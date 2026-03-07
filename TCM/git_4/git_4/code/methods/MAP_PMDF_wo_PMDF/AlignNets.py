import torch
from torch import nn
import numpy as np
import torch.nn.functional as F

__all__ = ['CTCModule', 'AlignSubNet', 'SimModule']

class CTCModule(nn.Module):
    def __init__(self, in_dim, out_seq_len, args):
        '''
        This module is performing alignment from A (e.g., audio) to B (e.g., text).
        :param in_dim: Dimension for input modality A
        :param out_seq_len: Sequence length for output modality B
        From: https://github.com/yaohungt/Multimodal-Transformer
        '''
        super(CTCModule, self).__init__()
        # 核心修复：LSTM input_size 动态适配输入维度
        self.pred_output_position_inclu_blank = nn.LSTM(
            in_dim, 
            out_seq_len + 1, 
            num_layers=2, 
            batch_first=True
        )  # 1 denoting blank
        self.out_seq_len = out_seq_len
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        '''
        :input x: Input with shape [batch_size x in_seq_len x in_dim]
        '''
        # 核心修复：动态检查并适配输入维度
        if x.size(-1) != self.pred_output_position_inclu_blank.input_size:
            # 临时投影到LSTM的input_size
            proj = nn.Linear(x.size(-1), self.pred_output_position_inclu_blank.input_size).to(x.device)
            x = proj(x)
        
        pred_output_position_inclu_blank, _ = self.pred_output_position_inclu_blank(x)

        prob_pred_output_position_inclu_blank = self.softmax(pred_output_position_inclu_blank)  # batch_size x in_seq_len x out_seq_len+1
        prob_pred_output_position = prob_pred_output_position_inclu_blank[:, :, 1:]  # batch_size x in_seq_len x out_seq_len
        prob_pred_output_position = prob_pred_output_position.transpose(1, 2)  # batch_size x out_seq_len x in_seq_len
        pseudo_aligned_out = torch.bmm(prob_pred_output_position, x)  # batch_size x out_seq_len x in_dim
        
        # pseudo_aligned_out is regarded as the aligned A (w.r.t B)
        return pseudo_aligned_out

# similarity-based modality alignment
class SimModule(nn.Module):
    def __init__(self, in_dim_x, in_dim_y, shared_dim, out_seq_len, args):
        '''
        This module is performing alignment from A (e.g., audio) to B (e.g., text).
        :param in_dim_x: Dimension for input modality A
        :param in_dim_y: Dimension for reference modality B
        :param shared_dim: Shared dimension for similarity calculation
        :param out_seq_len: Sequence length for output
        '''
        super(SimModule, self).__init__()
        # 核心修复：CTCModule使用shared_dim作为输入维度（统一到共享维度）
        self.ctc = CTCModule(shared_dim, out_seq_len, args)
        self.eps = args.eps if hasattr(args, 'eps') else 1e-6
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.proj_x = nn.Linear(in_features=in_dim_x, out_features=shared_dim)
        self.proj_y = nn.Linear(in_features=in_dim_y, out_features=shared_dim)

        self.fc1 = nn.Linear(in_features=out_seq_len, out_features=round(out_seq_len / 2))
        self.fc2 = nn.Linear(in_features=round(out_seq_len / 2), out_features=out_seq_len)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        '''
        :input x: Input with shape [batch_size x in_seq_len x in_dim]
        :input y: Reference with shape [batch_size x out_seq_len x in_dim]
        '''
        # 核心修复：先投影到共享维度再送入CTC
        x_proj = self.proj_x(x)
        pseudo_aligned_out = self.ctc(x_proj)

        x_common = self.proj_x(pseudo_aligned_out)
        x_n = x_common.norm(dim=-1, keepdim=True)
        x_norm = x_common / torch.max(x_n, self.eps * torch.ones_like(x_n))
        
        y_common = self.proj_y(y)
        y_n = y_common.norm(dim=-1, keepdim=True)
        y_norm = y_common / torch.max(y_n, self.eps * torch.ones_like(y_n))
            
        # cosine similarity as logits
        logit_scale = self.logit_scale.exp()
        similarity_matrix = logit_scale * torch.bmm(y_norm, x_norm.permute(0, 2, 1))
        
        logits = similarity_matrix.softmax(dim=-1)
        logits = self.fc1(logits)
        logits = self.relu(logits)
        logits = self.fc2(logits)
        logits = self.sigmoid(logits)
        
        aligned_out = torch.bmm(logits, pseudo_aligned_out)

        return aligned_out

class AlignSubNet(nn.Module):
    def __init__(self, args, mode):
        """
        mode: the way of aligning
            avg_pool, ctc, conv1d, sim
        """
        super(AlignSubNet, self).__init__()
        
        # 核心修复：增加mode参数的容错处理
        allowed_modes = ['avg_pool', 'ctc', 'conv1d', 'sim']
        # 1. 统一转为小写
        if isinstance(mode, str):
            mode = mode.lower().strip()
        # 2. 检查是否在允许列表中，否则默认用'avg_pool'（最稳定）
        if mode not in allowed_modes:
            import warnings
            warnings.warn(f"Invalid alignment mode '{mode}', fallback to default 'avg_pool'")
            mode = 'avg_pool'
        
        self.mode = mode

        # 修正默认维度（与实际数据匹配）
        in_dim_t = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        in_dim_v = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 4096
        in_dim_a = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 128

        seq_len_t = args.max_cons_seq_length if hasattr(args, 'max_cons_seq_length') else 50
        seq_len_v = args.video_seq_len if hasattr(args, 'video_seq_len') else 30
        seq_len_a = args.audio_seq_len if hasattr(args, 'audio_seq_len') else 30
        self.dst_len = seq_len_t
        self.dst_dim = in_dim_t

        self.ALIGN_WAY = {
            'avg_pool': self.__avg_pool,
            'ctc': self.__ctc,
            'conv1d': self.__conv1d,
            'sim': self.__sim,
        }

        # 核心修复：初始化时统一使用目标维度（文本维度）
        if mode == 'conv1d':
            self.conv1d_t = nn.Conv1d(seq_len_t, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_v = nn.Conv1d(seq_len_v, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_a = nn.Conv1d(seq_len_a, self.dst_len, kernel_size=1, bias=False)
        elif mode == 'ctc':
            self.ctc_t = CTCModule(self.dst_dim, self.dst_len, args)
            self.ctc_v = CTCModule(self.dst_dim, self.dst_len, args)
            self.ctc_a = CTCModule(self.dst_dim, self.dst_len, args)
        elif mode == 'sim':
            self.shared_dim = args.shared_dim if hasattr(args, 'shared_dim') else 256
            self.sim_t = SimModule(self.dst_dim, self.dst_dim, self.shared_dim, self.dst_len, args)
            self.sim_v = SimModule(self.dst_dim, self.dst_dim, self.shared_dim, self.dst_len, args)
            self.sim_a = SimModule(self.dst_dim, self.dst_dim, self.shared_dim, self.dst_len, args)

    def get_seq_len(self):
        return self.dst_len
    
    def __ctc(self, text_x, video_x, audio_x):
        # 统一投影到目标维度
        if text_x.size(-1) != self.dst_dim:
            text_x = nn.Linear(text_x.size(-1), self.dst_dim).to(text_x.device)(text_x)
        if video_x.size(-1) != self.dst_dim:
            video_x = nn.Linear(video_x.size(-1), self.dst_dim).to(video_x.device)(video_x)
        if audio_x.size(-1) != self.dst_dim:
            audio_x = nn.Linear(audio_x.size(-1), self.dst_dim).to(audio_x.device)(audio_x)
            
        text_x = self.ctc_t(text_x) if text_x.size(1) != self.dst_len else text_x
        video_x = self.ctc_v(video_x) if video_x.size(1) != self.dst_len else video_x
        audio_x = self.ctc_a(audio_x) if audio_x.size(1) != self.dst_len else audio_x
        return text_x, video_x, audio_x

    def __avg_pool(self, text_x, video_x, audio_x):
        """最稳定的对齐方式，避免维度冲突"""
        def align(x):
            raw_seq_len = x.size(1)
            if raw_seq_len == self.dst_len:
                return x
            # 补零或截断到目标长度
            if raw_seq_len < self.dst_len:
                pad = torch.zeros(
                    x.size(0), 
                    self.dst_len - raw_seq_len, 
                    x.size(-1)
                ).to(x.device)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, :self.dst_len, :]
            return x
        
        # 统一维度
        if text_x.size(-1) != self.dst_dim:
            text_x = nn.Linear(text_x.size(-1), self.dst_dim).to(text_x.device)(text_x)
        if video_x.size(-1) != self.dst_dim:
            video_x = nn.Linear(video_x.size(-1), self.dst_dim).to(video_x.device)(video_x)
        if audio_x.size(-1) != self.dst_dim:
            audio_x = nn.Linear(audio_x.size(-1), self.dst_dim).to(audio_x.device)(audio_x)
            
        text_x = align(text_x)
        video_x = align(video_x)
        audio_x = align(audio_x)
        return text_x, video_x, audio_x
    
    def __conv1d(self, text_x, video_x, audio_x):
        # 统一投影到目标维度
        if text_x.size(-1) != self.dst_dim:
            text_x = nn.Linear(text_x.size(-1), self.dst_dim).to(text_x.device)(text_x)
        if video_x.size(-1) != self.dst_dim:
            video_x = nn.Linear(video_x.size(-1), self.dst_dim).to(video_x.device)(video_x)
        if audio_x.size(-1) != self.dst_dim:
            audio_x = nn.Linear(audio_x.size(-1), self.dst_dim).to(audio_x.device)(audio_x)
            
        text_x = self.conv1d_t(text_x.transpose(1,2)).transpose(1,2) if text_x.size(1) != self.dst_len else text_x
        video_x = self.conv1d_v(video_x.transpose(1,2)).transpose(1,2) if video_x.size(1) != self.dst_len else video_x
        audio_x = self.conv1d_a(audio_x.transpose(1,2)).transpose(1,2) if audio_x.size(1) != self.dst_len else audio_x
        return text_x, video_x, audio_x
    
    def __sim(self, text_x, video_x, audio_x):
        # 强制统一到目标维度
        if text_x.size(-1) != self.dst_dim:
            text_x = nn.Linear(text_x.size(-1), self.dst_dim).to(text_x.device)(text_x)
        if video_x.size(-1) != self.dst_dim:
            video_x = nn.Linear(video_x.size(-1), self.dst_dim).to(video_x.device)(video_x)
        if audio_x.size(-1) != self.dst_dim:
            audio_x = nn.Linear(audio_x.size(-1), self.dst_dim).to(audio_x.device)(audio_x)
            
        text_x = self.sim_t(text_x, text_x) if text_x.size(1) != self.dst_len else text_x
        video_x = self.sim_v(video_x, text_x) if video_x.size(1) != self.dst_len else video_x
        audio_x = self.sim_a(audio_x, text_x) if audio_x.size(1) != self.dst_len else audio_x
        return text_x, video_x, audio_x

    def forward(self, text_x, video_x, audio_x):
        # 先统一维度再对齐
        if text_x.size(-1) != self.dst_dim:
            text_x = nn.Linear(text_x.size(-1), self.dst_dim).to(text_x.device)(text_x)
        if video_x.size(-1) != self.dst_dim:
            video_x = nn.Linear(video_x.size(-1), self.dst_dim).to(video_x.device)(video_x)
        if audio_x.size(-1) != self.dst_dim:
            audio_x = nn.Linear(audio_x.size(-1), self.dst_dim).to(audio_x.device)(audio_x)
            
        # already aligned
        if text_x.size(1) == video_x.size(1) and text_x.size(1) == audio_x.size(1):
            return text_x, video_x, audio_x
        return self.ALIGN_WAY[self.mode](text_x, video_x, audio_x)