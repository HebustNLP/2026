#MIntRec
# import torch
# import torch.nn.functional as F
# from .SubNets.FeatureNets import BERTEncoder
# from .SubNets.transformers_encoder.transformer import TransformerEncoder
# from torch import nn
# from einops import rearrange

# __all__ = ['MULT']


# class MULT_Model(nn.Module):
    
#     def __init__(self, args):
#         super(MULT_Model, self).__init__()
        
#         # 1. BERT 本地加载（确保不联网）
#         self.text_subnet = BERTEncoder.from_pretrained(
#             "/home/sharing/disk1/disk3/bert-base-uncased",  # 替换为你的本地 BERT 路径
#             cache_dir=args.cache_path if args.cache_path else "/home/sharing/disk1/disk3/TAV/cache"
#         )
        
#         # 2. 核心修改：强制设置视频特征维度为 256（忽略外部参数，避免传递失效）
#         self.text_feat_dim = args.text_feat_dim  # 保留外部参数（文本特征维度，如 BERT 768）
#         self.audio_feat_dim = args.audio_feat_dim  # 保留外部参数（音频特征维度，按实际数据填写）
#         self.video_feat_dim = 256  # 强制设为 256（与报错中实际输入维度一致）

#         dst_feature_dims = args.dst_feature_dims  # 保留原有配置（如 120）

#         # 原始维度：视频维度固定为 256
#         self.orig_d_l, self.orig_d_a, self.orig_d_v = self.text_feat_dim, self.audio_feat_dim, self.video_feat_dim
#         self.d_l = self.d_a = self.d_v = dst_feature_dims  # 所有模态投影后的维度（如 120）

#         # 以下参数保留原有配置
#         self.num_heads = args.nheads
#         self.layers = args.n_levels
#         self.attn_dropout = args.attn_dropout
#         self.attn_dropout_a = args.attn_dropout_a
#         self.attn_dropout_v = args.attn_dropout_v

#         self.relu_dropout = args.relu_dropout
#         self.embed_dropout = args.embed_dropout
#         self.res_dropout = args.res_dropout
#         self.output_dropout = args.output_dropout
#         self.text_dropout = args.text_dropout
#         self.attn_mask = args.attn_mask
        
#         self.combined_dim = combined_dim = 2 * (self.d_l + self.d_a + self.d_v)
#         args.feat_size = combined_dim
#         output_dim = args.num_labels
#         self.device = args.device

#         # 投影层：视频投影层输入通道数现在是 256（self.orig_d_v=256）
#         self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
#         self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
#         self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)
#         # 现在 self.proj_v 权重形状为 [120, 256, 1]，完全匹配输入 [16, 256, 230]

#         # 以下网络结构保留原有逻辑
#         self.trans_l_with_a = self._get_network(self_type='la')
#         self.trans_l_with_v = self._get_network(self_type='lv')

#         self.trans_a_with_l = self._get_network(self_type='al')
#         self.trans_a_with_v = self._get_network(self_type='av')

#         self.trans_v_with_l = self._get_network(self_type='vl')
#         self.trans_v_with_a = self._get_network(self_type='va')

#         self.trans_l_mem = self._get_network(self_type='l_mem', layers=3)
#         self.trans_a_mem = self._get_network(self_type='a_mem', layers=3)
#         self.trans_v_mem = self._get_network(self_type='v_mem', layers=3)

#         self.proj1 = nn.Linear(combined_dim, combined_dim)
#         self.proj2 = nn.Linear(combined_dim, combined_dim)
#         self.out_layer = nn.Linear(combined_dim, output_dim)
        
#     def _get_network(self, self_type='l', layers=-1):
#         if self_type in ['l', 'vl', 'al']:
#             embed_dim, attn_dropout = self.d_l, self.attn_dropout
#         elif self_type in ['a', 'la', 'va']:
#             embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
#         elif self_type in ['v', 'lv', 'av']:
#             embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
#         elif self_type == 'l_mem':
#             embed_dim, attn_dropout = 2 * self.d_l, self.attn_dropout
#         elif self_type == 'a_mem':
#             embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout
#         elif self_type == 'v_mem':
#             embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout
#         else:
#             raise ValueError("Unknown network type")
        
#         return TransformerEncoder(embed_dim=embed_dim,
#                                   num_heads=self.num_heads,
#                                   layers=max(self.layers, layers),
#                                   attn_dropout=attn_dropout,
#                                   relu_dropout=self.relu_dropout,
#                                   res_dropout=self.res_dropout,
#                                   embed_dropout=self.embed_dropout,
#                                   attn_mask=self.attn_mask)

#     def fuse(self, x_l, x_v, x_a):
#         # 投影层现在完全匹配输入维度
#         proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
#         proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
#         proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)  # 现在 x_v 是 256 通道，proj_v 输入也是 256

#         proj_x_a = proj_x_a.permute(2, 0, 1)
#         proj_x_v = proj_x_v.permute(2, 0, 1)
#         proj_x_l = proj_x_l.permute(2, 0, 1)

#         # (V,A) --> L
#         h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a)
#         h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)

#         h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim=2)
#         h_ls = self.trans_l_mem(h_ls)
#         if type(h_ls) == tuple:
#             h_ls = h_ls[0]
#         last_h_l = last_hs = h_ls[-1]

#         # (L,V) --> A
#         h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l)
#         h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)
#         h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)
#         h_as = self.trans_a_mem(h_as)
#         if type(h_as) == tuple:
#             h_as = h_as[0]
#         last_h_a = last_hs = h_as[-1]

#         # (L,A) --> V
#         h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l)
#         h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)
#         h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
#         h_vs = self.trans_v_mem(h_vs)
#         if type(h_vs) == tuple:
#             h_vs = h_vs[0]
#         last_h_v = last_hs = h_vs[-1]

#         last_hs = torch.cat([last_h_l, last_h_a, last_h_v], dim=1) 
        
#         last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
#         last_hs_proj += last_hs
        
#         logits = self.out_layer(last_hs_proj)
#         return logits, last_hs

#     def forward(self, text_feats, video_feats, audio_feats):
#         video_feats, audio_feats = video_feats.float(), audio_feats.float()

#         text = self.text_subnet(text_feats)
#         x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
#         x_a = audio_feats.transpose(1, 2)
#         x_v = video_feats.transpose(1, 2)  # 形状 [16, 256, 230]，与 proj_v 输入通道数一致

#         logits, last_hs = self.fuse(x_l, x_v, x_a)
#         return logits, last_hs


#MELD
import torch
import torch.nn.functional as F
from .SubNets.FeatureNets import BERTEncoder
from .SubNets.transformers_encoder.transformer import TransformerEncoder
from torch import nn
from einops import rearrange

__all__ = ['MULT']


class MULT_Model(nn.Module):
    
    def __init__(self, args):
        super(MULT_Model, self).__init__()
        
        # 1. BERT 本地加载（确保不联网）
        self.text_subnet = BERTEncoder.from_pretrained(
            "/home/sharing/disk1/disk3/bert-base-uncased",  # 替换为你的本地 BERT 路径
            cache_dir=args.cache_path if args.cache_path else "/home/sharing/disk1/disk3/TAV/cache"
        )
        
        # 2. 从args读取特征维度，移除硬编码（关键修改）
        self.text_feat_dim = args.text_feat_dim  # 文本特征维度（如BERT 768）
        self.audio_feat_dim = args.audio_feat_dim  # 音频特征维度（按实际数据填写）
        self.video_feat_dim = args.video_feat_dim  # 视频特征维度（从args传入，MELD-DA为1024）

        dst_feature_dims = args.dst_feature_dims  # 投影后的维度（如120）

        # 原始维度：使用从args读取的维度
        self.orig_d_l, self.orig_d_a, self.orig_d_v = self.text_feat_dim, self.audio_feat_dim, self.video_feat_dim
        self.d_l = self.d_a = self.d_v = dst_feature_dims  # 所有模态投影后的维度

        # 以下参数保留原有配置
        self.num_heads = args.nheads
        self.layers = args.n_levels
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v

        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask
        
        self.combined_dim = combined_dim = 2 * (self.d_l + self.d_a + self.d_v)
        args.feat_size = combined_dim
        output_dim = args.num_labels
        self.device = args.device

        # 投影层：输入通道数使用从args读取的原始维度（关键修改）
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # 以下网络结构保留原有逻辑
        self.trans_l_with_a = self._get_network(self_type='la')
        self.trans_l_with_v = self._get_network(self_type='lv')

        self.trans_a_with_l = self._get_network(self_type='al')
        self.trans_a_with_v = self._get_network(self_type='av')

        self.trans_v_with_l = self._get_network(self_type='vl')
        self.trans_v_with_a = self._get_network(self_type='va')

        self.trans_l_mem = self._get_network(self_type='l_mem', layers=3)
        self.trans_a_mem = self._get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self._get_network(self_type='v_mem', layers=3)

        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)
        
    def _get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'vl', 'al']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = 2 * self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = 2 * self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = 2 * self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")
        
        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)

    def fuse(self, x_l, x_v, x_a):
        # 投影层：根据原始维度和目标维度是否相等决定是否卷积（保留原有逻辑）
        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        proj_x_a = proj_x_a.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_l = proj_x_l.permute(2, 0, 1)

        # (V,A) --> L
        h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a)
        h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)

        h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim=2)
        h_ls = self.trans_l_mem(h_ls)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = last_hs = h_ls[-1]

        # (L,V) --> A
        h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l)
        h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)
        h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)
        h_as = self.trans_a_mem(h_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = last_hs = h_as[-1]

        # (L,A) --> V
        h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l)
        h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)
        h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = last_hs = h_vs[-1]

        last_hs = torch.cat([last_h_l, last_h_a, last_h_v], dim=1) 
        
        last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        
        logits = self.out_layer(last_hs_proj)
        return logits, last_hs

    def forward(self, text_feats, video_feats, audio_feats):
        video_feats, audio_feats = video_feats.float(), audio_feats.float()

        text = self.text_subnet(text_feats)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio_feats.transpose(1, 2)
        x_v = video_feats.transpose(1, 2)  # 输入维度现在为[B, video_feat_dim, seq_len]，与proj_v匹配

        logits, last_hs = self.fuse(x_l, x_v, x_a)
        return logits, last_hs