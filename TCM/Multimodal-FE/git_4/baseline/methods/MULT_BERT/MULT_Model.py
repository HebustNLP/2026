#MIntRec
# import torch
# import torch.nn.functional as F
# from .SubNets.FeatureNets import BERTEncoder
# from .SubNets.transformers_encoder.transformer import TransformerEncoder
# from torch import nn
# from .AlignNets import AlignSubNet
# from einops import rearrange


# class MULT_Model(nn.Module):
    
#     def __init__(self, config, args):

#         super(MULT_Model, self).__init__()
        
#         self.args = args
#         if args.need_aligned:
#             self.alignNet = AlignSubNet(args, args.aligned_method)

#         video_feat_dim = args.video_feat_dim
#         text_feat_dim = args.text_feat_dim
#         audio_feat_dim = args.audio_feat_dim

#         dst_feature_dims = args.dst_feature_dims

#         self.orig_d_l, self.orig_d_a, self.orig_d_v = text_feat_dim, audio_feat_dim, video_feat_dim
#         self.d_l = self.d_a = self.d_v = dst_feature_dims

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
#         self.device = args.device


#         self.proj_l = nn.Linear(self.orig_d_l, self.d_l)
#         self.proj_a = nn.Linear(self.orig_d_a, self.d_a)
#         self.proj_v = nn.Linear(self.orig_d_v, self.d_v)


#         # self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
#         # self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
#         # self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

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


#         proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
#         proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
#         proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

#         proj_x_a = proj_x_a.permute(1, 0, 2)
#         proj_x_v = proj_x_v.permute(1, 0, 2)
#         proj_x_l = proj_x_l.permute(1, 0, 2)

#         # (V,A) --> L
#         h_l_with_as = self.trans_l_with_a(proj_x_l, proj_x_a, proj_x_a)
#         h_l_with_vs = self.trans_l_with_v(proj_x_l, proj_x_v, proj_x_v)    # Dimension (L, N, d_l)

#         h_ls = torch.cat([h_l_with_as, h_l_with_vs], dim = 2)
#         h_ls = self.trans_l_mem(h_ls)

#         if type(h_ls) == tuple:
#             h_ls = h_ls[0]

#         # last_h_l = last_hs = h_ls[-1]   # Take the last output for prediction
#         # last_h_l = last_hs = torch.mean(h_ls,dim=0)


#         # (L,V) --> A
#         h_a_with_ls = self.trans_a_with_l(proj_x_a, proj_x_l, proj_x_l)
#         h_a_with_vs = self.trans_a_with_v(proj_x_a, proj_x_v, proj_x_v)
#         h_as = torch.cat([h_a_with_ls, h_a_with_vs], dim=2)
#         h_as = self.trans_a_mem(h_as)
#         if type(h_as) == tuple:
#             h_as = h_as[0]
#         # last_h_a = last_hs = h_as[-1]    
#         # last_h_a = last_hs = torch.mean(h_as,dim=0)

#         # (L,A) --> V
#         h_v_with_ls = self.trans_v_with_l(proj_x_v, proj_x_l, proj_x_l)
#         h_v_with_as = self.trans_v_with_a(proj_x_v, proj_x_a, proj_x_a)
#         h_vs = torch.cat([h_v_with_ls, h_v_with_as], dim=2)
#         h_vs = self.trans_v_mem(h_vs)
#         if type(h_vs) == tuple:
#             h_vs = h_vs[0]
#         # last_h_v = last_hs = h_vs[-1]
#         # last_h_v = last_hs = torch.mean(h_vs,dim=0)
        

#         last_hs = torch.cat([h_ls, h_as, h_vs], dim=2) 
        
#         last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        
#         last_hs_proj += last_hs
        
#         return last_hs_proj.permute(1, 0, 2)

#     def forward(self, text_feats, video_feats, audio_feats):

#         if self.args.need_aligned:
#             text_feats, video_feats, audio_feats  = self.alignNet(text_feats, video_feats, audio_feats)

#         x_l = text_feats
#         x_a = audio_feats
#         x_v = video_feats

#         fuse_embedding = self.fuse(x_l, x_v, x_a)

#         return fuse_embedding

#MELD
import torch
import torch.nn as nn
import torch.nn.functional as F
from .AlignNets import AlignSubNet

class MULT_Model(nn.Module):
    def __init__(self, config, args):
        super(MULT_Model, self).__init__()
        self.args = args
        self.alignNet = AlignSubNet(args)
        self.dst_len = args.dst_len  # 强制对齐长度为50
        
        # 统一所有特征维度为BERT隐藏层维度768
        self.text_feat_dim = config.hidden_size  # 768
        self.video_feat_dim = config.hidden_size  # 768
        self.audio_feat_dim = config.hidden_size  # 768

        # 投影层：输入=输出=768（维度完全匹配）
        self.text_proj = nn.Linear(self.text_feat_dim, config.hidden_size)
        self.video_proj = nn.Linear(self.video_feat_dim, config.hidden_size)
        self.audio_proj = nn.Linear(self.audio_feat_dim, config.hidden_size)

        # 跨模态注意力层
        self.multi_modal_att = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=8,
            batch_first=True
        )

    def forward(self, text_feats, video_feats, audio_feats):
        # 第一步：特征对齐（仅对齐序列长度到50）
        text_feats, video_feats, audio_feats = self.alignNet(text_feats, video_feats, audio_feats)
        
        # 强制校验：所有特征长度必须为50（快速定位问题）
        assert text_feats.size(1) == self.dst_len, f"文本特征长度{text_feats.size(1)}≠{self.dst_len}"
        assert video_feats.size(1) == self.dst_len, f"视频特征长度{video_feats.size(1)}≠{self.dst_len}"
        assert audio_feats.size(1) == self.dst_len, f"音频特征长度{audio_feats.size(1)}≠{self.dst_len}"

        # 第二步：强制统一特征维度为768（解决维度不一致）
        if video_feats.size(-1) != 768:
            video_feats = F.linear(video_feats, nn.Parameter(torch.randn(768, video_feats.size(-1))).to(video_feats.device))
        if audio_feats.size(-1) != 768:
            audio_feats = F.linear(audio_feats, nn.Parameter(torch.randn(768, audio_feats.size(-1))).to(audio_feats.device))
        if text_feats.size(-1) != 768:
            text_feats = F.linear(text_feats, nn.Parameter(torch.randn(768, text_feats.size(-1))).to(text_feats.device))

        # 第三步：特征投影（维度完全匹配）
        text_feats = self.text_proj(text_feats)
        video_feats = self.video_proj(video_feats)
        audio_feats = self.audio_proj(audio_feats)
        
        # 第四步：跨模态融合
        fused_embedding = text_feats + video_feats + audio_feats
        fused_embedding, _ = self.multi_modal_att(fused_embedding, fused_embedding, fused_embedding)
        
        # 最终校验：融合特征长度必须为50
        assert fused_embedding.size(1) == self.dst_len, f"融合特征长度{fused_embedding.size(1)}≠{self.dst_len}"
        
        return fused_embedding