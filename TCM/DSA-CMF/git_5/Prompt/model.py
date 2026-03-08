import torch
import torch.nn as nn
import torch.nn.functional as F
from functorch.einops import rearrange
from transformers import BertForMaskedLM
from transformers import XCLIPVisionModel, XCLIPVisionConfig
from transformers import ASTConfig, ASTModel
import warnings
warnings.filterwarnings('ignore')


# -------------------------- 辅助工具：数据划分校验（解决指标全1.0核心问题） --------------------------
def check_data_split(train_data, test_data, id_col='sample_id'):
    """校验训练/测试集无交集，避免数据泄露"""
    train_ids = set(train_data[id_col].tolist())
    test_ids = set(test_data[id_col].tolist())
    intersection = train_ids & test_ids
    if len(intersection) > 0:
        raise ValueError(f"训练/测试集存在{len(intersection)}个重复样本！数据泄露风险")
    print(f"数据划分校验通过：训练集{len(train_ids)}样本，测试集{len(test_ids)}样本，无交集")


# -------------------------- 辅助模块：GDFN（特征增强） --------------------------
class GDFN(nn.Module):
    def __init__(self, out_c, expansion_factor=2):
        super().__init__()
        self.conv1 = nn.Conv2d(out_c, out_c * expansion_factor, 1, 1, 0)
        self.conv2 = nn.Conv2d(out_c * expansion_factor, out_c, 1, 1, 0)
        self.dwconv = nn.Conv2d(out_c * expansion_factor, out_c * expansion_factor, 3, 1, 1, groups=out_c * expansion_factor)
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.dwconv(x)
        x = self.activation(x)
        x = self.conv2(x)
        return x


# -------------------------- 创新模块1：多模态提示嵌入层 --------------------------
class ModalityPromptEmbed(nn.Module):
    def __init__(self, modal_types, embed_dims, out_c):
        super().__init__()
        self.modal_prompts = nn.ModuleDict()
        self.out_c = out_c
        
        for modal, dim in zip(modal_types, embed_dims):
            if modal == "image":
                self.modal_prompts[modal] = nn.Conv2d(dim, out_c, 3, 1, 1)
            elif modal == "text":
                self.modal_prompts[modal] = nn.Sequential(
                    nn.Linear(dim, out_c * 16),
                    nn.GELU(),
                    nn.Unflatten(1, (out_c, 4, 4))
                )
            elif modal == "signal":
                # 1D卷积要求输入格式：(bs, in_channels, seq_len)
                self.modal_prompts[modal] = nn.Sequential(
                    nn.Conv1d(dim, out_c*2, 3, 1, 1),
                    nn.GELU(),
                    nn.Unflatten(1, (out_c, 2, -1))
                )
        
        self.global_prompt = nn.Parameter(torch.randn(1, out_c, 1, 1))

    def forward(self, modal_features):
        prompt_feats = {}
        for modal, feat in modal_features.items():
            embed_feat = self.modal_prompts[modal](feat)
            prompt_feats[modal] = embed_feat + self.global_prompt
            # 实时对齐尺寸
            max_h = max([v.shape[2] for v in prompt_feats.values()])
            max_w = max([v.shape[3] for v in prompt_feats.values()])
            prompt_feats[modal] = F.interpolate(
                prompt_feats[modal], 
                size=(max_h, max_w), 
                mode='bilinear', 
                align_corners=True
            )
        return prompt_feats


# -------------------------- 创新模块2：提示引导的动态权重器 --------------------------
class PromptGuidedDynamicWeighter(nn.Module):
    def __init__(self, out_c, num_modals):
        super().__init__()
        self.ms_cam = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Sigmoid()
        )
        self.weight_generator = nn.Sequential(
            nn.Conv2d(out_c, out_c//2, 1, 1, 0),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_c//2, 1)
        )
        self.num_modals = num_modals

    def forward(self, prompt_feats):
        modal_weights = []
        for feat in prompt_feats:
            cam_feat = self.ms_cam(feat) * feat
            weight = self.weight_generator(cam_feat)
            modal_weights.append(weight)
        
        dynamic_weights = torch.stack(modal_weights, dim=1)
        dynamic_weights = F.softmax(dynamic_weights, dim=1).unsqueeze(-1).unsqueeze(-1)
        weighted_feats = [feat * weight for feat, weight in zip(prompt_feats, dynamic_weights.unbind(1))]
        return dynamic_weights, weighted_feats


# -------------------------- 创新模块3：改进的MDTA（修复数值稳定性） --------------------------
class PromptMDTA(nn.Module):
    def __init__(self, out_c, num_modals):
        super().__init__()
        self.num_modals = num_modals
        self.q_conv = nn.ModuleList([nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        ) for _ in range(num_modals)])
        self.k_conv = nn.ModuleList([nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        ) for _ in range(num_modals)])
        self.v_conv = nn.ModuleList([nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        ) for _ in range(num_modals)])
        self.conv4 = nn.Conv2d(out_c * num_modals, out_c, 1, 1, 0)

    def forward(self, weighted_feats):
        b, c, h, w = weighted_feats[0].shape
        q_list, k_list, v_list = [], [], []
        
        for i in range(self.num_modals):
            feat = weighted_feats[i]
            q = self.q_conv[i](feat)
            q = rearrange(q, 'b c w h -> b (w h) c')
            k = self.k_conv[i](feat)
            k = rearrange(k, 'b c w h -> b c (w h)')
            v = self.v_conv[i](feat)
            v = rearrange(v, 'b c w h -> b (w h) c')
            q_list.append(q)
            k_list.append(k)
            v_list.append(v)
        
        aligned_v_list = []
        # 修复：将sqrt张量移至输入特征同一设备
        sqrt_c = torch.sqrt(torch.tensor(c, dtype=torch.float32, device=weighted_feats[0].device))
        for i in range(self.num_modals):
            cross_attention = 0
            for j in range(self.num_modals):
                A = torch.matmul(k_list[j], q_list[i])
                A = F.softmax(A / sqrt_c, dim=1)
                cross_attention += torch.matmul(v_list[j], A)
            aligned_v_list.append(cross_attention)
        
        aligned_v = torch.cat(aligned_v_list, dim=-1)
        aligned_v = rearrange(aligned_v, 'b (h w) (c nm) -> b (c nm) h w', h=h, w=w, c=c, nm=self.num_modals)
        return self.conv4(aligned_v)


# -------------------------- 主模型：基于提示的多模态动态加权融合网络 --------------------------
class PromptBasedDynamicFusion(nn.Module):
    def __init__(self, modal_config, out_c=64, output_dim=1):
        super().__init__()
        self.modal_types = modal_config['modal_types']
        self.num_modals = len(self.modal_types)
        self.out_c = out_c
        
        self.prompt_embed = ModalityPromptEmbed(
            modal_types=self.modal_types,
            embed_dims=modal_config['embed_dims'],
            out_c=out_c
        )
        
        self.dynamic_weighter = PromptGuidedDynamicWeighter(out_c=out_c, num_modals=self.num_modals)
        self.prompt_mdta = PromptMDTA(out_c=out_c, num_modals=self.num_modals)
        self.gdfn = GDFN(out_c=out_c)
        
        self.fusion_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_c, out_c//2),
            nn.GELU(),
            nn.Linear(out_c//2, output_dim)
        )

    def forward(self, modal_features, return_weights=False):
        prompt_feats = self.prompt_embed(modal_features)
        prompt_feats_list = list(prompt_feats.values())
        
        dynamic_weights, weighted_feats = self.dynamic_weighter(prompt_feats_list)
        aligned_feat = self.prompt_mdta(weighted_feats)
        fused_feat = self.gdfn(aligned_feat)
        out = self.fusion_head(fused_feat)
        
        # 修复：兼容权重返回/不返回两种场景
        if return_weights:
            return out, dynamic_weights
        return out


# -------------------------- 辅助：跨模态对齐损失 --------------------------
class CrossModalAlignmentLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.cos_sim = nn.CosineSimilarity(dim=1)

    def forward(self, prompt_feats_list):
        alignment_loss = 0.0
        for i in range(len(prompt_feats_list)):
            for j in range(i+1, len(prompt_feats_list)):
                feat_i = F.adaptive_avg_pool2d(prompt_feats_list[i], 1).flatten(1)
                feat_j = F.adaptive_avg_pool2d(prompt_feats_list[j], 1).flatten(1)
                sim = self.cos_sim(feat_i, feat_j)
                alignment_loss += (1 - sim).mean()
        return alignment_loss / (len(prompt_feats_list) * (len(prompt_feats_list)-1) / 2)


# -------------------------- 原有模块：CTCModule --------------------------
class CTCModule(nn.Module):
    def __init__(self, in_dim, out_seq_len):
        super(CTCModule, self).__init__()
        self.pred_output_position_inclu_blank = nn.LSTM(in_dim, out_seq_len+1, num_layers=2, batch_first=True)
        self.out_seq_len = out_seq_len
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        pred_output_position_inclu_blank, _ = self.pred_output_position_inclu_blank(x)
        prob_pred_output_position_inclu_blank = self.softmax(pred_output_position_inclu_blank)
        prob_pred_output_position = prob_pred_output_position_inclu_blank[:, :, 1:]
        prob_pred_output_position = prob_pred_output_position.transpose(1,2)
        pseudo_aligned_out = torch.bmm(prob_pred_output_position, x)
        return pseudo_aligned_out


# -------------------------- 原有模块：AlignSubNet --------------------------
class AlignSubNet(nn.Module):
    def __init__(self, args, mode):
        super(AlignSubNet, self).__init__()
        assert mode in ['avg_pool', 'ctc', 'conv1d']

        in_dim_t, in_dim_a, in_dim_v = 768, 768, 768
        seq_len_t, seq_len_a, seq_len_v = args.max_text_length, args.audio_token_len, args.video_token_len
        self.dst_len = args.av_token_len
        self.mode = mode

        self.ALIGN_WAY = {
            'avg_pool': self.__avg_pool,
            'ctc': self.__ctc,
            'conv1d': self.__conv1d
        }

        if mode == 'conv1d':
            self.conv1d_T = nn.Conv1d(seq_len_t, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_A = nn.Conv1d(seq_len_a, self.dst_len, kernel_size=1, bias=False)
            self.conv1d_V = nn.Conv1d(seq_len_v, self.dst_len, kernel_size=1, bias=False)
        elif mode == 'ctc':
            self.ctc_t = CTCModule(in_dim_t, self.dst_len)
            self.ctc_a = CTCModule(in_dim_a, self.dst_len)
            self.ctc_v = CTCModule(in_dim_v, self.dst_len)

    def get_seq_len(self):
        return self.dst_len
    
    def __ctc(self, text_x, audio_x, video_x):
        text_x = self.ctc_t(text_x) if text_x.size(1) != self.dst_len else text_x
        audio_x = self.ctc_a(audio_x) if audio_x.size(1) != self.dst_len else audio_x
        video_x = self.ctc_v(video_x) if video_x.size(1) != self.dst_len else video_x
        return text_x, audio_x, video_x

    def __avg_pool(self, text_x, audio_x, video_x):
        def align(x):
            raw_seq_len = x.size(1)
            if raw_seq_len == self.dst_len:
                return x
            if raw_seq_len // self.dst_len == raw_seq_len / self.dst_len:
                pad_len = 0
                pool_size = raw_seq_len // self.dst_len
            else:
                pad_len = self.dst_len - raw_seq_len % self.dst_len
                pool_size = raw_seq_len // self.dst_len + 1
            pad_x = x[:, -1, :].unsqueeze(1).expand([x.size(0), pad_len, x.size(-1)])
            x = torch.cat([x, pad_x], dim=1).view(x.size(0), pool_size, self.dst_len, -1)
            x = x.mean(dim=1)
            return x
        text_x = align(text_x)
        audio_x = align(audio_x)
        video_x = align(video_x)
        return text_x, audio_x, video_x
    
    def __conv1d(self, text_x, audio_x, video_x):
        text_x = self.conv1d_T(text_x) if text_x.size(1) != self.dst_len else text_x
        audio_x = self.conv1d_A(audio_x) if audio_x.size(1) != self.dst_len else audio_x
        video_x = self.conv1d_V(video_x) if video_x.size(1) != self.dst_len else video_x
        return text_x, audio_x, video_x
 
    def forward(self, text_x, audio_x, video_x):
        if text_x.size(1) == audio_x.size(1) == video_x.size(1):
            return text_x, audio_x, video_x
        return self.ALIGN_WAY[self.mode](text_x, audio_x, video_x)


# -------------------------- 原有模块：AVTModel（修复核心输入错误） --------------------------
class AVTModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM.from_pretrained(args.lm_model_name)

        self.no_video = args.no_video
        self.no_audio = args.no_audio

        if not args.no_fusion and not args.no_audio and not args.no_video:
            modal_config = {
                'modal_types': ['image', 'signal', 'text'],
                'embed_dims': [3, 768, 768]
            }
            self.fusion_module = PromptBasedDynamicFusion(modal_config, out_c=64, output_dim=768)
            self.av_token_id = args.av_token_id
            self.av_token_len = args.av_token_len
            self.a, self.b, self.c, self.d = args.a, args.b, args.c, args.d

        if not args.no_video:
            self.video_token_id = args.video_token_id
            self.video_token_len = args.video_token_len
            if args.pretrained_video_encoder is not None:
                config = XCLIPVisionConfig.from_pretrained(args.video_encoder_name)
                self.video_encoder = XCLIPVisionModel(config)
                print(f'Initializing video encoder with {args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt...')
                self.video_encoder.load_state_dict(torch.load(f'{args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt'))
            else:
                print(f'Initializing video encoder with {args.video_encoder_name}...')
                self.video_encoder = XCLIPVisionModel.from_pretrained(args.video_encoder_name)
        
        if not args.no_audio:
            self.audio_token_id = args.audio_token_id
            self.audio_token_len = args.audio_token_len
            if args.pretrained_audio_encoder is not None:
                config = ASTConfig.from_pretrained(args.audio_encoder_name)
                self.audio_encoder = ASTModel(config)
                print(f'Initializing audio encoder with {args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt...')
                self.audio_encoder.load_state_dict(torch.load(f'{args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt', map_location='cuda:0'))
            else:
                print(f'Initializing audio encoder with {args.audio_encoder_name}...')
                self.audio_encoder = ASTModel.from_pretrained(args.audio_encoder_name)

        self.embeddings = self.lm_model.bert.get_input_embeddings()
        self.embedding_dim = self.embeddings.embedding_dim
        self.no_fusion = args.no_fusion
    
    def embed_input(self, input_ids, video=None, audio=None):
        embeds = self.embeddings(input_ids)

        if not self.no_video:
            bs, f, c, h, w = video.shape
            video = video.view(-1, c, h, w)
            video_embeds = self.video_encoder(video).pooler_output.view(bs, f, -1)

            video_token_position = torch.nonzero(input_ids == self.video_token_id).reshape((bs,self.video_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.video_token_len):
                    embeds[bidx, video_token_position[bidx, i], :] = video_embeds[bidx, i, :]

        if not self.no_audio:
            bs = audio.shape[0]
            audio_embeds = self.audio_encoder(audio).pooler_output.unsqueeze(1)
            audio_token_position = torch.nonzero(input_ids == self.audio_token_id).reshape((bs,self.audio_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.audio_token_len):
                    embeds[bidx, audio_token_position[bidx, i], :] = audio_embeds[bidx, i, :]
        return embeds
    
    def embed_input_fusion(self, input_ids, video, audio, text_ids):
        embeds = self.embeddings(input_ids)
        # 文本特征
        text_embeds = self.embeddings(text_ids)
        text_feat = text_embeds[:, 0, :]
        
        # 视频特征
        bs, f, c, h, w = video.shape
        video_feat_reshaped = video.view(bs, f, c, h, w).mean(dim=1)
        
        # 音频特征（修复：调整维度为(bs, 768, 1)，匹配1D卷积输入）
        audio_feat = self.audio_encoder(audio).pooler_output  # (bs, 768)
        audio_feat_1d = audio_feat.unsqueeze(-1)  # (bs, 768, 1)
        
        # 多模态特征字典（修复后）
        modal_features = {
            'image': video_feat_reshaped,       # (bs, 3, h, w)
            'signal': audio_feat_1d,            # (bs, 768, 1) 符合1D卷积输入要求
            'text': text_feat                   # (bs, 768)
        }
        
        # 修复：兼容权重返回逻辑（避免单返回值报错）
        try:
            fusion_embeds, _ = self.fusion_module(modal_features, return_weights=True)
        except:
            fusion_embeds = self.fusion_module(modal_features, return_weights=False)
        fusion_embeds = fusion_embeds.unsqueeze(1).repeat(1, self.av_token_len, 1)
        
        # 填充融合特征
        av_token_position = torch.nonzero(input_ids == self.av_token_id).reshape((bs, self.av_token_len, 2))[:, :, 1]
        for bidx in range(bs):
            for i in range(self.av_token_len):
                embeds[bidx, av_token_position[bidx, i], :] = fusion_embeds[bidx, i, :]
        return embeds
        
    def forward(self, input_ids, attention_mask, label_mask, video=None, audio=None, text_ids=None):
        if (not self.no_fusion) and (not self.no_audio) and (not self.no_video):
            inputs_embeds = self.embed_input_fusion(input_ids, video, audio, text_ids)
        else:
            inputs_embeds = self.embed_input(input_ids, video, audio)
        output = self.lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = output.logits
        logits = logits[label_mask != 0][:, self.label_id_list]
        return logits


# -------------------------- 原有模块：VTModel --------------------------
class VTModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM.from_pretrained(args.lm_model_name)
        self.no_video = args.no_video
        
        if not args.no_video:
            self.video_token_id = args.video_token_id
            self.video_token_len = args.video_token_len
            if args.pretrained_video_encoder is not None:
                config = XCLIPVisionConfig.from_pretrained(args.video_encoder_name)
                self.video_encoder = XCLIPVisionModel(config)
                print(f'initializing video encoder with normalized_pretrained_video_encoder/epoch_{args.pretrained_video_encoder}.pt')
                self.video_encoder.load_state_dict(torch.load(f'normalized_pretrained_video_encoder/epoch_{args.pretrained_video_encoder}.pt'))
            else:
                print(f'initializing video encoder with {args.video_encoder_name}')
                self.video_encoder = XCLIPVisionModel.from_pretrained(args.video_encoder_name)

        self.embeddings = self.lm_model.bert.get_input_embeddings()
        self.embedding_dim = self.embeddings.embedding_dim
    
    def embed_input(self, input_ids, video=None):
        embeds = self.embeddings(input_ids)
        if not self.no_video:
            bs, f, c, h, w = video.shape
            video = video.view(-1, c, h, w)
            video_embeds = self.video_encoder(video).pooler_output.view(bs, f, -1)
            video_token_position = torch.nonzero(input_ids == self.video_token_id).reshape((bs,self.video_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.video_token_len):
                    embeds[bidx, video_token_position[bidx, i], :] = video_embeds[bidx, i, :]
        return embeds
        
    def forward(self, input_ids, attention_mask, label_mask, video=None):
        inputs_embeds = self.embed_input(input_ids, video)
        output = self.lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = output.logits
        logits = logits[label_mask != 0][:, self.label_id_list]
        return logits


# -------------------------- 原有模块：ATModel --------------------------
class ATModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM.from_pretrained(args.lm_model_name)
        self.no_audio = args.no_audio
        
        if not args.no_audio:
            self.audio_token_id = args.audio_token_id
            self.audio_token_len = args.audio_token_len
            if args.pretrained_audio_encoder is not None:
                config = ASTConfig.from_pretrained(args.audio_encoder_name)
                self.audio_encoder = ASTModel(config)
                print(f'initializing audio encoder with pretrained_audio_encoder/epoch_{args.pretrained_audio_encoder}.pt')
                self.audio_encoder.load_state_dict(torch.load(f'pretrained_audio_encoder/epoch_{args.pretrained_audio_encoder}.pt'))
            else:
                print(f'initializing audio encoder with {args.audio_encoder_name}')
                self.audio_encoder = ASTModel.from_pretrained(args.audio_encoder_name)

        self.embeddings = self.lm_model.bert.get_input_embeddings()
        self.embedding_dim = self.embeddings.embedding_dim
    
    def embed_input(self, input_ids, audio=None):
        embeds = self.embeddings(input_ids)
        if not self.no_audio:
            bs = audio.shape[0]
            audio_embeds = self.audio_encoder(audio).pooler_output
            audio_token_position = torch.nonzero(input_ids == self.audio_token_id).reshape((bs,self.audio_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.audio_token_len):
                    embeds[bidx, audio_token_position[bidx, i], :] = audio_embeds[bidx, :]
        return embeds
        
    def forward(self, input_ids, attention_mask, label_mask, audio=None):
        inputs_embeds = self.embed_input(input_ids, audio)
        output = self.lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = output.logits
        logits = logits[label_mask != 0][:, self.label_id_list]
        return logits