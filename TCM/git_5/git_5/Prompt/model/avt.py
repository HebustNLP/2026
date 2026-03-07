import torch
import torch.nn as nn
import torch.nn.functional as F
from functorch.einops import rearrange
from .modeling_bert import BertForMaskedLM_Prompt
from transformers import XCLIPVisionConfig
from .modeling_x_clip import XCLIPVisionModel_Prompt
from transformers import ASTConfig
from .modeling_audio_spectrogram_transformer import ASTModel_Prompt
import copy

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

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

# -------------------------- 创新模块1：多模态提示嵌入层（修复维度问题） --------------------------
class ModalityPromptEmbed(nn.Module):
    def __init__(self, out_c, video_dim=768, audio_dim=768):
        super().__init__()
        self.out_c = out_c
        
        # 视频特征提示嵌入（适配 (bs, 1, 768) 输入）
        self.video_prompt = nn.Sequential(
            nn.Linear(video_dim, out_c * 16),  # (bs, 1, 768) -> (bs, 1, 1024)
            nn.GELU(),
            nn.Flatten(1, 2),                  # (bs, 1, 1024) -> (bs, 1024)
            nn.Unflatten(1, (out_c, 4, 4))     # (bs, 1024) -> (bs, 64, 4, 4)
        )
        
        # 音频特征提示嵌入（适配 (bs, 1, 768) 输入）
        self.audio_prompt = nn.Sequential(
            nn.Linear(audio_dim, out_c * 16),  # (bs, 1, 768) -> (bs, 1, 1024)
            nn.GELU(),
            nn.Flatten(1, 2),                  # (bs, 1, 1024) -> (bs, 1024)
            nn.Unflatten(1, (out_c, 4, 4))     # (bs, 1024) -> (bs, 64, 4, 4)
        )
        
        self.global_prompt = nn.Parameter(torch.randn(1, out_c, 1, 1))

    def forward(self, video_feat, audio_feat):
        # 处理视频特征 (bs, 1, 768) -> (bs, out_c, 4, 4)
        video_embed = self.video_prompt(video_feat) + self.global_prompt
        # 处理音频特征 (bs, 1, 768) -> (bs, out_c, 4, 4)
        audio_embed = self.audio_prompt(audio_feat) + self.global_prompt
        
        # 对齐尺寸（确保兼容性）
        max_h = max(video_embed.shape[2], audio_embed.shape[2])
        max_w = max(video_embed.shape[3], audio_embed.shape[3])
        
        video_embed = F.interpolate(video_embed, size=(max_h, max_w), mode='bilinear', align_corners=True)
        audio_embed = F.interpolate(audio_embed, size=(max_h, max_w), mode='bilinear', align_corners=True)
        
        return video_embed, audio_embed

# -------------------------- 创新模块2：提示引导的动态权重器 --------------------------
class PromptGuidedDynamicWeighter(nn.Module):
    def __init__(self, out_c):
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

    def forward(self, video_embed, audio_embed):
        # 计算视频权重
        video_cam = self.ms_cam(video_embed) * video_embed
        video_weight = self.weight_generator(video_cam)
        
        # 计算音频权重
        audio_cam = self.ms_cam(audio_embed) * audio_embed
        audio_weight = self.weight_generator(audio_cam)
        
        # 归一化权重
        weights = torch.stack([video_weight, audio_weight], dim=1)
        weights = F.softmax(weights, dim=1).unsqueeze(-1).unsqueeze(-1)
        
        # 加权特征
        video_weighted = video_embed * weights[:, 0]
        audio_weighted = audio_embed * weights[:, 1]
        
        return weights, video_weighted, audio_weighted

# -------------------------- 创新模块3：改进的MDTA注意力 --------------------------
class PromptMDTA(nn.Module):
    def __init__(self, out_c):
        super().__init__()
        self.out_c = out_c
        
        # 视频/音频的Q/K/V卷积
        self.q_conv_v = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        self.k_conv_v = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        self.v_conv_v = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        
        self.q_conv_a = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        self.k_conv_a = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        self.v_conv_a = nn.Sequential(
            nn.Conv2d(out_c, out_c, 1, 1, 0),
            nn.Conv2d(out_c, out_c, 3, 1, 1)
        )
        
        self.conv4 = nn.Conv2d(out_c * 2, out_c, 1, 1, 0)

    def forward(self, video_weighted, audio_weighted):
        b, c, h, w = video_weighted.shape
        
        # 视频Q/K/V
        q_v = self.q_conv_v(video_weighted)
        q_v = rearrange(q_v, 'b c w h -> b (w h) c')
        k_v = self.k_conv_v(video_weighted)
        k_v = rearrange(k_v, 'b c w h -> b c (w h)')
        v_v = self.v_conv_v(video_weighted)
        v_v = rearrange(v_v, 'b c w h -> b (w h) c')
        
        # 音频Q/K/V
        q_a = self.q_conv_a(audio_weighted)
        q_a = rearrange(q_a, 'b c w h -> b (w h) c')
        k_a = self.k_conv_a(audio_weighted)
        k_a = rearrange(k_a, 'b c w h -> b c (w h)')
        v_a = self.v_conv_a(audio_weighted)
        v_a = rearrange(v_a, 'b c w h -> b (w h) c')
        
        # 跨模态注意力计算（修复数值稳定性）
        sqrt_c = torch.sqrt(torch.tensor(c, dtype=torch.float32, device=video_weighted.device))
        
        # 视频注意力
        attn_v = torch.matmul(k_v, q_v) / sqrt_c
        attn_v = F.softmax(attn_v, dim=1)
        out_v = torch.matmul(v_v, attn_v) + torch.matmul(v_a, attn_v)
        
        # 音频注意力
        attn_a = torch.matmul(k_a, q_a) / sqrt_c
        attn_a = F.softmax(attn_a, dim=1)
        out_a = torch.matmul(v_a, attn_a) + torch.matmul(v_v, attn_a)
        
        # 拼接并降维
        aligned_v = torch.cat([out_v, out_a], dim=-1)
        aligned_v = rearrange(aligned_v, 'b (h w) (c nm) -> b (c nm) h w', h=h, w=w, c=c, nm=2)
        out = self.conv4(aligned_v)
        
        return out

# -------------------------- 重构后的PMDF模块（修复维度问题） --------------------------
class PMDF(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.out_c = args.pmdf_out_c if hasattr(args, 'pmdf_out_c') else 64
        self.dropout_prob = args.dropout_prob if hasattr(args, 'dropout_prob') else 0.1
        
        # 模态特征维度
        video_feat_dim, audio_feat_dim = 768, 768
        
        # 多模态提示嵌入
        self.prompt_embed = ModalityPromptEmbed(
            out_c=self.out_c,
            video_dim=video_feat_dim,
            audio_dim=audio_feat_dim
        )
        
        # 动态权重器
        self.dynamic_weighter = PromptGuidedDynamicWeighter(out_c=self.out_c)
        
        # 改进的MDTA注意力
        self.prompt_mdta = PromptMDTA(out_c=self.out_c)
        
        # GDFN特征增强
        self.gdfn = GDFN(out_c=self.out_c)
        
        # 特征投影回原维度（适配 (bs, 1, 768) 输出）
        self.proj_video = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.out_c, video_feat_dim),
            nn.LayerNorm(video_feat_dim),
            nn.Dropout(self.dropout_prob),
            nn.Unflatten(1, (1, video_feat_dim))  # 新增：恢复 (bs, 1, 768) 形状
        )
        self.proj_audio = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.out_c, audio_feat_dim),
            nn.LayerNorm(audio_feat_dim),
            nn.Dropout(self.dropout_prob),
            nn.Unflatten(1, (1, audio_feat_dim))  # 新增：恢复 (bs, 1, 768) 形状
        )
        
        # 残差融合参数
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 融合权重

    def forward(self, video, audio):
        if video is None or audio is None:
            return video, audio
        
        # 输入形状: (bs, 1, 768)
        bs, n, dim = video.shape
        
        # 1. 多模态提示嵌入
        video_embed, audio_embed = self.prompt_embed(video, audio)
        
        # 2. 动态权重分配
        weights, video_weighted, audio_weighted = self.dynamic_weighter(video_embed, audio_embed)
        
        # 3. 跨模态注意力融合
        aligned_feat = self.prompt_mdta(video_weighted, audio_weighted)
        
        # 4. GDFN特征增强
        fused_feat = self.gdfn(aligned_feat)
        
        # 5. 投影回原维度 (bs, 1, 768)
        video_proj = self.proj_video(fused_feat)
        audio_proj = self.proj_audio(fused_feat)
        
        # 6. 残差融合（保持与原PMDF输出维度一致）
        embed_v = self.alpha * video + (1 - self.alpha) * video_proj
        embed_a = self.alpha * audio + (1 - self.alpha) * audio_proj
        
        return embed_v, embed_a

# -------------------------- 原有模块：Concat/WeightedSum --------------------------
class Concat(nn.Module):
    def __init__(self, args):
        super().__init__()
    def forward(self, video=None, audio=None):
        return video, audio

class WeightedSum(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.a, self.b, self.c, self.d = args.a, args.b, args.c, args.d
    def forward(self, video=None, audio=None):
        if video is None or audio is None:
            return video, audio
        # shape of video & audio: bz * n * 768
        embed_video = self.a * video + self.b * audio
        embed_audio = self.c * video + self.d * audio
        return embed_video, embed_audio

# -------------------------- 多模态提示编码器（原有） --------------------------
class MultiModalPromptEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        n_ptok = args.prompt_token_len
        prompt_depth = args.prompt_depth
        embed_size = args.embed_size
        self.video_prompts = nn.ParameterList([nn.Parameter(torch.empty(n_ptok, embed_size))
                                          for _ in range(prompt_depth)])
        for single_para in self.video_prompts:
            nn.init.normal_(single_para, std=0.02)
        self.audio_prompts = nn.ParameterList([nn.Parameter(torch.empty(n_ptok, embed_size))
                                               for _ in range(prompt_depth)])
        for single_para in self.audio_prompts:
            nn.init.normal_(single_para, std=0.02)

        # projection function from video and audio prompts to text prompts
        single_layer = nn.Linear(embed_size, embed_size)
        self.prompt_projections = _get_clones(single_layer, prompt_depth)
    def forward(self):
        text_prompts = []
        for idx, layer in enumerate(self.prompt_projections):
            video_prompt = self.video_prompts[idx]
            audio_prompt = self.audio_prompts[idx]
            fusion_prompt = video_prompt + audio_prompt
            text_prompts.append(layer(fusion_prompt))
        return text_prompts, self.video_prompts, self.audio_prompts

# -------------------------- AVTModel（原有，修复音频加载错误） --------------------------
class AVTModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM_Prompt.from_pretrained(args.lm_model_name)

        self.no_video = args.no_video
        self.no_audio = args.no_audio

        # if there is need of video
        if not args.no_video:
            self.video_token_id = args.video_token_id
            self.video_token_len = args.video_token_len
            if args.pretrained_video_encoder is not None:
                config = XCLIPVisionConfig.from_pretrained(args.video_encoder_name)
                self.video_encoder = XCLIPVisionModel_Prompt(config)
                print(f'Initializing video encoder with {args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt...')
                checkpoint = torch.load(f'{args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt',map_location=args.device)
                self.video_encoder.load_state_dict(checkpoint, strict=False)
            else:
                print(f'Initializing video encoder with {args.video_encoder_name}...')
                self.video_encoder = XCLIPVisionModel_Prompt.from_pretrained(args.video_encoder_name)
        # if there is need of audio
        if not args.no_audio:
            self.audio_token_id = args.audio_token_id
            self.audio_token_len = args.audio_token_len
            if args.pretrained_audio_encoder is not None:
                config = ASTConfig.from_pretrained(args.audio_encoder_name)
                self.audio_encoder = ASTModel_Prompt(config)
                print(f'Initializing audio encoder with {args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt...')
                # 修复：加载音频编码器的正确路径
                checkpoint = torch.load(f'{args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt',map_location=args.device)
                self.audio_encoder.load_state_dict(checkpoint, strict=False)
            else:
                print(f'Initializing audio encoder with {args.audio_encoder_name}...')
                self.audio_encoder = ASTModel_Prompt.from_pretrained(args.audio_encoder_name)

        self.embeddings = self.lm_model.bert.get_input_embeddings()
        self.embedding_dim = self.embeddings.embedding_dim

        # fusion
        fusion_method = fusion_dict[args.fusion_method]
        self.fusion_net = fusion_method(args)

        # prompt encoder
        self.use_prompt = args.use_prompt
        if args.use_prompt:
            self.prompt_encoder = MultiModalPromptEncoder(args)
            self.prompt_token_id = args.prompt_token_id
            self.prompt_token_len = args.prompt_token_len
            self.start_token = args.start_token
        else:
            self.start_token = None

    def embed_input(self, input_ids, video=None, audio=None, text_prompt=None, video_prompts=None, audio_prompts=None):
        # text + discrete prompt
        embeds = self.embeddings(input_ids)
        # batch size
        bs = input_ids.shape[0]
        # video
        if not self.no_video:
            bs, f, c, h, w = video.shape
            video = video.view(-1, c, h, w)
            video_embeds = self.video_encoder(video, prompts=video_prompts).pooler_output.view(bs, f, -1)
            video_embeds = torch.mean(video_embeds, dim=1).unsqueeze(1)
        else:
            video_embeds = None
        # audio
        if not self.no_audio:
            audio_embeds = self.audio_encoder(audio, prompts=audio_prompts).pooler_output.unsqueeze(1)
        else:
            audio_embeds = None
        # fusion
        video_embeds, audio_embeds = self.fusion_net(video_embeds, audio_embeds)
        # embed video and audio token into prompt embedding
        if not self.no_video:
            video_token_position = torch.nonzero(input_ids == self.video_token_id).reshape((bs, self.video_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.video_token_len):
                    embeds[bidx, video_token_position[bidx, i], :] = video_embeds[bidx, i, :]
        if not self.no_audio:
            audio_token_position = torch.nonzero(input_ids == self.audio_token_id).reshape((bs, self.audio_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.audio_token_len):
                    embeds[bidx, audio_token_position[bidx, i], :] = audio_embeds[bidx, i, :]
        # embed prompt token into prompt embedding
        if self.use_prompt:
            prompt_token_position = torch.nonzero(input_ids == self.prompt_token_id).reshape((bs, self.prompt_token_len, 2))[:, :, 1]
            for bidx in range(bs):
                for i in range(self.prompt_token_len):
                    embeds[bidx, prompt_token_position[bidx, i], :] = text_prompt[i, :]
        return embeds

    def forward(self, input_ids, attention_mask, label_mask, video=None, audio=None, text_ids=None):
        # prompt encoder
        if self.use_prompt:
            text_prompts, video_prompts, audio_prompts = self.prompt_encoder()
            input_prompt = text_prompts[0]
        else:
            input_prompt, text_prompts, video_prompts, audio_prompts = None, None, None, None

        inputs_embeds = self.embed_input(input_ids, video=video, audio=audio, text_prompt=input_prompt, video_prompts=video_prompts, audio_prompts=audio_prompts)

        output = self.lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, prompts=text_prompts, start_ptok=self.start_token)
        logits = output.logits

        logits = logits[label_mask != 0][:, self.label_id_list]
        return logits

# -------------------------- VTModel/ATModel（原有，保持不变） --------------------------
class VTModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM_Prompt.from_pretrained(args.lm_model_name)

        self.no_video = args.no_video
        if not args.no_video:
            self.video_token_id = args.video_token_id
            self.video_token_len = args.video_token_len
            if args.pretrained_video_encoder is not None:
                config = XCLIPVisionConfig.from_pretrained(args.video_encoder_name)
                self.video_encoder = XCLIPVisionModel_Prompt(config)
                print(f'initializing video encoder with normalized_pretrained_video_encoder/epoch_{args.pretrained_video_encoder}.pt')
                checkpoint = torch.load(f'{args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt',map_location=args.device)
                self.video_encoder.load_state_dict(checkpoint, strict=False)
            else:
                print(f'initializing video encoder with {args.video_encoder_name}')
                self.video_encoder = XCLIPVisionModel_Prompt.from_pretrained(args.video_encoder_name)

        self.embeddings = self.lm_model.bert.get_input_embeddings()
        self.embedding_dim = self.embeddings.embedding_dim
    
    def embed_input(self, input_ids, video=None):
        embeds = self.embeddings(input_ids)

        if not self.no_video:
            bs, f, c, h, w = video.shape
            video = video.view(-1, c, h, w)
            video_embeds = self.video_encoder(video).pooler_output.view(bs, f, -1)
            video_embeds = torch.mean(video_embeds, dim=1).unsqueeze(1)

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

class ATModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.label_id_list = args.label_id_list
        self.lm_model = BertForMaskedLM_Prompt.from_pretrained(args.lm_model_name)

        self.no_audio = args.no_audio
        if not args.no_audio:
            self.audio_token_id = args.audio_token_id
            self.audio_token_len = args.audio_token_len
            if args.pretrained_audio_encoder is not None:
                config = ASTConfig.from_pretrained(args.audio_encoder_name)
                self.audio_encoder = ASTModel_Prompt(config)
                print(f'initializing audio encoder with pretrained_audio_encoder/epoch_{args.pretrained_audio_encoder}.pt')
                checkpoint = torch.load(f'{args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt',map_location=args.device)
                self.audio_encoder.load_state_dict(checkpoint, strict=False)
            else:
                print(f'initializing audio encoder with {args.audio_encoder_name}')
                self.audio_encoder = ASTModel_Prompt.from_pretrained(args.audio_encoder_name)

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

# -------------------------- 融合方法字典 --------------------------
fusion_dict = {
    'concat': Concat, 
    'weighted_sum': WeightedSum,
    'pmdf': PMDF
}