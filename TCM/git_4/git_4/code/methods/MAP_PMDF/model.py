import torch.nn.functional as F
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import BertPreTrainedModel, BertConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
from .AlignNets import AlignSubNet
import warnings

class PMDF(nn.Module):
    """PMDF融合模块：修复全维度不匹配问题"""
    def __init__(self, config, args):
        super(PMDF, self).__init__()
        self.args = args

        # 核心：适配实际特征维度（根据报错调整）
        self.text_feat_dim = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        self.video_feat_dim = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 230  # visual最后一维
        self.audio_feat_dim = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 37   # acoustic最后一维
        
        # 文本→视频/音频投影层（匹配最后一维）
        self.t2v_proj = nn.Linear(self.text_feat_dim, self.video_feat_dim)
        self.t2a_proj = nn.Linear(self.text_feat_dim, self.audio_feat_dim)
        
        # 视频/音频→文本投影层
        self.v2t_proj = nn.Linear(self.video_feat_dim, self.text_feat_dim)
        self.a2t_proj = nn.Linear(self.audio_feat_dim, self.text_feat_dim)
        
        # 模态注意力层（输入=模态维度*2）
        self.v_attn = nn.Sequential(
            nn.Linear(self.video_feat_dim * 2, self.text_feat_dim),
            nn.ReLU(),
            nn.Sigmoid()
        )
        self.a_attn = nn.Sequential(
            nn.Linear(self.audio_feat_dim * 2, self.text_feat_dim),
            nn.ReLU(),
            nn.Sigmoid()
        )
        
        # 动态融合系数
        beta_shift = args.beta_shift if hasattr(args, 'beta_shift') else 1.0
        self.dynamic_beta = nn.Parameter(torch.ones(1) * beta_shift)
        self.eps = args.eps if hasattr(args, 'eps') else 1e-6
        
        # 归一化
        self.LayerNorm = nn.LayerNorm(self.text_feat_dim)
        dropout_prob = args.dropout_prob if hasattr(args, 'dropout_prob') else 0.1
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, text_embedding, visual, acoustic):
        """
        输入维度说明：
        - text_embedding: [B, L_text, D_text] （B=批次，L=序列长度，D=特征维度）
        - visual: [B, L_vis, D_vis]
        - acoustic: [B, L_acou, D_acou]
        """
        # 调试：打印所有输入维度（验证后可删除）
        print(f"text_embedding: {text_embedding.shape}, visual: {visual.shape}, acoustic: {acoustic.shape}")
        
        # 步骤1：统一序列长度（对齐到文本的序列长度）
        B, L_text, D_text = text_embedding.shape
        
        # 对齐visual到文本的序列长度
        if visual.dim() == 2:  # [B, D_vis] → 扩展为3维
            visual = visual.unsqueeze(1)  # [B, 1, D_vis]
        L_vis = visual.shape[1]
        if L_vis != L_text:
            # 使用插值对齐序列长度
            visual = F.interpolate(visual.transpose(1, 2), size=L_text, mode='linear').transpose(1, 2)  # [B, L_text, D_vis]
        
        # 对齐acoustic到文本的序列长度
        if acoustic.dim() == 2:  # [B, D_acou] → 扩展为3维
            acoustic = acoustic.unsqueeze(1)  # [B, 1, D_acou]
        L_acou = acoustic.shape[1]
        if L_acou != L_text:
            acoustic = F.interpolate(acoustic.transpose(1, 2), size=L_text, mode='linear').transpose(1, 2)  # [B, L_text, D_acou]
        
        # 步骤2：文本→视频/音频维度（匹配最后一维）
        t2v = self.t2v_proj(text_embedding)  # [B, L_text, D_vis]
        t2a = self.t2a_proj(text_embedding)  # [B, L_text, D_acou]
        
        # 步骤3：确保t2v/t2a与visual/acoustic维度完全一致（批次+序列长度+特征维度）
        assert t2v.shape == visual.shape, f"t2v {t2v.shape} != visual {visual.shape}"
        assert t2a.shape == acoustic.shape, f"t2a {t2a.shape} != acoustic {acoustic.shape}"
        
        # 步骤4：跨模态注意力计算（同维度拼接）
        v_weight = self.v_attn(torch.cat([visual, t2v], dim=-1))  # [B, L_text, D_text]
        a_weight = self.a_attn(torch.cat([acoustic, t2a], dim=-1))  # [B, L_text, D_text]
        
        # 步骤5：视频/音频→文本维度
        v2t = self.v2t_proj(visual)  # [B, L_text, D_text]
        a2t = self.a2t_proj(acoustic)  # [B, L_text, D_text]
        
        # 步骤6：加权融合
        modal_fused = v_weight * v2t + a_weight * a2t  # [B, L_text, D_text]
        
        # 步骤7：动态融合系数调整
        text_norm = text_embedding.norm(2, dim=-1, keepdim=True)
        modal_norm = modal_fused.norm(2, dim=-1, keepdim=True)
        modal_norm = torch.where(modal_norm == 0, torch.ones_like(modal_norm), modal_norm)
        
        sim_score = F.cosine_similarity(text_embedding, modal_fused, dim=-1, eps=self.eps).unsqueeze(-1)
        thresh_hold = (text_norm / modal_norm) * self.dynamic_beta * sim_score
        alpha = torch.clamp(thresh_hold, min=0.0, max=1.0)
        
        # 步骤8：最终融合+残差连接
        pmdf_fused = alpha * modal_fused + (1 - alpha) * text_embedding
        embedding_output = self.dropout(self.LayerNorm(pmdf_fused + text_embedding))
        
        return embedding_output

# 以下代码与之前完整版本一致，仅替换PMDF类即可
class MAP(BertPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.config = config

        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if hasattr(config, 'pooler_fc_size') else None
        self.PMDF = PMDF(config, args)
        self.args = args

        # aligned_method容错
        aligned_method = getattr(args, 'aligned_method', 'sim')
        allowed_modes = ['avg_pool', 'ctc', 'conv1d', 'sim']
        if isinstance(aligned_method, str):
            aligned_method = aligned_method.lower().strip()
        if aligned_method not in allowed_modes:
            warnings.warn(f"Invalid aligned_method '{aligned_method}', fallback to 'sim'")
            aligned_method = 'sim'
        self.alignNet = AlignSubNet(args, aligned_method)
        
        # 模态投影层参数
        self.embed_dim = self.text_feat_dim = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        self.num_heads = args.nheads if hasattr(args, 'nheads') else 8
        self.layers = args.n_levels if hasattr(args, 'n_levels') else 2
        self.attn_dropout = args.attn_dropout if hasattr(args, 'attn_dropout') else 0.1
        self.relu_dropout = args.relu_dropout if hasattr(args, 'relu_dropout') else 0.1
        self.res_dropout = args.res_dropout if hasattr(args, 'res_dropout') else 0.1
        self.embed_dropout = args.embed_dropout if hasattr(args, 'embed_dropout') else 0.1
        self.attn_mask = args.attn_mask if hasattr(args, 'attn_mask') else False

        # 模态投影层
        audio_feat_dim = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 37
        video_feat_dim = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 230
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_feat_dim),
            nn.Linear(audio_feat_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.video_proj = nn.Sequential(
            nn.LayerNorm(video_feat_dim),
            nn.Linear(video_feat_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.text_feat_dim),
            nn.Linear(self.text_feat_dim, self.embed_dim),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.text_feat_dim)
        )
        
        # Transformer编码器
        from .SubNets.transformers_encoder.transformer import TransformerEncoder
        self.trans_a_with_l = TransformerEncoder(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            layers=self.layers,
            attn_dropout=self.attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask
        )
        
        self.gamma = nn.Parameter(torch.ones(self.text_feat_dim) * 1e-4)
        self.init_weights()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            if layer < len(self.encoder.layer):
                self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_ids,
        visual,
        acoustic,
        condition_idx,
        ctx,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions if hasattr(self.config, 'output_attentions') else False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states if hasattr(self.config, 'output_hidden_states') else False

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        device = input_ids.device if input_ids is not None else inputs_embeds.device
        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=device)
        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)
        encoder_extended_attention_mask = None
        if hasattr(self.config, 'is_decoder') and self.config.is_decoder and encoder_hidden_states is not None:
            (encoder_batch_size, encoder_sequence_length, _) = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers if hasattr(self.config, 'num_hidden_layers') else 12)

        # 文本嵌入
        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        # 模态对齐
        batch_ctx = ctx.unsqueeze(0).repeat(acoustic.shape[0], 1, 1)
        _, aligned_visual, aligned_acoustic = self.alignNet(batch_ctx, visual, acoustic)
        aligned_acoustic = self.audio_proj(aligned_acoustic)
        aligned_visual = self.video_proj(aligned_visual)
        batch_ctx = self.text_proj(batch_ctx)
        generated_ctx = self.trans_a_with_l(batch_ctx.permute(1, 0, 2), aligned_visual.permute(1, 0, 2), aligned_acoustic.permute(1, 0, 2)).permute(1, 0, 2)
        generated_ctx = batch_ctx + self.out_proj(generated_ctx) * self.gamma
        
        # 上下文嵌入融合
        ctx_len = self.args.ctx_len if hasattr(self.args, 'ctx_len') else 10
        for i in range(embedding_output.shape[0]):
            start_idx = max(0, condition_idx[i] - ctx_len)
            end_idx = condition_idx[i]
            embedding_output[i, start_idx:end_idx, :] = generated_ctx[i, :end_idx-start_idx, :]

        # PMDF模态融合
        fused_embedding = self.PMDF(embedding_output, visual, acoustic)

        # Bert编码器
        encoder_outputs = self.encoder(
            fused_embedding,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else torch.mean(sequence_output, dim=1)

        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        return outputs, generated_ctx
    
class MAP_Model(BertPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = args.num_labels if hasattr(args, 'num_labels') else 2
        self.label_len = args.label_len if hasattr(args, 'label_len') else 1

        self.bert = MAP(config, args)
        dropout_prob = config.hidden_dropout_prob if hasattr(config, 'hidden_dropout_prob') else 0.1
        self.dropout = nn.Dropout(dropout_prob)
        hidden_size = config.hidden_size if hasattr(config, 'hidden_size') else 768
        self.classifier = nn.Linear(hidden_size, self.num_labels)

        self.init_weights()

    def forward(
        self,
        text,
        visual,
        acoustic,
        condition_idx,
        ctx,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        input_ids, attention_mask, token_type_ids = text[:, 0], text[:, 1], text[:, 2]

        outputs, generated_ctx = self.bert(
            input_ids,
            visual,
            acoustic,
            condition_idx,
            ctx,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        sequence_output = outputs[0]
        condition_tuple = []
        for i in range(self.label_len):
            idx = condition_idx.view(-1) + i
            idx = torch.clamp(idx, 0, sequence_output.shape[1]-1)
            condition_tuple.append(sequence_output[torch.arange(sequence_output.shape[0]), idx, :].unsqueeze(1))
        condition = torch.cat(condition_tuple, dim=1)
        
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        outputs = (logits,) + outputs[2:]

        if labels is not None:
            if self.num_labels == 1:
                loss_fct = MSELoss()
                loss = loss_fct(logits.view(-1), labels.view(-1))
            else:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs
            
        return outputs, pooled_output, condition, generated_ctx

class Cons_Model(BertPreTrainedModel):
    def __init__(self, config, args=None, add_pooling_layer=True):
        super().__init__(config)
        self.config = config
        self.args = args

        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if add_pooling_layer else None

        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            if layer < len(self.encoder.layer):
                self.encoder.layer[layer].attention.prune_heads(heads)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        args = kwargs.pop('args', None)
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model.args = args
        return model

    def forward(
        self,
        input_ids=None,
        condition_idx=None,
        ctx=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if self.config.is_decoder:
            use_cache = use_cache if use_cache is not None else self.config.use_cache
        else:
            use_cache = False

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        batch_size, seq_length = input_shape
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        if attention_mask is None:
            attention_mask = torch.ones(((batch_size, seq_length + past_key_values_length)), device=device)

        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)
        encoder_extended_attention_mask = None

        if self.config.is_decoder and encoder_hidden_states is not None:
            encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        # 增强样本嵌入
        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            past_key_values_length=past_key_values_length,
        )

        # 上下文提示融合
        ctx_len = self.args.ctx_len if hasattr(self.args, 'ctx_len') else 10
        for i in range(embedding_output.shape[0]):
            start_idx = max(0, condition_idx[i] - ctx_len)
            end_idx = condition_idx[i]
            embedding_output[i, start_idx:end_idx, :] = ctx[i, :end_idx-start_idx, :]

        # Bert编码器
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else torch.mean(sequence_output, dim=1)

        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            past_key_values=encoder_outputs.past_key_values if hasattr(encoder_outputs, 'past_key_values') else None,
            hidden_states=encoder_outputs.hidden_states if hasattr(encoder_outputs, 'hidden_states') else None,
            attentions=encoder_outputs.attentions if hasattr(encoder_outputs, 'attentions') else None,
            cross_attentions=encoder_outputs.cross_attentions if hasattr(encoder_outputs, 'cross_attentions') else None,
        )

class MAP_PMDF(nn.Module):
    def __init__(self, args):
        super(MAP_PMDF, self).__init__()
        
        # 加载预训练配置
        text_backbone = args.text_backbone if hasattr(args, 'text_backbone') else 'bert-base-uncased'
        cache_dir = args.cache_path if hasattr(args, 'cache_path') else './cache'
        try:
            config = BertConfig.from_pretrained(text_backbone, cache_dir=cache_dir)
        except:
            config = BertConfig()
        
        # 初始化模型
        self.model = MAP_Model.from_pretrained(
            text_backbone,
            config=config,
            cache_dir=cache_dir,
            args=args,
            local_files_only=getattr(args, 'local_files_only', True)
        )
        self.cons_model = Cons_Model.from_pretrained(
            text_backbone,
            config=config,
            cache_dir=cache_dir,
            args=args,
            add_pooling_layer=True,
            local_files_only=getattr(args, 'local_files_only', True)
        )
        
        # 上下文向量初始化
        ctx_len = args.ctx_len if hasattr(args, 'ctx_len') else 10
        text_feat_dim = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        self.ctx_vectors = self._init_ctx(ctx_len, text_feat_dim)
        self.ctx = nn.Parameter(self.ctx_vectors)

        self.label_len = args.label_len if hasattr(args, 'label_len') else 1
        args.feat_size = text_feat_dim
        args.video_feat_size = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 230
        args.audio_feat_size = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 37

    def _init_ctx(self, ctx_len, text_feat_dim):
        ctx = torch.empty(ctx_len, text_feat_dim, dtype=torch.float)
        nn.init.trunc_normal_(ctx, std=0.02)
        return ctx

    def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
        video_feats = video_feats.float()
        audio_feats = audio_feats.float()

        # 正常样本前向
        outputs, pooled_output, condition, generated_ctx = self.model(
            text=text_feats,
            visual=video_feats,
            acoustic=audio_feats,
            condition_idx=condition_idx,
            ctx=self.ctx
        )

        # 增强样本前向
        cons_input_ids, cons_input_mask, cons_segment_ids = cons_text_feats[:, 0], cons_text_feats[:, 1], cons_text_feats[:, 2]
        cons_outputs = self.cons_model(
            input_ids=cons_input_ids,
            condition_idx=condition_idx,
            ctx=generated_ctx,
            token_type_ids=cons_segment_ids,
            attention_mask=cons_input_mask,
            return_dict=True
        )
        last_hidden_state = cons_outputs.last_hidden_state
        
        # 条件特征拼接
        cons_condition_tuple = []
        for i in range(self.label_len):
            idx = condition_idx.view(-1) + i
            idx = torch.clamp(idx, 0, last_hidden_state.shape[1]-1)
            cons_condition_tuple.append(last_hidden_state[torch.arange(last_hidden_state.shape[0]), idx, :].unsqueeze(1))
        cons_condition = torch.cat(cons_condition_tuple, dim=1)

        return outputs[0], pooled_output, condition.mean(dim=1), cons_condition.mean(dim=1)