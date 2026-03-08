import torch.nn.functional as F
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import BertPreTrainedModel, BertConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
import warnings
import inspect
from .AlignNets import AlignSubNet  # 引入对齐网络

class MAPModule(nn.Module):
    """MAP模态感知提示模块（简化版，避免维度冲突）"""
    def __init__(self, config, args):
        super(MAPModule, self).__init__()
        self.args = args
        
        # 固定使用文本维度作为基准
        self.text_feat_dim = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        
        # 模态对齐网络 - 强制使用avg_pool（最稳定）
        self.align_net = AlignSubNet(args, mode='avg_pool')
        
        # 可学习提示令牌
        self.ctx_len = args.ctx_len if hasattr(args, 'ctx_len') else 3
        self.prompt_tokens = nn.Parameter(torch.randn(1, self.ctx_len, self.text_feat_dim))
        
        # 跨模态注意力层 - 固定参数
        self.nheads = args.nheads if hasattr(args, 'nheads') else 8
        if isinstance(self.nheads, list):
            self.nheads = self.nheads[0]
        
        attn_dropout = args.attn_dropout if hasattr(args, 'attn_dropout') else 0.1
        if isinstance(attn_dropout, list):
            attn_dropout = attn_dropout[0]
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.text_feat_dim,
            num_heads=self.nheads,
            dropout=attn_dropout,
            batch_first=True
        )
        
        # 归一化与Dropout
        self.LayerNorm = nn.LayerNorm(self.text_feat_dim)
        embed_dropout = args.embed_dropout if hasattr(args, 'embed_dropout') else 0.2
        if isinstance(embed_dropout, list):
            embed_dropout = embed_dropout[0]
        self.dropout = nn.Dropout(embed_dropout)

    def forward(self, text_embedding, visual, acoustic):
        """
        输入维度：
        - text_embedding: [B, L_text, D_text]
        - visual: [B, L_vis, D_vis]
        - acoustic: [B, L_acou, D_acou]
        """
        # 步骤1：使用avg_pool对齐（最稳定，避免CTC维度冲突）
        text_aligned, video_aligned, audio_aligned = self.align_net(text_embedding, visual, acoustic)
        
        # 强制对齐key/value的维度和长度
        if video_aligned.size(-1) != self.text_feat_dim:
            video_aligned = nn.Linear(video_aligned.size(-1), self.text_feat_dim).to(video_aligned.device)(video_aligned)
        if audio_aligned.size(-1) != self.text_feat_dim:
            audio_aligned = nn.Linear(audio_aligned.size(-1), self.text_feat_dim).to(audio_aligned.device)(audio_aligned)
        
        max_len = max(video_aligned.shape[1], audio_aligned.shape[1])
        if video_aligned.shape[1] < max_len:
            pad = torch.zeros(video_aligned.shape[0], max_len - video_aligned.shape[1], self.text_feat_dim).to(video_aligned.device)
            video_aligned = torch.cat([video_aligned, pad], dim=1)
        if audio_aligned.shape[1] < max_len:
            pad = torch.zeros(audio_aligned.shape[0], max_len - audio_aligned.shape[1], self.text_feat_dim).to(audio_aligned.device)
            audio_aligned = torch.cat([audio_aligned, pad], dim=1)
        
        # 步骤2：生成模态感知提示
        batch_size = text_embedding.shape[0]
        prompt = self.prompt_tokens.repeat(batch_size, 1, 1)
        
        # 步骤3：跨模态注意力融合
        attn_output, _ = self.cross_attn(
            query=prompt,
            key=video_aligned,
            value=audio_aligned
        )
        
        # 步骤4：残差连接+归一化
        prompt = self.dropout(self.LayerNorm(prompt + attn_output))
        
        # 步骤5：融入文本嵌入
        text_embedding[:, :self.ctx_len, :] = prompt
        
        return text_embedding

class MAP_Only(BertPreTrainedModel):
    """MAP_PMDF_wo_PMDF - 核心模型：保留MAP，移除PMDF"""
    def __init__(self, config, args):
        super().__init__(config)
        self.config = config
        self.args = args

        # 基础Bert组件
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if hasattr(config, 'pooler_fc_size') else None
        
        # MAP核心模块（简化版）
        self.MAP = MAPModule(config, args)
        
        # ========== 核心修复：强制3维权重初始化 + 维度兜底 ==========
        static_weight = args.static_fusion_weight if hasattr(args, 'static_fusion_weight') else [0.6, 0.2, 0.2]
        if isinstance(static_weight, list):
            static_weight = static_weight[:3]
        else:  # 兜底：若传参不是list，重置为默认值
            static_weight = [0.6, 0.2, 0.2]
        # 强制指定requires_grad + 确保是1维张量
        self.static_weights = nn.Parameter(
            torch.tensor(static_weight, dtype=torch.float32, requires_grad=True),
            requires_grad=True
        )
        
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

        # 基础Bert输入处理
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

        # MAP模态感知提示增强
        map_enhanced_embedding = self.MAP(embedding_output, visual, acoustic)
        
        # 静态加权融合
        # ========== 修复：处理空特征/维度异常 ==========
        if visual is not None:
            visual_proj = nn.Linear(visual.size(-1), self.config.hidden_size).to(device)(visual)
        else:
            visual_proj = torch.zeros_like(map_enhanced_embedding).to(device)

        if acoustic is not None:
            acoustic_proj = nn.Linear(acoustic.size(-1), self.config.hidden_size).to(device)(acoustic)
        else:
            acoustic_proj = torch.zeros_like(map_enhanced_embedding).to(device)
        
        # 统一序列长度
        if visual_proj.shape[1] != map_enhanced_embedding.shape[1]:
            visual_proj = F.interpolate(visual_proj.transpose(1,2), size=map_enhanced_embedding.shape[1], mode='linear').transpose(1,2)
        if acoustic_proj.shape[1] != map_enhanced_embedding.shape[1]:
            acoustic_proj = F.interpolate(acoustic_proj.transpose(1,2), size=map_enhanced_embedding.shape[1], mode='linear').transpose(1,2)
        
        # ========== 核心修复：权重维度校验 + 广播扩展 ==========
        weights = self.static_weights
        # 强制保证权重是1维张量 [3]
        if weights.dim() != 1 or weights.size(0) != 3:
            # 兜底：重置为默认权重
            weights = torch.tensor([0.6, 0.2, 0.2], dtype=torch.float32).to(device)
            self.static_weights.data = weights  # 同步更新参数
        
        # Softmax + 扩展维度为 [3,1,1]（支持广播到[B,L,D]）
        weights = F.softmax(weights, dim=0)
        weights = weights.unsqueeze(1).unsqueeze(2)

        # 加权融合（维度完全匹配）
        fused_embedding = (
            weights[0] * map_enhanced_embedding + 
            weights[1] * visual_proj + 
            weights[2] * acoustic_proj
        )
        fused_embedding = self.MAP.LayerNorm(fused_embedding)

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
        empty_ctx = torch.zeros((input_shape[0], self.args.ctx_len if hasattr(self.args, 'ctx_len') else 3, self.config.hidden_size)).to(device)
        return outputs, empty_ctx
    
class MAP_Only_Model(BertPreTrainedModel):
    """MAP_PMDF_wo_PMDF - 分类模型"""
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = args.num_labels if hasattr(args, 'num_labels') else 2
        self.label_len = args.label_len if hasattr(args, 'label_len') else 1

        self.bert = MAP_Only(config, args)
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
        # 保留condition逻辑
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
    """保留Cons_Model以兼容接口"""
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

        # ========== 修复：处理空ctx/长度不匹配 ==========
        ctx_len = self.args.ctx_len if hasattr(self.args, 'ctx_len') else 10
        if ctx.numel() == 0:  # ctx为空张量时跳过
            ctx = torch.zeros_like(embedding_output).to(embedding_output.device)

        for i in range(embedding_output.shape[0]):
            start_idx = max(0, condition_idx[i] - ctx_len)
            end_idx = condition_idx[i]
            ctx_slice_len = end_idx - start_idx
            # 防止ctx长度不足
            if ctx_slice_len > ctx.shape[1]:
                ctx_slice_len = ctx.shape[1]
                start_idx = end_idx - ctx_slice_len if ctx_slice_len > 0 else 0
            if ctx_slice_len > 0:
                embedding_output[i, start_idx:end_idx, :] = ctx[i, :ctx_slice_len, :]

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

class MAP_PMDF_wo_PMDF(nn.Module):
    """最终的MAP_PMDF_wo_PMDF模型"""
    def __init__(self, args):
        super(MAP_PMDF_wo_PMDF, self).__init__()
        
        # 加载预训练配置
        text_backbone = args.text_backbone if hasattr(args, 'text_backbone') else 'bert-base-uncased'
        cache_dir = args.cache_path if hasattr(args, 'cache_path') else './cache'
        try:
            config = BertConfig.from_pretrained(text_backbone, cache_dir=cache_dir)
        except:
            config = BertConfig()
        
        # 初始化模型参数
        model_kwargs = {
            'config': config,
            'args': args
        }
        if hasattr(MAP_Only_Model.from_pretrained, '__code__') and 'local_files_only' in inspect.signature(MAP_Only_Model.from_pretrained).parameters:
            model_kwargs['local_files_only'] = getattr(args, 'local_files_only', True)
        
        # 初始化模型
        self.model = MAP_Only_Model.from_pretrained(text_backbone,** model_kwargs)
        cons_model_kwargs = {
            'config': config,
            'args': args,
            'add_pooling_layer': True
        }
        self.cons_model = Cons_Model.from_pretrained(text_backbone, **cons_model_kwargs)
        
        self.label_len = args.label_len if hasattr(args, 'label_len') else 1
        args.feat_size = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
        args.video_feat_size = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 4096
        args.audio_feat_size = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 128

    def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
        video_feats = video_feats.float()
        audio_feats = audio_feats.float()

        # ========== 修复：空ctx的设备/形状匹配 ==========
        empty_ctx = torch.zeros((text_feats.shape[0], self.label_len if hasattr(self, 'label_len') else 10, self.model.config.hidden_size)).to(text_feats.device)
        # 正常样本前向
        outputs, pooled_output, condition, generated_ctx = self.model(
            text=text_feats,
            visual=video_feats,
            acoustic=audio_feats,
            condition_idx=condition_idx,
            ctx=empty_ctx  # 替换空张量为有效形状的0张量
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

