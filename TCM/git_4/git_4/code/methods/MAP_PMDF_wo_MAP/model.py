# import torch.nn.functional as F
# import torch
# import torch.utils.checkpoint
# from torch import nn
# from torch.nn import CrossEntropyLoss, MSELoss
# from transformers import BertPreTrainedModel, BertConfig
# from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
# from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
# import warnings
# import inspect

# class PMDF(nn.Module):
#     """MAP_PMDF_wo_MAP - PMDF融合模块：移除MAP依赖，仅保留核心跨模态融合逻辑"""
#     def __init__(self, config, args):
#         super(PMDF, self).__init__()
#         self.args = args

#         # 核心：适配实际特征维度
#         self.text_feat_dim = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
#         self.video_feat_dim = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 230
#         self.audio_feat_dim = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 37
        
#         # 文本→视频/音频投影层
#         self.t2v_proj = nn.Linear(self.text_feat_dim, self.video_feat_dim)
#         self.t2a_proj = nn.Linear(self.text_feat_dim, self.audio_feat_dim)
        
#         # 视频/音频→文本投影层
#         self.v2t_proj = nn.Linear(self.video_feat_dim, self.text_feat_dim)
#         self.a2t_proj = nn.Linear(self.audio_feat_dim, self.text_feat_dim)
        
#         # 模态注意力层
#         self.v_attn = nn.Sequential(
#             nn.Linear(self.video_feat_dim * 2, self.text_feat_dim),
#             nn.ReLU(),
#             nn.Sigmoid()
#         )
#         self.a_attn = nn.Sequential(
#             nn.Linear(self.audio_feat_dim * 2, self.text_feat_dim),
#             nn.ReLU(),
#             nn.Sigmoid()
#         )
        
#         # 动态融合系数
#         beta_shift = args.beta_shift if hasattr(args, 'beta_shift') else 1.0
#         self.dynamic_beta = nn.Parameter(torch.ones(1) * beta_shift)
#         self.eps = args.eps if hasattr(args, 'eps') else 1e-6
        
#         # 归一化与Dropout
#         self.LayerNorm = nn.LayerNorm(self.text_feat_dim)
#         dropout_prob = args.dropout_prob if hasattr(args, 'dropout_prob') else 0.1
#         self.dropout = nn.Dropout(dropout_prob)

#     def forward(self, text_embedding, visual, acoustic):
#         """
#         输入维度：
#         - text_embedding: [B, L_text, D_text]
#         - visual: [B, L_vis, D_vis]
#         - acoustic: [B, L_acou, D_acou]
#         """
#         # 步骤1：统一序列长度（对齐到文本）
#         B, L_text, D_text = text_embedding.shape
        
#         # 对齐visual
#         if visual.dim() == 2:
#             visual = visual.unsqueeze(1)
#         L_vis = visual.shape[1]
#         if L_vis != L_text:
#             visual = F.interpolate(visual.transpose(1, 2), size=L_text, mode='linear').transpose(1, 2)
        
#         # 对齐acoustic
#         if acoustic.dim() == 2:
#             acoustic = acoustic.unsqueeze(1)
#         L_acou = acoustic.shape[1]
#         if L_acou != L_text:
#             acoustic = F.interpolate(acoustic.transpose(1, 2), size=L_text, mode='linear').transpose(1, 2)
        
#         # 步骤2：文本→视频/音频维度
#         t2v = self.t2v_proj(text_embedding)
#         t2a = self.t2a_proj(text_embedding)
        
#         # 步骤3：跨模态注意力计算
#         v_weight = self.v_attn(torch.cat([visual, t2v], dim=-1))
#         a_weight = self.a_attn(torch.cat([acoustic, t2a], dim=-1))
        
#         # 步骤4：视频/音频→文本维度
#         v2t = self.v2t_proj(visual)
#         a2t = self.a2t_proj(acoustic)
        
#         # 步骤5：加权融合
#         modal_fused = v_weight * v2t + a_weight * a2t
        
#         # 步骤6：动态融合系数调整
#         text_norm = text_embedding.norm(2, dim=-1, keepdim=True)
#         modal_norm = modal_fused.norm(2, dim=-1, keepdim=True)
#         modal_norm = torch.where(modal_norm == 0, torch.ones_like(modal_norm), modal_norm)
        
#         sim_score = F.cosine_similarity(text_embedding, modal_fused, dim=-1, eps=self.eps).unsqueeze(-1)
#         thresh_hold = (text_norm / modal_norm) * self.dynamic_beta * sim_score
#         alpha = torch.clamp(thresh_hold, min=0.0, max=1.0)
        
#         # 步骤7：最终融合+残差连接
#         pmdf_fused = alpha * modal_fused + (1 - alpha) * text_embedding
#         embedding_output = self.dropout(self.LayerNorm(pmdf_fused + text_embedding))
        
#         return embedding_output

# class PMDF_Only(BertPreTrainedModel):
#     """MAP_PMDF_wo_MAP - 核心模型：移除MAP上下文增强分支，仅保留PMDF+BERT基础结构"""
#     def __init__(self, config, args):
#         super().__init__(config)
#         self.config = config

#         # 基础Bert组件
#         self.embeddings = BertEmbeddings(config)
#         self.encoder = BertEncoder(config)
#         self.pooler = BertPooler(config) if hasattr(config, 'pooler_fc_size') else None
        
#         # PMDF核心模块（保留）
#         self.PMDF = PMDF(config, args)
#         self.args = args

#         # 移除MAP相关的trans_a_with_l/alignNet/ctx等组件
#         self.gamma = nn.Parameter(torch.ones(self.PMDF.text_feat_dim) * 1e-4)
#         self.init_weights()

#     def get_input_embeddings(self):
#         return self.embeddings.word_embeddings

#     def set_input_embeddings(self, value):
#         self.embeddings.word_embeddings = value

#     def _prune_heads(self, heads_to_prune):
#         for layer, heads in heads_to_prune.items():
#             if layer < len(self.encoder.layer):
#                 self.encoder.layer[layer].attention.prune_heads(heads)

#     def forward(
#         self,
#         input_ids,
#         visual,
#         acoustic,
#         condition_idx,  # 保留参数以兼容接口，无实际作用
#         ctx,             # 保留参数以兼容接口，无实际作用
#         attention_mask=None,
#         token_type_ids=None,
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         encoder_hidden_states=None,
#         encoder_attention_mask=None,
#         output_attentions=None,
#         output_hidden_states=None,
#     ):
#         output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions if hasattr(self.config, 'output_attentions') else False
#         output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states if hasattr(self.config, 'output_hidden_states') else False

#         # 基础Bert输入处理（保留）
#         if input_ids is not None and inputs_embeds is not None:
#             raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
#         elif input_ids is not None:
#             input_shape = input_ids.size()
#         elif inputs_embeds is not None:
#             input_shape = inputs_embeds.size()[:-1]
#         else:
#             raise ValueError("You have to specify either input_ids or inputs_embeds")

#         device = input_ids.device if input_ids is not None else inputs_embeds.device
#         if attention_mask is None:
#             attention_mask = torch.ones(input_shape, device=device)
#         if token_type_ids is None:
#             token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

#         extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)
#         encoder_extended_attention_mask = None
#         if hasattr(self.config, 'is_decoder') and self.config.is_decoder and encoder_hidden_states is not None:
#             (encoder_batch_size, encoder_sequence_length, _) = encoder_hidden_states.size()
#             encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
#             if encoder_attention_mask is None:
#                 encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
#             encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)

#         head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers if hasattr(self.config, 'num_hidden_layers') else 12)

#         # 文本嵌入（无MAP上下文增强）
#         embedding_output = self.embeddings(
#             input_ids=input_ids,
#             position_ids=position_ids,
#             token_type_ids=token_type_ids,
#             inputs_embeds=inputs_embeds,
#         )

#         # 仅保留PMDF模态融合（移除MAP的ctx/alignNet/trans_a_with_l）
#         fused_embedding = self.PMDF(embedding_output, visual, acoustic)

#         # Bert编码器（保留）
#         encoder_outputs = self.encoder(
#             fused_embedding,
#             attention_mask=extended_attention_mask,
#             head_mask=head_mask,
#             encoder_hidden_states=encoder_hidden_states,
#             encoder_attention_mask=encoder_extended_attention_mask,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#         )
#         sequence_output = encoder_outputs[0]
#         pooled_output = self.pooler(sequence_output) if self.pooler is not None else torch.mean(sequence_output, dim=1)

#         outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
#         # 兼容原接口，生成与原ctx维度匹配的空张量
#         empty_ctx = torch.zeros((input_shape[0], getattr(self.args, 'ctx_len', 3), self.config.hidden_size)).to(device)
#         return outputs, empty_ctx
    
# class PMDF_Only_Model(BertPreTrainedModel):
#     """MAP_PMDF_wo_MAP - 分类模型：基于无MAP的PMDF+BERT实现多模态分类"""
#     def __init__(self, config, args):
#         super().__init__(config)
#         self.num_labels = args.num_labels if hasattr(args, 'num_labels') else 2
#         self.label_len = args.label_len if hasattr(args, 'label_len') else 1

#         self.bert = PMDF_Only(config, args)
#         dropout_prob = config.hidden_dropout_prob if hasattr(config, 'hidden_dropout_prob') else 0.1
#         self.dropout = nn.Dropout(dropout_prob)
#         hidden_size = config.hidden_size if hasattr(config, 'hidden_size') else 768
#         self.classifier = nn.Linear(hidden_size, self.num_labels)

#         self.init_weights()

#     def forward(
#         self,
#         text,
#         visual,
#         acoustic,
#         condition_idx,
#         ctx,
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         labels=None,
#         output_attentions=None,
#         output_hidden_states=None,
#     ):
#         input_ids, attention_mask, token_type_ids = text[:, 0], text[:, 1], text[:, 2]

#         outputs, generated_ctx = self.bert(
#             input_ids,
#             visual,
#             acoustic,
#             condition_idx,
#             ctx,
#             attention_mask=attention_mask,
#             token_type_ids=token_type_ids,
#             position_ids=position_ids,
#             head_mask=head_mask,
#             inputs_embeds=inputs_embeds,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#         )

#         sequence_output = outputs[0]
#         # 保留condition逻辑以兼容接口
#         condition_tuple = []
#         for i in range(self.label_len):
#             idx = condition_idx.view(-1) + i
#             idx = torch.clamp(idx, 0, sequence_output.shape[1]-1)
#             condition_tuple.append(sequence_output[torch.arange(sequence_output.shape[0]), idx, :].unsqueeze(1))
#         condition = torch.cat(condition_tuple, dim=1)
        
#         pooled_output = outputs[1]
#         pooled_output = self.dropout(pooled_output)
#         logits = self.classifier(pooled_output)

#         outputs = (logits,) + outputs[2:]

#         if labels is not None:
#             if self.num_labels == 1:
#                 loss_fct = MSELoss()
#                 loss = loss_fct(logits.view(-1), labels.view(-1))
#             else:
#                 loss_fct = CrossEntropyLoss()
#                 loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
#             outputs = (loss,) + outputs
            
#         return outputs, pooled_output, condition, generated_ctx

# class Cons_Model(BertPreTrainedModel):
#     """保留Cons_Model以兼容接口（无实际改动）"""
#     def __init__(self, config, args=None, add_pooling_layer=True):
#         super().__init__(config)
#         self.config = config
#         self.args = args

#         self.embeddings = BertEmbeddings(config)
#         self.encoder = BertEncoder(config)
#         self.pooler = BertPooler(config) if add_pooling_layer else None

#         self.post_init()

#     def get_input_embeddings(self):
#         return self.embeddings.word_embeddings

#     def set_input_embeddings(self, value):
#         self.embeddings.word_embeddings = value

#     def _prune_heads(self, heads_to_prune):
#         for layer, heads in heads_to_prune.items():
#             if layer < len(self.encoder.layer):
#                 self.encoder.layer[layer].attention.prune_heads(heads)

#     @classmethod
#     def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
#         args = kwargs.pop('args', None)
#         model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
#         model.args = args
#         return model

#     def forward(
#         self,
#         input_ids=None,
#         condition_idx=None,
#         ctx=None,
#         attention_mask=None,
#         token_type_ids=None,
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         encoder_hidden_states=None,
#         encoder_attention_mask=None,
#         past_key_values=None,
#         use_cache=None,
#         output_attentions=None,
#         output_hidden_states=None,
#         return_dict=None,
#     ):
#         output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
#         output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
#         return_dict = return_dict if return_dict is not None else self.config.use_return_dict

#         if self.config.is_decoder:
#             use_cache = use_cache if use_cache is not None else self.config.use_cache
#         else:
#             use_cache = False

#         if input_ids is not None and inputs_embeds is not None:
#             raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
#         elif input_ids is not None:
#             input_shape = input_ids.size()
#         elif inputs_embeds is not None:
#             input_shape = inputs_embeds.size()[:-1]
#         else:
#             raise ValueError("You have to specify either input_ids or inputs_embeds")

#         batch_size, seq_length = input_shape
#         device = input_ids.device if input_ids is not None else inputs_embeds.device

#         past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

#         if attention_mask is None:
#             attention_mask = torch.ones(((batch_size, seq_length + past_key_values_length)), device=device)

#         if token_type_ids is None:
#             token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

#         extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)
#         encoder_extended_attention_mask = None

#         if self.config.is_decoder and encoder_hidden_states is not None:
#             encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
#             encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
#             if encoder_attention_mask is None:
#                 encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
#             encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)

#         head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

#         # 增强样本嵌入
#         embedding_output = self.embeddings(
#             input_ids=input_ids,
#             position_ids=position_ids,
#             token_type_ids=token_type_ids,
#             inputs_embeds=inputs_embeds,
#             past_key_values_length=past_key_values_length,
#         )

#         # 上下文提示融合（保留以兼容接口）
#         ctx_len = self.args.ctx_len if hasattr(self.args, 'ctx_len') else 10
#         for i in range(embedding_output.shape[0]):
#             start_idx = max(0, condition_idx[i] - ctx_len)
#             end_idx = condition_idx[i]
#             embedding_output[i, start_idx:end_idx, :] = ctx[i, :end_idx-start_idx, :]

#         # Bert编码器
#         encoder_outputs = self.encoder(
#             embedding_output,
#             attention_mask=extended_attention_mask,
#             head_mask=head_mask,
#             encoder_hidden_states=encoder_hidden_states,
#             encoder_attention_mask=encoder_extended_attention_mask,
#             past_key_values=past_key_values,
#             use_cache=use_cache,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#             return_dict=return_dict,
#         )
#         sequence_output = encoder_outputs[0]
#         pooled_output = self.pooler(sequence_output) if self.pooler is not None else torch.mean(sequence_output, dim=1)

#         if not return_dict:
#             return (sequence_output, pooled_output) + encoder_outputs[1:]

#         return BaseModelOutputWithPoolingAndCrossAttentions(
#             last_hidden_state=sequence_output,
#             pooler_output=pooled_output,
#             past_key_values=encoder_outputs.past_key_values if hasattr(encoder_outputs, 'past_key_values') else None,
#             hidden_states=encoder_outputs.hidden_states if hasattr(encoder_outputs, 'hidden_states') else None,
#             attentions=encoder_outputs.attentions if hasattr(encoder_outputs, 'attentions') else None,
#             cross_attentions=encoder_outputs.cross_attentions if hasattr(encoder_outputs, 'cross_attentions') else None,
#         )

# class MAP_PMDF_wo_MAP(nn.Module):
#     """最终的MAP_PMDF_wo_MAP模型"""
#     def __init__(self, args):
#         super(MAP_PMDF_wo_MAP, self).__init__()
        
#         # 加载预训练配置
#         text_backbone = args.text_backbone if hasattr(args, 'text_backbone') else 'bert-base-uncased'
#         cache_dir = args.cache_path if hasattr(args, 'cache_path') else './cache'
#         try:
#             config = BertConfig.from_pretrained(text_backbone, cache_dir=cache_dir)
#         except:
#             config = BertConfig()
        
#         # 初始化模型参数（兼容local_files_only）
#         model_kwargs = {
#             'config': config,
#             'cache_dir': cache_dir,
#             'args': args
#         }
#         if hasattr(PMDF_Only_Model.from_pretrained, '__code__') and 'local_files_only' in inspect.signature(PMDF_Only_Model.from_pretrained).parameters:
#             model_kwargs['local_files_only'] = getattr(args, 'local_files_only', True)
        
#         # 初始化无MAP的PMDF模型
#         self.model = PMDF_Only_Model.from_pretrained(text_backbone,** model_kwargs)
        
#         # 初始化Cons_Model
#         cons_model_kwargs = model_kwargs.copy()
#         cons_model_kwargs['add_pooling_layer'] = True
#         self.cons_model = Cons_Model.from_pretrained(text_backbone, **cons_model_kwargs)
        
#         self.label_len = args.label_len if hasattr(args, 'label_len') else 1
#         args.feat_size = args.text_feat_dim if hasattr(args, 'text_feat_dim') else 768
#         args.video_feat_size = args.video_feat_dim if hasattr(args, 'video_feat_dim') else 230
#         args.audio_feat_size = args.audio_feat_dim if hasattr(args, 'audio_feat_dim') else 37

#     def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
#         video_feats = video_feats.float()
#         audio_feats = audio_feats.float()

#         # 正常样本前向（无MAP分支）
#         outputs, pooled_output, condition, generated_ctx = self.model(
#             text=text_feats,
#             visual=video_feats,
#             acoustic=audio_feats,
#             condition_idx=condition_idx,
#             ctx=torch.tensor([]).to(text_feats.device)  # 空张量替代无用的ctx参数
#         )

#         # 增强样本前向（保留以兼容接口）
#         cons_input_ids, cons_input_mask, cons_segment_ids = cons_text_feats[:, 0], cons_text_feats[:, 1], cons_text_feats[:, 2]
#         cons_outputs = self.cons_model(
#             input_ids=cons_input_ids,
#             condition_idx=condition_idx,
#             ctx=generated_ctx,
#             token_type_ids=cons_segment_ids,
#             attention_mask=cons_input_mask,
#             return_dict=True
#         )
#         last_hidden_state = cons_outputs.last_hidden_state
        
#         # 条件特征拼接
#         cons_condition_tuple = []
#         for i in range(self.label_len):
#             idx = condition_idx.view(-1) + i
#             idx = torch.clamp(idx, 0, last_hidden_state.shape[1]-1)
#             cons_condition_tuple.append(last_hidden_state[torch.arange(last_hidden_state.shape[0]), idx, :].unsqueeze(1))
#         cons_condition = torch.cat(cons_condition_tuple, dim=1)

#         return outputs[0], pooled_output, condition.mean(dim=1), cons_condition.mean(dim=1)


#MELD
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
import os

# 解决SSL证书问题：临时禁用SSL验证（可选，根据环境调整）
os.environ["HF_HUB_DISABLE_SSL"] = "1"
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["SSL_CERT_FILE"] = ""

# 忽略不必要的警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class PMDF(nn.Module):
    """MAP_PMDF_wo_MAP - PMDF融合模块：移除MAP依赖，仅保留核心跨模态融合逻辑"""
    def __init__(self, config, args):
        super(PMDF, self).__init__()
        self.args = args

        # 核心：适配实际特征维度（增加默认值容错）
        self.text_feat_dim = getattr(args, 'text_feat_dim', 768)
        self.video_feat_dim = getattr(args, 'video_feat_dim', 230)
        self.audio_feat_dim = getattr(args, 'audio_feat_dim', 37)
        
        # 文本→视频/音频投影层
        self.t2v_proj = nn.Linear(self.text_feat_dim, self.video_feat_dim)
        self.t2a_proj = nn.Linear(self.text_feat_dim, self.audio_feat_dim)
        
        # 视频/音频→文本投影层
        self.v2t_proj = nn.Linear(self.video_feat_dim, self.text_feat_dim)
        self.a2t_proj = nn.Linear(self.audio_feat_dim, self.text_feat_dim)
        
        # 模态注意力层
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
        
        # 动态融合系数（增加默认值容错）
        beta_shift = getattr(args, 'beta_shift', 1.0)
        self.dynamic_beta = nn.Parameter(torch.ones(1) * beta_shift)
        self.eps = getattr(args, 'eps', 1e-6)
        
        # 归一化与Dropout
        self.LayerNorm = nn.LayerNorm(self.text_feat_dim)
        dropout_prob = getattr(args, 'dropout_prob', 0.1)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, text_embedding, visual, acoustic):
        """
        输入维度：
        - text_embedding: [B, L_text, D_text]
        - visual: [B, L_vis, D_vis]
        - acoustic: [B, L_acou, D_acou]
        """
        # ========== 核心修复：统一所有输入的dtype为float32 ==========
        dtype = torch.float32
        text_embedding = text_embedding.to(dtype)
        visual = visual.to(dtype)
        acoustic = acoustic.to(dtype)
        
        # 步骤1：统一序列长度（对齐到文本）
        B, L_text, D_text = text_embedding.shape
        
        # 对齐visual（增加维度容错）
        if visual.dim() == 2:
            visual = visual.unsqueeze(1)
        L_vis = visual.shape[1]
        if L_vis != L_text:
            try:
                visual = F.interpolate(
                    visual.transpose(1, 2), 
                    size=L_text, 
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            except Exception as e:
                warnings.warn(f"Visual interpolation error: {e}, use average pooling instead")
                visual = torch.mean(visual, dim=1, keepdim=True).repeat(1, L_text, 1)
        
        # 对齐acoustic（增加维度容错）
        if acoustic.dim() == 2:
            acoustic = acoustic.unsqueeze(1)
        L_acou = acoustic.shape[1]
        if L_acou != L_text:
            try:
                acoustic = F.interpolate(
                    acoustic.transpose(1, 2), 
                    size=L_text, 
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            except Exception as e:
                warnings.warn(f"Acoustic interpolation error: {e}, use average pooling instead")
                acoustic = torch.mean(acoustic, dim=1, keepdim=True).repeat(1, L_text, 1)
        
        # 步骤2：文本→视频/音频维度
        t2v = self.t2v_proj(text_embedding)
        t2a = self.t2a_proj(text_embedding)
        
        # 步骤3：跨模态注意力计算（确保拼接后dtype一致）
        visual_cat = torch.cat([visual, t2v], dim=-1).to(dtype)
        v_weight = self.v_attn(visual_cat)
        
        acoustic_cat = torch.cat([acoustic, t2a], dim=-1).to(dtype)
        a_weight = self.a_attn(acoustic_cat)
        
        # 步骤4：视频/音频→文本维度
        v2t = self.v2t_proj(visual)
        a2t = self.a2t_proj(acoustic)
        
        # 步骤5：加权融合
        modal_fused = v_weight * v2t + a_weight * a2t
        
        # 步骤6：动态融合系数调整（增加数值稳定性）
        text_norm = text_embedding.norm(2, dim=-1, keepdim=True) + self.eps
        modal_norm = modal_fused.norm(2, dim=-1, keepdim=True) + self.eps
        
        sim_score = F.cosine_similarity(text_embedding, modal_fused, dim=-1, eps=self.eps).unsqueeze(-1)
        thresh_hold = (text_norm / modal_norm) * self.dynamic_beta * sim_score
        alpha = torch.clamp(thresh_hold, min=0.0, max=1.0)
        
        # 步骤7：最终融合+残差连接
        pmdf_fused = alpha * modal_fused + (1 - alpha) * text_embedding
        embedding_output = self.dropout(self.LayerNorm(pmdf_fused + text_embedding))
        
        return embedding_output


class PMDF_Only(BertPreTrainedModel):
    """MAP_PMDF_wo_MAP - 核心模型：移除MAP上下文增强分支，仅保留PMDF+BERT基础结构"""
    def __init__(self, config, args):
        super().__init__(config)
        self.config = config
        self.args = args

        # 基础Bert组件
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if hasattr(config, 'pooler_fc_size') and config.pooler_fc_size else None
        
        # PMDF核心模块（保留）
        self.PMDF = PMDF(config, args)

        # 移除MAP相关的trans_a_with_l/alignNet/ctx等组件
        self.gamma = nn.Parameter(torch.ones(self.PMDF.text_feat_dim) * 1e-4)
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
        condition_idx,  # 保留参数以兼容接口，无实际作用
        ctx,             # 保留参数以兼容接口，无实际作用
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
        output_attentions = output_attentions if output_attentions is not None else getattr(self.config, 'output_attentions', False)
        output_hidden_states = output_hidden_states if output_hidden_states is not None else getattr(self.config, 'output_hidden_states', False)

        # 基础Bert输入处理（保留）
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

        # 处理attention mask
        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)
        encoder_extended_attention_mask = None
        
        if getattr(self.config, 'is_decoder', False) and encoder_hidden_states is not None:
            (encoder_batch_size, encoder_sequence_length, _) = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)

        head_mask = self.get_head_mask(head_mask, getattr(self.config, 'num_hidden_layers', 12))

        # 文本嵌入（无MAP上下文增强）
        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        # ========== 确保visual/acoustic dtype与模型一致 ==========
        visual = visual.to(embedding_output.dtype)
        acoustic = acoustic.to(embedding_output.dtype)
        
        # 仅保留PMDF模态融合（移除MAP的ctx/alignNet/trans_a_with_l）
        fused_embedding = self.PMDF(embedding_output, visual, acoustic)

        # Bert编码器（保留）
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
        
        # Pooler处理（增加容错）
        if self.pooler is not None:
            pooled_output = self.pooler(sequence_output)
        else:
            pooled_output = torch.mean(sequence_output, dim=1)

        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        
        # 兼容原接口，生成与原ctx维度匹配的空张量
        ctx_len = getattr(self.args, 'ctx_len', 3)
        hidden_size = getattr(self.config, 'hidden_size', 768)
        empty_ctx = torch.zeros((input_shape[0], ctx_len, hidden_size), dtype=sequence_output.dtype).to(device)
        
        return outputs, empty_ctx


class PMDF_Only_Model(BertPreTrainedModel):
    """MAP_PMDF_wo_MAP - 分类模型：基于无MAP的PMDF+BERT实现多模态分类"""
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = getattr(args, 'num_labels', 2)
        self.label_len = getattr(args, 'label_len', 1)
        self.args = args

        self.bert = PMDF_Only(config, args)
        dropout_prob = getattr(config, 'hidden_dropout_prob', 0.1)
        self.dropout = nn.Dropout(dropout_prob)
        hidden_size = getattr(config, 'hidden_size', 768)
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
        # 解析文本特征
        input_ids = text[:, 0] if text.dim() >= 2 else text
        attention_mask = text[:, 1] if text.size(1) >= 2 else torch.ones_like(input_ids)
        token_type_ids = text[:, 2] if text.size(1) >= 3 else torch.zeros_like(input_ids)

        # ========== 确保visual/acoustic是float类型 ==========
        if visual.dtype not in [torch.float32, torch.float]:
            visual = visual.float()
        if acoustic.dtype not in [torch.float32, torch.float]:
            acoustic = acoustic.float()

        # 前向传播
        outputs, generated_ctx = self.bert(
            input_ids=input_ids,
            visual=visual,
            acoustic=acoustic,
            condition_idx=condition_idx,
            ctx=ctx,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        sequence_output = outputs[0]
        
        # 保留condition逻辑以兼容接口（增加边界检查）
        condition_tuple = []
        seq_len = sequence_output.shape[1]
        for i in range(self.label_len):
            idx = condition_idx.view(-1) + i
            idx = torch.clamp(idx, 0, seq_len - 1)
            condition_tuple.append(sequence_output[torch.arange(sequence_output.shape[0]), idx, :].unsqueeze(1))
        condition = torch.cat(condition_tuple, dim=1)
        
        # 分类头
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        outputs = (logits,) + outputs[2:]

        # 损失计算
        if labels is not None:
            # 确保labels dtype匹配
            if self.num_labels == 1:
                loss_fct = MSELoss()
                loss = loss_fct(logits.view(-1).float(), labels.view(-1).float())
            else:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels).float(), labels.view(-1).long())
            outputs = (loss,) + outputs
            
        return outputs, pooled_output, condition, generated_ctx


class Cons_Model(BertPreTrainedModel):
    """保留Cons_Model以兼容接口（无实际改动）"""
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
        # 增加local_files_only参数，优先加载本地模型
        if 'local_files_only' not in kwargs:
            kwargs['local_files_only'] = True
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

        # 上下文提示融合（保留以兼容接口，增加容错）
        if ctx is not None and ctx.nelement() > 0 and condition_idx is not None:
            ctx_len = getattr(self.args, 'ctx_len', 10)
            for i in range(embedding_output.shape[0]):
                start_idx = max(0, int(condition_idx[i]) - ctx_len)
                end_idx = int(condition_idx[i])
                ctx_slice = ctx[i, :end_idx-start_idx, :] if (end_idx-start_idx) > 0 else ctx[i, :1, :]
                embedding_output[i, start_idx:end_idx, :] = ctx_slice[:end_idx-start_idx, :]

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
        
        # Pooler处理
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else torch.mean(sequence_output, dim=1)

        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            past_key_values=getattr(encoder_outputs, 'past_key_values', None),
            hidden_states=getattr(encoder_outputs, 'hidden_states', None),
            attentions=getattr(encoder_outputs, 'attentions', None),
            cross_attentions=getattr(encoder_outputs, 'cross_attentions', None),
        )


class MAP_PMDF_wo_MAP(nn.Module):
    """最终的MAP_PMDF_wo_MAP模型"""
    def __init__(self, args):
        super(MAP_PMDF_wo_MAP, self).__init__()
        self.args = args
        
        # 加载预训练配置（增加本地加载优先）
        text_backbone = getattr(args, 'text_backbone', 'bert-base-uncased')
        cache_dir = getattr(args, 'cache_path', './cache')
        
        # 创建缓存目录
        os.makedirs(cache_dir, exist_ok=True)
        
        try:
            # 优先加载本地配置
            config = BertConfig.from_pretrained(
                text_backbone, 
                cache_dir=cache_dir,
                local_files_only=True
            )
        except:
            # 本地无配置时使用默认配置
            warnings.warn(f"Failed to load config from {text_backbone}, using default BertConfig")
            config = BertConfig(
                hidden_size=getattr(args, 'text_feat_dim', 768),
                num_hidden_layers=12,
                num_attention_heads=12,
                vocab_size=30522
            )
        
        # 初始化模型参数
        model_kwargs = {
            'config': config,
            'args': args
        }
        
        # 兼容不同transformers版本的参数
        sig = inspect.signature(PMDF_Only_Model.from_pretrained)
        if 'cache_dir' in sig.parameters:
            model_kwargs['cache_dir'] = cache_dir
        if 'local_files_only' in sig.parameters:
            model_kwargs['local_files_only'] = getattr(args, 'local_files_only', True)
        
        # 初始化无MAP的PMDF模型（增加异常处理）
        try:
            self.model = PMDF_Only_Model.from_pretrained(
                text_backbone,** model_kwargs
            )
        except Exception as e:
            warnings.warn(f"Failed to load pretrained model: {e}, initializing from scratch")
            self.model = PMDF_Only_Model(config, args)
        
        # 初始化Cons_Model
        cons_model_kwargs = model_kwargs.copy()
        cons_model_kwargs['add_pooling_layer'] = True
        
        try:
            self.cons_model = Cons_Model.from_pretrained(
                text_backbone, **cons_model_kwargs
            )
        except Exception as e:
            warnings.warn(f"Failed to load Cons_Model: {e}, initializing from scratch")
            self.cons_model = Cons_Model(config, args, add_pooling_layer=True)
        
        # 设置特征维度参数
        self.label_len = getattr(args, 'label_len', 1)
        args.feat_size = getattr(args, 'text_feat_dim', 768)
        args.video_feat_size = getattr(args, 'video_feat_dim', 230)
        args.audio_feat_size = getattr(args, 'audio_feat_dim', 37)

    def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
        # ========== 强制转换为float32，解决dtype不匹配 ==========
        video_feats = video_feats.to(torch.float32) if not video_feats.is_floating_point() else video_feats
        audio_feats = audio_feats.to(torch.float32) if not audio_feats.is_floating_point() else audio_feats

        # 正常样本前向（无MAP分支）
        outputs, pooled_output, condition, generated_ctx = self.model(
            text=text_feats,
            visual=video_feats,
            acoustic=audio_feats,
            condition_idx=condition_idx,
            ctx=torch.tensor([]).to(text_feats.device, dtype=torch.float32)  # 空张量指定dtype
        )

        # 增强样本前向（保留以兼容接口）
        if cons_text_feats is not None and cons_text_feats.nelement() > 0:
            cons_input_ids = cons_text_feats[:, 0] if cons_text_feats.dim() >= 2 else cons_text_feats
            cons_input_mask = cons_text_feats[:, 1] if cons_text_feats.size(1) >= 2 else torch.ones_like(cons_input_ids)
            cons_segment_ids = cons_text_feats[:, 2] if cons_text_feats.size(1) >= 3 else torch.zeros_like(cons_input_ids)
            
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
            seq_len = last_hidden_state.shape[1]
            for i in range(self.label_len):
                idx = condition_idx.view(-1) + i
                idx = torch.clamp(idx, 0, seq_len - 1)
                cons_condition_tuple.append(last_hidden_state[torch.arange(last_hidden_state.shape[0]), idx, :].unsqueeze(1))
            cons_condition = torch.cat(cons_condition_tuple, dim=1) if cons_condition_tuple else torch.tensor([]).to(text_feats.device, dtype=torch.float32)
        else:
            cons_condition = torch.tensor([]).to(text_feats.device, dtype=torch.float32)

        # 返回结果（增加维度容错）
        condition_mean = condition.mean(dim=1) if condition.nelement() > 0 else torch.tensor([]).to(text_feats.device, dtype=torch.float32)
        cons_condition_mean = cons_condition.mean(dim=1) if cons_condition.nelement() > 0 else torch.tensor([]).to(text_feats.device, dtype=torch.float32)
        
        return outputs[0], pooled_output, condition_mean, cons_condition_mean