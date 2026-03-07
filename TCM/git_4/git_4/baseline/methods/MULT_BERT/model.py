#MIntRec
# import torch.nn.functional as F
# import torch
# import torch.utils.checkpoint
# from torch import nn
# from torch.nn import CrossEntropyLoss, MSELoss
# from transformers import BertPreTrainedModel, BertModel, BertConfig
# from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
# from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions  # 导入输出类
# from .MULT_Model import MULT_Model

# class MULT_BertModel(BertPreTrainedModel):
#     def __init__(self, config, args):
#         super().__init__(config)
#         self.config = config

#         self.embeddings = BertEmbeddings(config)
#         self.encoder = BertEncoder(config)
#         self.pooler = BertPooler(config)
        
#         # 强制设置对齐参数（核心！）
#         self.dst_len = 50
#         args.align_way = 'sim'
#         args.dst_len = self.dst_len
        
#         self.MULT = MULT_Model(config, args)
#         self.beta_shift = args.beta_shift if hasattr(args, 'beta_shift') else 1.0
#         self.LayerNorm = nn.LayerNorm(config.hidden_size)
#         self.dropout = nn.Dropout(args.dropout_prob if hasattr(args, 'dropout_prob') else 0.1)

#         self.init_weights()

#     def get_input_embeddings(self):
#         return self.embeddings.word_embeddings

#     def set_input_embeddings(self, value):
#         self.embeddings.word_embeddings = value

#     def _prune_heads(self, heads_to_prune):
#         for layer, heads in heads_to_prune.items():
#             self.encoder.layer[layer].attention.prune_heads(heads)

#     def forward(
#         self,
#         input_ids,
#         visual,
#         acoustic,
#         attention_mask=None,
#         token_type_ids=None,
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         encoder_hidden_states=None,
#         encoder_attention_mask=None,
#         output_attentions=None,
#         output_hidden_states=None,
#         return_dict=None,
#     ):
#         output_attentions = (
#             output_attentions
#             if output_attentions is not None
#             else self.config.output_attentions
#         )
#         output_hidden_states = (
#             output_hidden_states
#             if output_hidden_states is not None
#             else self.config.output_hidden_states
#         )
#         return_dict = return_dict if return_dict is not None else self.config.use_return_dict

#         if input_ids is not None and inputs_embeds is not None:
#             raise ValueError(
#                 "You cannot specify both input_ids and inputs_embeds at the same time"
#             )
#         elif input_ids is not None:
#             input_shape = input_ids.size()
#         elif inputs_embeds is not None:
#             input_shape = inputs_embeds.size()[:-1]
#         else:
#             raise ValueError(
#                 "You have to specify either input_ids or inputs_embeds")

#         device = input_ids.device if input_ids is not None else inputs_embeds.device
#         if attention_mask is None:
#             attention_mask = torch.ones(input_shape, device=device)
#         if token_type_ids is None:
#             token_type_ids = torch.zeros(
#                 input_shape, dtype=torch.long, device=device)

#         # 初始扩展注意力掩码（后续会更新）
#         extended_attention_mask: torch.Tensor = self.get_extended_attention_mask(
#             attention_mask, input_shape, device
#         )

#         if self.config.is_decoder and encoder_hidden_states is not None:
#             (
#                 encoder_batch_size,
#                 encoder_sequence_length,
#                 _,
#             ) = encoder_hidden_states.size()
#             encoder_hidden_shape = (
#                 encoder_batch_size, encoder_sequence_length)
#             if encoder_attention_mask is None:
#                 encoder_attention_mask = torch.ones(
#                     encoder_hidden_shape, device=device)
#             encoder_extended_attention_mask = self.invert_attention_mask(
#                 encoder_attention_mask
#             )
#         else:
#             encoder_extended_attention_mask = None

#         head_mask = self.get_head_mask(
#             head_mask, self.config.num_hidden_layers)

#         # 生成文本嵌入
#         embedding_output = self.embeddings(
#             input_ids=input_ids,
#             position_ids=position_ids,
#             token_type_ids=token_type_ids,
#             inputs_embeds=inputs_embeds,
#         )

#         # ========== 核心修复：提前强制对齐文本特征长度到50 ==========
#         if embedding_output.size(1) != self.dst_len:
#             if embedding_output.size(1) < self.dst_len:
#                 # 补0到50长度
#                 padding = (0, 0, 0, self.dst_len - embedding_output.size(1))
#                 embedding_output = F.pad(embedding_output, padding)
#                 # 同步更新attention_mask
#                 attention_mask = F.pad(attention_mask, (0, self.dst_len - attention_mask.size(1)))
#             else:
#                 # 截断到50长度
#                 embedding_output = embedding_output[:, :self.dst_len, :]
#                 attention_mask = attention_mask[:, :self.dst_len]
#             # 重新生成扩展注意力掩码（必须！）
#             extended_attention_mask = self.get_extended_attention_mask(
#                 attention_mask, (embedding_output.size(0), self.dst_len), device
#             )

#         # 确保视觉/音频特征是三维张量，保留原维度
#         if len(visual.shape) == 2:
#             batch_size = embedding_output.size(0)
#             visual = visual.reshape(batch_size, -1, visual.size(-1))
#         if len(acoustic.shape) == 2:
#             batch_size = embedding_output.size(0)
#             acoustic = acoustic.reshape(batch_size, -1, acoustic.size(-1))

#         # Early fusion with MAG（此时文本特征已对齐到50）
#         fused_embedding = self.MULT(embedding_output, visual, acoustic)

#         # ========== 维度完全匹配：均为50长度 ==========
#         eps = 1e-6
#         em_norm = embedding_output.norm(2, dim=-1)  # [batch, 50]
#         hm_norm = fused_embedding.norm(2, dim=-1)   # [batch, 50]

#         hm_norm_ones = torch.ones(hm_norm.shape, requires_grad=True).to(embedding_output.device)
#         hm_norm = torch.where(hm_norm == 0, hm_norm_ones, hm_norm)

#         # 维度匹配！无报错
#         thresh_hold = (em_norm / (hm_norm + eps)) * self.beta_shift

#         ones = torch.ones(thresh_hold.shape, requires_grad=True).to(embedding_output.device)
#         alpha = torch.min(thresh_hold, ones)
#         alpha = alpha.unsqueeze(dim=-1)

#         acoustic_vis_embedding = alpha * fused_embedding
#         embedding_output = self.dropout(
#             self.LayerNorm(acoustic_vis_embedding + embedding_output)
#         )

#         # BERT编码（使用更新后的注意力掩码）
#         encoder_outputs = self.encoder(
#             embedding_output,
#             attention_mask=extended_attention_mask,
#             head_mask=head_mask,
#             encoder_hidden_states=encoder_hidden_states,
#             encoder_attention_mask=encoder_extended_attention_mask,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#             return_dict=return_dict,
#         )
#         sequence_output = encoder_outputs[0]
#         pooled_output = self.pooler(sequence_output)

#         # ========== 核心修复：统一初始化outputs变量 ==========
#         if return_dict:
#             # 构造标准的HuggingFace输出对象
#             outputs = BaseModelOutputWithPoolingAndCrossAttentions(
#                 last_hidden_state=sequence_output,
#                 pooler_output=pooled_output,
#                 hidden_states=encoder_outputs.hidden_states if output_hidden_states else None,
#                 attentions=encoder_outputs.attentions if output_attentions else None,
#                 cross_attentions=encoder_outputs.cross_attentions if self.config.is_decoder else None,
#             )
#         else:
#             # 传统元组输出格式
#             outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]

#         return outputs

# class MULT_BertForSequenceClassification(BertPreTrainedModel):
#     def __init__(self, config, args):
#         super().__init__(config)
#         self.num_labels = args.num_labels if hasattr(args, 'num_labels') else 2

#         self.bert = MULT_BertModel(config, args)
#         self.dropout = nn.Dropout(config.hidden_dropout_prob if hasattr(config, 'hidden_dropout_prob') else 0.1)
#         self.classifier = nn.Linear(config.hidden_size, self.num_labels)

#         self.init_weights()

#     # 重写from_pretrained，强制离线加载
#     @classmethod
#     def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
#         args = kwargs.pop('args', None)
#         # 本地BERT路径（请确认路径正确性）
#         local_bert_path = "/home/sharing/disk1/disk3/bert-base-uncased"
#         config = BertConfig.from_pretrained(local_bert_path)
#         model = cls(config, args)
        
#         # 加载本地BERT权重
#         bert_pretrained = BertModel.from_pretrained(local_bert_path)
#         pretrained_state_dict = bert_pretrained.state_dict()
#         model_state_dict = model.state_dict()
        
#         filtered_weights = {}
#         for pretrained_key, pretrained_val in pretrained_state_dict.items():
#             model_key = f"bert.{pretrained_key}"
#             if model_key in model_state_dict and model_state_dict[model_key].shape == pretrained_val.shape:
#                 filtered_weights[model_key] = pretrained_val
        
#         model.load_state_dict(filtered_weights, strict=False)
#         print(f"[MULT_BERT] 离线加载 {len(filtered_weights)} 个BERT基础层权重")
        
#         return model

#     # ========== 匹配调用参数 ==========
#     def forward(
#         self,
#         text,          # 对应text_feats
#         visual,        # 对应video_feats
#         acoustic,      # 对应audio_feats
#         condition_idx, # 条件索引
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         labels=None,   # 可选标签
#         output_attentions=None,
#         output_hidden_states=None,
#         return_dict=None,
#     ):
#         # 解析text为input_ids/attention_mask/token_type_ids
#         input_ids = text[:, 0]
#         attention_mask = text[:, 1]
#         token_type_ids = text[:, 2]

#         # 调用MULT_BertModel的forward方法
#         outputs = self.bert(
#             input_ids=input_ids,
#             visual=visual,
#             acoustic=acoustic,
#             attention_mask=attention_mask,
#             token_type_ids=token_type_ids,
#             position_ids=position_ids,
#             head_mask=head_mask,
#             inputs_embeds=inputs_embeds,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#             return_dict=return_dict,
#         )

#         sequence_output = outputs[0]
#         pooled_output = outputs[1]

#         # 分类头
#         pooled_output = self.dropout(pooled_output)
#         logits = self.classifier(pooled_output)

#         # 提取condition特征（对应condition_idx）
#         condition_tuple = tuple(sequence_output[torch.arange(sequence_output.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) for i in range(4))
#         condition = torch.cat(condition_tuple, dim=1)

#         # 计算损失（如果传入labels）
#         loss = None
#         if labels is not None:
#             if self.num_labels == 1:
#                 loss_fct = MSELoss()
#                 loss = loss_fct(logits.view(-1), labels.view(-1))
#             else:
#                 loss_fct = CrossEntropyLoss()
#                 loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

#         # 返回格式：(loss/None, logits, pooled_output, condition)
#         return (loss, logits, pooled_output, condition) if loss is not None else (logits, pooled_output, condition)

# class MULT_BERT(nn.Module):
#     def __init__(self, args):
#         super(MULT_BERT, self).__init__()
        
#         # 深拷贝args，避免修改原对象
#         import copy
#         self.args = copy.deepcopy(args)
        
#         # 补充所有必要参数（核心：添加feat_size）
#         default_args = {
#             'align_way': 'sim',
#             'dst_len': 50,
#             'beta_shift': 1.0,
#             'dropout_prob': 0.1,
#             'num_labels': 2,
#             'cache_path': './cache',
#             'feat_size': 768,          # 核心补充：文本特征维度（BERT隐藏层）
#             'video_feat_size': 256,    # 视频特征维度
#             'audio_feat_size': 256     # 音频特征维度
#         }
#         for k, v in default_args.items():
#             if not hasattr(self.args, k):
#                 setattr(self.args, k, v)
        
#         # 加载模型（离线）
#         self.model = MULT_BertForSequenceClassification.from_pretrained(
#             self.args.text_backbone,
#             cache_dir = self.args.cache_path,
#             args = self.args
#         )
        
#         # 离线加载cons_model
#         self.cons_model = BertModel.from_pretrained("/home/sharing/disk1/disk3/bert-base-uncased")

#         # 强制将参数同步到原始args（解决manager.py访问问题）
#         for k, v in self.args.items():
#             if not hasattr(args, k):
#                 setattr(args, k, v)
        
#         # 设备初始化
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.to(self.device)
    
#     def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
#         video_feats = video_feats.float()
#         audio_feats = audio_feats.float()

#         # 处理cons_text_feats（辅助特征）
#         cons_input_ids, cons_input_mask, cons_segment_ids = cons_text_feats[:, 0], cons_text_feats[:, 1], cons_text_feats[:, 2]
#         cons_outputs = self.cons_model(
#             input_ids = cons_input_ids, 
#             token_type_ids = cons_segment_ids, 
#             attention_mask = cons_input_mask
#         )
#         last_hidden_state = cons_outputs.last_hidden_state
#         cons_condition_tuple = tuple(last_hidden_state[torch.arange(last_hidden_state.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) for i in range(4))
#         cons_condition = torch.cat(cons_condition_tuple, dim=1)

#         # ========== 适配新的forward返回值 ==========
#         outputs = self.model(
#             text = text_feats,
#             visual = video_feats,
#             acoustic = audio_feats,
#             condition_idx=condition_idx
#         )
        
#         # 解析返回值：(logits, pooled_output, condition) 或 (loss, logits, pooled_output, condition)
#         if len(outputs) == 4:
#             loss, logits, pooled_output, condition = outputs
#         else:
#             logits, pooled_output, condition = outputs
        
#         return logits, pooled_output, condition.mean(dim=1), cons_condition.mean(dim=1)

#MELD
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import BertPreTrainedModel, BertModel, BertConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions

# 假设MULT_Model在同一目录下的MULT_Model.py中
from .MULT_Model import MULT_Model

class MULT_BertModel(BertPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.config = config

        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        
        # 强制设置对齐参数
        self.dst_len = 50
        args.align_way = 'sim'
        args.dst_len = self.dst_len
        
        self.MULT = MULT_Model(config, args)
        self.beta_shift = args.beta_shift if hasattr(args, 'beta_shift') else 1.0
        self.LayerNorm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(args.dropout_prob if hasattr(args, 'dropout_prob') else 0.1)

        self.init_weights()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        input_ids,
        visual,
        acoustic,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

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

        # 初始扩展注意力掩码
        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, device)

        if self.config.is_decoder and encoder_hidden_states is not None:
            encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
            encoder_extended_attention_mask = self.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_extended_attention_mask = None

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        # 生成文本嵌入
        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        # 强制对齐文本特征长度到50
        if embedding_output.size(1) != self.dst_len:
            if embedding_output.size(1) < self.dst_len:
                padding = (0, 0, 0, self.dst_len - embedding_output.size(1))
                embedding_output = F.pad(embedding_output, padding)
                attention_mask = F.pad(attention_mask, (0, self.dst_len - attention_mask.size(1)))
            else:
                embedding_output = embedding_output[:, :self.dst_len, :]
                attention_mask = attention_mask[:, :self.dst_len]
            # 重新生成扩展注意力掩码
            extended_attention_mask = self.get_extended_attention_mask(
                attention_mask, (embedding_output.size(0), self.dst_len), device
            )
        
        # 序列长度最小值检查
        assert embedding_output.size(1) >= 4, f"文本特征长度({embedding_output.size(1)})小于4，无法生成condition_tuple"

        # 确保视觉/音频特征是三维张量
        if len(visual.shape) == 2:
            batch_size = embedding_output.size(0)
            visual = visual.reshape(batch_size, -1, visual.size(-1))
        if len(acoustic.shape) == 2:
            batch_size = embedding_output.size(0)
            acoustic = acoustic.reshape(batch_size, -1, acoustic.size(-1))

        # Early fusion with MAG
        fused_embedding = self.MULT(embedding_output, visual, acoustic)

        # 特征融合权重计算
        eps = 1e-6
        em_norm = embedding_output.norm(2, dim=-1)
        hm_norm = fused_embedding.norm(2, dim=-1)

        hm_norm_ones = torch.ones(hm_norm.shape, requires_grad=True).to(embedding_output.device)
        hm_norm = torch.where(hm_norm == 0, hm_norm_ones, hm_norm)

        thresh_hold = (em_norm / (hm_norm + eps)) * self.beta_shift

        ones = torch.ones(thresh_hold.shape, requires_grad=True).to(embedding_output.device)
        alpha = torch.min(thresh_hold, ones)
        alpha = alpha.unsqueeze(dim=-1)

        acoustic_vis_embedding = alpha * fused_embedding
        embedding_output = self.dropout(self.LayerNorm(acoustic_vis_embedding + embedding_output))

        # BERT编码
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output)

        # 构造输出
        if return_dict:
            outputs = BaseModelOutputWithPoolingAndCrossAttentions(
                last_hidden_state=sequence_output,
                pooler_output=pooled_output,
                hidden_states=encoder_outputs.hidden_states if output_hidden_states else None,
                attentions=encoder_outputs.attentions if output_attentions else None,
                cross_attentions=encoder_outputs.cross_attentions if self.config.is_decoder else None,
            )
        else:
            outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]

        return outputs

class MULT_BertForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = args.num_labels if hasattr(args, 'num_labels') else 2

        self.bert = MULT_BertModel(config, args)
        self.dropout = nn.Dropout(config.hidden_dropout_prob if hasattr(config, 'hidden_dropout_prob') else 0.1)
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)

        self.init_weights()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        args = kwargs.pop('args', None)
        # 本地BERT路径（根据实际环境调整）
        local_bert_path = "/home/sharing/disk1/disk3/bert-base-uncased"
        config = BertConfig.from_pretrained(local_bert_path)
        model = cls(config, args)
        
        # 加载本地BERT权重
        bert_pretrained = BertModel.from_pretrained(local_bert_path)
        pretrained_state_dict = bert_pretrained.state_dict()
        model_state_dict = model.state_dict()
        
        filtered_weights = {}
        for pretrained_key, pretrained_val in pretrained_state_dict.items():
            model_key = f"bert.{pretrained_key}"
            if model_key in model_state_dict and model_state_dict[model_key].shape == pretrained_val.shape:
                filtered_weights[model_key] = pretrained_val
        
        model.load_state_dict(filtered_weights, strict=False)
        print(f"[MULT_BERT] 离线加载 {len(filtered_weights)} 个BERT基础层权重")
        
        return model

    def forward(
        self,
        text,
        visual,
        acoustic,
        condition_idx,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        # 解析text输入
        input_ids = text[:, 0]
        attention_mask = text[:, 1]
        token_type_ids = text[:, 2]

        # 调用MULT_BertModel
        outputs = self.bert(
            input_ids=input_ids,
            visual=visual,
            acoustic=acoustic,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = outputs[0]
        pooled_output = outputs[1]

        # 分类头计算
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        # 提取condition特征（防护索引越界）
        condition_idx = condition_idx.long().to(sequence_output.device)
        assert condition_idx.view(-1).shape[0] == sequence_output.shape[0], \
            f"condition_idx批次大小({condition_idx.view(-1).shape[0]})与sequence_output批次大小({sequence_output.shape[0]})不匹配"
        batch_size = sequence_output.shape[0]
        seq_len = sequence_output.shape[1]
        idx = condition_idx.view(-1).unsqueeze(1) + torch.arange(4).to(sequence_output.device)
        idx = torch.clamp(idx, 0, seq_len - 1)  # 限制索引范围
        condition_tuple = tuple(sequence_output[torch.arange(batch_size)[:, None], idx[:, i], :].unsqueeze(1) for i in range(4))
        condition = torch.cat(condition_tuple, dim=1)

        # 计算损失
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss_fct = MSELoss()
                loss = loss_fct(logits.view(-1), labels.view(-1))
            else:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        # 构造返回值
        return (loss, logits, pooled_output, condition) if loss is not None else (logits, pooled_output, condition)

class MULT_BERT(nn.Module):
    def __init__(self, args):
        super(MULT_BERT, self).__init__()
        
        # 深拷贝args避免修改原对象
        import copy
        self.args = copy.deepcopy(args)
        
        # 补充必要参数
        default_args = {
            'align_way': 'sim',
            'dst_len': 50,
            'beta_shift': 1.0,
            'dropout_prob': 0.1,
            'num_labels': 2,
            'cache_path': './cache',
            'feat_size': 768,
            'video_feat_size': 256,
            'audio_feat_size': 256,
            'temperature': 0.1,  # NT-Xent温度系数
            'num_classes': 16,    # 任务类别数（根据实际调整）
        }
        for k, v in default_args.items():
            if not hasattr(self.args, k):
                setattr(self.args, k, v)
        
        # 加载主模型
        self.model = MULT_BertForSequenceClassification.from_pretrained(
            self.args.text_backbone,
            cache_dir=self.args.cache_path,
            args=self.args
        )
        
        # 加载cons_model（离线BERT）
        self.cons_model = BertModel.from_pretrained("/home/sharing/disk1/disk3/bert-base-uncased")

        # 同步参数到原始args
        for k, v in self.args.__dict__.items():
            if not hasattr(args, k):
                setattr(args, k, v)
        
        # 设备初始化
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        
        # 定义投影层（用于NT-Xent损失的特征维度匹配）
        self.cons_proj = nn.Linear(768, self.args.num_classes).to(self.device)  # 768为BERT隐藏层维度
    
    def forward(self, text_feats, video_feats, audio_feats, cons_text_feats, condition_idx):
        # 数据类型转换
        video_feats = video_feats.float().to(self.device)
        audio_feats = audio_feats.float().to(self.device)
        condition_idx = condition_idx.to(self.device)

        # 处理cons_text_feats
        cons_input_ids = cons_text_feats[:, 0].to(self.device)
        cons_input_mask = cons_text_feats[:, 1].to(self.device)
        cons_segment_ids = cons_text_feats[:, 2].to(self.device)
        cons_outputs = self.cons_model(
            input_ids=cons_input_ids,
            token_type_ids=cons_segment_ids,
            attention_mask=cons_input_mask
        )
        last_hidden_state = cons_outputs.last_hidden_state

        # 提取cons_condition特征（防护索引越界）
        condition_idx_cons = condition_idx.long().to(last_hidden_state.device)
        assert condition_idx_cons.view(-1).shape[0] == last_hidden_state.shape[0], \
            f"condition_idx批次大小({condition_idx_cons.view(-1).shape[0]})与last_hidden_state批次大小({last_hidden_state.shape[0]})不匹配"
        batch_size = last_hidden_state.shape[0]
        seq_len = last_hidden_state.shape[1]
        idx_cons = condition_idx_cons.view(-1).unsqueeze(1) + torch.arange(4).to(last_hidden_state.device)
        idx_cons = torch.clamp(idx_cons, 0, seq_len - 1)
        cons_condition_tuple = tuple(last_hidden_state[torch.arange(batch_size)[:, None], idx_cons[:, i], :].unsqueeze(1) for i in range(4))
        cons_condition = torch.cat(cons_condition_tuple, dim=1)
        
        # 特征投影（适配NT-Xent损失）
        cons_condition_mean = cons_condition.mean(dim=1)  # [batch_size, hidden_size]
        cons_feature = self.cons_proj(cons_condition_mean)  # [batch_size, num_classes]

        # 主模型前向传播
        outputs = self.model(
            text=text_feats.to(self.device),
            visual=video_feats,
            acoustic=audio_feats,
            condition_idx=condition_idx
        )
        
        # 解析输出
        if len(outputs) == 4:
            loss, logits, pooled_output, condition = outputs
        else:
            loss = None
            logits, pooled_output, condition = outputs
        
        # 处理主特征（适配NT-Xent损失）
        condition_mean = condition.mean(dim=1)
        main_feature = self.cons_proj(condition_mean)  # 共享投影层

        return logits, pooled_output, main_feature, cons_feature
