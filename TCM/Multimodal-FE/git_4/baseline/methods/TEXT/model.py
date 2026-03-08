#MIntRec
# import torch.nn.functional as F
# import torch
# import torch.utils.checkpoint
# from torch import nn
# from torch.nn import CrossEntropyLoss, MSELoss
# from transformers import BertPreTrainedModel, BertModel
# from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler


# class TEXT_BertForSequenceClassification(BertPreTrainedModel):
#     def __init__(self, config, args):
#         super().__init__(config)
#         self.num_labels = args.num_labels

#         self.bert = BertModel(config, args)
#         self.dropout = nn.Dropout(config.hidden_dropout_prob)
#         self.classifier = nn.Linear(config.hidden_size, args.num_labels)

#         self.init_weights()

#     def forward(
#         self,
#         text,
#         condition_idx,
#         position_ids=None,
#         head_mask=None,
#         inputs_embeds=None,
#         labels=None,
#         output_attentions=None,
#         output_hidden_states=None,
#     ):
#         r"""
#         labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size,)`, `optional`, defaults to :obj:`None`):
#             Labels for computing the sequence classification/regression loss.
#             Indices should be in :obj:`[0, ..., config.num_labels - 1]`.
#             If :obj:`config.num_labels == 1` a regression loss is computed (Mean-Square loss),
#             If :obj:`config.num_labels > 1` a classification loss is computed (Cross-Entropy).
#     Returns:
#         :obj:`tuple(torch.FloatTensor)` comprising various elements depending on the configuration (:class:`~transformers.BertConfig`) and inputs:
#         loss (:obj:`torch.FloatTensor` of shape :obj:`(1,)`, `optional`, returned when :obj:`label` is provided):
#             Classification (or regression if config.num_labels==1) loss.
#         logits (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, config.num_labels)`):
#             Classification (or regression if config.num_labels==1) scores (before SoftMax).
#         hidden_states (:obj:`tuple(torch.FloatTensor)`, `optional`, returned when ``output_hidden_states=True`` is passed or when ``config.output_hidden_states=True``):
#             Tuple of :obj:`torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer)
#             of shape :obj:`(batch_size, sequence_length, hidden_size)`.
#             Hidden-states of the model at the output of each layer plus the initial embedding outputs.
#         attentions (:obj:`tuple(torch.FloatTensor)`, `optional`, returned when ``output_attentions=True`` is passed or when ``config.output_attentions=True``):
#             Tuple of :obj:`torch.FloatTensor` (one for each layer) of shape
#             :obj:`(batch_size, num_heads, sequence_length, sequence_length)`.
#             Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
#             heads.
#         """
#         input_ids, attention_mask, token_type_ids = text[:, 0], text[:, 1], text[:, 2]

#         outputs = self.bert(
#             input_ids,
#             attention_mask=attention_mask,
#             token_type_ids=token_type_ids,
#             position_ids=position_ids,
#             head_mask=head_mask,
#             inputs_embeds=inputs_embeds,
#             output_attentions=output_attentions,
#             output_hidden_states=output_hidden_states,
#         )

#         sequence_output = outputs[0]
#         condition_tuple = tuple(sequence_output[torch.arange(sequence_output.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) for i in range(4))
#         condition = torch.cat(condition_tuple, dim=1)
        
#         pooled_output = outputs[1]

#         pooled_output = self.dropout(pooled_output)
#         logits = self.classifier(pooled_output)

#         outputs = (logits,) + outputs[
#             2:
#         ]  # add hidden states and attention if they are here

#         if labels is not None:
#             if self.num_labels == 1:
#                 #  We are doing regression
#                 loss_fct = MSELoss()
#                 loss = loss_fct(logits.view(-1), labels.view(-1))
#             else:
#                 loss_fct = CrossEntropyLoss()
#                 loss = loss_fct(
#                     logits.view(-1, self.num_labels), labels.view(-1))
#             outputs = (loss,) + outputs
            
#         return outputs, pooled_output, condition



# class TEXT_BERT(nn.Module):
#     def __init__(self, args):
        
#         super(TEXT_BERT, self).__init__()
        
#         self.model = TEXT_BertForSequenceClassification.from_pretrained(args.text_backbone, cache_dir = args.cache_path, args = args)
#         self.cons_model = BertModel.from_pretrained(args.text_pretrained_model)

#         args.feat_size = args.text_feat_dim
    
#     def forward(self, text_feats, cons_text_feats, condition_idx):

#         cons_input_ids, cons_input_mask, cons_segment_ids = cons_text_feats[:, 0], cons_text_feats[:, 1], cons_text_feats[:, 2]
#         cons_outputs = self.cons_model(input_ids = cons_input_ids, token_type_ids = cons_segment_ids, attention_mask = cons_input_mask)
#         cons_last_hidden_state = cons_outputs.last_hidden_state
#         cons_condition_tuple = tuple(cons_last_hidden_state[torch.arange(cons_last_hidden_state.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) for i in range(4))
#         cons_condition = torch.cat(cons_condition_tuple, dim=1)

    
#         outputs, pooled_output, condition = self.model(
#             text = text_feats,
#             condition_idx=condition_idx
#         )
        
#         return outputs[0], pooled_output, condition.mean(dim=1), cons_condition.mean(dim=1)
    

#MELD
import torch.nn.functional as F
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import BertPreTrainedModel, BertModel, BertConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertEncoder, BertPooler
import os.path as osp

# ========== 核心配置：本地 BERT 模型路径（必须与 text_pre.py 保持一致） ==========
LOCAL_BERT_PATH = "/home/sharing/disk1/disk1/pretrained_embedding/bert/uncased_L-12_H-768_A-12"

# 校验本地路径和必要文件（确保模型文件完整，启动时直接报错便于排查）
def check_local_bert_files(local_path):
    required_files = ['config.json', 'vocab.txt', 'pytorch_model.bin']
    missing_files = []
    for file in required_files:
        file_path = osp.join(local_path, file)
        if not osp.exists(file_path):
            missing_files.append(file)
    if missing_files:
        raise FileNotFoundError(
            f"本地 BERT 模型路径缺少必要文件：{missing_files}\n"
            f"路径：{local_path}\n"
            f"请确保路径下有完整的 BERT 预训练文件（config.json、vocab.txt、pytorch_model.bin）"
        )
    return local_path.rstrip('/')  # 返回无末尾斜杠的有效路径

# 提前校验本地路径（确保启动时就发现路径问题）
VALID_BERT_PATH = check_local_bert_files(LOCAL_BERT_PATH)


class TEXT_BertForSequenceClassification(BertPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = args.num_labels

        self.bert = BertModel(config)  # 修正：BertModel 不需要传入 args（原始代码可能笔误）
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, args.num_labels)

        self.init_weights()

    def forward(
        self,
        text,
        condition_idx,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
    ):
        r"""
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size,)`, `optional`, defaults to :obj:`None`):
            Labels for computing the sequence classification/regression loss.
            Indices should be in :obj:`[0, ..., config.num_labels - 1]`.
            If :obj:`config.num_labels == 1` a regression loss is computed (Mean-Square loss),
            If :obj:`config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        Returns:
            :obj:`tuple(torch.FloatTensor)` comprising various elements depending on the configuration (:class:`~transformers.BertConfig`) and inputs:
            loss (:obj:`torch.FloatTensor` of shape :obj:`(1,)`, `optional`, returned when :obj:`label` is provided):
                Classification (or regression if config.num_labels==1) loss.
            logits (:obj:`torch.FloatTensor` of shape :obj:`(batch_size, config.num_labels)`):
                Classification (or regression if config.num_labels==1) scores (before SoftMax).
            hidden_states (:obj:`tuple(torch.FloatTensor)`, `optional`, returned when ``output_hidden_states=True`` is passed or when ``config.output_hidden_states=True``):
                Tuple of :obj:`torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer)
                of shape :obj:`(batch_size, sequence_length, hidden_size)`.
                Hidden-states of the model at the output of each layer plus the initial embedding outputs.
            attentions (:obj:`tuple(torch.FloatTensor)`, `optional`, returned when ``output_attentions=True`` is passed or when ``config.output_attentions=True``):
                Tuple of :obj:`torch.FloatTensor` (one for each layer) of shape
                :obj:`(batch_size, num_heads, sequence_length, sequence_length)`.
                Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
                heads.
        """
        input_ids, attention_mask, token_type_ids = text[:, 0], text[:, 1], text[:, 2]

        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        sequence_output = outputs[0]
        # 取 condition_idx 对应的 4 个位置的特征（保持原始逻辑不变）
        condition_tuple = tuple(
            sequence_output[torch.arange(sequence_output.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) 
            for i in range(4)
        )
        condition = torch.cat(condition_tuple, dim=1)
        
        pooled_output = outputs[1]

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        outputs = (logits,) + outputs[2:]  # add hidden states and attention if they are here

        if labels is not None:
            if self.num_labels == 1:
                # 回归任务：MSE 损失
                loss_fct = MSELoss()
                loss = loss_fct(logits.view(-1), labels.view(-1))
            else:
                # 分类任务：交叉熵损失
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs
            
        return outputs, pooled_output, condition


class TEXT_BERT(nn.Module):
    def __init__(self, args):
        super(TEXT_BERT, self).__init__()
        
        # ========== 核心修改1：加载主模型（TEXT_BertForSequenceClassification） ==========
        # 1. 加载本地 BERT 配置
        self.config = BertConfig.from_pretrained(
            VALID_BERT_PATH,
            num_labels=args.num_labels,
            local_files_only=True,  # 强制本地加载配置，不访问 Hub
            trust_remote_code=False
        )
        
        # 2. 加载本地主模型（替换原 args.text_backbone 为本地路径）
        self.model = TEXT_BertForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path=VALID_BERT_PATH,
            config=self.config,
            args=args,
            cache_dir=args.cache_path if hasattr(args, 'cache_path') else None,
            local_files_only=True,  # 关键：只加载本地文件，不访问 Hugging Face Hub
            trust_remote_code=False,  # 禁用远程代码，避免安全风险
            ignore_mismatched_sizes=True  # 忽略分类头权重不匹配（预训练模型无分类头时必要）
        )
        
        # ========== 核心修改2：加载辅助模型（cons_model） ==========
        # 辅助模型也使用相同的本地 BERT 路径（替换原 args.text_pretrained_model）
        self.cons_model = BertModel.from_pretrained(
            pretrained_model_name_or_path=VALID_BERT_PATH,
            local_files_only=True,  # 强制本地加载
            trust_remote_code=False,
            cache_dir=args.cache_path if hasattr(args, 'cache_path') else None
        )

        # 保持原始逻辑：设置特征维度
        args.feat_size = args.text_feat_dim
    
    def forward(self, text_feats, cons_text_feats, condition_idx):
        # 处理辅助模型输入
        cons_input_ids, cons_input_mask, cons_segment_ids = cons_text_feats[:, 0], cons_text_feats[:, 1], cons_text_feats[:, 2]
        cons_outputs = self.cons_model(
            input_ids=cons_input_ids,
            token_type_ids=cons_segment_ids,
            attention_mask=cons_input_mask
        )
        cons_last_hidden_state = cons_outputs.last_hidden_state
        # 取辅助模型的 condition 特征（保持原始逻辑不变）
        cons_condition_tuple = tuple(
            cons_last_hidden_state[torch.arange(cons_last_hidden_state.shape[0]), condition_idx.view(-1) + i, :].unsqueeze(1) 
            for i in range(4)
        )
        cons_condition = torch.cat(cons_condition_tuple, dim=1)

        # 主模型前向传播（保持原始逻辑不变）
        outputs, pooled_output, condition = self.model(
            text=text_feats,
            condition_idx=condition_idx
        )
        
        return outputs[0], pooled_output, condition.mean(dim=1), cons_condition.mean(dim=1)