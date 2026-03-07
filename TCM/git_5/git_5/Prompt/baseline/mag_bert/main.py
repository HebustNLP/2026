import numpy as np
import torch
import os,sys
import csv
import torch.nn.functional as F
import logging
import copy
import datetime
import pickle
import random
import csv
import argparse

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from tqdm import tqdm, trange
from transformers import BertModel, BertTokenizer, XCLIPVisionModel, ASTModel, XCLIPVisionConfig, ASTConfig
from transformers.models.bert.modeling_bert import BertEmbeddings, BertPooler
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
sys.path.append("../")
os.chdir(sys.path[0])
from utils import *
from config import configs


class CTCModule(nn.Module):
    def __init__(self, in_dim, out_seq_len):
        '''
        This module is performing alignment from A (e.g., audio) to B (e.g., text).
        :param in_dim: Dimension for input modality A
        :param out_seq_len: Sequence length for output modality B
        From: https://github.com/yaohungt/Multimodal-Transformer
        '''
        super(CTCModule, self).__init__()
        # Use LSTM for predicting the position from A to B
        self.pred_output_position_inclu_blank = nn.LSTM(in_dim, out_seq_len+1, num_layers=2, batch_first=True) # 1 denoting blank
        
        self.out_seq_len = out_seq_len
        
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        '''
        :input x: Input with shape [batch_size x in_seq_len x in_dim]
        '''
        # NOTE that the index 0 refers to blank. 
        pred_output_position_inclu_blank, _ = self.pred_output_position_inclu_blank(x)

        prob_pred_output_position_inclu_blank = self.softmax(pred_output_position_inclu_blank) # batch_size x in_seq_len x out_seq_len+1
        prob_pred_output_position = prob_pred_output_position_inclu_blank[:, :, 1:] # batch_size x in_seq_len x out_seq_len
        prob_pred_output_position = prob_pred_output_position.transpose(1,2) # batch_size x out_seq_len x in_seq_len
        pseudo_aligned_out = torch.bmm(prob_pred_output_position, x) # batch_size x out_seq_len x in_dim
        
        # pseudo_aligned_out is regarded as the aligned A (w.r.t B)
        return pseudo_aligned_out

class AlignSubNet(nn.Module):
    def __init__(self, args, mode):
        """
        mode: the way of aligning
            avg_pool, ctc, conv1d
        """
        super(AlignSubNet, self).__init__()
        assert mode in ['avg_pool', 'ctc', 'conv1d']

        in_dim_t, in_dim_a, in_dim_v = 768, 768, 768
        seq_len_t, seq_len_a, seq_len_v = args.max_text_length, args.audio_token_len, args.video_token_len
        self.dst_len = args.max_text_length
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
        # already aligned
        if text_x.size(1) == audio_x.size(1) == video_x.size(1):
            return text_x, audio_x, video_x
        return self.ALIGN_WAY[self.mode](text_x, audio_x, video_x)

class PMDF(nn.Module):
    def __init__(self, args):
        super(PMDF, self).__init__()
        self.args = args

        if self.args.need_aligned:
            self.alignNet = AlignSubNet(args, args.aligned_method)

        text_feat_dim, audio_feat_dim, video_feat_dim = 768, 768, 768
        
        self.W_hv = nn.Linear(video_feat_dim + text_feat_dim, text_feat_dim)
        self.W_ha = nn.Linear(audio_feat_dim + text_feat_dim, text_feat_dim)

        self.W_v = nn.Linear(video_feat_dim, text_feat_dim)
        self.W_a = nn.Linear(audio_feat_dim, text_feat_dim)

        self.beta_shift = args.beta_shift

        self.LayerNorm = nn.LayerNorm(768)
        self.dropout = nn.Dropout(args.dropout_prob)

    def forward(self, text_embedding, visual, acoustic):
        eps = 1e-6

        if self.args.need_aligned:
            text_embedding, acoustic, visual  = self.alignNet(text_embedding, acoustic, visual)
        
        weight_v = F.relu(self.W_hv(torch.cat((visual, text_embedding), dim=-1))) * 0.01
        weight_a = F.relu(self.W_ha(torch.cat((acoustic, text_embedding), dim=-1)))

        h_m = weight_v * self.W_v(visual) + weight_a * self.W_a(acoustic)

        em_norm = text_embedding.norm(2, dim=-1)
        hm_norm = h_m.norm(2, dim=-1)

        hm_norm_ones = torch.ones(hm_norm.shape, requires_grad=True).to(self.args.device)
        hm_norm = torch.where(hm_norm == 0, hm_norm_ones, hm_norm)

        thresh_hold = (em_norm / (hm_norm + eps)) * self.beta_shift

        ones = torch.ones(thresh_hold.shape, requires_grad=True).to(self.args.device)

        alpha = torch.min(thresh_hold, ones)
        alpha = alpha.unsqueeze(dim=-1)

        acoustic_vis_embedding = alpha * h_m

        embedding_output = self.dropout(
            self.LayerNorm(acoustic_vis_embedding + text_embedding)
        )

        return embedding_output
    

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        
        # ---------- Text Encoder ----------
        self.lm_model = BertModel.from_pretrained(args.lm_model_name)
        self.embeddings = self.lm_model.get_input_embeddings()
        hidden_size = self.embeddings.embedding_dim  # e.g., 768

        # ---------- Video Encoder ----------
        v_config = XCLIPVisionConfig.from_pretrained(args.video_encoder_name)
        self.video_encoder = XCLIPVisionModel(v_config)
        print(f'Initializing video encoder with {args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt...')
        state_dict_v = torch.load(
            f'{args.pretrained_video_encoder_path}/epoch_{args.pretrained_video_encoder}.pt',
            map_location="cpu"
        )
        missing_v, unexpected_v = self.video_encoder.load_state_dict(state_dict_v, strict=False)
        print("[Video Encoder] Missing keys:", missing_v)
        print("[Video Encoder] Unexpected keys:", unexpected_v)
        self.video_proj = nn.Linear(self.video_encoder.config.hidden_size, hidden_size)

        # ---------- Audio Encoder ----------
        a_config = ASTConfig.from_pretrained(args.audio_encoder_name)
        self.audio_encoder = ASTModel(a_config)
        print(f'Initializing audio encoder with {args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt...')
        state_dict_a = torch.load(
            f'{args.pretrained_audio_encoder_path}/epoch_{args.pretrained_audio_encoder}.pt',
            map_location="cpu"
        )
        missing_a, unexpected_a = self.audio_encoder.load_state_dict(state_dict_a, strict=False)
        print("[Audio Encoder] Missing keys:", missing_a)
        print("[Audio Encoder] Unexpected keys:", unexpected_a)
        self.audio_proj = nn.Linear(self.audio_encoder.config.hidden_size, hidden_size)

        # ---------- Fusion (PMDF) ----------
        self.pmdf = PMDF(args)

        # ---------- Classifier ----------
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, args.num_labels)

    def embed_input(self, input_ids, video, audio):
        # ---- text ----
        text_embeds = self.embeddings(input_ids)  # [bs, seq, hidden]

        # ---- video ----
        bs, f, c, h, w = video.shape
        video = video.view(-1, c, h, w)  # [bs*f, c, h, w]
        video_outputs = self.video_encoder(video).last_hidden_state  # [bs*f, seq_v, dim_v]
        video_embeds = video_outputs.mean(dim=1).view(bs, f, -1)     # [bs, f, dim_v]
        video_embeds = video_embeds.mean(dim=1, keepdim=True)        # [bs, 1, dim_v]
        video_embeds = self.video_proj(video_embeds)                 # [bs, 1, hidden]

        # ---- audio ----
        audio_outputs = self.audio_encoder(audio).last_hidden_state  # [bs, seq_a, dim_a]
        audio_embeds = audio_outputs.mean(dim=1, keepdim=True)       # [bs, 1, dim_a]
        audio_embeds = self.audio_proj(audio_embeds)                 # [bs, 1, hidden]

        # ---- fusion ----
        fusion_embeds = self.pmdf(text_embeds, video_embeds, audio_embeds)  # [bs, seq, hidden]
        return fusion_embeds
  
    def forward(self, input_ids, attention_mask, video, audio):
        inputs_embeds = self.embed_input(input_ids, video, audio)
        output = self.lm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)

        # CLS pooling
        last_hidden = output.last_hidden_state  # [bs, seq, hidden]
        pooled_output = last_hidden[:, 0]       # [CLS] token

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits




class AVTDataset(torch.utils.data.Dataset):
    def __init__(self, args, mode='train'):
        tokenizer = BertTokenizer.from_pretrained(args.lm_model_name, do_lower_case=True)

        if mode == 'train':
            pkl_path = os.path.join(args.dataset_dir, f'few_shot/{args.train_version}.pkl')
        elif mode == 'val':
            pkl_path = os.path.join(args.dataset_dir, f'val/{args.train_version}.pkl')
        else:
            pkl_path = os.path.join(args.dataset_dir, f'{mode}.pkl')
        
        # 加载 .pkl 文件
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        data = list(data.values())
        print(f"加载到 {len(data)} 个原始样本（{mode} 集）")

        lines, video, audio, labels = [], [], [], []
        for idx, d in enumerate(tqdm(data, desc=f'Processing {mode} data')):
            # 容错：跳过长度不足的样本
            if len(d) < 4:
                print(f"警告：跳过索引 {idx} 的样本（长度={len(d)}）")
                continue
            # 根据 .pkl 实际格式调整索引（关键！这里假设是 (text, audio, video, label)）
            lines.append(d[0])
            audio.append(d[1])
            video.append(d[2])
            labels.append(d[3])
        
        # 检查有效样本数
        if len(lines) == 0:
            raise ValueError(f"没有加载到有效 {mode} 样本！请检查 .pkl 文件格式（期望 4 元组）")
        print(f"有效样本数：{len(lines)}")

        # 标签转换为 ID
        label_ids = [args.label_list.index(label) for label in labels]

        self.video = video
        self.audio = audio
        self.label_ids = torch.tensor(label_ids)
        self.input_ids, self.attention_mask = [], []

        # 文本编码
        tokens = [tokenizer.tokenize(line) for line in lines]
        max_length = args.max_text_length
        for i, t in enumerate(tokens):
            input_ids = tokenizer.convert_tokens_to_ids(t)
            attention_mask = [1] * len(t)

            # 填充/截断到 max_length
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                attention_mask = attention_mask[:max_length]
            else:
                padding = [0] * (max_length - len(input_ids))
                input_ids += padding
                attention_mask += padding

            assert len(input_ids) == max_length
            assert len(attention_mask) == max_length

            self.input_ids.append(torch.tensor(input_ids))
            self.attention_mask.append(torch.tensor(attention_mask))
        
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'label_id': self.label_ids[idx],
            'video': self.video[idx],
            'audio': self.audio[idx]
        }

  
def evaluation(model, dataloader, args):
    model.eval()
    total_logits = torch.empty((0, args.num_labels)).to(args.device)
    total_labels = torch.empty(0,dtype=torch.long).to(args.device)
    
    for batch in tqdm(dataloader, desc='Evaluation'):
        
        with torch.set_grad_enabled(False):
            
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, attention_mask, label_ids, video, audio = batch
            logits = model(input_ids, attention_mask, video, audio)


            total_logits = torch.cat((total_logits, logits))
            total_labels = torch.cat((total_labels, label_ids))
    
    total_probs = F.softmax(total_logits.detach(), dim=1)
    total_maxprobs, total_preds = total_probs.max(dim = 1)
    
    y_true = total_labels.cpu().numpy()
    y_pred = total_preds.cpu().numpy()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    precision = precision_score(y_true, y_pred, average='macro')
    
    outputs = {
        'y_true': y_true,
        'y_pred': y_pred,
        'acc': acc,
        'f1': f1,
        'recall': recall,
        'precision': precision
    }
    
    return outputs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="random seed for initialization")

    parser.add_argument("--log_path", type=str, default='logs')
    parser.add_argument("--logger_name", type=str, default='PMDF-BERT')


    parser.add_argument("--data_dir", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/processed_dataset')
    parser.add_argument("--dataset", type=str, default='urfunny')

    
    parser.add_argument("--result_dir", type=str, default='result')

    parser.add_argument("--train_setting", type=str, default='few_shot', choices=['few_shot', 'full'],help='which training set should be used(few_shot or full)')
    parser.add_argument("--train_version", type=int, default=1111, help='which version of train file should be used(annoted with random seed)')


    #about pretrained model
    parser.add_argument("--lm_model_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/bert-base-uncased')
    parser.add_argument("--video_encoder_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/xclip-base-patch32')
    parser.add_argument("--audio_encoder_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/ast-finetuned-speech-commands-v2')
    parser.add_argument("--pretrained_video_encoder_path", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/pretrained_model/video')
    parser.add_argument("--pretrained_video_encoder", type=int, default=8)
    parser.add_argument("--pretrained_audio_encoder_path", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/pretrained_model/audio')
    parser.add_argument("--pretrained_audio_encoder", type=str, default=7)

    #audio and video
    parser.add_argument("--video_token_len", type=int, default=8)
    parser.add_argument("--audio_token_len", type=int, default=1)

    #about align net and pmdf
    parser.add_argument("--need_aligned", type=bool, default=True)
    parser.add_argument("--aligned_method", type=str, default='ctc')
    parser.add_argument("--beta_shift", type=float, default=0.05)
    parser.add_argument("--dropout_prob", type=float, default=0.5)


    #about trainging
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--wait_patience", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval_monitor", type=str, default='acc')
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    
    args = parser.parse_args()
    args.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    args.dataset_dir = os.path.join(args.data_dir, args.dataset)

    config = configs[args.dataset]
    args.label_list = config['label_list']
    args.label_map = config['label_map']
    args.template = config['template_t']
    args.max_text_length = config['max_text_length']

    args.num_labels = len(args.label_list)

    set_seed(args.seed)
    logger = set_logger(args)

    model = Model(args)
    model = model.to(args.device)

    train_set = AVTDataset(args, 'train')
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
    val_set = AVTDataset(args, 'val')
    val_loader = DataLoader(val_set, args.batch_size, shuffle=True)
    test_set = AVTDataset(args, 'test')
    test_loader = DataLoader(test_set, args.batch_size, shuffle=True)

    for p in model.video_encoder.parameters():
        p.requires_grad = False
    for p in model.audio_encoder.parameters():
        p.requires_grad = False

    def get_params_for_decay(named_params: list, lr: float):
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            returns = [
                {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay, 'lr': lr},
                {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr}
            ]
            return returns
        
    params = []
    params.extend(get_params_for_decay(model.lm_model.named_parameters(), lr=args.lr))
    params.extend(get_params_for_decay(model.pmdf.named_parameters(), lr=args.lr))
    params.extend(get_params_for_decay(model.dropout.named_parameters(), lr=args.lr))
    params.extend(get_params_for_decay(model.classifier.named_parameters(), lr=args.lr))
    params.extend(get_params_for_decay(model.video_encoder.named_parameters(), lr=0))
    params.extend(get_params_for_decay(model.audio_encoder.named_parameters(), lr=0))

    ### initializing stuff about training
    optimizer = AdamW(params)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0.03, len(train_loader)* args.num_train_epochs)
    criterion = nn.CrossEntropyLoss()

    early_stopping = EarlyStopping(args.wait_patience, args.logger_name, args.eval_monitor)

    for epoch in trange(args.num_train_epochs, desc='epoches'):
        model.train()
        loss_record = AverageMeter()
        for step, batch in enumerate(tqdm(train_loader, desc='Iteration')):
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, attention_mask, label_ids, video , audio= batch
            logits = model(input_ids, attention_mask, video, audio)

            loss = criterion(logits, label_ids)
            loss_record.update(loss.item(), label_ids.shape[0])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        #validation
        outputs = evaluation(model, val_loader, args)
        val_score = outputs['acc']
        val_results = {
            'train_loss': round(loss_record.avg, 4),
            'eval_score': round(val_score, 4),
            'best_val_score': round(early_stopping.best_score, 4)
        }

        logger.info("******** Epoch: %s: Eval results *********", str(epoch+1))
        for key in val_results.keys():
            logger.info("   %s = %s", key, str(val_results[key]))
        if epoch == 0:
            continue
        early_stopping(val_score, model)

        if early_stopping.early_stop:
            logger.info(f'EarlyStopping at epoch {epoch + 1}')
            break

    best_val_score = early_stopping.best_score
    model = early_stopping.best_model

    outputs = evaluation(model, test_loader, args)
    logger.info("****** TEST results *******")
    for key in outputs.keys():
        if key in ['y_true', 'y_pred']:
            continue
        logger.info('metric:{}, value:{}'.format(key, outputs[key]))
    
    outputs['logger name'] = logger.name

    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)
    result_name = f'{args.dataset}_{args.wait_patience}.csv'
    save_result(os.path.join(args.result_dir, result_name),outputs)

