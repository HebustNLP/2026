# import numpy as np
# import torch
# import os,sys
# import torch.nn.functional as F
# import pickle
# import csv
# import argparse

# from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
# from torch import nn
# from tqdm import tqdm, trange
# from transformers import XCLIPProcessor, XCLIPModel
# from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
# from transformers import AdamW, get_linear_schedule_with_warmup
# sys.path.append("..")
# os.chdir(sys.path[0])
# from utils import *
# from config import configs
# from model.clip.clip import tokenize
# from model.audioclip import AudioCLIP





# class ATDataset(torch.utils.data.Dataset):
#     def __init__(self, args, mode='train'):
#         if mode == 'train':
#             with open(os.path.join(args.dataset_dir, f'{args.train_setting}/{args.train_version}.pkl'), 'rb') as f:
#                 data = pickle.load(f)
#         elif mode == 'val':
#             with open(os.path.join(args.dataset_dir, f'val/{args.train_version}.pkl'), 'rb') as f:
#                 data = pickle.load(f)
#         else:
#             with open(os.path.join(args.dataset_dir, f'{mode}.pkl'), 'rb') as f:
#                 data = pickle.load(f)
#         data = list(data.values())
#         lines, audio, labels = [], [], []
#         for d in tqdm(data, desc='Loading data'):
#             lines.append(d[0])
#             audio.append(d[1])
#             labels.append(d[2])
#         label_ids = [args.label_list.index(label) for label in labels]

#         self.audio = audio
#         self.label_ids = torch.tensor(label_ids)
#         self.input_ids = []

        
#         for line in lines:
#             templates = [f'{x}.{line}' for x in args.label_list]
#             self.input_ids.append(tokenize(templates, truncate=True))

        
#     def __len__(self):
#         return len(self.input_ids)
#     def __getitem__(self, idx):
#         return {
#             'input_ids': self.input_ids[idx],
#             'label_id': self.label_ids[idx],
#             'audio': self.audio[idx]
#         }
    
  
# def evaluation(model, dataloader, args):
#     model.eval()
#     total_logits = torch.empty((0, args.num_labels)).to(args.device)
#     total_labels = torch.empty(0,dtype=torch.long).to(args.device)
    
#     for batch in tqdm(dataloader, desc='Evaluation'):
        
#         with torch.set_grad_enabled(False):
            
#             batch = tuple(t.to(args.device) for t in batch.values())
#             input_ids, label_ids, audio = batch
#             logits = model(audio=audio, text=input_ids)


#             total_logits = torch.cat((total_logits, logits))
#             total_labels = torch.cat((total_labels, label_ids))
    
#     total_probs = F.softmax(total_logits.detach(), dim=1)
#     total_maxprobs, total_preds = total_probs.max(dim = 1)
    
#     y_true = total_labels.cpu().numpy()
#     y_pred = total_preds.cpu().numpy()
#     acc = accuracy_score(y_true, y_pred)
#     f1 = f1_score(y_true, y_pred, average='macro')
#     recall = recall_score(y_true, y_pred, average='macro')
#     precision = precision_score(y_true, y_pred, average='macro')
    
#     outputs = {
#         'y_true': y_true,
#         'y_pred': y_pred,
#         'acc': acc,
#         'f1': f1,
#         'recall': recall,
#         'precision': precision
#     }
    
#     return outputs

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--seed", type=int, default=0, help="random seed for initialization")

#     parser.add_argument("--log_path", type=str, default='logs')
#     parser.add_argument("--logger_name", type=str, default='AudioCLIP')


#     parser.add_argument("--data_dir", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/processed_dataset')
#     parser.add_argument("--dataset", type=str, default='urfunny')

    
#     parser.add_argument("--result_dir", type=str, default='result')

#     parser.add_argument("--train_setting", type=str, default='few_shot', choices=['few_shot', 'full'],help='which training set should be used(few_shot or full)')
#     parser.add_argument("--train_version", type=int, default=1111, help='which version of train file should be used(annoted with random seed)')


#     #about pretrained model
#     parser.add_argument("--model_name", type=str, default='pretrained_model/AudioCLIP-Full-Training.pt')


#     #about trainging
#     parser.add_argument("--num_train_epochs", type=int, default=100)
#     parser.add_argument("--wait_patience", type=int, default=20)
#     parser.add_argument("--batch_size", type=int, default=16)
#     parser.add_argument("--lr", type=float, default=2e-5)
#     parser.add_argument("--eval_monitor", type=str, default='acc')
#     parser.add_argument("--weight_decay", type=float, default=0.0005)
    
#     args = parser.parse_args()
#     args.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
#     args.dataset_dir = os.path.join(args.data_dir, args.dataset)

#     config = configs[args.dataset]
#     args.label_list = config['label_list']
#     args.label_map = config['label_map']
#     args.template = config['template_t']

#     args.num_labels = len(args.label_list)

#     set_seed(args.seed)
#     logger = set_logger(args)

#     model = AudioCLIP(pretrained='pretrained_model/AudioCLIP-Full-Training.pt')
#     model = model.to(args.device)

#     train_set = ATDataset(args, 'train')
#     train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
#     val_set = ATDataset(args, 'val')
#     val_loader = DataLoader(val_set, args.batch_size, shuffle=True)
#     test_set = ATDataset(args, 'test')
#     test_loader = DataLoader(test_set, args.batch_size, shuffle=True)

#     def get_params_for_decay(named_params: list, lr: float):
#             no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
#             returns = [
#                 {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay, 'lr': lr},
#                 {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr}
#             ]
#             return returns
#     params = []
#     params.extend(get_params_for_decay(model.named_parameters(), lr=args.lr))

#     ### initializing stuff about training
#     optimizer = AdamW(params)
#     scheduler = get_linear_schedule_with_warmup(optimizer, 0.03, len(train_loader)* args.num_train_epochs)
#     criterion = nn.CrossEntropyLoss()

#     early_stopping = EarlyStopping(args.wait_patience, args.logger_name, args.eval_monitor)

#     for epoch in trange(args.num_train_epochs, desc='epoches'):
#         model.train()
#         loss_record = AverageMeter()
#         for step, batch in enumerate(tqdm(train_loader, desc='Iteration')):
#             batch = tuple(t.to(args.device) for t in batch.values())
#             input_ids, label_ids, audio = batch
#             logits = model(audio=audio, text=input_ids)

#             loss = criterion(logits, label_ids)
#             loss_record.update(loss.item(), label_ids.shape[0])

#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             scheduler.step()
#         #validation
#         outputs = evaluation(model, val_loader, args)
#         val_score = outputs['acc']
#         val_results = {
#             'train_loss': round(loss_record.avg, 4),
#             'eval_score': round(val_score, 4),
#             'best_val_score': round(early_stopping.best_score, 4)
#         }

#         logger.info("******** Epoch: %s: Eval results *********", str(epoch+1))
#         for key in val_results.keys():
#             logger.info("   %s = %s", key, str(val_results[key]))
#         if epoch == 0:
#             continue
#         early_stopping(val_score, model)

#         if early_stopping.early_stop:
#             logger.info(f'EarlyStopping at epoch {epoch + 1}')
#             break

#     best_val_score = early_stopping.best_score
#     model = early_stopping.best_model

#     outputs = evaluation(model, test_loader, args)
#     logger.info("****** TEST results *******")
#     for key in outputs.keys():
#         if key in ['y_true', 'y_pred']:
#             continue
#         logger.info('metric:{}, value:{}'.format(key, outputs[key]))
    
#     outputs['logger name'] = logger.name

#     if not os.path.exists(args.result_dir):
#         os.makedirs(args.result_dir)
#     result_name = f'{args.dataset}_{args.wait_patience}.csv'
#     save_result(os.path.join(args.result_dir, result_name),outputs)

#mintrec版本的AudioCLIP代码，修复了导入路径和前向传播维度问题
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
import argparse

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from tqdm import tqdm, trange
# 修复DataLoader导入
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import AdamW, get_linear_schedule_with_warmup
sys.path.append("../")
os.chdir(sys.path[0])
from utils import *
from config import configs

# 修复AudioCLIP导入路径，并手动处理权重加载
sys.path.append("/home/zhangxiaohan/Prompt/backup/baseline/audioclip")
from model.audioclip import AudioCLIP as _AudioCLIP
from model.clip.clip import tokenize

# 全局设置：关闭torch.load警告
torch.serialization.add_safe_globals([torch.Tensor, nn.Module, dict, list])
os.environ["TORCH_WARN_ONLY"] = "1"

# 重写AudioCLIP类，避免默认路径加载
class AudioCLIP(nn.Module):
    def __init__(self, pretrained_path=None):
        super(AudioCLIP, self).__init__()
        # 初始化原始AudioCLIP，但跳过默认权重加载
        self.base_model = _AudioCLIP(pretrained=False)
        
        # 加载指定的预训练权重
        if pretrained_path and os.path.exists(pretrained_path):
            state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            self.base_model.load_state_dict(state_dict, strict=False)
        else:
            raise FileNotFoundError(f"AudioCLIP预训练文件不存在：{pretrained_path}")

    def forward(self, audio, text_templates):
        """
        重新设计前向传播，确保维度匹配：
        - audio: [batch_size, 128, 128]
        - text_templates: [batch_size, num_labels, 77]
        返回：相似度得分 [batch_size, num_labels]
        """
        batch_size = audio.shape[0]
        num_labels = text_templates.shape[1]
        
        # 1. 编码音频特征 [batch_size, 768]
        audio_features = self.base_model.encode_audio(audio)
        audio_features = F.normalize(audio_features, dim=-1)
        
        # 2. 编码文本特征：逐个处理每个样本的文本模板
        text_features_list = []
        for i in range(batch_size):
            # 单个样本的文本模板 [num_labels, 77]
            text = text_templates[i]
            # 编码文本 [num_labels, 768]
            text_feat = self.base_model.encode_text(text.unsqueeze(0))[0]  # 增加batch维度
            text_feat = F.normalize(text_feat, dim=-1)
            text_features_list.append(text_feat)
        
        # 3. 堆叠文本特征 [batch_size, num_labels, 768]
        text_features = torch.stack(text_features_list, dim=0)
        
        # 4. 计算音频-文本相似度 [batch_size, num_labels]
        audio_features = audio_features.unsqueeze(2)  # [batch_size, 768, 1]
        similarity = torch.bmm(text_features, audio_features).squeeze(2)  # [batch_size, num_labels]
        
        return similarity

class AVTDataset(torch.utils.data.Dataset):
    def __init__(self, args, mode='train'):
        # 加载PKL文件（适配mintrec的4元素元组：text,audio,video,label）
        if mode == 'train':
            pkl_path = os.path.join(args.dataset_dir, f'{args.train_setting}/{args.train_version}.pkl')
        elif mode == 'val':
            pkl_path = os.path.join(args.dataset_dir, f'val/{args.train_version}.pkl')
        else:
            pkl_path = os.path.join(args.dataset_dir, f'{mode}.pkl')
        
        # 检查PKL文件是否存在
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(f"PKL文件不存在：{pkl_path}")
        
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        data = list(data.values())
        lines, audio, labels = [], [], []
        
        # 加载数据：读取音频特征（d[1]）和标签（d[3]），适配mintrec的PKL结构
        for d in tqdm(data, desc='Loading data'):
            lines.append(d[0])       # 文本
            audio.append(d[1])       # 音频特征
            labels.append(d[3])      # 标签（mintrec的标签在索引3）
        
        # 标签转ID（增加容错）
        label_ids = []
        for label in labels:
            label_str = str(label).strip()
            if label_str not in args.label_list:
                raise ValueError(f"标签'{label_str}'不在label_list中：{args.label_list}")
            label_ids.append(args.label_list.index(label_str))
        
        # 统一音频数据类型和形状
        self.audio = []
        for a in audio:
            if not isinstance(a, torch.Tensor):
                a = torch.tensor(a)
            # 确保音频形状是 [128, 128]
            if a.shape != (128, 128):
                if a.dim() == 1:
                    a = a.view(128, 128)
                elif a.dim() == 3:
                    a = a.squeeze(0)
            self.audio.append(a)
        
        self.label_ids = torch.tensor(label_ids)
        self.input_ids = []
        
        # 使用AudioCLIP的tokenize处理文本模板
        for line in lines:
            # 构建标签+文本的模板
            templates = [f'{x}.{line}' for x in args.label_list]
            # tokenize返回：[num_labels, 77]
            tokenized = tokenize(templates, truncate=True)
            self.input_ids.append(tokenized)
        
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],  # [num_labels, 77]
            'label_id': self.label_ids[idx],
            'audio': self.audio[idx]           # [128, 128]
        }

# 定义Model封装类（简化，直接调用AudioCLIP的相似度计算）
class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        # 初始化自定义的AudioCLIP模型
        self.audioclip = AudioCLIP(pretrained_path=args.model_name)
        self.num_labels = args.num_labels
        self.device = args.device

    def forward(self, audio, input_ids):
        """
        直接返回相似度得分（替代原有的embedding计算）
        - audio: [batch_size, 128, 128]
        - input_ids: [batch_size, num_labels, 77]
        """
        # 直接调用AudioCLIP计算相似度
        logits = self.audioclip(audio=audio, text_templates=input_ids)
        return logits

def evaluation(model, dataloader, args):
    model.eval()
    total_logits = torch.empty((0, args.num_labels)).to(args.device)
    total_labels = torch.empty(0, dtype=torch.long).to(args.device)
    
    for batch in tqdm(dataloader, desc='Evaluation'):
        with torch.set_grad_enabled(False):
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, label_ids, audio = batch
            logits = model(audio=audio, input_ids=input_ids)

            total_logits = torch.cat((total_logits, logits))
            total_labels = torch.cat((total_labels, label_ids))
    
    # 计算评估指标
    total_probs = F.softmax(total_logits.detach(), dim=1)
    total_maxprobs, total_preds = total_probs.max(dim=1)
    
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
    parser.add_argument("--logger_name", type=str, default='AudioCLIP')

    # 数据路径配置
    parser.add_argument("--data_dir", type=str, 
                        default='/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/processed_dataset')
    parser.add_argument("--dataset", type=str, default='mintrec')  # 默认使用mintrec数据集
    parser.add_argument("--result_dir", type=str, default='result')
    parser.add_argument("--train_setting", type=str, default='few_shot', 
                        choices=['few_shot', 'full'],help='which training set should be used')
    parser.add_argument("--train_version", type=int, default=1111, 
                        help='which version of train file should be used')

    # AudioCLIP预训练模型路径（核心修改）
    parser.add_argument("--model_name", type=str, 
                        default='/home/zhangxiaohan/Prompt/backup/baseline/audioclip/pretrained_model/AudioCLIP-Full-Training.pt')

    # 训练参数
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--wait_patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)  # 进一步降低batch_size
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval_monitor", type=str, default='acc')
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    
    args = parser.parse_args()
    
    # 设备配置
    args.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    args.dataset_dir = os.path.join(args.data_dir, args.dataset)

    # 加载数据集配置（label_list等）
    config = configs[args.dataset]
    args.label_list = config['label_list']
    args.label_map = config['label_map']
    args.template = config['template_t']
    args.num_labels = len(args.label_list)

    # 检查模型文件是否存在
    if not os.path.exists(args.model_name):
        raise FileNotFoundError(f"AudioCLIP预训练文件不存在：{args.model_name}")

    # 设置随机种子
    set_seed(args.seed)
    logger = set_logger(args)

    # 初始化AudioCLIP模型
    model = Model(args)
    model = model.to(args.device)

    # 加载数据集
    train_set = AVTDataset(args, 'train')
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
    val_set = AVTDataset(args, 'val')
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False)  # 验证集不shuffle
    test_set = AVTDataset(args, 'test')
    test_loader = DataLoader(test_set, args.batch_size, shuffle=False)

    # 优化器配置
    def get_params_for_decay(named_params: list, lr: float):
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        returns = [
            {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 
             'weight_decay': args.weight_decay, 'lr': lr},
            {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 
             'weight_decay': 0.0, 'lr': lr}
        ]
        return returns

    # 获取AudioCLIP的参数
    params = []
    params.extend(get_params_for_decay(model.audioclip.named_parameters(), lr=args.lr))

    # 初始化优化器和学习率调度器
    optimizer = AdamW(params)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=0.03 * len(train_loader) * args.num_train_epochs,
        num_training_steps=len(train_loader) * args.num_train_epochs
    )
    criterion = nn.CrossEntropyLoss()

    # 早停机制
    early_stopping = EarlyStopping(args.wait_patience, args.logger_name, args.eval_monitor)

    # 训练循环
    for epoch in trange(args.num_train_epochs, desc='epoches'):
        model.train()
        loss_record = AverageMeter()
        
        for step, batch in enumerate(tqdm(train_loader, desc='Iteration')):
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, label_ids, audio = batch
            
            # 前向传播（直接返回相似度得分）
            logits = model(audio=audio, input_ids=input_ids)
            loss = criterion(logits, label_ids)
            loss_record.update(loss.item(), label_ids.shape[0])

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        
        # 验证集评估
        outputs = evaluation(model, val_loader, args)
        val_score = outputs['acc']
        val_results = {
            'train_loss': round(loss_record.avg, 4),
            'eval_score': round(val_score, 4),
            'best_val_score': round(early_stopping.best_score, 4)
        }

        # 日志记录
        logger.info("******** Epoch: %s: Eval results *********", str(epoch+1))
        for key in val_results.keys():
            logger.info("   %s = %s", key, str(val_results[key]))
        
        # 早停判断（跳过第一个epoch）
        if epoch == 0:
            continue
        early_stopping(val_score, model)
        if early_stopping.early_stop:
            logger.info(f'EarlyStopping at epoch {epoch + 1}')
            break

    # 加载最优模型评估测试集
    best_val_score = early_stopping.best_score
    model = early_stopping.best_model

    # 测试集评估
    outputs = evaluation(model, test_loader, args)
    logger.info("****** TEST results *******")
    for key in outputs.keys():
        if key in ['y_true', 'y_pred']:
            continue
        logger.info('metric:{}, value:{}'.format(key, outputs[key]))
    
    # 保存结果
    outputs['logger name'] = logger.name
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)
    result_name = f'{args.dataset}_{args.wait_patience}_AudioCLIP.csv'
    save_result(os.path.join(args.result_dir, result_name), outputs)