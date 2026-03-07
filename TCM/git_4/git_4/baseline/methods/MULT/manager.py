# MIntRec
import torch
import torch.nn.functional as F
import logging
from torch import nn
from utils.functions import restore_model, save_model, EarlyStopping
from tqdm import trange, tqdm
from data.utils import get_dataloader
from utils.metrics import AverageMeter, Metrics
from transformers import AdamW, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from .model import MULT_Model
from .loss import NT_Xent

__all__ = ['MULT_manager']

class MULT_manager:

    def __init__(self, args, data):
             
        self.logger = logging.getLogger(args.logger_name)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        args.device = self.device
        self.model = MULT_Model(args)
        self.model.to(self.device)
        self.optimizer, self.scheduler = self._set_optimizer(args, self.model)

        mm_dataloader = get_dataloader(args, data.mm_data)
        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            mm_dataloader['train'], mm_dataloader['dev'], mm_dataloader['test']
            
        self.args = args
        self.criterion = nn.CrossEntropyLoss()
        self.metrics = Metrics(args)
        
        if args.train:
            self.best_eval_score = 0
        else:
            self.model = restore_model(self.model, args.model_output_path, self.device)
            
    def _set_optimizer(self, args, model):
        
        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        ]
        
        optimizer = AdamW(optimizer_grouped_parameters, lr = args.lr, correct_bias=False)
        
        num_train_optimization_steps = int(args.num_train_examples / args.train_batch_size) * args.num_train_epochs
        num_warmup_steps= int(args.num_train_examples * args.num_train_epochs * args.warmup_proportion / args.train_batch_size)
        
        scheduler = get_linear_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=num_warmup_steps,
                                                    num_training_steps=num_train_optimization_steps)
        
        return optimizer, scheduler

    def _train(self, args): 
        
        early_stopping = EarlyStopping(args)
        
        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            self.model.train()
            loss_record = AverageMeter()
            cls_loss_record = AverageMeter()
            
            for step, batch in enumerate(tqdm(self.train_dataloader, desc="Iteration")):

                text_feats = batch['text_feats'].to(self.device)
                cons_text_feats = batch['cons_text_feats'].to(self.device)
                condition_idx = batch['condition_idx'].to(self.device)
                video_feats = batch['video_feats'].to(self.device)
                audio_feats = batch['audio_feats'].to(self.device)
                label_ids = batch['label_ids'].to(self.device)
                

                with torch.set_grad_enabled(True):

                    logits, _, = self.model(text_feats, video_feats, audio_feats)
                    
                    cls_loss = self.criterion(logits, label_ids)
                    loss = cls_loss
                    self.optimizer.zero_grad()

                    
                    loss.backward()
                    loss_record.update(loss.item(), label_ids.size(0))
                    cls_loss_record.update(cls_loss.item(), label_ids.size(0))

                    if args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_([param for param in self.model.parameters() if param.requires_grad], args.grad_clip)

                    self.optimizer.step()
                    self.scheduler.step()
            
            outputs = self._get_outputs(args, self.eval_dataloader)
            eval_score = outputs[args.eval_monitor]

            eval_results = {
                'train_loss': round(loss_record.avg, 4),
                'cls_loss': round(cls_loss_record.avg, 4),
                'eval_score': round(eval_score, 4),
                'best_eval_score': round(early_stopping.best_score, 4),
            }

            self.logger.info("***** Epoch: %s: Eval results *****", str(epoch + 1))
            for key in eval_results.keys():
                self.logger.info("  %s = %s", key, str(eval_results[key]))
            
            early_stopping(eval_score, self.model)

            if early_stopping.early_stop:
                self.logger.info(f'EarlyStopping at epoch {epoch + 1}')
                break

        self.best_eval_score = early_stopping.best_score
        self.model = early_stopping.best_model  
        
        if args.save_model:
            self.logger.info('Trained models are saved in %s', args.model_output_path)
            save_model(self.model, args.model_output_path)   

    def _get_outputs(self, args, dataloader, show_results = False):

        self.model.eval()

        total_labels = torch.empty(0,dtype=torch.long).to(self.device)
        total_preds = torch.empty(0,dtype=torch.long).to(self.device)
        total_logits = torch.empty((0, args.num_labels)).to(self.device)
        total_features = torch.empty((0, args.feat_size)).to(self.device)
        
        for batch in tqdm(dataloader, desc="Iteration"):

            text_feats = batch['text_feats'].to(self.device)
            cons_text_feats = batch['cons_text_feats'].to(self.device)
            condition_idx = batch['condition_idx'].to(self.device)
            video_feats = batch['video_feats'].to(self.device)
            audio_feats = batch['audio_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)
                
            with torch.set_grad_enabled(False):
                
                logits, features = self.model(text_feats, video_feats, audio_feats)
                total_logits = torch.cat((total_logits, logits))
                total_labels = torch.cat((total_labels, label_ids))
                total_features = torch.cat((total_features, features))

        total_probs = F.softmax(total_logits.detach(), dim=1)
        total_maxprobs, total_preds = total_probs.max(dim = 1)

        y_logit = total_logits.cpu().numpy()
        y_pred = total_preds.cpu().numpy()
        y_true = total_labels.cpu().numpy()
        y_prob = total_maxprobs.cpu().numpy()
        y_feat = total_features.cpu().numpy()
        
        outputs = self.metrics(y_true, y_pred, show_results = show_results)
        
        def multi_2_binary(multi_label):
            if multi_label < 11:
                return 0
            else:
                return 1
        binary_y_true = [multi_2_binary(y) for y in y_true]
        binary_y_pred = [multi_2_binary(y) for y in y_pred]
        binary_outputs = self.metrics(binary_y_true, binary_y_pred, show_results = show_results)
        print(binary_outputs)

        outputs.update(
            {
                'y_prob': y_prob,
                'y_logit': y_logit,
                'y_true': y_true,
                'y_pred': y_pred,
                'y_feat': y_feat
            }
        )

        return outputs

    def _test(self, args):
        
        test_results = {}
        
        ind_outputs = self._get_outputs(args, self.test_dataloader, show_results = True)
        if args.train:
            ind_outputs['best_eval_score'] = round(self.best_eval_score, 4)
        
        test_results.update(ind_outputs)
        
        return test_results

#MELD
# import torch
# import os
# import sys
# import torch.nn as nn
# import torch.optim as optim
# from tqdm import tqdm
# from .model import MULTModel
# from easydict import EasyDict

# class MULT_manager:
#     def __init__(self, args, data):
#         self.args = args
#         self.data = data
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
#         # 强制设置特征维度和分类数（根据实际任务调整）
#         self.args.text_feat_dim = 76    # 文本特征实际维度
#         self.args.video_feat_dim = 1024 # 视频特征实际维度
#         self.args.audio_feat_dim = 768  # 音频特征实际维度
#         self.args.proj_dim = 120        # 投影后维度
#         self.args.num_heads = 5         # 注意力头数（120/5=24，整数兼容）
#         self.args.layers = 3            # 编码器层数
#         self.args.attn_dropout = 0.1
#         self.args.num_classes = 2       # 分类数（二分类）
#         self.args.label_min = 0         # 标签最小值（根据实际数据调整）
#         self.args.label_max = 1         # 标签最大值（根据实际数据调整）
#         self.args.lr = 1e-4
#         self.args.epochs = 10
        
#         # 初始化模型（确保参数正确传递）
#         self.model = MULTModel(self.args).to(self.device)
        
#         # 优化器和损失函数
#         self.optimizer = optim.AdamW(
#             self.model.parameters(), 
#             lr=self.args.lr,
#             weight_decay=1e-5
#         )
#         self.criterion = nn.CrossEntropyLoss() if self.args.num_classes > 1 else nn.MSELoss()
        
#         # 数据加载器读取
#         target_data = data.mm_data if hasattr(data, 'mm_data') else data
#         if 'train' in target_data:
#             self.train_dataloader = target_data['train']
#             print(f"✅ 从字典读取训练加载器：mm_data['train']")
#         else:
#             raise ValueError("未找到训练数据加载器！")
        
#         if 'dev' in target_data:
#             self.eval_dataloader = target_data['dev']
#             self.eval_type = 'dev'
#             print(f"✅ 从字典读取评估加载器：mm_data['dev']")
#         elif 'test' in target_data:
#             self.eval_dataloader = target_data['test']
#             self.eval_type = 'test'
#             print(f"✅ 从字典读取评估加载器：mm_data['test']")
#         else:
#             raise ValueError("未找到评估加载器！")
        
#         self.best_acc = 0.0  # 保留最佳准确率记录，但不保存模型

#     def _process_feat(self, feat, batch_size, target_dim):
#         """处理特征形状：补全batch维度+调整为3D"""
#         # 补全batch维度
#         if feat.ndim == 2:
#             # 若形状为(seq_len, dim)，扩展为(batch_size, seq_len, dim)
#             if feat.shape[1] == target_dim:
#                 seq_len = feat.shape[0]
#                 # 重复到batch_size（临时方案，实际需数据加载器输出正确batch）
#                 feat = feat.unsqueeze(0).repeat(batch_size, 1, 1)
#             # 若形状为(batch_size, dim)，扩展为(batch_size, 1, dim)
#             elif feat.shape[0] == batch_size:
#                 feat = feat.unsqueeze(1)
#         elif feat.ndim == 1:
#             # 一维特征：扩展为(batch_size, 1, target_dim)
#             if feat.shape[0] == target_dim:
#                 feat = feat.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1)
#             else:
#                 feat = feat.unsqueeze(1).unsqueeze(1).repeat(1, batch_size, 1).permute(1, 0, 2)
        
#         # 确保最后一维为target_dim
#         if feat.shape[-1] != target_dim:
#             raise ValueError(f"特征最后一维{feat.shape[-1]}≠目标维度{target_dim}")
        
#         return feat

#     def _safe_process_labels(self, labels, batch_size):
#         """安全处理标签：限制值域+调整形状"""
#         # 1. 处理0维标量
#         if labels.ndim == 0:
#             labels = labels.unsqueeze(0).repeat(batch_size)  # 扩展到batch_size
#         # 2. 处理1维/2维标签
#         elif labels.ndim == 2:
#             labels = labels.squeeze(1)  # (B,1)→(B,)
#         # 3. 调整到batch_size
#         if labels.shape[0] != batch_size:
#             if labels.shape[0] > batch_size:
#                 labels = labels[:batch_size]
#             else:
#                 labels = torch.cat([labels, labels[-1:].repeat(batch_size - labels.shape[0])], dim=0)
#         # 4. 限制标签值域（核心修复）
#         labels = torch.clamp(labels, self.args.label_min, self.args.label_max)
#         # 5. 确保为long类型
#         return labels.long()

#     def _train_epoch(self, args):
#         self.model.train()
#         total_loss = 0.0
#         progress_bar = tqdm(self.train_dataloader, desc=f"Training Epoch")
        
#         for batch in progress_bar:
#             try:
#                 # 读取批次数据并获取batch_size（以文本特征为准）
#                 text_feats = batch['text_feats'].to(self.device, dtype=torch.float32)
#                 video_feats = batch['video_feats'].to(self.device, dtype=torch.float32)
#                 audio_feats = batch['audio_feats'].to(self.device, dtype=torch.float32)
#                 labels = batch['label_ids'].to(self.device)
#                 batch_size = text_feats.shape[0]
                
#                 # 处理特征形状（修复视频/音频batch维度）
#                 text_feats = self._process_feat(text_feats, batch_size, self.args.text_feat_dim)
#                 video_feats = self._process_feat(video_feats, batch_size, self.args.video_feat_dim)
#                 audio_feats = self._process_feat(audio_feats, batch_size, self.args.audio_feat_dim)
                
#                 # 处理标签（限制值域+调整形状）
#                 labels = self._safe_process_labels(labels, batch_size)
                
#                 # 前向传播
#                 self.optimizer.zero_grad()
#                 logits, _ = self.model(text_feats, video_feats, audio_feats)
                
#                 # 确保logits和labels形状匹配
#                 logits = logits[:labels.shape[0]]
                
#                 # 计算损失（二分类）
#                 loss = self.criterion(logits, labels)
                
#                 # 反向传播（禁用CUDA异步，便于调试）
#                 with torch.cuda.device(self.device):
#                     loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
#                 self.optimizer.step()
                
#                 total_loss += loss.item()
#                 progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            
#             except Exception as e:
#                 print(f"\nError processing batch: {str(e)}")
#                 print(f"Text feats shape: {batch['text_feats'].shape}")
#                 print(f"Video feats shape: {batch['video_feats'].shape}")
#                 print(f"Audio feats shape: {batch['audio_feats'].shape}")
#                 print(f"Labels shape before processing: {batch['label_ids'].shape}")
#                 print(f"Labels values after processing: {labels.cpu().numpy()[:5]}")  # 打印标签值
#                 raise e
        
#         return total_loss / len(self.train_dataloader) if len(self.train_dataloader) > 0 else 0.0

#     def _eval(self, args):
#         self.model.eval()
#         total_correct = 0
#         total_samples = 0
#         progress_bar = tqdm(self.eval_dataloader, desc=f"Evaluating ({self.eval_type})")
        
#         with torch.no_grad():
#             for batch in progress_bar:
#                 try:
#                     text_feats = batch['text_feats'].to(self.device, dtype=torch.float32)
#                     video_feats = batch['video_feats'].to(self.device, dtype=torch.float32)
#                     audio_feats = batch['audio_feats'].to(self.device, dtype=torch.float32)
#                     labels = batch['label_ids'].to(self.device)
#                     batch_size = text_feats.shape[0]
                    
#                     # 处理特征和标签
#                     text_feats = self._process_feat(text_feats, batch_size, self.args.text_feat_dim)
#                     video_feats = self._process_feat(video_feats, batch_size, self.args.video_feat_dim)
#                     audio_feats = self._process_feat(audio_feats, batch_size, self.args.audio_feat_dim)
#                     labels = self._safe_process_labels(labels, batch_size)
                    
#                     # 前向传播
#                     logits, _ = self.model(text_feats, video_feats, audio_feats)
#                     logits = logits[:labels.shape[0]]
                    
#                     # 计算准确率
#                     preds = torch.argmax(logits, dim=1)
#                     preds = preds[:labels.shape[0]]
                    
#                     total_correct += (preds == labels).sum().item()
#                     total_samples += labels.numel()
                
#                 except Exception as e:
#                     print(f"\nError processing batch: {str(e)}")
#                     print(f"Labels shape before processing: {batch['label_ids'].shape}")
#                     raise e
        
#         return total_correct / total_samples if total_samples > 0 else 0.0

#     def _train(self, args):
#         # 打印训练开始信息（匹配用户输出）
#         for _ in range(6):
#             print("Training begins...")
        
#         # 启用CUDA同步（便于调试）
#         torch.backends.cudnn.deterministic = True
#         torch.backends.cudnn.benchmark = False
        
#         for epoch in range(self.args.epochs):
#             print(f"\n========== Epoch {epoch+1}/{self.args.epochs} ==========")
            
#             train_loss = self._train_epoch(args)
#             print(f"Training Loss: {train_loss:.4f}")
            
#             eval_acc = self._eval(args)
#             print(f"Evaluation Accuracy ({self.eval_type}): {eval_acc:.4f} (Best: {self.best_acc:.4f})")
            
#             if eval_acc > self.best_acc:
#                 self.best_acc = eval_acc
#                 print(f"New best accuracy achieved: {self.best_acc:.4f}")  # 仅打印最佳准确率，不保存模型
        
#         return {'best_acc': self.best_acc, 'eval_type': self.eval_type}