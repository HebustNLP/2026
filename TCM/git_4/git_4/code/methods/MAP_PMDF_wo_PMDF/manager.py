import torch
import torch.nn.functional as F
import logging
from torch import nn
from utils.functions import restore_model, save_model, EarlyStopping
from tqdm import trange, tqdm
from data.utils import get_dataloader
from utils.metrics import AverageMeter, Metrics
from transformers import AdamW, get_linear_schedule_with_warmup
from .model import MAP_PMDF_wo_PMDF  # 关键：修改为MAP_PMDF_wo_PMDF模型
from .loss import SupConLoss
import numpy as np

__all__ = ['MAP_PMDF_wo_PMDF_manager']  # 修改管理器名称

class MAP_PMDF_wo_PMDF_manager:  # 修改类名
    def __init__(self, args, data):
        self.logger = logging.getLogger(args.logger_name)
        
        # GPU ID处理：类型转换+可用性校验
        try:
            gpu_id = int(args.gpu_id)
        except (ValueError, TypeError):
            gpu_id = 0
            self.logger.warning(f"Invalid gpu_id '{args.gpu_id}', fallback to GPU 0")
        
        # GPU范围校验
        max_gpu_id = torch.cuda.device_count() - 1 if torch.cuda.is_available() else -1
        if torch.cuda.is_available():
            if gpu_id < 0 or gpu_id > max_gpu_id:
                self.logger.warning(f"GPU ID {gpu_id} is out of range (0~{max_gpu_id}), fallback to GPU 0")
                gpu_id = 0
        else:
            self.logger.warning("CUDA is not available, using CPU")
            gpu_id = -1
        
        # 设备初始化
        self.device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() and gpu_id >= 0 else 'cpu')
        args.device = self.device
        self.logger.info(f"Using device: {self.device}")
        
        # 初始化无PMDF的MAP模型
        self.model = MAP_PMDF_wo_PMDF(args)  # 关键：修改模型实例化
        self.logger.info(f"Successfully initialized MAP_PMDF_wo_PMDF model with text backbone: {getattr(args, 'text_backbone', 'bert-base-uncased')}")
        self.model.to(self.device)
        self.optimizer, self.scheduler = self._set_optimizer(args, self.model)

        # 数据加载器
        mm_dataloader = get_dataloader(args, data.mm_data)
        self.train_dataloader = mm_dataloader.get('train', None)
        self.eval_dataloader = mm_dataloader.get('dev', None)
        self.test_dataloader = mm_dataloader.get('test', None)
            
        self.args = args
        self.criterion = nn.CrossEntropyLoss()
        self.cons_criterion = SupConLoss(temperature=args.temperature if hasattr(args, 'temperature') else 0.07)
        self.metrics = Metrics(args)
        
        self.best_eval_score = 0
        if not args.train:
            self.model = restore_model(self.model, args.model_path, self.device)
            
    def _set_optimizer(self, args, model):
        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 
             'weight_decay': args.weight_decay if hasattr(args, 'weight_decay') else 0.01},
            {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 
             'weight_decay': 0.0}
        ]
        
        # 适配参数列表/整数格式
        lr = args.lr if hasattr(args, 'lr') else 2e-5
        if isinstance(lr, list):
            lr = lr[0] if len(lr) > 0 else 2e-5
        optimizer = AdamW(optimizer_grouped_parameters, lr=lr, correct_bias=False)
        
        # 调度器参数
        if hasattr(args, 'num_train_examples') and hasattr(args, 'train_batch_size') and hasattr(args, 'num_train_epochs'):
            num_train_optimization_steps = int(args.num_train_examples / args.train_batch_size) * args.num_train_epochs
            warmup_proportion = args.warmup_proportion if hasattr(args, 'warmup_proportion') else 0.1
            num_warmup_steps = int(args.num_train_examples * args.num_train_epochs * warmup_proportion / args.train_batch_size)
        else:
            num_train_optimization_steps = 10000
            num_warmup_steps = 1000
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_train_optimization_steps
        )
        
        return optimizer, scheduler

    def _train(self, args): 
        if self.train_dataloader is None:
            self.logger.error("No training dataloader found!")
            return
        
        early_stopping = EarlyStopping(args)
        num_epochs = int(args.num_train_epochs) if hasattr(args, 'num_train_epochs') else 10
        
        for epoch in trange(num_epochs, desc="Epoch"):
            self.model.train()
            loss_record = AverageMeter()
            cons_loss_record = AverageMeter()
            cls_loss_record = AverageMeter()
            
            for step, batch in enumerate(tqdm(self.train_dataloader, desc="Iteration")):
                # 数据加载
                text_feats = batch['text_feats'].to(self.device)
                cons_text_feats = batch['cons_text_feats'].to(self.device)
                condition_idx = batch['condition_idx'].to(self.device)
                video_feats = batch['video_feats'].to(self.device)
                audio_feats = batch['audio_feats'].to(self.device)
                label_ids = batch['label_ids'].to(self.device)
                
                with torch.set_grad_enabled(True):
                    # 前向传播（无PMDF分支，保留MAP）
                    logits, _, condition, cons_condition = self.model(
                        text_feats, video_feats, audio_feats, cons_text_feats, condition_idx
                    )
                    
                    # 损失计算（保留以兼容接口）
                    cons_feature = torch.cat((condition.unsqueeze(1), cons_condition.unsqueeze(1)), dim=1)
                    cons_loss = self.cons_criterion(cons_feature)
                    cls_loss = self.criterion(logits, label_ids)
                    loss = cls_loss + cons_loss
                    
                    # 反向传播
                    self.optimizer.zero_grad()
                    loss.backward()
                    
                    # 损失记录
                    loss_record.update(loss.item(), label_ids.size(0))
                    cons_loss_record.update(cons_loss.item(), label_ids.size(0))
                    cls_loss_record.update(cls_loss.item(), label_ids.size(0))

                    # 梯度裁剪
                    if hasattr(args, 'grad_clip') and args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(
                            [param for param in self.model.parameters() if param.requires_grad], 
                            args.grad_clip
                        )

                    self.optimizer.step()
                    self.scheduler.step()
            
            # 验证集评估
            eval_score = 0.0
            if self.eval_dataloader is not None:
                outputs = self._get_outputs(args, self.eval_dataloader)
                eval_monitor = args.eval_monitor if hasattr(args, 'eval_monitor') else 'f1'
                eval_score = outputs[eval_monitor]

            # 日志记录
            eval_results = {
                'train_loss': round(loss_record.avg, 4),
                'cons_loss': round(cons_loss_record.avg, 4),
                'cls_loss': round(cls_loss_record.avg, 4),
                'eval_score': round(eval_score, 4),
                'best_eval_score': round(early_stopping.best_score, 4),
            }

            self.logger.info("***** Epoch: %s: Eval results *****", str(epoch + 1))
            for key in eval_results.keys():
                self.logger.info("  %s = %s", key, str(eval_results[key]))
            
            # 早停
            early_stopping(eval_score, self.model)
            if early_stopping.early_stop:
                self.logger.info(f'EarlyStopping at epoch {epoch + 1}')
                break

        # 保存最佳模型
        self.best_eval_score = early_stopping.best_score
        self.model = early_stopping.best_model  
        
        if hasattr(args, 'save_model') and args.save_model:
            self.logger.info('Trained models are saved in %s', args.model_path)
            save_model(self.model, args.model_path)   

    def _get_outputs(self, args, dataloader, show_results = False):
        self.model.eval()
        
        # 结果容器
        total_labels = torch.empty(0, dtype=torch.long).to(self.device)
        total_preds = torch.empty(0, dtype=torch.long).to(self.device)
        num_labels = args.num_labels if hasattr(args, 'num_labels') else 2
        total_logits = torch.empty((0, num_labels)).to(self.device)
        feat_size = args.feat_size if hasattr(args, 'feat_size') else 768
        total_features = torch.empty((0, feat_size)).to(self.device)
        
        for batch in tqdm(dataloader, desc="Iteration"):
            # 数据加载
            text_feats = batch['text_feats'].to(self.device)
            cons_text_feats = batch['cons_text_feats'].to(self.device)
            condition_idx = batch['condition_idx'].to(self.device)
            video_feats = batch['video_feats'].to(self.device)
            audio_feats = batch['audio_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)
                
            with torch.set_grad_enabled(False):
                # 前向传播（无PMDF分支，保留MAP）
                logits, features, condition, cons_condition = self.model(
                    text_feats, video_feats, audio_feats, cons_text_feats, condition_idx
                )
                # 结果拼接
                total_logits = torch.cat((total_logits, logits))
                total_labels = torch.cat((total_labels, label_ids))
                total_features = torch.cat((total_features, features))

        # 预测结果
        total_probs = F.softmax(total_logits.detach(), dim=1)
        total_maxprobs, total_preds = total_probs.max(dim = 1)

        # 转为numpy
        y_logit = total_logits.cpu().numpy()
        y_pred = total_preds.cpu().numpy()
        y_true = total_labels.cpu().numpy()
        y_prob = total_maxprobs.cpu().numpy()
        y_feat = total_features.cpu().numpy()
        
        # 指标计算
        outputs = self.metrics(y_true, y_pred, show_results = show_results)
        
        # 保存预测
        if hasattr(args, 'save_pred') and args.save_pred and show_results:
            seed = args.seed if hasattr(args, 'seed') else ''
            np.save(f'y_true_{seed}.npy', y_true)
            np.save(f'y_pred_{seed}.npy', y_pred)

        # 补充结果
        outputs.update({
            'y_prob': y_prob,
            'y_logit': y_logit,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_feat': y_feat
        })

        return outputs

    def _test(self, args):
        test_results = {}
        if self.test_dataloader is not None:
            ind_outputs = self._get_outputs(args, self.test_dataloader, show_results = True)
            if hasattr(args, 'train') and args.train:
                ind_outputs['best_eval_score'] = round(self.best_eval_score, 4)
            test_results.update(ind_outputs)
        return test_results