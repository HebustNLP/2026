import torch
import torch.nn.functional as F
import logging

from data.utils import get_dataloader
from data.base import get_data
from torch.utils.data import DataLoader
from torch import nn
from tqdm import trange, tqdm
from transformers import BertForSequenceClassification, RobertaForSequenceClassification
from utils.functions import restore_model, save_model, EarlyStopping
from utils.metrics import AverageMeter, Metrics
from torch.utils.data import Dataset
from transformers import AdamW, get_linear_schedule_with_warmup
from .model import TEXT_BERT
from .loss import NT_Xent

__all__ = ['TEXT_manager']

class TextDataset(Dataset):
    
    def __init__(self, label_ids, text_feats, cons_text_feats, condition_idx):
        
        self.label_ids = torch.tensor(label_ids)
        self.text_feats = torch.tensor(text_feats)
        self.cons_text_feats = torch.tensor(cons_text_feats)
        self.condition_idx = torch.tensor(condition_idx)
        self.size = len(self.text_feats)

    def __len__(self):
        return self.size

    def __getitem__(self, index):

        sample = {
            'text_feats': self.text_feats[index],
            'label_ids': self.label_ids[index], 
            'cons_text_feats': self.cons_text_feats[index],
            'condition_idx': self.condition_idx[index]
        } 
        return sample
    
class TEXT_manager:

    def __init__(self, args, data):

        self.logger = logging.getLogger(args.logger_name)
        
        self.model = TEXT_BERT(args)
            
        self.optimizer, self.scheduler = self._set_optimizer(args, self.model)
        self.device = torch.device('cuda:%d' % int(args.gpu_id) if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        text_feats, cons_text_feats, condition_idx, train_label_ids, dev_label_ids, test_label_ids = get_data(args, self.logger)
        self.train_data = TextDataset(train_label_ids, text_feats['train'], cons_text_feats['train'], condition_idx['train'])
        self.dev_data = TextDataset(dev_label_ids, text_feats['dev'], cons_text_feats['dev'], condition_idx['dev'])
        self.test_data = TextDataset(test_label_ids, text_feats['test'], cons_text_feats['test'], condition_idx['test'])
        
        self.text_data = {
            'train': self.train_data,
            'dev': self.dev_data,
            'test': self.test_data
        }

        self.text_dataloader = get_dataloader(args, self.text_data)

        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            self.text_dataloader['train'], self.text_dataloader['dev'], self.text_dataloader['test']
        
        self.criterion = nn.CrossEntropyLoss()
        self.cons_criterion = NT_Xent(self.device, args.temperature)
        self.metrics = Metrics(args)
   
        if args.train:
            self.best_eval_score = 0
        else:
            self.model = restore_model(self.model, args.model_output_path, self.device)

    def _set_optimizer(self, args, model):

        param_optimizer = list(model.named_parameters())
        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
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
            cons_loss_record = AverageMeter()
            cls_loss_record = AverageMeter()
            
            for step, batch in enumerate(tqdm(self.train_dataloader, desc="Iteration")):

                text_feats = batch['text_feats'].to(self.device)
                label_ids = batch['label_ids'].to(self.device)
                cons_text_feats = batch['cons_text_feats'].to(self.device)
                condition_idx = batch['condition_idx'].to(self.device)

                with torch.set_grad_enabled(True):
                    logits, _, condition, cons_condition = self.model(text_feats, cons_text_feats, condition_idx)
                    
                    cons_feature = torch.cat((condition, cons_condition), dim=0)
                    cons_loss = self.cons_criterion(cons_feature)
                    cls_loss = self.criterion(logits, label_ids)
                    loss = cls_loss + cons_loss
                    self.optimizer.zero_grad()

                    
                    loss.backward()
                    loss_record.update(loss.item(), label_ids.size(0))
                    cons_loss_record.update(cons_loss.item(), label_ids.size(0))
                    cls_loss_record.update(cls_loss.item(), label_ids.size(0))

                    if args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_([param for param in self.model.parameters() if param.requires_grad], args.grad_clip)

                    self.optimizer.step()
                    self.scheduler.step()
                    
            outputs = self._get_outputs(args, self.eval_dataloader)
            eval_score = outputs[args.eval_monitor]

            eval_results = {
                'train_loss': round(loss_record.avg, 4),
                'cons_loss': round(cons_loss_record.avg, 4),
                'cls_loss': round(cls_loss_record.avg, 4),
                'best_eval_score': round(early_stopping.best_score, 4),
                'eval_score': round(eval_score, 4)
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
        total_features = torch.empty((0, args.text_feat_dim)).to(self.device)
        # loss_record = AverageMeter()

        # if mode == 'test' and ood:
            
        #     if args.ood_detection_method in ['energy', 'maxlogit', 'msp']:
        #         ind_scores, ood_scores = self.ood_detection_func(args, self.model, dataloader, self.ood_dataloader, self.device)
        #     elif args.ood_detection_method in ['ma', 'vim', 'residual', 'sbm', 'hub']:
        #         ind_scores, ood_scores = self.ood_detection_func(args, self.model, dataloader, self.train_dataloader, \
        #             args.text_feat_dim, self.ood_dataloader, self.device, self.logger)
            
        #     return ind_scores, ood_scores
       
        for batch in tqdm(dataloader, desc="Iteration"):
            text_feats = batch['text_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)
            cons_text_feats = batch['cons_text_feats'].to(self.device)
            condition_idx = batch['condition_idx'].to(self.device)
            
            with torch.set_grad_enabled(False):
                logits, features, condition, cons_condition = self.model(text_feats, cons_text_feats, condition_idx)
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