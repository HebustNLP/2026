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
from transformers import XCLIPProcessor, XCLIPModel
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AdamW, get_linear_schedule_with_warmup
sys.path.append("../")
os.chdir(sys.path[0])
from utils import *
from config import configs





class AVTDataset(torch.utils.data.Dataset):
    def __init__(self, args, mode='train'):

        if mode == 'train':
            with open(os.path.join(args.dataset_dir, f'{args.train_setting}/{args.train_version}.pkl'), 'rb') as f:
                data = pickle.load(f)
        elif mode == 'val':
            with open(os.path.join(args.dataset_dir, f'val/{args.train_version}.pkl'), 'rb') as f:
                data = pickle.load(f)
        else:
            with open(os.path.join(args.dataset_dir, f'{mode}.pkl'), 'rb') as f:
                data = pickle.load(f)
        data = list(data.values())
        lines, video, labels = [], [], []
        for d in tqdm(data, desc='Loading data'):
            lines.append(d[0])
            video.append(d[2])
            labels.append(d[3])
        label_ids = [args.label_list.index(label) for label in labels]

        self.video = video
        self.label_ids = torch.tensor(label_ids)
        self.input_ids, self.attention_mask = [],[]

        templates = []
        for line in lines:
            templates.extend([f'{x}.{line}' for x in args.label_list])
        feats = args.processor(templates, return_tensors='pt', padding=True)
        if feats['input_ids'].shape[1] > 77:
            feats['input_ids'] = feats['input_ids'][:, :77]
            feats['attention_mask'] = feats['attention_mask'][:, :77]
        for i in range(feats['input_ids'].shape[0] // args.num_labels):
            self.input_ids.append(feats['input_ids'][i * args.num_labels : (i + 1) * args.num_labels])
            self.attention_mask.append(feats['attention_mask'][i * args.num_labels : (i+1)* args.num_labels])
        
    def __len__(self):
        return len(self.input_ids)
    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'label_id': self.label_ids[idx],
            'video': self.video[idx]
        }
    
class Model(nn.Module):
  def __init__(self, args):
    super(Model,self).__init__()
    
    self.xclip = XCLIPModel.from_pretrained(args.model_name)
    self.num_labels = args.num_labels
    

  def forward(self, input_ids, attention_mask, video):
    input_ids = input_ids.view(-1, input_ids.shape[-1])
    attention_mask = attention_mask.view(-1, attention_mask.shape[-1])

    logits = self.xclip(input_ids = input_ids, attention_mask = attention_mask, pixel_values = video)
    
    logits_video = logits.logits_per_video
    logits_text = logits.logits_per_text

    a = [[i for _ in range(self.num_labels)] for i in range(video.shape[0])]
    b = [list(range(i * self.num_labels, (i+1) * self.num_labels)) for i in range(video.shape[0])]
    logits = logits_video[a,b]
    
    return logits
  
def evaluation(model, dataloader, args):
    model.eval()
    total_logits = torch.empty((0, args.num_labels)).to(args.device)
    total_labels = torch.empty(0,dtype=torch.long).to(args.device)
    
    for batch in tqdm(dataloader, desc='Evaluation'):
        
        with torch.set_grad_enabled(False):
            
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, attention_mask, label_ids, video = batch
            logits = model(input_ids, attention_mask, video)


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
    parser.add_argument("--logger_name", type=str, default='XCLIP')


    parser.add_argument("--data_dir", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/processed_dataset')
    parser.add_argument("--dataset", type=str, default='urfunny')

    
    parser.add_argument("--result_dir", type=str, default='result')

    parser.add_argument("--train_setting", type=str, default='few_shot', choices=['few_shot', 'full'],help='which training set should be used(few_shot or full)')
    parser.add_argument("--train_version", type=int, default=1111, help='which version of train file should be used(annoted with random seed)')


    #about pretrained model
    parser.add_argument("--model_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/xclip-base-patch32')


    #about trainging
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--wait_patience", type=int, default=20)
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

    args.num_labels = len(args.label_list)
    args.processor = XCLIPProcessor.from_pretrained(args.model_name)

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

    def get_params_for_decay(named_params: list, lr: float):
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            returns = [
                {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)], 'weight_decay': args.weight_decay, 'lr': lr},
                {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': lr}
            ]
            return returns
    params = []
    params.extend(get_params_for_decay(model.xclip.named_parameters(), lr=args.lr))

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
            input_ids, attention_mask, label_ids, video = batch
            logits = model(input_ids, attention_mask, video)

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