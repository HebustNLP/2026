import os,sys
import argparse
import torch
import torch.nn as nn
from transformers import BertTokenizer, AdamW, get_linear_schedule_with_warmup
from tqdm import tqdm, trange
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from utils import *
from config import *
from model.avt import AVTModel
from dataset import AVTDataset
import pickle



os.chdir(sys.path[0])




def evaluation(model, dataloader, args):
    model.eval()
    total_logits = torch.empty((0, args.num_labels)).to(args.device)
    total_labels = torch.empty(0,dtype=torch.long).to(args.device)
    
    for batch in tqdm(dataloader, desc='Evaluation'):
        
        with torch.set_grad_enabled(False):
            
            batch = tuple(t.to(args.device) for t in batch.values())
            input_ids, attention_mask, label_mask, label_ids, video, audio, text_ids = batch
            logits = model(input_ids, attention_mask, label_mask, video, audio, text_ids)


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
    parser.add_argument("--seed", type=int, default=1, help="random seed for initialization")

    parser.add_argument("--log_path", type=str, default='logs')
    parser.add_argument("--logger_name", type=str, default='AVT')


    parser.add_argument("--data_dir", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/')
    parser.add_argument("--dataset", type=str, default='urfunny')

    
    parser.add_argument("--result_dir", type=str, default='result')

    parser.add_argument("--train_version", type=int, default=1111, help='which version of train file should be used(annoted with random seed)')


    # about pretrained model
    parser.add_argument("--lm_model_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/bert-base-uncased')
    parser.add_argument("--video_encoder_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/xclip-base-patch32')
    parser.add_argument("--audio_encoder_name", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/ast-finetuned-speech-commands-v2')
    parser.add_argument("--pretrained_video_encoder_path", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/pretrained_model/video')
    parser.add_argument("--pretrained_video_encoder", type=int, default=7)
    parser.add_argument("--pretrained_audio_encoder_path", type=str, default='/home/sharing/disk2/zhangxiaohan/prompt/backup/pretrained_model/audio')
    parser.add_argument("--pretrained_audio_encoder", type=str, default=7)



    # about video token
    parser.add_argument("--no_video", action='store_true')
    parser.add_argument("--video_token", type=str, default='[unused1]')
    parser.add_argument("--video_token_len", type=int, default=1)

    # about audio token
    parser.add_argument("--no_audio", action='store_true')
    parser.add_argument("--audio_token", type=str, default='[unused2]')
    parser.add_argument("--audio_token_len", type=int, default=1)

    # about fusion of video and audio token
    parser.add_argument("--no_fusion", action='store_true')
    parser.add_argument("--fusion_token", type=str, default='[unused3]')
    parser.add_argument("--fusion_token_len", type=int, default=2)

    # about fusion method
    parser.add_argument("--fusion_method", type=str, default='pmdf')
    ## mag
    parser.add_argument("--beta_shift", type=float, default=0.05)
    parser.add_argument("--dropout_prob", type=float, default=0.1)
    ## weighted sum
    parser.add_argument("--a", type=float, default=1)
    parser.add_argument("--b", type=float, default=0.5)
    parser.add_argument("--c", type=float, default=0.5)
    parser.add_argument("--d", type=float, default=1)

    # about prompt encoder
    parser.add_argument("--use_prompt", action='store_true')
    parser.add_argument("--prompt_token", type=str, default='[unused4]')
    parser.add_argument("--prompt_token_len", type=int, default=2)
    parser.add_argument("--prompt_depth", type=int, default=6)
    parser.add_argument("--embed_size", type=int, default=768)


    # about trainging
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--wait_patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--optimize_video_encoder", type=bool, default=False)
    parser.add_argument("--optimize_audio_encoder", type=bool, default=False)
    parser.add_argument("--eval_monitor", type=str, default='acc')
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    
    args = parser.parse_args()
    args.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    args.dataset_dir = os.path.join(args.data_dir, args.dataset)

    config = configs[args.dataset]
    args.label_list = config['label_list']
    args.label_map = config['label_map']
    args.template = config[f'template_{"a" if not args.no_audio else ""}{"v" if not args.no_video else ""}t{"_prompt" if args.use_prompt else ""}']
    if args.use_prompt:
        args.start_token = args.template['start_token']
    
    args.max_text_length = config['max_text_length']


    args.num_labels = len(args.label_list)


    tokenizer = BertTokenizer.from_pretrained(args.lm_model_name, do_lower_case=True)
    args.label_id_list = tokenizer.convert_tokens_to_ids([args.label_map[i].lower() for i in args.label_list])
    args.video_token_id = tokenizer.convert_tokens_to_ids(args.video_token)
    args.audio_token_id = tokenizer.convert_tokens_to_ids(args.audio_token)
    args.fusion_token_id = tokenizer.convert_tokens_to_ids(args.fusion_token)
    args.prompt_token_id = tokenizer.convert_tokens_to_ids(args.prompt_token)

    args.tokenizer = tokenizer
    
    set_seed(args.seed)
    logger = set_logger(args)

    ### initializing model & dataloader
    model = AVTModel(args)
    model = model.to(args.device)

    train_set = AVTDataset(args, 'train')
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
    val_set = AVTDataset(args, 'val')
    val_loader = DataLoader(val_set, args.batch_size, shuffle=True)
    test_set = AVTDataset(args, 'test')
    test_loader = DataLoader(test_set, args.batch_size, shuffle=True)



    if not (args.no_video or args.optimize_video_encoder):
        for p in model.video_encoder.parameters():
            p.requires_grad = False
    if not (args.no_audio or args.optimize_audio_encoder):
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
    params.extend(get_params_for_decay(model.fusion_net.named_parameters(), lr=args.lr))
    # params.extend(get_params_for_decay(model.mag.named_parameters(), lr=0))
    if not args.no_video:
        params.extend(get_params_for_decay(model.video_encoder.named_parameters(), lr=args.lr if args.optimize_video_encoder else 0))
    if not args.no_audio:
        params.extend(get_params_for_decay(model.audio_encoder.named_parameters(), lr=args.lr if args.optimize_audio_encoder else 0))
    if args.use_prompt:
        params.extend(get_params_for_decay(model.prompt_encoder.named_parameters(), lr=args.lr))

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
            input_ids, attention_mask, label_mask, label_ids, video, audio, text_ids = batch
            logits = model(input_ids, attention_mask, label_mask, video, audio, text_ids)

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

    args.result_dir = f'{args.result_dir}/{args.dataset}'
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    result_name = f'{args.dataset}_{"a" if not args.no_audio else ""}{"v" if not args.no_video else ""}t_{args.train_version}_{args.wait_patience}_{args.a}_{args.b}_{args.c}_{args.d}.csv'
    result_name = f'{args.dataset}_{"a" if not args.no_audio else ""}{"v" if not args.no_video else ""}t_with_prompt_{args.prompt_depth}_{args.prompt_token_len}.csv'
    result_name = f'{args.train_version}_{"a" if not args.no_audio else ""}{"v" if not args.no_video else ""}t.csv'
    if result_name == 'avt.csv':
        result_name = f'{args.train_version}_avt_{args.fusion_method}_fusion.csv'
    save_result(os.path.join(args.result_dir, result_name),outputs)


