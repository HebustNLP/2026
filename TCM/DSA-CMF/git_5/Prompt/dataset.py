import os
import glob
import pickle
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

class AVTDataset(Dataset):
    def __init__(self, args, mode='train', val_ratio=0.1, seed=42):
        # 寻找对应的 pkl 文件
        search_pattern = os.path.join(args.dataset_dir, "**", f"{mode}.pkl")
        files = glob.glob(search_pattern, recursive=True)

        if not files:
            if mode == "val":
                train_file = os.path.join(args.dataset_dir, "train.pkl")
                if os.path.exists(train_file):
                    print(f"[AVTDataset] No val.pkl found, splitting train.pkl into train/val")
                    with open(train_file, "rb") as f:
                        all_data = list(pickle.load(f).values())
                    # 固定随机种子
                    import random
                    random.seed(seed)
                    random.shuffle(all_data)
                    n_val = int(len(all_data) * val_ratio)
                    if n_val == 0: n_val = 1
                    data = all_data[:n_val]
                else:
                    raise FileNotFoundError(f"[AVTDataset] No {mode}.pkl or train.pkl found under {args.dataset_dir}")
            else:
                raise FileNotFoundError(f"[AVTDataset] No {mode}.pkl found under {args.dataset_dir}")
        else:
            with open(files[0], "rb") as f:
                data = list(pickle.load(f).values())

        # 数据解析
        lines, video, audio, labels = [], [], [], []
        for d in tqdm(data, desc=f'Loading {mode} data'):
            lines.append(d[0])
            audio.append(d[1])
            video.append(d[2])
            labels.append(d[3])
        label_ids = [args.label_list.index(label) for label in labels]

        self.video = video
        self.audio = audio
        self.label_ids = torch.tensor(label_ids)
        self.input_ids, self.attention_mask, self.label_mask = [], [], []
        self.text_ids = []

        tokenizer = args.tokenizer
        template = args.template

        tokens = []
        tokens_fusion = []
        for line in lines:
            temp = []
            for e in template['map']:
                if e == 't':
                    temp.extend(tokenizer.tokenize(line))
                elif e == 'v':
                    temp.extend([args.video_token] * args.video_token_len)
                elif e == 'a':
                    temp.extend([args.audio_token] * args.audio_token_len)
                elif e == 'f':
                    temp.extend([args.fusion_token] * args.fusion_token_len)
                elif e == 'p':
                    temp.extend([args.prompt_token] * args.prompt_token_len)
                else:
                    temp.extend(tokenizer.tokenize(template['content'][e]))
            tokens.append(temp)
            tokens_fusion.append(tokenizer.tokenize(line))

        max_length = args.max_text_length + template['length'] + \
                     (args.video_token_len if not args.no_video else 0) + \
                     (args.audio_token_len if not args.no_audio else 0) + \
                     (args.prompt_token_len if args.use_prompt else 0)

        for i, t in enumerate(tokens):
            input_ids = tokenizer.convert_tokens_to_ids(t)
            attention_mask = [1] * len(t)
            label_mask = [0] * len(t)
            label_mask[template['label_mask']] = 1

            padding = [0] * (max_length - len(t))
            input_ids += padding
            attention_mask += padding
            label_mask += padding

            self.input_ids.append(torch.tensor(input_ids))
            self.attention_mask.append(torch.tensor(attention_mask))
            self.label_mask.append(torch.tensor(label_mask))

            text_ids = tokenizer.convert_tokens_to_ids(tokens_fusion[i])
            padding_fusion = [0] * (args.max_text_length - len(text_ids))
            text_ids += padding_fusion
            self.text_ids.append(torch.tensor(text_ids))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'label_mask': self.label_mask[idx],
            'label_id': self.label_ids[idx],
            'video': self.video[idx],
            'audio': self.audio[idx],
            'text_ids': self.text_ids[idx],
        }


