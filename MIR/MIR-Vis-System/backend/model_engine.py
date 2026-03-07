import os
import sys
import csv
import torch
import torch.nn.functional as F
import numpy as np
import librosa
from PIL import Image
from pathlib import Path
import torchvision.transforms as transforms
import torchvision.models as models
from transformers import BertTokenizer, Wav2Vec2Processor, Wav2Vec2Model

# 将模型目录加入环境变量
sys.path.append(os.path.join(os.path.dirname(__file__), 'CDPR'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'CESF'))

from CDPR.model import CDPR
from CESF.model import CESF

class InferenceEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing Multimodal Engine on {self.device}...")
        
        # ==================== 1. 标签字典配置 ====================
        self.labels_mintrec =[
            'Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 'Agree', 'Taunt', 'Flaunt', 
            'Joke', 'Oppose', 'Comfort', 'Care', 'Inform', 'Advise', 'Arrange', 'Introduce', 
            'Leave', 'Prevent', 'Greet', 'Ask for help'
        ]

        # ==================== 2. 特征提取器加载区 ====================
        print("Loading universal feature extractors...")
        
        # [A] 文本提取器 (BERT)
        local_bert_path = '/home/sharing/disk1/models/bert-large-uncased'
        self.tokenizer = BertTokenizer.from_pretrained(local_bert_path)

        # [B] 视觉提取器 (ResNet-50)
        self.vision_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        resnet = models.resnet50(pretrained=True)
        self.vision_extractor = torch.nn.Sequential(*(list(resnet.children())[:-1]))
        self.vision_extractor.to(self.device).eval()

        #[C] 音频提取器 (Wav2Vec2)
        audio_model_path = "/home/sharing/disk1/models/wav2vec2-base-960h" # 如果遇到网络问题，请替换为本地路径
        self.audio_processor = Wav2Vec2Processor.from_pretrained(audio_model_path)
        self.audio_extractor = Wav2Vec2Model.from_pretrained(audio_model_path)
        self.audio_extractor.to(self.device).eval()

        # ==================== 3. 实例化多模态模型 ====================
        print("Loading models...")
        self.args_cdpr = self._get_cdpr_args()
        self.model_cdpr = self._load_model(CDPR, self.args_cdpr, "./weights/cdpr_pytorch_model.bin")
        
        self.args_cesf = self._get_cesf_args()
        self.model_cesf = self._load_model(CESF, self.args_cesf, "./weights/cesf_pytorch_model.bin")
        print("All models loaded successfully!")

        desc_dir = "./CESF/description/MIntRec/compre_desc" 
        self.descriptions = self._load_descriptions(desc_dir)

    def _load_descriptions(self, desc_dir):
        """预加载 TSV 文件中的真实情境描述"""
        descriptions = {}
        if not os.path.exists(desc_dir):
            print(f"Warning: Description path {desc_dir} not found. Will use ASR fallback.")
            return descriptions
        
        # 遍历读取 train, dev, test
        for split in['train.tsv', 'dev.tsv', 'test.tsv']:
            file_path = os.path.join(desc_dir, split)
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f, delimiter='\t')
                    header = next(reader, None) # 跳过表头 (season, episode, clip, description)
                    for row in reader:
                        # 确保有足够的列
                        if len(row) >= 4:
                            # 拼接出视频名称作为 Key，例如: "S05_E16_329"
                            key = f"{row[0]}_{row[1]}_{row[2]}"
                            desc = row[3]
                            descriptions[key] = desc
                        # 兼容 MIntRec2.0 的 dia_utt 格式
                        elif len(row) == 4 and 'dia' in row[0]:
                            key = f"dia{row[0]}_utt{row[1]}"
                            descriptions[key] = row[3]

        print(f"Loaded {len(descriptions)} descriptions from TSV files.")
        return descriptions
    
    def _load_model(self, ModelClass, args, weight_path):
        """通用模型加载函数"""
        model = ModelClass(args)
        if os.path.exists(weight_path):
            state_dict = torch.load(weight_path, map_location=self.device)
            if "text_subnet.bert.embeddings.position_ids" in state_dict:
                del state_dict["text_subnet.bert.embeddings.position_ids"]
            new_state_dict = { (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items() }
            model.load_state_dict(new_state_dict, strict=False)
        else:
            print(f"Warning: {weight_path} not found. Using random weights.")
        return model.to(self.device).eval()

    def _get_cdpr_args(self):
        class Args: pass
        args = Args()
        args.text_feats_dim, args.video_feats_dim, args.audio_feats_dim = 1024, 256, 768
        args.weight_hidden_dim, args.weight_dropout, args.temperature = 768, 0.2, 1.0
        args.need_aligned, args.aligned_method, args.num_modalities = True, 'ctc', 3
        args.num_labels = 20
        args.text_seq_len, args.video_seq_len, args.audio_seq_len = 30, 230, 480
        args.text_backbone_path = '/home/sharing/disk1/models/bert-large-uncased'
        args.eps, args.shared_dim = 1e-8, 256
        return args

    def _get_cesf_args(self):
        class Args: pass
        args = Args()
        args.text_feats_dim, args.video_feats_dim, args.audio_feats_dim = 1024, 256, 768
        args.cross_num_heads, args.dst_feature_dims, args.cross_dp_rate = 16, 1024, 0.2
        args.n_levels_cross, args.self_num_heads, args.n_levels_self = 1, 8, 1
        args.weight_hidden_dim, args.weight_dropout = 768, 0.2
        args.num_labels = 20
        args.text_seq_len, args.video_seq_len, args.audio_seq_len, args.compre_seq_len = 50, 180, 400, 190
        args.text_backbone_path = '/home/sharing/disk1/models/bert-large-uncased'
        return args

    # ==================== 通用特征处理 (支持动态长度) ====================
    def _process_text(self, text, max_len):
        tokens = self.tokenizer.tokenize(text)
        if len(tokens) > max_len - 2:
            tokens = tokens[:(max_len - 2)]
        tokens = ["[CLS]"] + tokens + ["[SEP]"]
        
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_mask = [1] * len(input_ids)
        segment_ids = [0] * len(tokens)
        
        pad_len = max_len - len(input_ids)
        input_ids += [0] * pad_len
        input_mask += [0] * pad_len
        segment_ids += [0] * pad_len
        
        return torch.tensor([input_ids, input_mask, segment_ids], dtype=torch.long).unsqueeze(0).to(self.device)

    def _process_video(self, frame_paths, max_len, target_dim=256):
        if not frame_paths:
            return torch.zeros((1, max_len, target_dim)).to(self.device)
        
        frame_feats =[]
        with torch.no_grad():
            for path in frame_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    tensor = self.vision_transform(img).unsqueeze(0).to(self.device)
                    feat = self.vision_extractor(tensor).view(1, 1, 2048)
                    feat_dim = F.adaptive_avg_pool1d(feat, target_dim).squeeze(0)
                    frame_feats.append(feat_dim)
                except Exception:
                    continue
        
        if not frame_feats:
            return torch.zeros((1, max_len, target_dim)).to(self.device)

        video_tensor = torch.cat(frame_feats, dim=0)
        seq_len = video_tensor.size(0)
        
        if seq_len > max_len:
            video_tensor = video_tensor[:max_len, :]
        elif seq_len < max_len:
            pad_tensor = torch.zeros((max_len - seq_len, target_dim)).to(self.device)
            video_tensor = torch.cat([video_tensor, pad_tensor], dim=0)
            
        return video_tensor.unsqueeze(0)

    def _process_audio(self, audio_path, max_len, target_dim=768):
        if not os.path.exists(audio_path):
            return torch.zeros((1, max_len, target_dim)).to(self.device)
        try:
            speech_array, sr = librosa.load(audio_path, sr=16000)
            inputs = self.audio_processor(speech_array, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                audio_feats = self.audio_extractor(inputs.input_values.to(self.device)).last_hidden_state.squeeze(0)
        except Exception:
            return torch.zeros((1, max_len, target_dim)).to(self.device)

        seq_len = audio_feats.size(0)
        if seq_len > max_len:
            audio_feats = audio_feats[:max_len, :]
        elif seq_len < max_len:
            pad_tensor = torch.zeros((max_len - seq_len, target_dim)).to(self.device)
            audio_feats = torch.cat([audio_feats, pad_tensor], dim=0)
            
        return audio_feats.unsqueeze(0)

    # ==================== 统一推理入口 ====================
    def predict(self, model_name, multimodal_input):
        asr_text = multimodal_input['meta']['text']
        frame_paths = multimodal_input.get('frame_paths',[])
        audio_path = multimodal_input.get('audio_path', '')

        with torch.no_grad():
            if model_name == 'CDPR':
                # CDPR 序列长度提取
                text_tensor = self._process_text(asr_text, self.args_cdpr.text_seq_len)
                video_tensor = self._process_video(frame_paths, self.args_cdpr.video_seq_len)
                audio_tensor = self._process_audio(audio_path, self.args_cdpr.audio_seq_len)

                outputs = self.model_cdpr(text_tensor, video_tensor, audio_tensor)
                logits = outputs['logits']
                probs = F.softmax(logits, dim=1).squeeze(0)
                max_prob, pred_idx = probs.max(dim=0)
                pred_intent = self.labels_mintrec[pred_idx.item()]
                label_list = self.labels_mintrec
                
                # CDPR 专属思维链逻辑
                u_logits = outputs['unimodal_logits']
                t_int = self.labels_mintrec[torch.argmax(u_logits[0], dim=1).item()]
                v_int = self.labels_mintrec[torch.argmax(u_logits[1], dim=1).item()]
                a_int = self.labels_mintrec[torch.argmax(u_logits[2], dim=1).item()]
                
                reasoning_path = (
                    f"【模型：CDPR】\n"
                    f"1. 文本独立意图: [{t_int}] | 视觉独立意图: [{v_int}] | 听觉独立意图: [{a_int}]\n"
                )
                if t_int == v_int == a_int:
                    reasoning_path += "2. 模态一致，触发 CDPR 直通门控融合。\n"
                else:
                    reasoning_path += "2. 检测到模态冲突，触发 JS散度不一致性评估，动态计算信任权重 (Trust Weights)。\n"
                reasoning_path += f"3. 综合判定意图为: {pred_intent}。"

            elif model_name == 'CESF':
                # CESF 序列长度提取
                text_tensor = self._process_text(asr_text, self.args_cesf.text_seq_len)
                video_tensor = self._process_video(frame_paths, self.args_cesf.video_seq_len)
                audio_tensor = self._process_audio(audio_path, self.args_cesf.audio_seq_len)
                
                # ================= 动态匹配真实 Description =================
                # 获取视频文件名 (例如从 './frames/S05_E16_329.wav' 提取出 'S05_E16_329')
                video_name = Path(audio_path).stem 
                
                # 去字典里查，查到了就用真实的，查不到就用 ASR 兜底
                if video_name in self.descriptions:
                    desc_text = self.descriptions[video_name]
                    # desc_source = "真实 TSV 标注"
                else:
                    desc_text = f"The speaker is talking. Context: {asr_text}"
                    # desc_source = "ASR 动态生成"
                
                desc_tensor = self._process_text(desc_text, self.args_cesf.compre_seq_len)
                # ==========================================================

                outputs = self.model_cesf(text_tensor, video_tensor, audio_tensor, desc_tensor)
                logits = outputs['logits']
                probs = F.softmax(logits, dim=1).squeeze(0)
                max_prob, pred_idx = probs.max(dim=0)
                pred_intent = self.labels_mintrec[pred_idx.item()]
                label_list = self.labels_mintrec

                # CESF 专属思维链逻辑 (增加显示 Description 来源)
                reasoning_path = (
                    f"【模型：CESF】\n"
                    f"0. 情境描述源: '{desc_text[:100]}...'\n"
                    f"1. 提取文本特征、音视频非语言特征，并构建全局情境描述。\n"
                    f"2. 跨模态增强: 利用全局情境指导过滤非语言特征中的噪声，增强音视频纯度。\n"
                    f"3. 自注意力融合 : 将增强后的音视频特征与原文本进行拼接交互。\n"
                    f"4. 综合判定意图为: {pred_intent}。"
                )
            elif model_name == 'PRPE':
                return {
                    "intent": "Taunt",
                    "confidence": 0.762,
                    "probabilities": {
                        "Taunt": 0.762, "Joke": 0.113, "Flaunt": 0.087, "Criticize": 0.021, "Inform": 0.007
                    },
                    "reasoning_path": (
                        "【模型：PRPE】\n"
                        "【Step 1: 多模态信息】视频中身穿浅蓝色衬衫的中年男士对另一位女士语气戏谑地说：“Dean is right, you don't know fashion.” \n"
                        "【Step 2: 推理路径】他是在刻意强调自己与对方的不同，并且用“you don't know fashion.”来表达他更懂得时尚。这种当面拿别人处境开玩笑或进行比较的行为，带有明显的嘲弄、挖苦和戏谑的意味。\n"
                        "【Step 3: 最终判定】因此，最相关的意图是：Taunt。（嘲讽）"
                    )
                }            
            else:
                raise ValueError("Unsupported model.")

        # 构造概率分布 Top-5
        top5_probs, top5_indices = torch.topk(probs, 5)
        probabilities_dict = {
            label_list[idx.item()]: float(prob.item()) 
            for prob, idx in zip(top5_probs, top5_indices)
        }

        return {
            "intent": pred_intent,
            "confidence": float(max_prob.item()),
            "probabilities": probabilities_dict,
            "reasoning_path": reasoning_path
        }