

import os
import pickle
from transformers import BertTokenizer
from tqdm import tqdm

# ========== 关键修改：解决本地路径加载问题 ==========
bert_path = '/home/sharing/disk1/disk3/pretrained_embedding/uncased_L-12_H-768_A-12'
# 去掉路径末尾可能的斜杠 + 明确本地加载
tokenizer = BertTokenizer.from_pretrained(
    bert_path.rstrip('/'),  # 确保路径末尾无 /
    do_lower_case=True,
    local_files_only=True  # 跳过 Hugging Face Hub 验证，强制加载本地文件
)

# ========== 文本长度统计（优化变量命名和逻辑） ==========
text_max_len = -1
text_total_length = 0
text_count = 0  # 直接从 0 开始计数，更直观
tsv_path = '/home/sharing/disk1/disk3/TAV/Datasets/EMOTyDA/MELD-DA/all.tsv'

with open(tsv_path, 'r', encoding='utf-8') as f:  # 指定编码，避免中文/特殊字符报错
    lines = f.readlines()
    for line in tqdm(lines[1:], desc="Processing text"):  # 跳过表头（lines[1:]），用 tqdm 显示进度
        try:
            text = line.split('\t')[2].strip()  # strip() 去除前后空白字符
            tokens = tokenizer.tokenize(text)
            text_len = len(tokens)
            
            text_total_length += text_len
            if text_len > text_max_len:
                text_max_len = text_len
            text_count += 1
        except IndexError:
            # 跳过格式错误的行（避免 split 后索引越界）
            print(f"Warning: 跳过格式异常的行: {line.strip()}")
            continue

# 输出文本统计结果
print("\n=== 文本长度统计 ===")
print(f"最大长度: {text_max_len}")
print(f"样本数: {text_count}")
print(f"平均长度: {text_total_length / text_count:.2f}")  # 保留 2 位小数，更整洁

# ========== 视频特征长度统计（优化变量命名和进度显示） ==========
video_max_length = 0
video_total_length = 0
video_count = 0
video_feat_path = '/home/sharing/disk1/disk3/TAV/Datasets/EMOTyDA/MELD-DA/video_data/swin_feats.pkl'

with open(video_feat_path, 'rb') as f:
    video_feats = pickle.load(f)

for k, v in tqdm(video_feats.items(), desc="Processing video feats"):
    seq_len = v.shape[0]
    if seq_len > video_max_length:
        video_max_length = seq_len
    video_total_length += seq_len
    video_count += 1

# ========== 音频特征长度统计（同上） ==========
audio_max_length = 0
audio_total_length = 0
audio_count = 0
audio_feat_path = '/home/sharing/disk1/disk3/TAV/Datasets/EMOTyDA/MELD-DA/audio_data/wav2vec_feats.pkl'

with open(audio_feat_path, 'rb') as f:
    audio_feats = pickle.load(f)

for k, v in tqdm(audio_feats.items(), desc="Processing audio feats"):
    seq_len = v.shape[0]
    if seq_len > audio_max_length:
        audio_max_length = seq_len
    audio_total_length += seq_len
    audio_count += 1

# 输出视频和音频统计结果
print("\n=== 视频特征长度统计 ===")
print(f"最大长度: {video_max_length}")
print(f"样本数: {video_count}")
print(f"平均长度: {video_total_length / video_count:.2f}")

print("\n=== 音频特征长度统计 ===")
print(f"最大长度: {audio_max_length}")
print(f"样本数: {audio_count}")
print(f"平均长度: {audio_total_length / audio_count:.2f}")