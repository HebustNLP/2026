import numpy as np
import os
import sys
import torch
import csv
import random
import pandas as pd
from tqdm import tqdm, trange
from moviepy.editor import AudioFileClip, VideoFileClip
import pickle
from utils_audioclip.transforms import ToTensor1D
from utils_audioclip.transforms import *
from torchvision import transforms
import librosa

# 固定工作目录
os.chdir(sys.path[0])

# ====================== 音频处理配置（和原代码保持一致） ======================
audio_transform = transforms.Compose([
    ToTensor1D(),
    RandomPadding(),
    RandomCrop()
])
# 最终生效的变换（覆盖上面的组合变换，和原代码一致）
audio_transform = ToTensor1D()
MAX_SIZE = 423000

def read_audio(path):
    """读取并标准化音频，返回1D张量"""
    try:
        track, _ = librosa.load(path, sr=44100, dtype=np.float32)
    except Exception as e:
        print(f"警告：读取音频 {path} 失败，错误：{e}")
        track = np.zeros(MAX_SIZE, dtype=np.float32)
    # 统一长度 + 数值缩放
    track = np.resize(track, (MAX_SIZE,))
    audio = audio_transform(track) * 32768.0
    return audio.squeeze(1)

# ====================== 核心配置：路径对齐main.py ======================
# 生成的pkl保存路径（必须和main.py的args.data_dir一致）
TARGET_ROOT = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/processed_dataset'
# 少样本种子列表（保留原逻辑）
SEED_LIST = [1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 0]

# ====================== 通用工具函数：生成全量train/val/test.pkl ======================
def generate_full_split_pkl(
    df_split: pd.DataFrame,
    split_type: str,  # 'train'/'val'/'test'
    dataset_name: str,
    save_root: str,
    raw_data_path: str
):
    """
    为单个数据集的单个拆分（train/val/test）生成pkl文件
    :param df_split: 该拆分的DataFrame
    :param split_type: 拆分类型（train/val/test）
    :param dataset_name: 数据集名称（mintrec/mosi/mustrad/urfunny/meld/mosei）
    :param save_root: 该数据集的pkl保存根路径
    :param raw_data_path: 该数据集的原始数据路径
    """
    # 创建保存目录
    os.makedirs(save_root, exist_ok=True)
    # 存储该拆分的所有样本
    split_data = {}
    # 临时音频文件（仅MELD/MOSEI需要）
    temp_audio = 'temp_audio.wav' if dataset_name in ['meld', 'mosei'] else None

    # 遍历所有样本
    for idx in trange(len(df_split), desc=f'[{dataset_name}] 处理{split_type}集'):
        try:
            if dataset_name == 'mintrec':
                # MIntRec数据处理逻辑
                row = df_split.iloc[idx]
                sample_id = row['id']
                text = row['text']
                label = row['label']
                # 拆分音频路径
                s_id, e_id, c_id = sample_id.split('_')
                audio_path = os.path.join(raw_data_path, f'raw_audio/{s_id}/{e_id}/{c_id}.wav')
                audio = read_audio(audio_path)
                # 关键修改：None → 空张量（兼容DataLoader）
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            elif dataset_name == 'mosi':
                # MOSI数据处理逻辑
                row = df_split.iloc[idx]
                sample_id = row['id']
                text = row['text']
                label = row['label']
                # 拆分音频路径
                v_id, c_id = sample_id.split('/')
                audio_path = os.path.join(raw_data_path, f'raw_audio/{v_id}/{c_id}.wav')
                audio = read_audio(audio_path)
                # 关键修改：None → 空张量
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            elif dataset_name == 'mustrad':
                # MUStARD数据处理逻辑
                row = df_split.iloc[idx]
                sample_id = row['id']
                text = row['text']
                label = row['label']
                audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id}.wav')
                audio = read_audio(audio_path)
                # 关键修改：None → 空张量
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            elif dataset_name == 'urfunny':
                # UR-FUNNY数据处理逻辑
                row = df_split.iloc[idx]
                sample_id = int(row['id'])
                text = row['text']
                label = row['label']
                audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id}.wav')
                audio = read_audio(audio_path)
                # 关键修改：None → 空张量
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            elif dataset_name == 'meld':
                # MELD数据处理逻辑（无label.csv，直接读train/val/test_sent_emo.csv）
                row = df_split.iloc[idx]
                d_id = row['Dialogue_ID']
                u_id = row['Utterance_ID']
                sample_id = f'dia{d_id}_utt{u_id}'
                text = row['Utterance']
                label = row['Emotion']
                # 从视频提取音频
                video_path = os.path.join(raw_data_path, f'{split_type}/{sample_id}.mp4')
                audio_clip = VideoFileClip(video_path).audio
                audio_clip.write_audiofile(temp_audio, logger=None)  # 禁用日志输出
                audio = read_audio(temp_audio)
                # 关键修改：None → 空张量
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            elif dataset_name == 'mosei':
                # MOSEI数据处理逻辑
                row = df_split.iloc[idx]
                sample_id = row['id']
                text = row['text']
                label = row['label']
                # 从视频提取音频
                v_id, c_id = sample_id.split('/')
                video_path = os.path.join(raw_data_path, f'raw_video/{v_id}/{c_id}.mp4')
                audio_clip = VideoFileClip(video_path).audio
                audio_clip.write_audiofile(temp_audio, logger=None)
                audio = read_audio(temp_audio)
                # 关键修改：None → 空张量
                split_data[sample_id] = (text, audio, torch.zeros(1), label)

            else:
                print(f"警告：未知数据集 {dataset_name}，跳过")
                continue

        except Exception as e:
            print(f"[{dataset_name}] {split_type}集样本{idx}处理失败：{e}")
            continue

    # 保存该拆分的pkl文件
    pkl_path = os.path.join(save_root, f'{split_type}.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(split_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[{dataset_name}] {split_type}.pkl 已保存：{pkl_path}")

    # 清理临时音频文件
    if temp_audio and os.path.exists(temp_audio):
        os.remove(temp_audio)

# ====================== 通用工具函数：生成少样本pkl（保留原逻辑） ======================
def generate_few_shot_pkl(
    dataset_name: str,
    save_root: str,
    raw_data_path: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame
):
    """生成少样本训练/验证pkl（few_shot/{seed}.pkl）"""
    # 创建少样本目录
    fs_train_path = os.path.join(save_root, 'few_shot')
    fs_val_path = os.path.join(save_root, 'val')
    os.makedirs(fs_train_path, exist_ok=True)
    os.makedirs(fs_val_path, exist_ok=True)

    # 临时音频文件（仅MELD/MOSEI需要）
    temp_audio = 'temp_audio.wav' if dataset_name in ['meld', 'mosei'] else None

    # 遍历所有种子
    for seed in SEED_LIST:
        # -------------------- 处理少样本训练集 --------------------
        fs_train_data = {}
        # 读取该种子的训练样本ID列表
        fs_train_list = os.path.join(raw_data_path, 'few_shot_list', f'{seed}.txt')
        if not os.path.exists(fs_train_list):
            print(f"警告：{dataset_name} 种子{seed}的少样本训练列表不存在：{fs_train_list}")
            continue

        with open(fs_train_list, 'r') as f:
            sample_ids = [line.strip() for line in f.readlines()]

        for sample_id in tqdm(sample_ids, desc=f'[{dataset_name}] 种子{seed} - 少样本训练集'):
            try:
                if dataset_name == 'mintrec':
                    row = df_train[df_train['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    s_id, e_id, c_id = sample_id.split('_')
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{s_id}/{e_id}/{c_id}.wav')
                    audio = read_audio(audio_path)
                    fs_train_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mosi':
                    row = df_train[df_train['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    v_id, c_id = sample_id.split('/')
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{v_id}/{c_id}.wav')
                    audio = read_audio(audio_path)
                    fs_train_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mustrad':
                    row = df_train[df_train['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id}.wav')
                    audio = read_audio(audio_path)
                    fs_train_data[sample_id] = (text, audio, label)

                elif dataset_name == 'urfunny':
                    sample_id_int = int(sample_id)
                    row = df_train[df_train['id'] == sample_id_int].iloc[0]
                    text = row['text']
                    label = row['label']
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id_int}.wav')
                    audio = read_audio(audio_path)
                    fs_train_data[sample_id_int] = (text, audio, label)

                elif dataset_name == 'meld':
                    d_id = int(sample_id.split('_')[0][3:])
                    u_id = int(sample_id.split('_')[1][3:])
                    row = df_train[(df_train['Dialogue_ID'] == d_id) & (df_train['Utterance_ID'] == u_id)].iloc[0]
                    text = row['Utterance']
                    label = row['Emotion']
                    video_path = os.path.join(raw_data_path, f'train/{sample_id}.mp4')
                    audio_clip = VideoFileClip(video_path).audio
                    audio_clip.write_audiofile(temp_audio, logger=None)
                    audio = read_audio(temp_audio)
                    fs_train_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mosei':
                    row = df_train[df_train['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    v_id, c_id = sample_id.split('/')
                    video_path = os.path.join(raw_data_path, f'raw_video/{v_id}/{c_id}.mp4')
                    audio_clip = VideoFileClip(video_path).audio
                    audio_clip.write_audiofile(temp_audio, logger=None)
                    audio = read_audio(temp_audio)
                    fs_train_data[sample_id] = (text, audio, label)

            except Exception as e:
                print(f"[{dataset_name}] 种子{seed} - 训练样本{sample_id}失败：{e}")
                continue

        # 保存少样本训练pkl
        fs_train_pkl = os.path.join(fs_train_path, f'{seed}.pkl')
        with open(fs_train_pkl, 'wb') as f:
            pickle.dump(fs_train_data, f)
        print(f"[{dataset_name}] 种子{seed} 少样本训练集已保存：{fs_train_pkl}")

        # -------------------- 处理少样本验证集 --------------------
        fs_val_data = {}
        # 读取该种子的验证样本ID列表
        fs_val_list = os.path.join(raw_data_path, 'val_list', f'{seed}.txt')
        if not os.path.exists(fs_val_list):
            print(f"警告：{dataset_name} 种子{seed}的少样本验证列表不存在：{fs_val_list}")
            continue

        with open(fs_val_list, 'r') as f:
            sample_ids = [line.strip() for line in f.readlines()]

        for sample_id in tqdm(sample_ids, desc=f'[{dataset_name}] 种子{seed} - 少样本验证集'):
            try:
                if dataset_name == 'mintrec':
                    row = df_val[df_val['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    s_id, e_id, c_id = sample_id.split('_')
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{s_id}/{e_id}/{c_id}.wav')
                    audio = read_audio(audio_path)
                    fs_val_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mosi':
                    row = df_val[df_val['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    v_id, c_id = sample_id.split('/')
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{v_id}/{c_id}.wav')
                    audio = read_audio(audio_path)
                    fs_val_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mustrad':
                    row = df_val[df_val['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id}.wav')
                    audio = read_audio(audio_path)
                    fs_val_data[sample_id] = (text, audio, label)

                elif dataset_name == 'urfunny':
                    sample_id_int = int(sample_id)
                    row = df_val[df_val['id'] == sample_id_int].iloc[0]
                    text = row['text']
                    label = row['label']
                    audio_path = os.path.join(raw_data_path, f'raw_audio/{sample_id_int}.wav')
                    audio = read_audio(audio_path)
                    fs_val_data[sample_id_int] = (text, audio, label)

                elif dataset_name == 'meld':
                    d_id = int(sample_id.split('_')[0][3:])
                    u_id = int(sample_id.split('_')[1][3:])
                    row = df_val[(df_val['Dialogue_ID'] == d_id) & (df_val['Utterance_ID'] == u_id)].iloc[0]
                    text = row['Utterance']
                    label = row['Emotion']
                    video_path = os.path.join(raw_data_path, f'val/{sample_id}.mp4')
                    audio_clip = VideoFileClip(video_path).audio
                    audio_clip.write_audiofile(temp_audio, logger=None)
                    audio = read_audio(temp_audio)
                    fs_val_data[sample_id] = (text, audio, label)

                elif dataset_name == 'mosei':
                    row = df_val[df_val['id'] == sample_id].iloc[0]
                    text = row['text']
                    label = row['label']
                    v_id, c_id = sample_id.split('/')
                    video_path = os.path.join(raw_data_path, f'raw_video/{v_id}/{c_id}.mp4')
                    audio_clip = VideoFileClip(video_path).audio
                    audio_clip.write_audiofile(temp_audio, logger=None)
                    audio = read_audio(temp_audio)
                    fs_val_data[sample_id] = (text, audio, label)

            except Exception as e:
                print(f"[{dataset_name}] 种子{seed} - 验证样本{sample_id}失败：{e}")
                continue

        # 保存少样本验证pkl
        fs_val_pkl = os.path.join(fs_val_path, f'{seed}.pkl')
        with open(fs_val_pkl, 'wb') as f:
            pickle.dump(fs_val_data, f)
        print(f"[{dataset_name}] 种子{seed} 少样本验证集已保存：{fs_val_pkl}")

    # 清理临时文件
    if temp_audio and os.path.exists(temp_audio):
        os.remove(temp_audio)

# ====================== 各数据集生成函数（统一逻辑） ======================
# def build_mintrec():
#     """生成MIntRec的train/val/test.pkl + 少样本pkl"""
#     dataset_name = 'mintrec'
#     raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/MIntRec'
#     save_path = os.path.join(TARGET_ROOT, dataset_name)

#     # 读取标签文件
#     df_all = pd.read_csv(os.path.join(raw_path, 'label.csv'))
#     df_train = df_all[df_all['mode'] == 'train'].reset_index(drop=True)
#     df_val = df_all[df_all['mode'] == 'val'].reset_index(drop=True)
#     df_test = df_all[df_all['mode'] == 'test'].reset_index(drop=True)

#     # 生成全量train/val/test.pkl
#     generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

#     # 生成少样本pkl（保留原逻辑）
#     generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

# def build_mosi():
#     """生成MOSI的train/val/test.pkl + 少样本pkl"""
#     dataset_name = 'mosi'
#     raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/MOSI'
#     save_path = os.path.join(TARGET_ROOT, dataset_name)

#     # 读取标签文件
#     df_all = pd.read_csv(os.path.join(raw_path, 'label.csv'))
#     df_train = df_all[df_all['mode'] == 'train'].reset_index(drop=True)
#     df_val = df_all[df_all['mode'] == 'val'].reset_index(drop=True)
#     df_test = df_all[df_all['mode'] == 'test'].reset_index(drop=True)

#     # 生成全量train/val/test.pkl
#     generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

#     # 生成少样本pkl
#     generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

# def build_mustrad():
#     """生成MUStARD的train/val/test.pkl + 少样本pkl"""
#     dataset_name = 'mustrad'
#     raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/MUStARD'
#     save_path = os.path.join(TARGET_ROOT, dataset_name)

#     # 读取标签文件
#     df_all = pd.read_csv(os.path.join(raw_path, 'label.csv'))
#     df_train = df_all[df_all['mode'] == 'train'].reset_index(drop=True)
#     df_val = df_all[df_all['mode'] == 'val'].reset_index(drop=True)
#     df_test = df_all[df_all['mode'] == 'test'].reset_index(drop=True)

#     # 生成全量train/val/test.pkl
#     generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

#     # 生成少样本pkl
#     generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

# def build_urfunny():
#     """生成UR-FUNNY的train/val/test.pkl + 少样本pkl"""
#     dataset_name = 'urfunny'
#     raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/UR-FUNNY'
#     save_path = os.path.join(TARGET_ROOT, dataset_name)

#     # 读取标签文件
#     df_all = pd.read_csv(os.path.join(raw_path, 'label.csv'))
#     df_train = df_all[df_all['mode'] == 'train'].reset_index(drop=True)
#     df_val = df_all[df_all['mode'] == 'val'].reset_index(drop=True)
#     df_test = df_all[df_all['mode'] == 'test'].reset_index(drop=True)

#     # 生成全量train/val/test.pkl
#     generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

#     # 生成少样本pkl
#     generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

def build_meld():
    """生成MELD的train/val/test.pkl + 少样本pkl"""
    dataset_name = 'meld'
    raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/MELD'
    save_path = os.path.join(TARGET_ROOT, dataset_name)

    # 读取MELD的拆分文件（无统一label.csv）
    df_train = pd.read_csv(os.path.join(raw_path, 'train_sent_emo.csv'))
    df_val = pd.read_csv(os.path.join(raw_path, 'val_sent_emo.csv'))
    df_test = pd.read_csv(os.path.join(raw_path, 'test_sent_emo.csv'))

    # 生成全量train/val/test.pkl
    generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
    generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
    generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

    # 生成少样本pkl
    generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

# def build_mosei():
#     """生成MOSEI的train/val/test.pkl + 少样本pkl"""
#     dataset_name = 'mosei'
#     raw_path = '/home/sharing/disk2/zhangxiaohan/prompt/backup/Datasets/MOSEI'
#     save_path = os.path.join(TARGET_ROOT, dataset_name)

#     # 读取标签文件
#     df_all = pd.read_csv(os.path.join(raw_path, 'label.csv'))
#     df_train = df_all[df_all['mode'] == 'train'].reset_index(drop=True)
#     df_val = df_all[df_all['mode'] == 'val'].reset_index(drop=True)
#     df_test = df_all[df_all['mode'] == 'test'].reset_index(drop=True)

#     # 生成全量train/val/test.pkl
#     generate_full_split_pkl(df_train, 'train', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_val, 'val', dataset_name, save_path, raw_path)
#     generate_full_split_pkl(df_test, 'test', dataset_name, save_path, raw_path)

#     # 生成少样本pkl
#     generate_few_shot_pkl(dataset_name, save_path, raw_path, df_train, df_val)

# ====================== 主函数：批量生成所有数据集 ======================
if __name__ == "__main__":
    print("===== 开始生成所有数据集的train/val/test.pkl（空张量替代None） =====")
    # 按顺序生成6个数据集
    # build_mintrec()
    # build_mosi()
    # build_mustrad()
    # build_urfunny()
    build_meld()
    # build_mosei()
    print("===== 所有数据集pkl文件生成完成 =====")