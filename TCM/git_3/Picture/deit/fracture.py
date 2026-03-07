import cv2
import os
import numpy as np
import torch
import pandas as pd
from tqdm import trange
import pickle
from transformers import ViTImageProcessor, ViTModel

# **本地DeiT模型路径（优先使用本地路径，也可直接用huggingface在线路径）**
# 在线路径："facebook/deit-base-patch16-224"
DEIT_LOCAL_PATH = "/home/sharing/disk1/CM/deit-base-patch16-224"  # 替换为你的本地DeiT模型路径

# **加载本地DeiT模型（和ViT加载方式完全一致，仅路径不同）**
deit_model = ViTModel.from_pretrained(DEIT_LOCAL_PATH)
deit_processor = ViTImageProcessor.from_pretrained(DEIT_LOCAL_PATH)
deit_model.eval()  # 固定模型为评估模式

# **复用你原有的X光片预处理函数（仅替换processor为deit_processor）**
def preprocess_xray(image_path, view_type="rotated0"):
    """
    读取并预处理X光图像，为不同角度增加专属增强（和ViT预处理逻辑完全一致）
    """
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV 读取是 BGR，转换为 RGB
    
    # 不同角度专属resize/增强（放大角度差异）
    if view_type == "rotated0":
        image = cv2.resize(image, (224, 224))  # 特写图保持原尺寸
        # 特写图增加锐化（突出细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        image = cv2.filter2D(image, -1, kernel)
    else:
        image = cv2.resize(image, (224, 224))

    # **归一化 & 标准化**（DeiT模型所需，和ViT的processor兼容）
    inputs = deit_processor(images=image, return_tensors="pt")  # 转换为 PyTorch 张量
    return inputs["pixel_values"]

# **提取DeiT特征（和ViT特征提取逻辑完全一致，仅模型调用不同）**
def extract_deit_features(image_path, view_type="rotated0"):
    """
    使用DeiT-base-patch16-224提取X光片特征，拼接CLS和Patch特征（和ViT保持一致）
    """
    image_tensor = preprocess_xray(image_path, view_type)  # 获取预处理的图像
    with torch.no_grad():  # 关闭梯度计算，加速推理
        outputs = deit_model(image_tensor)
        cls_feat = outputs.pooler_output  # CLS token (1, 768)
        patch_feat = outputs.last_hidden_state[:, 1:, :].mean(dim=1)  # Patch token均值 (1, 768)
        # 拼接CLS和Patch特征，保留角度特异性（总维度1536，和ViT特征维度一致）
        features = torch.cat([cls_feat, patch_feat], dim=1)
    return features.squeeze(0).numpy()  # 转换为 NumPy 数组

# **复用你原有的批量处理数据集函数（仅替换特征提取函数）**
def process_xray_dataset(csv_path, image_folder, output_file, view_type="rotated0"):
    """
    读取包含X光片路径的CSV文件，批量处理X光片并提取DeiT特征，保存到.pkl文件中。
    """
    df = pd.read_csv(csv_path)  # 读取CSV文件
    xray_features = {}

    for i in trange(len(df)):  # tqdm 进度条
        img_id = int(df.iloc[i][view_type])  # 获取图像ID
        img_path = os.path.join(image_folder, f"{img_id}.jpg")

        if os.path.exists(img_path):
            xray_features[img_id] = extract_deit_features(img_path, view_type)  # 提取DeiT特征

    # **保存特征到.pkl**
    with open(output_file, "wb") as f:
        pickle.dump(xray_features, f)
    print(f"DeiT特征已保存至 {output_file}")
    # 打印特征维度，验证是否和ViT一致
    if xray_features:
        sample_feat = next(iter(xray_features.values()))
        print(f"{view_type} DeiT特征维度: {sample_feat.shape}")  # 预期输出 (1536,)

# **运行程序（路径和你原有ViT代码一致）**
if __name__ == "__main__":
    csv_path = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv"  # CSV文件路径
    image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/rotated0"  # X光片存储路径
    output_file = "/home/zhangxiaohan/Picture/deit/rotated0_deit.pkl"  # DeiT特征输出路径
    view_type = "rotated0"  # 显式指定角度类型

    process_xray_dataset(csv_path, image_folder, output_file, view_type)