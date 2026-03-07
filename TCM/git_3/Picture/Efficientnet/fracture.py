import cv2
import os
import numpy as np
import torch
import pandas as pd
from tqdm import trange
import pickle
from transformers import AutoImageProcessor, EfficientNetForImageClassification

# **本地EfficientNet-B0模型路径（优先本地，也可直接用在线路径）**
# 在线路径："google/efficientnet-b0"
EFFICIENTNET_B0_LOCAL_PATH = "/home/sharing/disk1/CM/efficientnet-b0"  # 替换为你的本地模型路径

# **加载本地EfficientNet-B0模型（和ResNet50加载逻辑一致）**
efficientnet_processor = AutoImageProcessor.from_pretrained(EFFICIENTNET_B0_LOCAL_PATH)
efficientnet_model = EfficientNetForImageClassification.from_pretrained(EFFICIENTNET_B0_LOCAL_PATH)
efficientnet_model.eval()  # 固定模型为评估模式

# **X光片预处理函数（适配EfficientNet-B0的224x224输入尺寸）**
def preprocess_xray(image_path, view_type="rotated0"):
    """
    读取并预处理X光图像，保留你原有增强逻辑，适配EfficientNet-B0输入
    """
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV 读取是 BGR，转换为 RGB
    
    # 不同角度专属resize/增强（EfficientNet-B0默认输入224x224，无需调整尺寸）
    if view_type == "rotated0":
        image = cv2.resize(image, (224, 224))  # B0默认输入尺寸
        # 特写图增加锐化（突出细节，复用你原有逻辑）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        image = cv2.filter2D(image, -1, kernel)
    else:
        image = cv2.resize(image, (224, 224))

    # **归一化 & 标准化**（EfficientNet-B0模型专用processor）
    inputs = efficientnet_processor(images=image, return_tensors="pt")  # 转换为 PyTorch 张量
    return inputs["pixel_values"]

# **提取EfficientNet-B0特征（CNN特征提取逻辑）**
def extract_efficientnet_b0_features(image_path, view_type="rotated0"):
    """
    使用EfficientNet-B0提取X光片特征，取最后一层隐藏层空间均值池化特征
    """
    image_tensor = preprocess_xray(image_path, view_type)  # 获取预处理的图像
    with torch.no_grad():  # 关闭梯度计算，加速推理
        # 输出隐藏层以获取特征
        outputs = efficientnet_model(image_tensor, output_hidden_states=True)
        # EfficientNet-B0最后一层隐藏层形状：(1, 1280, 7, 7)，对空间维度做均值池化
        features = outputs.hidden_states[-1].mean(dim=[2, 3])  # 池化后维度(1, 1280)
    return features.squeeze(0).numpy()  # 转换为 NumPy 数组

# **复用你原有的批量处理数据集函数（仅替换特征提取函数）**
def process_xray_dataset(csv_path, image_folder, output_file, view_type="rotated0"):
    """
    读取包含X光片路径的CSV文件，批量处理X光片并提取EfficientNet-B0特征，保存到.pkl文件中。
    """
    df = pd.read_csv(csv_path)  # 读取CSV文件
    xray_features = {}

    for i in trange(len(df)):  # tqdm 进度条
        img_id = int(df.iloc[i][view_type])  # 获取图像ID
        img_path = os.path.join(image_folder, f"{img_id}.jpg")

        if os.path.exists(img_path):
            xray_features[img_id] = extract_efficientnet_b0_features(img_path, view_type)  # 提取EfficientNet-B0特征

    # **保存特征到.pkl**
    with open(output_file, "wb") as f:
        pickle.dump(xray_features, f)
    print(f"EfficientNet-B0特征已保存至 {output_file}")
    # 打印特征维度，验证EfficientNet-B0特征维度（预期输出 (1280,)）
    if xray_features:
        sample_feat = next(iter(xray_features.values()))
        print(f"{view_type} EfficientNet-B0特征维度: {sample_feat.shape}")

# **运行程序（路径和你原有代码一致）**
if __name__ == "__main__":
    csv_path = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv"  # CSV文件路径
    image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/rotated0"  # X光片存储路径
    output_file = "/home/zhangxiaohan/Picture/Efficientnet/rotated0_efficientnet.pkl"  # B0特征输出路径
    view_type = "rotated0"  # 显式指定角度类型

    process_xray_dataset(csv_path, image_folder, output_file, view_type)