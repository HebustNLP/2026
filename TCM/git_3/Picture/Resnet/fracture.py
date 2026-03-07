import cv2
import os
import numpy as np
import torch
import pandas as pd
from tqdm import trange
import pickle
# 替换ResNet50对应的模型和处理器
from transformers import AutoImageProcessor, ResNetForImageClassification

# **本地ResNet50模型路径（优先使用本地路径，也可直接用huggingface在线路径）**
# 在线路径："microsoft/resnet-50"
RESNET50_LOCAL_PATH = "/home/sharing/disk1/CM/resnet50"  # 替换为你的本地ResNet50模型路径

# **加载本地ResNet50模型（适配ResNet的加载方式）**
resnet50_processor = AutoImageProcessor.from_pretrained(RESNET50_LOCAL_PATH)
resnet50_model = ResNetForImageClassification.from_pretrained(RESNET50_LOCAL_PATH)
resnet50_model.eval()  # 固定模型为评估模式

# **复用原有的X光片预处理函数（仅替换processor为resnet50_processor）**
def preprocess_xray(image_path, view_type="rotated0"):
    """
    读取并预处理X光图像，为不同角度增加专属增强（保留原有预处理逻辑）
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

    # **归一化 & 标准化**（ResNet50模型所需）
    inputs = resnet50_processor(images=image, return_tensors="pt")  # 转换为 PyTorch 张量
    return inputs["pixel_values"]

# **提取ResNet50特征（适配CNN的特征提取逻辑）**
def extract_resnet50_features(image_path, view_type="rotated0"):
    """
    使用ResNet50提取X光片特征，取最后一层隐藏层的空间均值作为特征
    """
    image_tensor = preprocess_xray(image_path, view_type)  # 获取预处理的图像
    with torch.no_grad():  # 关闭梯度计算，加速推理
        # 输出隐藏层以获取特征，ResNet的特征在hidden_states中
        outputs = resnet50_model(image_tensor, output_hidden_states=True)
        # 取最后一层隐藏层，对空间维度（H/W）做均值池化，得到全局特征
        # ResNet50最后一层隐藏层形状：(1, 2048, 7, 7)，池化后为(1, 2048)
        features = outputs.hidden_states[-1].mean(dim=[2, 3])
    return features.squeeze(0).numpy()  # 转换为 NumPy 数组

# **复用原有的批量处理数据集函数（仅替换特征提取函数）**
def process_xray_dataset(csv_path, image_folder, output_file, view_type="rotated0"):
    """
    读取包含X光片路径的CSV文件，批量处理X光片并提取ResNet50特征，保存到.pkl文件中。
    """
    df = pd.read_csv(csv_path)  # 读取CSV文件
    xray_features = {}

    for i in trange(len(df)):  # tqdm 进度条
        img_id = int(df.iloc[i][view_type])  # 获取图像ID
        img_path = os.path.join(image_folder, f"{img_id}.jpg")

        if os.path.exists(img_path):
            xray_features[img_id] = extract_resnet50_features(img_path, view_type)  # 提取ResNet50特征

    # **保存特征到.pkl**
    with open(output_file, "wb") as f:
        pickle.dump(xray_features, f)
    print(f"ResNet50特征已保存至 {output_file}")
    # 打印特征维度，验证ResNet50特征维度（预期输出 (2048,)）
    if xray_features:
        sample_feat = next(iter(xray_features.values()))
        print(f"{view_type} ResNet50特征维度: {sample_feat.shape}")

# **运行程序（保留你原有的文件路径）**
if __name__ == "__main__":
    csv_path = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv"  # CSV文件路径
    image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/rotated0"  # X光片存储路径
    output_file = "/home/zhangxiaohan/Picture/Resnet/rotated0_resnet50.pkl"  # ResNet50特征输出路径
    view_type = "rotated0"  # 显式指定角度类型

    process_xray_dataset(csv_path, image_folder, output_file, view_type)