import cv2
import os
import numpy as np
import torch
import pandas as pd
from tqdm import trange
import pickle
from transformers import MobileViTImageProcessor, MobileViTForImageClassification
import warnings
warnings.filterwarnings("ignore")

# 设备配置：优先使用GPU，无GPU则用CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# **本地MobileViT模型路径（优先本地，无则自动下载）**
# 若有本地预训练权重，替换为本地路径；无则使用"apple/mobilevit-small"
MOBILEVIT_LOCAL_PATH = "/home/sharing/disk1/CM/mobilevit-small"  # 或你的本地模型路径

# **加载本地MobileViT模型**
mobilevit_model = MobileViTForImageClassification.from_pretrained(MOBILEVIT_LOCAL_PATH)
mobilevit_processor = MobileViTImageProcessor.from_pretrained(MOBILEVIT_LOCAL_PATH)
# 冻结模型参数，仅用于推理
for param in mobilevit_model.parameters():
    param.requires_grad = False
mobilevit_model = mobilevit_model.to(DEVICE)
mobilevit_model.eval()  # 固定模型为评估模式

# **X光片预处理（保留原有角度专属增强逻辑）**
def preprocess_xray(image_path, view_type="rotated0"):
    """
    读取并预处理X光图像，为不同角度增加专属增强
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图片: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV 读取是 BGR，转换为 RGB
    
    # 不同角度专属resize/增强（放大角度差异）
    if view_type == "rotated0":
        image = cv2.resize(image, (224, 224))  # 特写图保持原尺寸
        # 特写图增加锐化（突出细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        image = cv2.filter2D(image, -1, kernel)
    else:
        image = cv2.resize(image, (224, 224))

    # **归一化 & 标准化**（MobileViT模型所需）
    inputs = mobilevit_processor(
        images=image,
        return_tensors="pt",
        do_rescale=True,
        do_normalize=True
    )  # 转换为 PyTorch 张量
    return inputs["pixel_values"].to(DEVICE)

# **提取MobileViT特征（适配MobileViT输出结构）**
def extract_mobilevit_features(image_path, view_type="rotated0"):
    """
    使用MobileViT-Small提取X光片特征，输出固定维度特征向量
    """
    image_tensor = preprocess_xray(image_path, view_type)  # 获取预处理的图像
    with torch.no_grad():  # 关闭梯度计算，加速推理
        # 前向推理，获取模型输出
        outputs = mobilevit_model(image_tensor, output_hidden_states=True)
        # 提取主干网络的特征图（hidden_states最后一层为特征图）
        feature_map = outputs.hidden_states[-1]  # (1, 1024, 8, 8)
        
        # 全局平均池化，将特征图转为固定维度向量 (1, 1024)
        features = torch.mean(feature_map, dim=[2, 3])
    
    # 转换为 NumPy 数组并移除batch维度
    return features.squeeze(0).cpu().numpy()  # (1024,)

# **批量处理数据集（保留原有逻辑）**
def process_xray_dataset(csv_path, image_folder, output_file, view_type="rotated0"):
    """
    读取包含X光片路径的CSV文件，批量处理X光片并提取特征，保存到.pkl文件中。
    """
    df = pd.read_csv(csv_path)  # 读取CSV文件
    xray_features = {}

    for i in trange(len(df)):  # tqdm 进度条
        img_id = int(df.iloc[i][view_type])  # 获取图像ID
        img_path = os.path.join(image_folder, f"{img_id}.jpg")

        if os.path.exists(img_path):
            try:
                xray_features[img_id] = extract_mobilevit_features(img_path, view_type)  # 提取特征
            except Exception as e:
                print(f"\n处理图片 {img_id} 失败: {e}")
                continue

    # **保存特征到.pkl**
    with open(output_file, "wb") as f:
        pickle.dump(xray_features, f)
    print(f"特征已保存至 {output_file}")
    # 打印特征维度，验证是否修改成功
    if xray_features:
        sample_feat = next(iter(xray_features.values()))
        print(f"{view_type} 特征维度: {sample_feat.shape}")

# **运行程序**
if __name__ == "__main__":
    csv_path = "/home/sharing/disk3/zhangxiaohan/Bone/BoneFractureDataset/pic_info.csv"  # CSV文件路径
    image_folder = "/home/sharing/disk3/zhangxiaohan/Bone/BoneFractureDataset/rotated0"  # X光片存储路径
    output_file = "/home/zhangxiaohan/Picture/mobilevit/rotated0_moblievit.pkl"  # 输出特征文件
    view_type = "rotated0"  # 显式指定角度类型

    process_xray_dataset(csv_path, image_folder, output_file, view_type)