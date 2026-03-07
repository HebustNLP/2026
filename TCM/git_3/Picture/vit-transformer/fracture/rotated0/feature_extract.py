

import cv2
import os
import time
import numpy as np
import torch
import pandas as pd
from tqdm import trange
import pickle
import warnings
from transformers import ViTImageProcessor, ViTModel

# 忽略无关警告
warnings.filterwarnings("ignore")

# **本地ViT模型路径**
VIT_LOCAL_PATH = "/home/sharing/disk1/CM/vit_base_patch16_224_in21k"

# **加载本地ViT模型（增加设备适配）**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vit_model = ViTModel.from_pretrained(VIT_LOCAL_PATH).to(device)
vit_processor = ViTImageProcessor.from_pretrained(VIT_LOCAL_PATH)
vit_model.eval()  # 固定模型为评估模式
print(f"模型加载完成，使用设备: {device}")

# **X光片预处理（增加角度专属增强）**
def preprocess_xray(image_path, view_type="rotated0"):
    """
    读取并预处理X光图像，为不同角度增加专属增强
    新增：图像读取失败处理、灰度图适配
    """
    # 读取图像（优先灰度图，适配X光片特性）
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"警告：图像读取失败 -> {image_path}")
        return None
    
    # 转为3通道（适配ViT输入要求）
    image = np.repeat(image[:, :, np.newaxis], 3, axis=2)
    
    # 不同角度专属resize/增强（放大角度差异）
    if view_type == "rotated0":
        image = cv2.resize(image, (224, 224))  # 特写图保持原尺寸
        # 特写图增加锐化（突出细节）
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        image = cv2.filter2D(image, -1, kernel)
    else:
        image = cv2.resize(image, (224, 224))

    # **归一化 & 标准化**（ViT模型所需）
    inputs = vit_processor(images=image, return_tensors="pt")  # 转换为 PyTorch 张量
    return inputs["pixel_values"].to(device)

# **提取ViT特征（保留更多角度信息）**
def extract_vit_features(image_path, view_type="rotated0"):
    """
    使用Vision Transformer (ViT) 提取X光片特征，拼接CLS和Patch特征
    新增：异常处理、维度校验
    """
    image_tensor = preprocess_xray(image_path, view_type)  # 获取预处理的图像
    if image_tensor is None:
        return None
    
    try:
        with torch.no_grad():  # 关闭梯度计算，加速推理
            outputs = vit_model(image_tensor)
            cls_feat = outputs.pooler_output  # CLS token (1, 768)
            patch_feat = outputs.last_hidden_state[:, 1:, :].mean(dim=1)  # Patch token均值 (1, 768)
            # 拼接CLS和Patch特征，保留角度特异性（总维度1536）
            features = torch.cat([cls_feat, patch_feat], dim=1)
        
        # 维度校验
        if features.shape != (1, 1536):
            print(f"警告：特征维度异常 -> 预期(1,1536)，实际{features.shape}，图像路径：{image_path}")
            return None
        
        return features.squeeze(0).cpu().numpy()  # 转换为 NumPy 数组并移到CPU
    except Exception as e:
        print(f"错误：提取特征失败 -> 图像路径：{image_path}，错误信息：{str(e)}")
        return None

# **批量处理数据集**
def process_xray_dataset(csv_path, image_folder, output_file, view_type="rotated0"):
    """
    读取包含X光片路径的CSV文件，批量处理X光片并提取特征，保存到.pkl文件中。
    新增：详细统计信息、有效性校验、耗时统计、路径预检
    """
    # ========== 新增：路径预检 ==========
    print("="*60)
    print("📌 路径预检")
    print("="*60)
    # 检查CSV文件是否存在
    if not os.path.exists(csv_path):
        print(f"❌ CSV文件不存在：{csv_path}")
        return
    else:
        print(f"✅ CSV文件存在：{csv_path}")
    
    # 检查图像文件夹是否存在
    if not os.path.exists(image_folder):
        print(f"❌ 图像文件夹不存在：{image_folder}")
        return
    else:
        print(f"✅ 图像文件夹存在：{image_folder}")
        # 列出文件夹内前5个文件（方便核对文件名格式）
        folder_files = os.listdir(image_folder)[:5]
        print(f"📂 图像文件夹内前5个文件：{folder_files}")
    
    # 初始化统计变量
    start_time = time.time()
    total_samples = 0
    exist_samples = 0
    success_samples = 0
    fail_samples = []
    invalid_dim_samples = []

    # 读取CSV文件（增加异常处理）
    try:
        df = pd.read_csv(csv_path)
        print(f"\n✅ 成功读取CSV文件：{csv_path}，总行数：{len(df)}")
        # 校验列是否存在
        if view_type not in df.columns:
            raise ValueError(f"CSV文件中不存在{view_type}列！现有列：{df.columns.tolist()}")
        else:
            print(f"✅ CSV中存在{view_type}列")
    except Exception as e:
        print(f"\n❌ 读取CSV失败 -> {str(e)}")
        return

    xray_features = {}
    total_samples = len(df)

    # 批量提取特征
    for i in trange(total_samples, desc="提取特征进度"):
        try:
            # 获取图像ID（增加空值/类型校验）
            img_id_val = df.iloc[i][view_type]
            if pd.isna(img_id_val):
                fail_samples.append(f"行{i} - 空ID")
                continue
            img_id = int(img_id_val)
            img_path = os.path.join(image_folder, f"{img_id}.jpg")

            # 检查文件是否存在
            if not os.path.exists(img_path):
                fail_samples.append(f"行{i} - 文件不存在：{img_path}")
                continue
            exist_samples += 1

            # 提取特征
            feat = extract_vit_features(img_path, view_type)
            if feat is None:
                fail_samples.append(f"行{i} - 特征提取失败：{img_id}.jpg")
                continue
            
            # 校验特征维度
            if feat.shape != (1536,):
                invalid_dim_samples.append(f"行{i} - 维度异常：{img_id}.jpg (实际{feat.shape})")
                continue
            
            xray_features[img_id] = feat
            success_samples += 1
        except Exception as e:
            fail_samples.append(f"行{i} - 未知错误：{str(e)}")
            continue

    # 保存特征到.pkl
    try:
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "wb") as f:
            pickle.dump(xray_features, f)
        print(f"\n✅ 特征文件已保存至：{output_file}")
    except Exception as e:
        print(f"\n❌ 保存特征失败：{str(e)}")
        return

    # ========== 输出详细的有效性校验报告 ==========
    print("\n" + "="*60)
    print("📊 特征提取有效性报告")
    print("="*60)
    # 1. 基础统计
    print(f"📋 基础信息：")
    print(f"   - 角度类型：{view_type}")
    print(f"   - CSV总样本数：{total_samples}")
    print(f"   - 图像文件存在数：{exist_samples} ({exist_samples/total_samples*100:.2f}%)")
    print(f"   - 特征提取成功数：{success_samples} ({success_samples/total_samples*100:.2f}%)")
    print(f"   - 提取失败数：{len(fail_samples)}")
    print(f"   - 维度异常数：{len(invalid_dim_samples)}")
    
    # 2. 特征维度校验
    if xray_features:
        sample_feat = next(iter(xray_features.values()))
        print(f"\n📏 特征维度校验：")
        print(f"   - 单样本特征维度：{sample_feat.shape} (预期(1536,))")
        print(f"   - 特征数据类型：{sample_feat.dtype} (预期float32)")
        print(f"   - 特征值范围：[{np.min(sample_feat):.4f}, {np.max(sample_feat):.4f}]")
    else:
        print(f"\n📏 特征维度校验：无有效特征！")
    
    # 3. 耗时统计
    end_time = time.time()
    total_time = end_time - start_time
    print(f"\n⏱️  耗时统计：")
    print(f"   - 总耗时：{total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    if success_samples > 0:
        print(f"   - 单样本平均耗时：{total_time/success_samples:.4f} 秒/样本")
    
    # 4. 失败详情（可选输出）
    if fail_samples:
        print(f"\n❌ 失败详情（前10条）：")
        for idx, fail_info in enumerate(fail_samples[:10]):
            print(f"   {idx+1}. {fail_info}")
        if len(fail_samples) > 10:
            print(f"   ... 还有 {len(fail_samples)-10} 条失败记录")
    
    # 5. 维度异常详情
    if invalid_dim_samples:
        print(f"\n⚠️  维度异常详情：")
        for idx, dim_info in enumerate(invalid_dim_samples):
            print(f"   {idx+1}. {dim_info}")
    
    # 6. PKL文件校验
    try:
        # 读取pkl文件验证是否可正常加载
        with open(output_file, "rb") as f:
            test_load = pickle.load(f)
        print(f"\n📁 PKL文件有效性：")
        print(f"   - 文件大小：{os.path.getsize(output_file)/1024/1024:.2f} MB")
        print(f"   - 加载后样本数：{len(test_load)}")
        print(f"   - 加载状态：✅ 正常（可读取）")
    except Exception as e:
        print(f"\n📁 PKL文件有效性：❌ 加载失败 - {str(e)}")
    
    print("="*60)

# **运行程序**
if __name__ == "__main__":
    # ========== 修正所有ratated0为rotated0 ==========
    csv_path = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv"  # CSV文件路径
    image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/rotated0"  # 修正：ratated0 → rotated0
    output_file = "/home/zhangxiaohan/Picture/vit-transformer/fracture/rotated0/rotated0.pkl"  # 修正：ratated0 → rotated0
    view_type = "rotated0"  # 修正：ratated0 → rotated0（需确保CSV列名也是rotated0）

    # 执行特征提取并输出详细报告
    process_xray_dataset(csv_path, image_folder, output_file, view_type)