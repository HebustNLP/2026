import os
import re
import torch
import csv
import numpy as np
from PIL import Image
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
)
from transformers import AutoFeatureExtractor, Swinv2Model

# ===================== 配置参数 =====================
# 基础路径设置
local_model_path = "/home/sharing/disk1/CM/swinv2-large-patch4"
image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/rotated0"
output_pkl_path = "/home/zhangxiaohan/Picture/swin-transformer/rotated0/rotated0.pkl"
label_file = "/home/zhangxiaohan/Picture/swin-transformer/labels_rotated0.txt"
# CSV输出路径（可自行修改）
output_csv_path = "/home/zhangxiaohan/Picture/swin-transformer/rotated0.csv"
# 实验配置
VIEW_NAME = "rotated0"  # 对应csv中的view列
SEED = 2023  # 对应csv中的seed列
NUM_RUNS = 10  # 对应csv中的fold列（1~NUM_RUNS）
TEST_SIZE = 0.2  # 测试集比例
# ===================== 配置结束 =====================

# 加载模型和特征提取器
extractor = AutoFeatureExtractor.from_pretrained(local_model_path)
model = Swinv2Model.from_pretrained(local_model_path)
model.eval()

# 提取图像编号，用于排序
def extract_number(filename):
    numbers = re.findall(r'\d+', filename)
    return int(numbers[0]) if numbers else -1

# 获取图像文件
image_files = sorted([
    f for f in os.listdir(image_folder)
    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
], key=extract_number)

# 读取标签文件
label_dict = {}
with open(label_file, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            label_dict[parts[0]] = int(parts[1])

# 特征提取
features_list = []
labels = []
for file_name in image_files:
    image_path = os.path.join(image_folder, file_name)
    if file_name not in label_dict:
        print(f"⚠️ 找不到标签: {file_name}，跳过")
        continue
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"跳过无法读取的图像 {file_name}：{e}")
        continue

    inputs = extractor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(** inputs)
        feature_vector = outputs.last_hidden_state[:, 0, :].squeeze(0)

    features_list.append({
        "name": file_name,
        "feature": feature_vector.cpu()
    })
    labels.append(label_dict[file_name])

# 保存特征
os.makedirs(os.path.dirname(output_pkl_path), exist_ok=True)
with open(output_pkl_path, "wb") as f:
    pickle.dump(features_list, f)

print(f"\n✅ 共提取图像数: {len(features_list)}，特征保存至: {output_pkl_path}")

# 准备分类数据
X = np.stack([item['feature'].numpy() for item in features_list])
y = np.array(labels)

# 初始化CSV结果列表（包含表头）
csv_header = ["view", "seed", "fold", "acc", "precision_weighted", 
              "recall_weighted", "f1_weighted", "kappa", "f1_macro", 
              "f1_micro", "status"]
csv_results = [csv_header]

# 多次随机训练 + 计算完整评估指标
for fold in range(1, NUM_RUNS + 1):
    try:
        # 划分训练/测试集（无固定random_state，保证随机性）
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=None
        )
        
        # 训练MLP分类器
        clf = MLPClassifier(
            hidden_layer_sizes=(128,), 
            max_iter=300, 
            random_state=None
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        # 计算各项评估指标
        acc = accuracy_score(y_test, y_pred)
        precision_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        kappa = cohen_kappa_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)
        
        # 构造当前fold的结果行
        result_row = [
            VIEW_NAME,          # view列
            SEED,               # seed列
            fold,               # fold列
            acc,                # acc列
            precision_weighted, # precision_weighted列
            recall_weighted,    # recall_weighted列
            f1_weighted,        # f1_weighted列
            kappa,              # kappa列
            f1_macro,           # f1_macro列
            f1_micro,           # f1_micro列
            "success"           # status列
        ]
        csv_results.append(result_row)
        
        # 打印当前fold结果
        print(f"\n📌 Fold {fold}/{NUM_RUNS} 结果:")
        print(f"准确率(acc): {acc:.4f} | 加权精确率: {precision_weighted:.4f} | 加权召回率: {recall_weighted:.4f}")
        print(f"加权F1: {f1_weighted:.4f} | Kappa: {kappa:.4f} | 宏F1: {f1_macro:.4f} | 微F1: {f1_micro:.4f}")
        
    except Exception as e:
        # 捕获异常，标记status为failed
        error_row = [
            VIEW_NAME, SEED, fold, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"failed: {str(e)}"
        ]
        csv_results.append(error_row)
        print(f"\n❌ Fold {fold}/{NUM_RUNS} 执行失败: {e}")

# 保存CSV文件
os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
with open(output_csv_path, "w", newline='', encoding='utf-8') as f:
    csv_writer = csv.writer(f)
    csv_writer.writerows(csv_results)

# 输出汇总信息
success_folds = sum(1 for row in csv_results[1:] if row[-1] == "success")
print(f"\n🏆 训练完成 | 成功Fold数: {success_folds}/{NUM_RUNS}")
print(f"📄 CSV结果已保存至: {output_csv_path}")

# 计算并输出最高/平均准确率
if success_folds > 0:
    acc_list = [row[3] for row in csv_results[1:] if row[-1] == "success"]
    best_acc = max(acc_list)
    avg_acc = np.mean(acc_list)
    print(f"📊 最高准确率: {best_acc:.4f} | 平均准确率: {avg_acc:.4f}")