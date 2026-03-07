import os
import re
import torch
import csv
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import pickle
import random
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from transformers import AutoImageProcessor, Swinv2Model
import torch.nn.functional as F

# ===================== 配置参数 =====================
# 基础路径设置
local_model_path = "/home/sharing/disk1/CM/swinv2-large-patch4"
image_folder = "/home/sharing/disk3/zhangxiaohan/chapter3/Guizhoudata/rotated0"
output_pkl_path = "/home/zhangxiaohan/Picture/swin-transformer/rotated0/closeup.pkl"
label_file = "/home/zhangxiaohan/Picture/swin-transformer/labels_closeup.txt"
output_csv_path = "/home/zhangxiaohan/Picture/swin-transformer/closeup_results.csv"

# 实验配置
VIEW_NAME = "rotated0"
SEED_LIST = [2022,2023, 2024, 2025,2026,2027,2028,2029,2030]
NUM_RUNS_PER_SEED = 5
TEST_SIZE = 0.2  # 降低测试集比例（小样本更适配0.2）

# 核心优化配置
USE_STRATIFIED_SPLIT = True
USE_FEATURE_SCALING = True
USE_ADVANCED_CLASSIFIER = True
CLASSIFIER_TYPE = "SVM"  # 保持SVM，重点调优
AUGMENT_FEATURES = False  # 关闭特征融合（减少维度冗余）
USE_PCA = True  # PCA降维（解决高维特征过拟合）
PCA_VARIANCE = 0.95  # 保留95%方差
USE_GRID_SEARCH = True  # SVM超参数网格搜索
USE_STRONG_IMAGE_AUG = True  # 增强图像数据增广
# ===================== 配置结束 =====================

# 设置全局随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# 加载模型和图像处理器
processor = AutoImageProcessor.from_pretrained(local_model_path)
model = Swinv2Model.from_pretrained(local_model_path)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 提取图像编号
def extract_number(filename):
    numbers = re.findall(r'\d+', filename)
    return int(numbers[0]) if numbers else -1

# 增强版图像增广（提升特征鲁棒性）
def augment_image_strong(image):
    aug_list = []
    # 基础亮度/对比度/锐度调整
    aug_list.append(ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2)))
    aug_list.append(ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2)))
    aug_list.append(ImageEnhance.Sharpness(image).enhance(random.uniform(0.7, 1.3)))
    
    # 随机翻转/旋转（轻度）
    if random.random() < 0.5:
        aug_list.append(ImageOps.flip(image))
    if random.random() < 0.5:
        aug_list.append(ImageOps.mirror(image))
    if random.random() < 0.3:
        angle = random.uniform(-5, 5)
        aug_list.append(image.rotate(angle, expand=False))
    
    # 随机选择一种增广
    return random.choice(aug_list)

# 特征提取（简化版，仅用CLS Token，避免维度冗余）
def extract_enhanced_features(image, processor, model):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        # 仅使用CLS Token特征（维度1536）
        cls_feature = outputs.last_hidden_state[:, 0, :].squeeze(0)
        # 特征归一化
        cls_feature = F.normalize(cls_feature, p=2, dim=0)
        return cls_feature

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

# 统计类别分布
label_counts = {}
for fname, lbl in label_dict.items():
    label_counts[lbl] = label_counts.get(lbl, 0) + 1
print(f"📊 类别分布: {label_counts}")

# 特征提取（带增强）
features_list = []
labels = []
print("\n🚀 开始提取特征（带图像增广）...")
for idx, file_name in enumerate(image_files):
    if idx % 50 == 0:
        print(f"进度: {idx}/{len(image_files)}")
    
    image_path = os.path.join(image_folder, file_name)
    if file_name not in label_dict:
        print(f"⚠️ 找不到标签: {file_name}，跳过")
        continue
    try:
        image = Image.open(image_path).convert("RGB")
        # 图像增广（提升鲁棒性）
        if USE_STRONG_IMAGE_AUG and random.random() < 0.5:
            image = augment_image_strong(image)
    except Exception as e:
        print(f"跳过无法读取的图像 {file_name}：{e}")
        continue

    feature_vector = extract_enhanced_features(image, processor, model)
    features_list.append({
        "name": file_name,
        "feature": feature_vector.cpu()
    })
    labels.append(label_dict[file_name])

# 保存特征
os.makedirs(os.path.dirname(output_pkl_path), exist_ok=True)
with open(output_pkl_path, "wb") as f:
    pickle.dump(features_list, f)

print(f"\n✅ 共提取图像数: {len(features_list)}，特征维度: 1536")

# 准备分类数据
if len(features_list) > 0:
    X = np.stack([item['feature'].numpy() for item in features_list])
    y = np.array(labels)
else:
    print("❌ 无有效特征数据，跳过分类训练")
    X = np.array([])
    y = np.array([])

# 初始化CSV结果
csv_header = ["view", "seed", "fold", "acc", "precision_weighted", 
              "recall_weighted", "f1_weighted", "kappa", "f1_macro", 
              "f1_micro", "status"]
csv_results = [csv_header]

# 优化的分类器构建函数（重点调优SVM）
def get_optimized_classifier(seed, X_train, y_train):
    if CLASSIFIER_TYPE == "SVM":
        # SVM超参数网格搜索（小样本最优参数）
        if USE_GRID_SEARCH and len(X_train) > 10:
            print(f"\n🔍 种子 {seed} 进行SVM超参数搜索...")
            # 定义搜索空间（小样本适配）
            param_grid = {
                'C': [0.1, 1, 5, 10, 20],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf', 'linear'],
                'class_weight': ['balanced', None]
            }
            # 网格搜索（5折交叉验证）
            grid_search = GridSearchCV(
                SVC(random_state=seed, probability=True),
                param_grid,
                cv=min(5, len(X_train)//2),  # 适配小样本
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            best_svm = grid_search.best_estimator_
            print(f"✅ 最优SVM参数: {grid_search.best_params_}")
            return best_svm
        else:
            # 小样本默认最优参数
            return SVC(
                kernel='rbf',
                C=5.0,
                gamma='scale',
                class_weight='balanced',
                probability=True,
                random_state=seed
            )
    
    elif CLASSIFIER_TYPE == "GB":
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            min_samples_split=2,
            subsample=0.8,
            random_state=seed
        )
    elif CLASSIFIER_TYPE == "RF":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=2,
            class_weight='balanced',
            random_state=seed,
            n_jobs=-1
        )
    elif CLASSIFIER_TYPE == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            alpha=0.01,  # 增强正则化
            batch_size=16,
            learning_rate_init=0.001,
            random_state=seed
        )

# 多种子循环训练
total_success_folds = 0
seed_metrics = {}

if len(X) > 0 and len(y) > 0:
    for seed in SEED_LIST:
        print(f"\n{'='*50}")
        print(f"📌 开始种子 {seed} 的 {NUM_RUNS_PER_SEED} 折训练")
        print(f"{'='*50}")
        
        set_seed(seed)
        seed_acc_list = []
        seed_kappa_list = []
        
        # 特征预处理（标准化+PCA）
        if USE_FEATURE_SCALING:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = X
        
        # PCA降维（解决高维特征过拟合）
        if USE_PCA and len(X_scaled) > 10:
            pca = PCA(n_components=PCA_VARIANCE, random_state=seed)
            X_processed = pca.fit_transform(X_scaled)
            print(f"🔧 PCA降维完成: 原维度 {X_scaled.shape[1]} → 新维度 {X_processed.shape[1]}")
        else:
            X_processed = X_scaled
        
        # 分层抽样
        if USE_STRATIFIED_SPLIT:
            n_splits = min(NUM_RUNS_PER_SEED, len(X_processed))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            fold_generator = skf.split(X_processed, y)
        else:
            fold_generator = [
                train_test_split(np.arange(len(X_processed)), test_size=TEST_SIZE, random_state=seed+i)
                for i in range(NUM_RUNS_PER_SEED)
            ]
        
        # 单种子多折训练
        for fold_idx, (train_idx, test_idx) in enumerate(fold_generator, 1):
            try:
                X_train, X_test = X_processed[train_idx], X_processed[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                if len(X_train) == 0 or len(X_test) == 0:
                    raise ValueError("训练/测试集为空")
                
                # 获取优化后的分类器
                if USE_ADVANCED_CLASSIFIER:
                    clf = get_optimized_classifier(seed, X_train, y_train)
                else:
                    clf = SVC(random_state=seed, class_weight='balanced')
                
                # 训练
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)
                
                # 计算指标
                acc = accuracy_score(y_test, y_pred)
                precision_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                kappa = cohen_kappa_score(y_test, y_pred)
                f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
                f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)
                
                # 保存结果
                seed_acc_list.append(acc)
                seed_kappa_list.append(kappa)
                result_row = [
                    VIEW_NAME, seed, fold_idx, acc, precision_weighted,
                    recall_weighted, f1_weighted, kappa, f1_macro, f1_micro, "success"
                ]
                csv_results.append(result_row)
                total_success_folds += 1
                
                print(f"\n📌 Seed {seed} - Fold {fold_idx}/{NUM_RUNS_PER_SEED} 结果:")
                print(f"准确率(acc): {acc:.4f} | 加权F1: {f1_weighted:.4f} | Kappa: {kappa:.4f}")
                
            except Exception as e:
                error_row = [
                    VIEW_NAME, seed, fold_idx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"failed: {str(e)}"
                ]
                csv_results.append(error_row)
                print(f"\n❌ Seed {seed} - Fold {fold_idx}/{NUM_RUNS_PER_SEED} 执行失败: {e}")
        
        # 种子汇总
        if len(seed_acc_list) > 0:
            seed_metrics[seed] = {
                "avg_acc": np.mean(seed_acc_list),
                "std_acc": np.std(seed_acc_list),
                "best_acc": max(seed_acc_list),
                "avg_kappa": np.mean(seed_kappa_list),
                "success_folds": len(seed_acc_list)
            }
        else:
            seed_metrics[seed] = {
                "avg_acc": 0.0, "std_acc": 0.0, "best_acc": 0.0, "avg_kappa": 0.0, "success_folds": 0
            }
        
        print(f"\n📊 Seed {seed} 汇总结果:")
        print(f"平均准确率: {seed_metrics[seed]['avg_acc']:.4f} ± {seed_metrics[seed]['std_acc']:.4f}")
        print(f"最高准确率: {seed_metrics[seed]['best_acc']:.4f}")

else:
    # 无数据处理
    for seed in SEED_LIST:
        for fold_idx in range(1, NUM_RUNS_PER_SEED+1):
            error_row = [
                VIEW_NAME, seed, fold_idx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "failed: 无有效特征数据"
            ]
            csv_results.append(error_row)
        seed_metrics[seed] = {
            "avg_acc": 0.0, "std_acc": 0.0, "best_acc": 0.0, "avg_kappa": 0.0, "success_folds": 0
        }
    print("\n❌ 无有效数据，无法进行训练")

# 保存CSV
os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
with open(output_csv_path, "w", newline='', encoding='utf-8') as f:
    csv_writer = csv.writer(f)
    csv_writer.writerows(csv_results)

# 全量汇总
total_folds = len(SEED_LIST) * NUM_RUNS_PER_SEED
print(f"\n{'='*60}")
print(f"🏆 全量训练完成 | 总折数: {total_folds} | 成功折数: {total_success_folds}")
print(f"📄 CSV结果已保存至: {output_csv_path}")
print(f"{'='*60}")

# 详细汇总
print("\n📊 各种子详细指标汇总:")
all_avg_acc = []
all_best_acc = []
all_kappa = []
for seed in SEED_LIST:
    print(f"\nSeed {seed}:")
    print(f"  - 平均准确率: {seed_metrics[seed]['avg_acc']:.4f} ± {seed_metrics[seed]['std_acc']:.4f}")
    print(f"  - 最高准确率: {seed_metrics[seed]['best_acc']:.4f}")
    print(f"  - 平均Kappa值: {seed_metrics[seed]['avg_kappa']:.4f}")
    print(f"  - 成功折数: {seed_metrics[seed]['success_folds']}/{NUM_RUNS_PER_SEED}")
    
    if seed_metrics[seed]['success_folds'] > 0:
        all_avg_acc.append(seed_metrics[seed]['avg_acc'])
        all_best_acc.append(seed_metrics[seed]['best_acc'])
        all_kappa.append(seed_metrics[seed]['avg_kappa'])

# 全局汇总
if len(all_avg_acc) > 0:
    print(f"\n{'='*60}")
    print(f"🌐 全局汇总结果（{CLASSIFIER_TYPE}分类器）:")
    print(f"所有种子平均准确率: {np.mean(all_avg_acc):.4f} ± {np.std(all_avg_acc):.4f}")
    print(f"所有种子最高准确率: {np.max(all_best_acc):.4f}")
    print(f"所有种子Kappa均值: {np.mean(all_kappa):.4f}")
    print(f"{'='*60}")