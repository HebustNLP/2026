import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score
import re
import csv
import random

# ---------- 设置随机种子 ----------
def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"✅ 所有随机种子已手动设置为: {seed}")

# ---------- 加载函数（重点修复标签处理） ----------
def load_features(pkl_file):
    try:
        with open(pkl_file, 'rb') as f:
            features = pickle.load(f)
        return features
    except Exception as e:
        print(f"加载文件 {pkl_file} 时发生错误: {e}")
        return None

def load_labels(label_file):
    """
    加载标签文件，自动适配编码，并校验标签有效性
    """
    encodings = ['utf-8', 'utf-16', 'gbk', 'gb2312', 'latin-1']
    for encoding in encodings:
        try:
            with open(label_file, 'r', encoding=encoding) as f:
                lines = f.readlines()
                if len(lines) <= 1:
                    print(f"警告：{label_file} 仅包含表头，无标签数据！")
                    return []
                
                # 第一步：读取原始标签，不急于减1
                raw_labels = []
                for idx, line in enumerate(lines[1:]):
                    line = line.strip()
                    if not line:
                        print(f"警告：第{idx+2}行标签为空，已跳过")
                        continue
                    try:
                        raw_label = int(line)
                        raw_labels.append(raw_label)
                    except ValueError:
                        print(f"警告：第{idx+2}行标签 '{line}' 不是数字，已跳过")
                        continue
                
                # 第二步：校验原始标签范围，确保减1后非负
                if not raw_labels:
                    print(f"错误：{label_file} 无有效标签数据")
                    return None
                
                min_raw = min(raw_labels)
                max_raw = max(raw_labels)
                print(f"原始标签范围: [{min_raw}, {max_raw}]，有效标签数: {len(raw_labels)}")
                
                # 只有当原始标签最小值 >=1 时才减1，避免负数
                if min_raw >= 1:
                    labels = [x - 1 for x in raw_labels]
                    print(f"标签已减1，新范围: [{min(labels)}, {max(labels)}]")
                else:
                    labels = raw_labels
                    print(f"原始标签最小值<1，未减1，标签范围: [{min(labels)}, {max(labels)}]")
                
                return labels
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"使用 {encoding} 加载 {label_file} 时发生错误: {e}")
            continue
    print(f"❌ 所有编码格式均无法加载标签文件 {label_file}")
    return None

def concatenate_input_feature(image_feat1):
    concatenated = []
    for i in range(len(image_feat1)):
        feature = image_feat1[i][1]
        if not isinstance(feature, np.ndarray):
            raise TypeError(f"第{i}个特征不是numpy数组，类型为 {type(feature)}")
        f_img1 = feature.reshape(-1)
        concatenated.append(f_img1)
    return np.stack(concatenated)

# ---------- 模型定义 ----------
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_layers, num_classes):
        super(MLPClassifier, self).__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            # 增加Dropout防止过拟合，同时减少内存占用
            layers.append(nn.Dropout(0.2))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ---------- 模型保存 ----------
def save_best_model(model, acc, model_dir="saved_models", filename_prefix="rotated0_best_model"):
    os.makedirs(model_dir, exist_ok=True)
    pattern = os.path.join(model_dir, f"{filename_prefix}_*.pth")
    existing_models = glob.glob(pattern)

    best_acc = 0.0
    for path in existing_models:
        match = re.search(rf"{filename_prefix}_(\d+\.\d+)\.pth", os.path.basename(path))
        if match:
            try:
                model_acc = float(match.group(1))
                if model_acc > best_acc:
                    best_acc = model_acc
            except:
                continue

    print(f"当前准确率: {acc:.4f}，历史最佳准确率: {best_acc:.4f}")
    if acc > best_acc:
        for path in existing_models:
            os.remove(path)
        new_model_path = os.path.join(model_dir, f"{filename_prefix}_{acc:.4f}.pth")
        torch.save({
            "model_state_dict": model.state_dict(),
            "accuracy": acc
        }, new_model_path)
        print(f"✅ 当前模型已保存为: {new_model_path}")
    else:
        print("⚠️ 当前模型未超过最佳准确率，不保存。")

# ---------- 保存评估指标 ----------
def save_metrics_to_csv(csv_save_path, metrics_data):
    csv_dir = os.path.dirname(csv_save_path)
    if csv_dir and not os.path.exists(csv_dir):
        os.makedirs(csv_dir, exist_ok=True)

    csv_header = ["view", "seed", "fold", "acc", "precision_weighted", "recall_weighted", "f1_weighted", "kappa", "f1_macro", "f1_micro", "status"]
    with open(csv_save_path, 'w', encoding='utf-8', newline='') as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_header)
        csv_writer.writeheader()
        for row_data in metrics_data:
            csv_writer.writerow(row_data)
    print(f"\n📊 评估指标已保存到: {csv_save_path}")

# ---------- 主函数（重点修复类别数计算+内存优化） ----------
def main():
    # 配置参数
    manual_seeds = [2023, 2024, 2025,2026,2027,2028,2029,2030]
    n_folds_per_seed = 3
    view_name = "rotated0"

    # 路径配置
    image_feat1_path = '/home/zhangxiaohan/Picture/med-flamingo/rotated0.pkl'
    label_path = '/home/zhangxiaohan/Picture/med-flamingo/rotated0_labels.txt'
    csv_save_path = '/home/zhangxiaohan/Picture/med-flamingo/rotated0_results.csv'

    # 加载数据
    image_feat1 = load_features(image_feat1_path)
    labels = load_labels(label_path)

    # 数据校验
    if image_feat1 is None:
        print(f"❌ 特征文件加载失败")
        return
    if labels is None or len(labels) == 0:
        print(f"❌ 标签加载失败或无有效标签")
        return
    if len(image_feat1) != len(labels):
        print(f"❌ 特征数({len(image_feat1)})与标签数({len(labels)})不匹配")
        return
    
    # 关键修复：正确计算类别数（最大值+1，确保覆盖所有标签）
    max_label = max(labels)
    num_classes = max_label + 1
    print(f"样本数: {len(labels)} | 标签范围: [{min(labels)}, {max_label}] | 类别数: {num_classes}")

    # 特征拼接
    input_feature = concatenate_input_feature(image_feat1)

    # 内存优化：清空无用变量
    del image_feat1
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    all_metrics_data = []

    for seed in manual_seeds:
        print(f"\n=====================================")
        print(f"========== 种子 {seed} 训练开始 ==========")
        print(f"=====================================")
        
        for fold in range(1, n_folds_per_seed + 1):
            print(f"\n---------- 种子 {seed} 第 {fold} 折 ----------")
            set_random_seeds(seed=seed)

            # 数据划分
            X_train, X_test, y_train, y_test = train_test_split(
                input_feature, labels, test_size=0.3, random_state=seed + fold
            )

            # 转换为张量
            X_train = torch.tensor(X_train, dtype=torch.float32)
            y_train = torch.tensor(y_train, dtype=torch.long)
            X_test = torch.tensor(X_test, dtype=torch.float32)
            y_test = torch.tensor(y_test, dtype=torch.long)

            # 内存优化：减小batch size
            train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=4, shuffle=True)
            test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=4)

            # 模型配置
            input_dim = input_feature.shape[1]
            hidden_dim = [512, 128, 32]  # 减小隐藏层维度，降低内存占用
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            # 模型初始化+内存清理
            torch.cuda.empty_cache()
            model = MLPClassifier(input_dim, hidden_dim, num_classes).to(device)

            # 优化器配置
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-4)

            # 训练（增加梯度裁剪，防止内存溢出）
            epochs = 25
            for epoch in range(epochs):
                model.train()
                total_loss = 0
                for inputs, targets in train_loader:
                    # 关键校验：确保标签在有效范围内
                    assert torch.all(targets >= 0) and torch.all(targets < num_classes), \
                        f"标签越界！标签范围[{targets.min()}, {targets.max()}]，类别数{num_classes}"
                    
                    inputs, targets = inputs.to(device), targets.to(device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    # 梯度裁剪：防止梯度爆炸，减少内存占用
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_loss += loss.item()
                
                if (epoch + 1) % 5 == 0:
                    print(f"Seed {seed}, Fold {fold}, Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

            # 评估
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for inputs, targets in test_loader:
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    preds = outputs.argmax(dim=1).cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(targets.numpy())

            # 计算指标
            acc = accuracy_score(all_labels, all_preds)
            precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
            recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
            f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
            kappa = cohen_kappa_score(all_labels, all_preds)
            f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
            f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)

            print(f"\nSeed {seed}, Fold {fold} 评估结果：")
            print(f"acc: {acc:.4f}, f1_weighted: {f1_weighted:.4f}, kappa: {kappa:.4f}")

            # 保存指标
            fold_metrics = {
                "view": view_name,
                "seed": seed,
                "fold": fold,
                "acc": acc,
                "precision_weighted": precision_weighted,
                "recall_weighted": recall_weighted,
                "f1_weighted": f1_weighted,
                "kappa": kappa,
                "f1_macro": f1_macro,
                "f1_micro": f1_micro,
                "status": "success"
            }
            all_metrics_data.append(fold_metrics)

            # 保存模型
            save_best_model(model, acc, filename_prefix=f"{view_name}_best_model_seed{seed}_fold{fold}")
            
            # 内存清理
            del model, X_train, X_test, y_train, y_test
            torch.cuda.empty_cache()

    # 保存所有指标
    save_metrics_to_csv(csv_save_path, all_metrics_data)
    print(f"\n🎉 所有结果已保存，共 {len(all_metrics_data)} 行数据！")

if __name__ == "__main__":
    main()