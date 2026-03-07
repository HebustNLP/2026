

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
import csv  # 导入csv模块用于保存结果
import random  # 导入random模块设置随机种子

# ---------- 新增：设置随机种子函数（支持手动传入种子，保证实验可复现） ----------
def set_random_seeds(seed):
    """
    手动设置所有相关库的随机种子，确保实验结果可复现
    :param seed: 手动指定的随机种子值（可自定义传入）
    """
    # Python内置随机种子
    random.seed(seed)
    # Numpy随机种子
    np.random.seed(seed)
    # PyTorch CPU随机种子
    torch.manual_seed(seed)
    # PyTorch GPU随机种子（单GPU）
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        # PyTorch GPU随机种子（多GPU，若有）
        torch.cuda.manual_seed_all(seed)
        # 禁用cuDNN的自动优化，确保结果一致性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"✅ 所有随机种子已手动设置为: {seed}")

# ---------- 加载函数 ----------
def load_features(pkl_file):
    try:
        with open(pkl_file, 'rb') as f:
            features = pickle.load(f)
        return features
    except Exception as e:
        print(f"加载文件 {pkl_file} 时发生错误: {e}")
        return None

def load_labels(label_file):
    try:
        with open(label_file, 'r', encoding='utf-8') as f:
            labels = [int(line.strip()) - 1 for line in f.readlines()[1:]]  # 跳过第一行表头
        return labels
    except Exception as e:
        print(f"加载标签文件 {label_file} 时发生错误: {e}")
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
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ---------- 模型保存 ----------
def save_best_model(model, acc, model_dir="saved_models", filename_prefix="closeup_best_model"):
    os.makedirs(model_dir, exist_ok=True)

    # 查找当前最佳模型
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
        # 删除所有旧模型
        for path in existing_models:
            os.remove(path)

        new_model_path = os.path.join(model_dir, f"{filename_prefix}_{acc:.4f}.pth")
        torch.save({
            "model_state_dict": model.state_dict(),
            "accuracy": acc
        }, new_model_path)

        print(f"✅ 当前模型优于历史记录，已保存为: {new_model_path}")
    else:
        print("⚠️ 当前模型未超过最佳准确率，不保存。")

# ---------- 保存指定格式的评估指标到CSV文件 ----------
def save_metrics_to_csv(csv_save_path, metrics_data):
    """
    保存指定格式的模型评估指标到CSV文件
    :param csv_save_path: CSV文件保存路径
    :param metrics_data: 评估指标列表，每个元素是一行数据的字典
    """
    # 创建保存目录（若不存在）
    csv_dir = os.path.dirname(csv_save_path)
    if csv_dir and not os.path.exists(csv_dir):
        os.makedirs(csv_dir, exist_ok=True)

    # 定义固定表头（与需求完全一致）
    csv_header = ["view", "seed", "fold", "acc", "precision_weighted", "recall_weighted", "f1_weighted", "kappa", "f1_macro", "f1_micro", "status"]

    # 写入CSV文件
    with open(csv_save_path, 'w', encoding='utf-8', newline='') as csv_file:
        # 使用DictWriter按表头顺序写入
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_header)
        # 写入表头
        csv_writer.writeheader()
        # 写入每行数据
        for row_data in metrics_data:
            csv_writer.writerow(row_data)

    print(f"\n📊 所有评估指标已保存到CSV文件: {csv_save_path}")

# ---------- 主函数 ----------
def main():
    # ============== 手动配置区域（可自由修改，生成更多结果） ==============
    # 1. 手动设置多个随机种子（按需增加，比如[2023,2024,2025,2026]，每个种子对应n_folds行结果）
    manual_seeds = [2023, 2024, 2025]  # 可自定义添加更多种子，如增加2026、2027等
    # 2. 手动设置每个种子对应的折数（按需调整，比如设为5折，每个种子生成5行）
    n_folds_per_seed = 3  # 可修改为5、10等，增大结果数量
    # 3. 手动设置view名称（可自定义）
    view_name = "closeup"  # 对应你的文件路径，也可改为"double_front"
    # ===================================================================

    # 路径配置
    image_feat1_path = '/home/zhangxiaohan/Picture/med-flamingo/closeup.pkl'
    label_path = '/home/zhangxiaohan/Picture/med-flamingo/closeup_labels.txt'
    csv_save_path = '/home/zhangxiaohan/Picture/med-flamingo/closeup_results.csv'  # CSV保存路径

    # 加载特征和标签
    image_feat1 = load_features(image_feat1_path)
    labels = load_labels(label_path)

    print(f"样本数: {len(labels)}")
    assert len(image_feat1) == len(labels), f"特征数 ({len(image_feat1)}) 与标签数 ({len(labels)}) 不匹配！"

    # 特征拼接
    input_feature = concatenate_input_feature(image_feat1)

    # 存储所有种子+所有折的评估指标（生成更多结果）
    all_metrics_data = []

    # 遍历每个手动设置的随机种子
    for seed in manual_seeds:
        print(f"\n=====================================")
        print(f"========== 开始使用种子 {seed} 训练 ==========")
        print(f"=====================================")
        # 遍历每个折数
        for fold in range(1, n_folds_per_seed + 1):
            print(f"\n---------- 开始训练种子 {seed} 的第 {fold} 折 ----------")
            # 第一步：手动设置当前种子（保证每折可复现）
            set_random_seeds(seed=seed)  # 传入手动指定的种子

            # 数据划分（每个种子的每折使用不同随机偏移，保证划分多样性）
            X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
                input_feature, labels, list(range(len(labels))), test_size=0.3, random_state=seed + fold
            )

            # 转换为PyTorch张量
            X_train = torch.tensor(X_train, dtype=torch.float32)
            y_train = torch.tensor(y_train, dtype=torch.long)
            X_test = torch.tensor(X_test, dtype=torch.float32)
            y_test = torch.tensor(y_test, dtype=torch.long)

            # 创建数据加载器
            train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=8, shuffle=True)
            test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=8)

            # 模型参数配置
            input_dim = input_feature.shape[1]
            hidden_dim = [1024, 256, 64]
            num_classes = len(set(labels))

            # 设备配置
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = MLPClassifier(input_dim, hidden_dim, num_classes).to(device)

            # 损失函数和优化器
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-4)

            # 模型训练
            epochs = 25
            for epoch in range(epochs):
                model.train()
                total_loss = 0
                for inputs, targets in train_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                if (epoch + 1) % 5 == 0:  # 每5个epoch打印一次损失，减少冗余输出
                    print(f"Seed {seed}, Fold {fold}, Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

            # 模型评估
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for inputs, targets in test_loader:
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    preds = outputs.argmax(dim=1).cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(targets.numpy())

            # 计算各类评估指标（与需求列完全对应）
            acc = accuracy_score(all_labels, all_preds)
            precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
            recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
            f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
            kappa = cohen_kappa_score(all_labels, all_preds)
            f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
            f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
            status = "success"

            # 打印当前种子+折的评估结果
            print(f"\nSeed {seed}, Fold {fold} 测试集评估结果：")
            print(f"准确率(acc): {acc:.4f}")
            print(f"加权精确率(precision_weighted): {precision_weighted:.4f}")
            print(f"加权召回率(recall_weighted): {recall_weighted:.4f}")
            print(f"加权F1(f1_weighted): {f1_weighted:.4f}")
            print(f"Kappa系数: {kappa:.4f}")
            print(f"宏F1(f1_macro): {f1_macro:.4f}")
            print(f"微F1(f1_micro): {f1_micro:.4f}")

            # 保存当前种子+折的指标数据（与需求格式完全一致）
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
                "status": status
            }
            all_metrics_data.append(fold_metrics)

            # 保存当前种子+折的最佳模型
            save_best_model(model, acc, filename_prefix=f"{view_name}_best_model_seed{seed}_fold{fold}")

    # 保存所有种子+折的评估指标到CSV文件（生成大量结果）
    save_metrics_to_csv(csv_save_path, all_metrics_data)
    print(f"\n🎉 所有种子({manual_seeds})、所有折数({n_folds_per_seed}折)的结果已保存，共 {len(all_metrics_data)} 行数据！")

if __name__ == "__main__":
    main()