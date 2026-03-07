import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, cohen_kappa_score, classification_report
)
from torch import nn, optim
from pathlib import Path
from tqdm import tqdm
import os
import time
import logging
import os, sys
import csv
import random
import pandas as pd
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import pickle
from torch.cuda.amp import autocast, GradScaler

os.chdir(sys.path[0])
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
logger = logging.getLogger()

# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# 简化版注意力模块（降低复杂度，提升稳定性）
class SimpleAttention(nn.Module):
    def __init__(self, input_dim, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(input_dim, input_dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // reduction, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.size()
        y = self.avg_pool(x.unsqueeze(2)).view(b, c)
        y = self.fc(y)
        return x * y

# 简化残差块（降低过拟合风险）
class SimpleResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        self.downsample = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        
    def forward(self, x):
        residual = self.downsample(x)
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

# 简化版模型（降低复杂度，提升训练稳定性）
class SimpleModel(nn.Module):
    def __init__(self, num_classes=3, input_dim=320):
        super().__init__()
        
        # 注意力层
        self.attention = SimpleAttention(input_dim)
        
        # 特征提取
        self.backbone = nn.Sequential(
            SimpleResidualBlock(input_dim, 512, 0.1),
            SimpleResidualBlock(512, 256, 0.1),
            SimpleResidualBlock(256, 128, 0.1)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 注意力增强
        x = self.attention(x)
        # 特征提取
        x = self.backbone(x)
        # 分类
        out = self.classifier(x)
        return out

# 基础交叉熵损失（移除复杂混合损失，提升稳定性）
class SimpleCrossEntropy(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        self.class_weights = class_weights

    def forward(self, pred, target):
        return F.cross_entropy(pred, target, weight=self.class_weights)

# 数据集类（修复关键问题）
class FixedTCMDataset(Dataset):
    def __init__(self, data, img_dict, view_type, mode, scaler=None, augment=False):  # 默认关闭增强
        super().__init__()
            
        self.data = data.reset_index(drop=True)
        self.img = img_dict
        self.view_type = view_type
        self.mode = mode
        self.augment = augment and mode == "train"
        self.scaler = scaler
        
        # 获取特征维度
        if self.img and len(self.data) > 0:
            sample_key = self.data[view_type].iloc[0]
            self.input_dim = self.img[sample_key].shape[0]
        else:
            self.input_dim = 320
        
        self.empty = len(self.data) == 0
        
        # 打印数据集信息
        if not self.empty:
            logger.info(f"{mode} dataset - samples: {len(self.data)}, classes: {np.unique(self.data['label'].values)}")
    
    def _simple_augment_feature(self, feature):
        """简化增强（仅轻微噪声）"""
        if not self.augment:
            return feature
        
        # 轻微高斯噪声
        noise_std = np.std(feature) * 0.01
        noise = np.random.normal(0, noise_std, feature.shape)
        feature = feature + noise
        
        return feature

    def __len__(self):
        return len(self.data) if not self.empty else 0
    
    def __getitem__(self, index):
        if self.empty:
            raise ValueError("数据集为空")
            
        feat_key = self.data[self.view_type].iloc[index]
        # 安全获取特征
        if feat_key not in self.img:
            logger.warning(f"Key {feat_key} not found in img_dict, using zero feature")
            feature = np.zeros(self.input_dim, dtype=np.float32)
        else:
            feature = self.img[feat_key].copy().astype(np.float32)
        
        # 简化增强
        feature = self._simple_augment_feature(feature)
        
        # 归一化（增加异常值处理）
        if self.scaler is not None:
            try:
                feature = self.scaler.transform(feature.reshape(1, -1)).reshape(-1)
            except:
                logger.warning(f"Scaler transform failed for {feat_key}, using original feature")
        
        # 特征裁剪
        feature = np.clip(feature, -5, 5)
        
        label = int(self.data['label'].iloc[index])
        # 确保标签在有效范围内
        label = np.clip(label, 0, 2)
        
        sample = {
            'id': feat_key,
            'label': torch.tensor(label, dtype=torch.long),
            'img': torch.tensor(feature, dtype=torch.float32)
        }
        return sample
    
    def get_input_dim(self):
        return self.input_dim
    
    def get_class_weights(self):
        """计算类别权重"""
        if self.empty:
            return None
        labels = self.data['label'].values
        labels = np.clip(labels, 0, 2)  # 确保标签有效
        class_counts = np.bincount(labels, minlength=3)
        class_counts = np.maximum(class_counts, 1)  # 避免除零
        class_weights = 1.0 / class_counts
        class_weights = class_weights / class_weights.sum() * len(class_weights)
        return torch.tensor(class_weights, dtype=torch.float32)
    
    def get_sampler(self):
        """获取加权采样器"""
        if self.mode != "train" or self.empty:
            return None
        labels = self.data['label'].values
        labels = np.clip(labels, 0, 2)
        class_counts = np.bincount(labels, minlength=3)
        class_counts = np.maximum(class_counts, 1)
        weights = 1.0 / class_counts[labels]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# 数据加载函数（修复核心问题）
def create_dataloaders(image_path, label_name, seed=2023, batch_size=16, k=5, test_fold=0, view_type="rotated0"):
    # 1. 加载原始数据
    data_path = Path('/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv')
    all_data = pd.read_csv(data_path, encoding="utf-8")
    
    # 检查标签列是否存在
    if label_name not in all_data.columns:
        logger.error(f"标签列 {label_name} 不存在！")
        return None, None, None, 320
    
    # 过滤无效标签
    all_data = all_data[all_data[label_name].isin([0, 1, 2])].reset_index(drop=True)
    if len(all_data) == 0:
        logger.error("无有效标签数据！")
        return None, None, None, 320
    
    # 2. 加载特征文件
    try:
        with open(image_path, 'rb') as f:
            img_dict = pickle.load(f)
        logger.info(f"加载特征数: {len(img_dict)}")
    except:
        logger.error("特征文件加载失败！")
        return None, None, None, 320
    
    # 3. 过滤无效样本
    valid_keys = set(img_dict.keys())
    mask = all_data[view_type].isin(valid_keys)
    all_data = all_data[mask].reset_index(drop=True)
    
    if len(all_data) == 0:
        logger.error(f"{view_type} 无有效样本！")
        return None, None, None, 320
    
    logger.info(f"有效样本数: {len(all_data)}, 类别分布: {np.bincount(all_data[label_name].values)}")
    
    # 4. K折划分
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = list(skf.split(all_data.index, all_data[label_name]))
    
    # 5. 划分测试集和训练+验证集
    test_idx = folds[test_fold][1]
    train_val_idx = folds[test_fold][0]  # 修复：使用同一折的训练集
    
    train_val_data = all_data.iloc[train_val_idx].reset_index(drop=True)
    test_data = all_data.iloc[test_idx].reset_index(drop=True)
    
    # 6. 划分训练集和验证集
    if len(train_val_data) < 10:  # 最小样本数判断
        train_data = train_val_data
        val_data = train_val_data
    else:
        train_idx, val_idx = train_test_split(
            train_val_data.index, 
            test_size=0.15,  # 增大验证集比例
            random_state=seed, 
            stratify=train_val_data[label_name]
        )
        train_data = train_val_data.iloc[train_idx]
        val_data = train_val_data.iloc[val_idx]
    
    logger.info(f"训练集: {len(train_data)}, 验证集: {len(val_data)}, 测试集: {len(test_data)}")
    
    # 7. 拟合scaler
    scaler = StandardScaler()
    if len(train_data) > 0:
        train_features = []
        for key in train_data[view_type]:
            if key in img_dict:
                train_features.append(img_dict[key])
        if len(train_features) > 0:
            train_features = np.array(train_features).astype(np.float32)
            scaler.fit(train_features)
    
    # 8. 创建数据集实例
    train_set = FixedTCMDataset(train_data, img_dict, view_type, "train", scaler, augment=False)  # 关闭增强
    val_set = FixedTCMDataset(val_data, img_dict, view_type, "val", scaler, augment=False)
    test_set = FixedTCMDataset(test_data, img_dict, view_type, "test", scaler, augment=False)
    
    # 9. 获取加权采样器
    train_sampler = train_set.get_sampler()
    
    # 10. 批次大小
    train_bs = min(batch_size, len(train_set)) if len(train_set) > 0 else 4
    val_bs = min(batch_size * 2, len(val_set)) if len(val_set) > 0 else 4
    test_bs = min(batch_size * 2, len(test_set)) if len(test_set) > 0 else 4
    
    # 11. 创建DataLoader
    train_loader = DataLoader(
        train_set, batch_size=train_bs, sampler=train_sampler if train_sampler else None,
        shuffle=train_sampler is None, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=val_bs, shuffle=False, num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=test_bs, shuffle=False, num_workers=0, pin_memory=True
    )
    
    # 12. 获取输入维度
    input_dim = train_set.get_input_dim()
    
    return train_loader, val_loader, test_loader, input_dim

# 评估函数（修复集成逻辑）
def evaluate_dev(net, dev_loader, loss_fn, device, f1=False, save_cm=False, fold_info=""):
    dev_loss_sum, dev_acc_sum, n_samples = 0.0, 0.0, 0
    all_preds = []
    all_true = []
    
    if len(dev_loader) == 0 or dev_loader.dataset.empty:
        logger.warning("评估数据集为空")
        if f1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return 0.0, 0.0
    
    net.eval()
    with torch.no_grad():
        for batch_data in dev_loader:
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].to(device, non_blocking=True)
            y = batch_data['label'].to(device, non_blocking=True)
            
            # 移除autocast，提升稳定性
            y_hat = net(x)
            l = loss_fn(y_hat, y)
            
            all_preds.append(y_hat.cpu())
            all_true.append(y.cpu())
            dev_loss_sum += l.item() * b_size
            dev_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n_samples += b_size
    
    if n_samples == 0:
        logger.warning("评估样本数为0")
        if f1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return 0.0, 0.0
    
    dev_loss = dev_loss_sum / n_samples
    dev_acc = dev_acc_sum / n_samples
    
    # 打印预测分布
    pred = torch.cat(all_preds).numpy()
    true = torch.cat(all_true).numpy()
    y_pred = np.argmax(pred, axis=1)
    logger.info(f"预测分布: {np.bincount(y_pred, minlength=3)}, 真实分布: {np.bincount(true, minlength=3)}")
    
    if f1:
        acc = accuracy_score(true, y_pred)
        precision_weighted = precision_score(true, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(true, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(true, y_pred, average='weighted', zero_division=0)
        
        try:
            kappa = cohen_kappa_score(true, y_pred)
        except:
            kappa = 0.0
            
        f1_macro = f1_score(true, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(true, y_pred, average='micro', zero_division=0)
        
        return (dev_loss, acc, precision_weighted, 
                recall_weighted, f1_weighted, kappa, f1_macro, f1_micro)
    
    return dev_loss, dev_acc

# 训练函数（大幅简化，提升稳定性）
def train_model(net, train_loader, dev_loader, loss_fn, optimizer, n_epochs, device, early_stop=20):
    if len(train_loader) == 0 or train_loader.dataset.empty or len(dev_loader) == 0 or dev_loader.dataset.empty:
        logger.warning("训练/验证集为空，跳过训练")
        return net, 0, 0
    
    net = net.to(device)
    logger.info(f"Training on {device}")
    
    best_dev_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None
    
    # 简单学习率调度
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    for epoch in range(1, n_epochs+1):
        train_loss_sum, train_acc_sum, n_samples = 0.0, 0.0, 0
        start = time.time()
        net.train()
        
        for step, batch_data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{n_epochs}")):
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].to(device, non_blocking=True)
            y = batch_data['label'].to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            y_hat = net(x)
            l = loss_fn(y_hat, y)
            
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += l.item() * b_size
            train_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n_samples += b_size
        
        if n_samples == 0:
            logger.warning(f"Epoch {epoch}: 训练集样本数为0，跳过本轮")
            continue
            
        train_loss = train_loss_sum / n_samples
        train_acc = train_acc_sum / n_samples

        # 验证集评估
        dev_loss, dev_acc = evaluate_dev(net, dev_loader, loss_fn, device)
        
        # 学习率调度
        scheduler.step(dev_acc)
        
        # 日志输出
        logger.info(
            f"Epoch {epoch}: "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"dev_loss: {dev_loss:.4f}, dev_acc: {dev_acc:.4f}, "
            f"lr: {optimizer.param_groups[0]['lr']:.6f}, "
            f"time: {time.time()-start:.1f}s"
        )
        
        # 早停逻辑
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = net.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= early_stop:
                logger.info(f"Early Stopped. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
                break
 
    # 加载最优模型
    if best_state_dict is not None:
        net.load_state_dict(best_state_dict)
    
    logger.info(f"Training finished. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
    return net, best_dev_acc, best_epoch

# 主函数（修复核心逻辑）
def main(label_name="label", seed_list=[2022,2023, 2024, 2025,2026], modality="rotated0", path=""):
    # 初始化CSV文件
    result_name = f"/home/zhangxiaohan/Picture/Efficientnet/{modality}_result.csv"
    Path(result_name).parent.mkdir(parents=True, exist_ok=True)
    
    with open(result_name, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['view', 'seed', 'fold', 'acc', 'precision_weighted', 'recall_weighted', 
                         'f1_weighted', 'kappa', 'f1_macro', 'f1_micro', 'status', 'input_dim', 'best_epoch'])
    
    # 遍历不同随机种子（减少种子数量，加快测试）
    for seed in seed_list:
        set_seed(seed)
        num_class = 3
        
        # 配置日志
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        
        log_dir = Path(f'/home/zhangxiaohan/Picture/Efficientnet/train_log')
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{modality}_seed{seed}.log", encoding='utf-8')
        fh_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(fh_formatter)
        logger.addHandler(fh)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch_formatter = logging.Formatter('%(levelname)s - %(message)s')
        ch.setFormatter(ch_formatter)
        logger.addHandler(ch)
        
        # 超参数（大幅简化）
        batch_size = 16
        n_epochs = 100
        lr = 0.001
        weight_decay = 1e-4
        early_stop = 20
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        logger.info(f"\n==================== Start Training ({modality}, seed={seed}) ====================")
        
        # 5折交叉验证
        k = 5
        fold_acc_list = []
        
        for i in range(k):
            fold_info = f"{modality}_seed{seed}_fold{i+1}"
            logger.info(f"\n----- {modality} Seed {seed} Fold {i+1} -----")
            
            # 加载数据集
            try:
                train_loader, val_loader, test_loader, input_dim = create_dataloaders(
                    image_path=path, 
                    label_name=label_name,
                    batch_size=batch_size,
                    seed=seed,
                    k=k,
                    test_fold=i,
                    view_type=modality
                )
                
                if train_loader is None or len(train_loader) == 0:
                    raise ValueError("训练集为空或加载失败")
                logger.info(f"当前特征输入维度: {input_dim}")
                
                # 获取类别权重
                class_weights = train_loader.dataset.get_class_weights()
                if class_weights is not None:
                    class_weights = class_weights.to(device)
                
            except Exception as e:
                logger.error(f"数据集加载失败: {str(e)}", exc_info=True)
                with open(result_name, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"load_error: {str(e)}", 0, 0])
                continue

            # 初始化模型
            net = SimpleModel(num_classes=num_class, input_dim=input_dim)
            
            # 损失函数
            loss_fn = SimpleCrossEntropy(class_weights=class_weights)
            
            # 优化器
            optimizer = optim.AdamW(
                net.parameters(), 
                lr=lr, 
                weight_decay=weight_decay
            )
            
            # 训练模型
            try:
                trained_net, best_dev_acc, best_epoch = train_model(
                    net, train_loader, val_loader, loss_fn, optimizer, 
                    n_epochs, device, early_stop
                )
            except Exception as e:
                logger.error(f"训练失败: {str(e)}", exc_info=True)
                with open(result_name, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"train_error: {str(e)}", input_dim, 0])
                continue

            # 评估模型
            try:
                if test_loader is None or len(test_loader) == 0:
                    raise ValueError("测试集为空")
                
                test_metrics = evaluate_dev(
                    trained_net, test_loader, loss_fn, device, 
                    f1=True, save_cm=True, fold_info=fold_info
                )
                test_loss, test_acc, test_precision, test_recall, test_f1, test_kappa, test_f1_macro, test_f1_micro = test_metrics
                
                logger.info(
                    f"Fold {i+1} Test Results - "
                    f"acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}, "
                    f"kappa: {test_kappa:.4f}"
                )
                
                fold_acc_list.append(test_acc)
                
                # 写入结果
                with open(result_name, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        modality, seed, i+1, test_acc, test_precision, test_recall, 
                        test_f1, test_kappa, test_f1_macro, test_f1_micro, 
                        "success", input_dim, best_epoch
                    ])
                    
            except Exception as e:
                logger.error(f"评估失败: {str(e)}", exc_info=True)
                with open(result_name, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"eval_error: {str(e)}", input_dim, best_epoch])
        
        # 计算种子平均准确率
        if fold_acc_list:
            avg_acc = np.mean(fold_acc_list)
            std_acc = np.std(fold_acc_list)
            logger.info(f"\nSeed {seed} 平均准确率: {avg_acc:.4f} ± {std_acc:.4f}")
            logger.info(f"各折准确率: {[f'{acc:.4f}' for acc in fold_acc_list]}")
    
    logger.info(f"\n所有实验完成！结果已保存到: {result_name}")


if __name__ == "__main__":
    argument = [("rotated0","/home/zhangxiaohan/Picture/Efficientnet/rotated0_efficientnet.pkl")]
    modality, path = argument[0]
    main(
        label_name="label", 
        seed_list=[2022,2023, 2024, 2025,2026],  # 先测试少量种子
        modality=modality, 
        path=path
    )