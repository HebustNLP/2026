import numpy as np
import torch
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
from torch.utils.data import Dataset, DataLoader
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

# 特征归一化器（全局拟合，避免数据泄露）
class FeatureScaler:
    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False
    
    def fit(self, features):
        self.scaler.fit(features)
        self.fitted = True
    
    def transform(self, features):
        if not self.fitted:
            return features
        return self.scaler.transform(features)

# 改进的模型结构（增加残差连接、BN层、更优激活函数）
class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout_rate=0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.relu = nn.GELU()  # 更优的激活函数
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 残差连接适配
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

class EnhancedModel(nn.Module):
    # 修改：增加input_dim参数，不再硬编码输入维度
    def __init__(self, num_classes=3, input_dim=160, dropout_rate=0.2):
        super().__init__()
        
        # 根据输入维度动态生成网络配置（按比例缩小）
        dims = self._get_dynamic_dims(input_dim)
        logger.info(f"模型维度配置: {dims}")
        
        # 特征预处理层 - 使用动态输入维度
        self.feature_bn = nn.BatchNorm1d(dims[0])
        self.feature_drop = nn.Dropout(0.1)
        
        # 构建残差块
        layers = []
        for i in range(len(dims)-1):
            layers.append(ResidualBlock(dims[i], dims[i+1], dropout_rate))
        
        self.backbone = nn.Sequential(*layers)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]//2),
            nn.BatchNorm1d(dims[-1]//2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dims[-1]//2, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _get_dynamic_dims(self, input_dim):
        """根据输入维度动态生成网络维度配置"""
        # 保持网络深度，按比例调整维度
        scale = input_dim / 1536  # 原始基准维度
        base_dims = [1536, 1024, 512, 256]
        dynamic_dims = [max(16, int(d * scale)) for d in base_dims]
        # 确保维度为偶数，避免后续整除问题
        dynamic_dims = [d if d % 2 == 0 else d + 1 for d in dynamic_dims]
        # 第一个维度必须等于输入维度
        dynamic_dims[0] = input_dim
        return dynamic_dims
    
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
        # 特征预处理
        x = self.feature_bn(x)
        x = self.feature_drop(x)
        
        # 主干网络
        x = self.backbone(x)
        
        # 分类
        out = self.classifier(x)
        return out

# 带数据增强的数据集
class EnhancedTCMDataset(Dataset):
    def __init__(self, root_path="./data", image_path="", name="", mode="", seed=2023, k=5, test=0, view_type="closeup", augment=True):
        super().__init__()
            
        self.root_path = root_path
        self.name = name
        self.view_type = view_type
        self.mode = mode
        self.augment = augment and mode == "train"  # 只在训练集做增强
        self.feature_dim = 0  # 存储实际特征维度
        
        # 加载数据
        self.data = pd.read_csv(Path('/home/sharing/disk3/zhangxiaohan/chapter3/Guizhoudata/pic_info.csv'), encoding="utf-8")
        
        with open(image_path, 'rb') as f:
            self.img = pickle.load(f)
        
        # 校验特征维度并记录实际维度
        if self.img:
            sample_feat = next(iter(self.img.values()))
            self.feature_dim = sample_feat.shape[0]
            logger.info(f"{view_type} 特征维度校验: {self.feature_dim}")
            if self.feature_dim != 1536:
                logger.warning(f"特征维度异常！预期1536，实际{self.feature_dim}")
        
        # 过滤无效样本
        drop_list = []
        for i, v in self.data[view_type].items():
            if v not in self.img.keys():
                drop_list.append(i)
        self.data = self.data.drop(drop_list)
        self.data = self.data.reset_index(drop=True)

        # 空数据校验
        if len(self.data) == 0:
            logger.error(f"{view_type} 无有效样本！")
            self.empty = True
            self.scaler = FeatureScaler()
            return
        self.empty = False

        # 动态调整折数
        if len(self.data) < k * 2:
            k = max(2, len(self.data) // 2)
            logger.info(f"样本数不足，调整折数为{k}")

        # k折交叉验证
        cv_split = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        train_idx, val_idx, test_idx = [], [], []
        
        for i, (_, fold_index) in enumerate(cv_split.split(self.data.index, self.data[self.name])):
            if i == test:
                test_idx.extend(fold_index)
            else:
                train_idx.extend(fold_index)
        
        # 划分训练/验证集
        if len(train_idx) < 2:
            val_idx = train_idx
        else:
            train_idx, val_idx, _, _ = train_test_split(
                train_idx, self.data.loc[train_idx][self.name], 
                test_size=0.2, random_state=seed, stratify=self.data.loc[train_idx][self.name]
            )
        
        # 分配数据集
        if mode == 'train':
            self.data = self.data.loc[train_idx].reset_index(drop=True)
            # 拟合归一化器（仅训练集）
            self.scaler = FeatureScaler()
            all_features = np.array([self.img[self.data[view_type][i]] for i in range(len(self.data))])
            self.scaler.fit(all_features)
        elif mode == 'val':
            self.data = self.data.loc[val_idx].reset_index(drop=True)
            self.scaler = FeatureScaler()  # 验证集不拟合
        else:
            self.data = self.data.loc[test_idx].reset_index(drop=True)
            self.scaler = FeatureScaler()  # 测试集不拟合

    def _augment_feature(self, feature):
        """特征增强：添加高斯噪声、随机缩放"""
        if not self.augment:
            return feature
        
        # 高斯噪声
        noise = np.random.normal(0, 0.01, feature.shape)
        feature = feature + noise
        
        # 随机缩放
        scale = np.random.uniform(0.95, 1.05)
        feature = feature * scale
        
        # 随机dropout部分特征
        mask = np.random.binomial(1, 0.98, feature.shape)
        feature = feature * mask
        
        return feature
    
    def __len__(self):
        return len(self.data) if not self.empty else 0
    
    def __getitem__(self, index):
        feat_key = self.data[self.view_type][index]
        feature = self.img[feat_key].copy()
        
        # 特征增强
        feature = self._augment_feature(feature)
        
        # 归一化
        feature = self.scaler.transform(feature.reshape(1, -1)).reshape(-1)
        
        sample = {
            'id': feat_key,
            'label': torch.tensor(int(self.data[self.name][index]), dtype=torch.long),
            'img': torch.tensor(feature, dtype=torch.float32)
        }
        return sample

# 改进的数据加载器
def EnhancedTCMDataloader(root_path="./data", image_path ="", name="", seed=2023, batch_size=16, num_workers=0, k=5, test=0, view_type="closeup"):
    train_set = EnhancedTCMDataset(root_path, image_path, name, mode="train", k=k, test=test, seed=seed, view_type=view_type, augment=True)
    val_set = EnhancedTCMDataset(root_path, image_path, name, mode="val", k=k, test=test, seed=seed, view_type=view_type, augment=False)
    test_set = EnhancedTCMDataset(root_path, image_path, name, mode="test", k=k, test=test, seed=seed, view_type=view_type, augment=False)
    
    # 动态调整批次大小
    train_bs = min(batch_size, len(train_set)) if len(train_set) > 0 else 1
    val_bs = min(batch_size, len(val_set)) if len(val_set) > 0 else 1
    test_bs = min(batch_size, len(test_set)) if len(test_set) > 0 else 1
    
    # 训练集使用更大的批次和打乱
    train_loader = DataLoader(train_set, batch_size=train_bs, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=val_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=test_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # 返回特征维度信息
    feature_dim = train_set.feature_dim if train_set.feature_dim > 0 else val_set.feature_dim
    return train_loader, val_loader, test_loader, feature_dim

# 标签平滑损失
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.1, dim=-1):
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

# 改进的评估函数
def evaluate_dev(net, dev_loader, loss_fn, device, f1=False):
    dev_loss_sum, dev_acc_sum, n_samples = 0.0, 0.0, 0
    y_pred, y_true = [], []
    
    net.eval()
    with torch.no_grad():
        for batch_data in dev_loader:
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].to(device, non_blocking=True)
            y = batch_data['label'].to(device, non_blocking=True)
            
            with autocast():  # 混合精度评估
                y_hat = net(x)
                l = loss_fn(y_hat, y)
            
            y_pred.append(y_hat.cpu())
            y_true.append(y.cpu())
            dev_loss_sum += l.item() * b_size
            dev_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n_samples += b_size
    
    if n_samples == 0:
        if f1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return 0.0, 0.0
    
    dev_loss = dev_loss_sum / n_samples
    dev_acc = dev_acc_sum / n_samples
    
    if f1:
        pred = torch.cat(y_pred).numpy()
        true = torch.cat(y_true).numpy()
        y_pred_4 = np.argmax(pred, axis=1)
        
        acc = accuracy_score(true, y_pred_4)
        precision_weighted = precision_score(true, y_pred_4, average='weighted', zero_division=0)
        recall_weighted = recall_score(true, y_pred_4, average='weighted', zero_division=0)
        f1_weighted = f1_score(true, y_pred_4, average='weighted', zero_division=0)
        kappa = cohen_kappa_score(true, y_pred_4)
        f1_macro = f1_score(true, y_pred_4, average='macro', zero_division=0)
        f1_micro = f1_score(true, y_pred_4, average='micro', zero_division=0)
        
        return (dev_loss, acc, precision_weighted, 
                recall_weighted, f1_weighted, kappa, f1_macro, f1_micro)
    
    return dev_loss, dev_acc

# 改进的训练函数
def train_model(net, train_loader, dev_loader, loss_fn, optimizer, n_epochs, device, early_stop=20, scheduler=None):
    if len(train_loader.dataset) == 0 or len(dev_loader.dataset) == 0:
        logger.warning("训练/验证集为空，跳过训练")
        return net
    
    net = net.to(device)
    scaler = GradScaler()  # 混合精度训练
    logger.info(f"Training on {device} with mixed precision")
    
    # 早停和模型保存
    best_dev_acc = 0.0
    best_dev_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None
    
    for epoch in range(1, n_epochs+1):
        train_loss_sum, train_acc_sum, n_samples = 0.0, 0.0, 0
        start = time.time()
        net.train()
        
        for batch_data in tqdm(train_loader, desc=f"Epoch {epoch}"):
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].to(device, non_blocking=True)
            y = batch_data['label'].to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 混合精度前向传播
            with autocast():
                y_hat = net(x)
                l = loss_fn(y_hat, y)
            
            # 反向传播
            scaler.scale(l).backward()
            scaler.step(optimizer)
            scaler.update()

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
        
        # 学习率调整
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(dev_loss)
            else:
                scheduler.step()

        logger.info(
            f"Epoch {epoch}: "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"dev_loss: {dev_loss:.4f}, dev_acc: {dev_acc:.4f}, "
            f"lr: {optimizer.param_groups[0]['lr']:.6f}, "
            f"time: {time.time()-start:.1f}s"
        )
        
        # 早停逻辑（同时监控准确率和损失）
        if dev_acc > best_dev_acc or (dev_acc == best_dev_acc and dev_loss < best_dev_loss):
            best_dev_acc = dev_acc
            best_dev_loss = dev_loss
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = net.state_dict()  # 保存最优模型
        else:
            patience_counter += 1
            if patience_counter >= early_stop:
                logger.info(f"Early Stopped. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
                break
 
    # 加载最优模型
    if best_state_dict is not None:
        net.load_state_dict(best_state_dict)
    
    logger.info(f"Training finished. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
    return net

# 主函数
def main(label_name ="", seed_list=[2023, 2024, 2025, 2026, 2027], modality="", path=""):
    # 初始化CSV文件
    result_name = f"/home/zhangxiaohan/Picture/mobilevit/{modality}_result.csv"
    Path(result_name).parent.mkdir(parents=True, exist_ok=True)
    
    with open(result_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view', 'seed', 'fold', 'acc', 'precision_weighted', 'recall_weighted', 
                         'f1_weighted', 'kappa', 'f1_macro', 'f1_micro', 'status'])
    
    # 遍历不同随机种子
    for seed in seed_list:
        set_seed(seed)
        num_class = 3
        
        # 配置日志
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        
        log_dir = Path(f'/home/zhangxiaohan/Picture/mobilevit/train_log')
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{modality}_seed{seed}.log")
        fh_formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
        fh.setFormatter(fh_formatter)
        logger.addHandler(fh)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch_formatter = logging.Formatter('%(name)s - %(message)s')
        ch.setFormatter(ch_formatter)
        logger.addHandler(ch)
        
        # 优化后的训练参数
        batch_size = 16  # 增大批次
        n_epochs = 200   # 增加训练轮数
        lr = 0.001       # 调整初始学习率
        weight_decay = 1e-4  # 增加权重衰减
        early_stop = 25  # 更合理的早停
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 使用标签平滑损失
        loss_fn = LabelSmoothingLoss(classes=num_class, smoothing=0.1)

        logger.info(f"\n==================== Start Enhanced Training ({modality}, seed={seed}) ====================")
        
        # 5折交叉验证
        k = 5
        for i in range(k):
            logger.info(f"\n----- {modality} Seed {seed} Fold {i+1} -----")
            
            # 加载数据集（修改：获取特征维度）
            try:
                train_loader, val_loader, test_loader, feature_dim = EnhancedTCMDataloader(
                    image_path=path, 
                    name=label_name,
                    batch_size=batch_size,
                    seed=seed,
                    k=k,
                    test=i,
                    view_type=modality
                )
                if train_loader.dataset.empty:
                    raise ValueError("训练集为空")
                if feature_dim == 0:
                    raise ValueError("无法获取特征维度")
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 数据集加载失败: {str(e)}")
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"load_error: {str(e)}"])
                continue

            # 初始化增强模型（修改：传入实际特征维度）
            net = EnhancedModel(
                num_classes=num_class, 
                input_dim=feature_dim,  # 使用实际特征维度
                dropout_rate=0.25
            )
            
            # 优化器配置
            optimizer = optim.AdamW(
                net.parameters(), 
                lr=lr, 
                weight_decay=weight_decay,
                betas=(0.9, 0.999)
            )
            
            # 学习率调度器
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5, 
                patience=8,
                min_lr=1e-6,
                verbose=True
            )

            # 训练模型
            try:
                trained_net = train_model(
                    net, train_loader, val_loader, loss_fn, optimizer, 
                    n_epochs, device, early_stop, scheduler
                )
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 训练失败: {str(e)}")
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"train_error: {str(e)}"])
                continue

            # 评估模型
            try:
                if test_loader.dataset.empty:
                    raise ValueError("测试集为空")
                test_loss, test_acc, test_precision, test_recall, test_f1, test_kappa, test_f1_macro, test_f1_micro = evaluate_dev(trained_net, test_loader, loss_fn, device, f1=True)
                
                logger.info(
                    f"{modality} Seed {seed} Fold {i+1} Test Results - "
                    f"acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}, "
                    f"kappa: {test_kappa:.4f}, precision: {test_precision:.4f}"
                )
                
                # 写入结果
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, test_acc, test_precision, test_recall, 
                                     test_f1, test_kappa, test_f1_macro, test_f1_micro, "success"])
                    
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 评估失败: {str(e)}")
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"eval_error: {str(e)}"])
    
    logger.info(f"\n所有增强实验完成！{modality} 结果已保存到: {result_name}")


if __name__ == "__main__":
    argument = [("closeup","/home/zhangxiaohan/Picture/mobilevit/closeup_moblievit.pkl")]
    modality, path = argument[0]
    main(
        label_name="label", 
        seed_list=[2020,2021,2022,2023, 2024, 2025], 
        modality=modality, 
        path=path
    )