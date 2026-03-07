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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
import pickle
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
from collections import Counter

os.chdir(sys.path[0])
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# 全局日志初始化函数
def init_logger(log_file_path=None):
    """初始化日志配置"""
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    # 控制台处理器
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter('%(name)s - %(message)s')
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)
    
    # 文件处理器（如果指定）
    if log_file_path:
        log_dir = Path(log_file_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file_path)
        fh_formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
        fh.setFormatter(fh_formatter)
        logger.addHandler(fh)
    
    return logger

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

# 改进的特征归一化器
class AdvancedFeatureScaler:
    def __init__(self, scaler_type='minmax'):
        self.scaler_type = scaler_type
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler(feature_range=(0.01, 0.99))
        self.fitted = False
    
    def fit(self, features):
        features = np.nan_to_num(features, nan=0, posinf=1e6, neginf=-1e6)
        features = np.clip(features, np.percentile(features, 1), np.percentile(features, 99))
        self.scaler.fit(features)
        self.fitted = True
    
    def transform(self, features):
        if not self.fitted:
            return features
        features = np.nan_to_num(features, nan=0, posinf=1e6, neginf=-1e6)
        return self.scaler.transform(features)

# 改进的注意力机制
class CBAMAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel)
        )
        # 空间注意力
        self.spatial = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C] -> [B, C, 1]
        x = x.unsqueeze(-1)
        
        # 通道注意力
        avg_out = self.fc(self.avg_pool(x).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1))
        channel_att = self.sigmoid(avg_out + max_out).unsqueeze(-1)
        x = x * channel_att
        
        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.spatial(torch.cat([avg_out, max_out], dim=1))
        x = x * spatial_att
        
        return x.squeeze(-1)

# 改进的残差块
class ImprovedResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout_rate=0.1, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.act1 = nn.ReLU()
        
        if use_attention:
            self.attention = CBAMAttention(out_dim)
        
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.act2 = nn.ReLU()
        
        self.dropout = nn.Dropout(dropout_rate)
        self.downsample = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        
    def forward(self, x):
        residual = self.downsample(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.dropout(out)
        
        if self.use_attention:
            out = self.attention(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        out += residual
        out = self.act2(out)
        
        return out

# 改进的模型架构（动态适配类别数）
class ImprovedModel(nn.Module):
    def __init__(self, num_classes=2, input_dim=160, dropout_rate=0.1):
        super().__init__()
        
        # 特征提取
        self.feature_extractor = nn.Sequential(
            ImprovedResidualBlock(input_dim, 256, dropout_rate, use_attention=True),
            ImprovedResidualBlock(256, 128, dropout_rate, use_attention=True),
            ImprovedResidualBlock(128, 64, dropout_rate, use_attention=False),
        )
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # 分类头（添加Dropout和正则化）
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 1.5),
            nn.Linear(32, num_classes)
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
        x = self.feature_extractor(x)
        x = self.fusion(x)
        out = self.classifier(x)
        return out

# 增强型数据集（纯PyTorch实现类别平衡）
class EnhancedTCMDataset(Dataset):
    def __init__(self, root_path="./data", image_path="", name="", mode="", seed=2023, k=5, test=0, view_type="closeup", augment=True):
        super().__init__()
        self.logger = logging.getLogger()
            
        self.root_path = root_path
        self.name = name
        self.view_type = view_type
        self.mode = mode
        self.augment = augment and mode == "train"
        self.feature_dim = 0
        self.empty = True
        
        # 加载并清理数据
        try:
            self.data = pd.read_csv(Path('/home/sharing/disk3/zhangxiaohan/Bone/BoneFractureDataset/pic_info.csv'), encoding="utf-8")
            
            if self.name not in self.data.columns:
                self.logger.error(f"标签列 {self.name} 不存在于数据中")
                self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
                return
            
            # 清理标签
            self.data[self.name] = pd.to_numeric(self.data[self.name], errors='coerce')
            self.data = self.data.dropna(subset=[self.name])
            self.data[self.name] = self.data[self.name].astype(int)
            
            # 打印标签分布
            unique_labels = sorted(self.data[self.name].unique())
            self.logger.info(f"原始标签分布: {dict(self.data[self.name].value_counts())}")
            self.logger.info(f"实际类别数: {len(unique_labels)}, 类别列表: {unique_labels}")
            
        except Exception as e:
            self.logger.error(f"加载数据失败: {str(e)}")
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            return
        
        # 加载特征
        try:
            with open(image_path, 'rb') as f:
                self.img = pickle.load(f)
        except Exception as e:
            self.logger.error(f"加载特征文件失败: {str(e)}")
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            return
        
        # 校验特征维度
        if self.img and len(self.img) > 0:
            sample_feat = next(iter(self.img.values()))
            self.feature_dim = sample_feat.shape[0]
            self.logger.info(f"{view_type} 特征维度: {self.feature_dim}")
        
        # 过滤无效样本
        if self.img:
            valid_keys = set(self.img.keys())
            self.data = self.data[self.data[view_type].isin(valid_keys)]
        self.data = self.data.reset_index(drop=True)

        # 空数据校验
        if len(self.data) == 0:
            self.logger.error(f"{view_type} 无有效样本！")
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            return
        
        # 动态调整折数
        k = min(k, len(self.data))
        k = max(2, k)
        
        # k折交叉验证
        try:
            cv_split = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            folds = list(cv_split.split(self.data.index, self.data[self.name]))
        except:
            from sklearn.model_selection import KFold
            cv_split = KFold(n_splits=k, shuffle=True, random_state=seed)
            folds = list(cv_split.split(self.data.index))
        
        # 划分训练/测试集
        train_val_idx = []
        test_idx = []
        test = min(test, len(folds)-1)
        for i, (train_idx, fold_test_idx) in enumerate(folds):
            if i == test:
                test_idx = fold_test_idx.tolist()
            else:
                train_val_idx.extend(train_idx.tolist())
        
        # 划分训练/验证集
        if len(train_val_idx) < 2:
            train_idx = train_val_idx
            val_idx = train_val_idx
        else:
            try:
                train_idx, val_idx, _, _ = train_test_split(
                    train_val_idx, self.data.loc[train_val_idx][self.name], 
                    test_size=0.15, random_state=seed, stratify=self.data.loc[train_val_idx][self.name]
                )
            except:
                train_idx, val_idx = train_test_split(
                    train_val_idx, 
                    test_size=0.15, 
                    random_state=seed
                )
        
        # 确保索引有效
        train_idx = [i for i in train_idx if i < len(self.data)]
        val_idx = [i for i in val_idx if i < len(self.data)]
        test_idx = [i for i in test_idx if i < len(self.data)]
        
        # 分配数据集
        if mode == 'train':
            self.data = self.data.loc[train_idx].reset_index(drop=True)
            
            # 提取特征用于归一化
            features = []
            for i in range(len(self.data)):
                feat_key = self.data[view_type].iloc[i]
                features.append(self.img[feat_key])
            
            # 拟合归一化器
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            if features:
                self.scaler.fit(np.array(features))
                
            # 保存训练集标签分布（用于加权采样）
            self.train_labels = self.data[self.name].values
            
        elif mode == 'val':
            self.data = self.data.loc[val_idx].reset_index(drop=True)
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            # 拟合验证集归一化器
            features = []
            for i in range(len(self.data)):
                feat_key = self.data[view_type].iloc[i]
                features.append(self.img[feat_key])
            if features:
                self.scaler.fit(np.array(features))
        else:
            self.data = self.data.loc[test_idx].reset_index(drop=True)
            self.scaler = AdvancedFeatureScaler(scaler_type='minmax')
            # 拟合测试集归一化器
            features = []
            for i in range(len(self.data)):
                feat_key = self.data[view_type].iloc[i]
                features.append(self.img[feat_key])
            if features:
                self.scaler.fit(np.array(features))
        
        self.empty = False

    def _augment_feature(self, feature):
        """增强特征增强"""
        if not self.augment:
            return feature
        
        # 高斯噪声（降低强度）
        noise = np.random.normal(0, 0.005, feature.shape)
        feature = feature + noise
        
        # 随机缩放
        scale = np.random.uniform(0.95, 1.05)
        feature = feature * scale
        
        # 特征偏移
        shift = np.random.normal(0, 0.01, feature.shape)
        feature = feature + shift
        
        return np.clip(feature, 0, 1)
    
    def __len__(self):
        return len(self.data) if not self.empty else 0
    
    def __getitem__(self, index):
        # 使用原始样本
        feat_key = self.data[self.view_type].iloc[index]
        feature = self.img[feat_key].copy()
        label = self.data[self.name].iloc[index]
        
        # 特征增强
        feature = self._augment_feature(feature)
        
        # 归一化
        feature = self.scaler.transform(feature.reshape(1, -1)).reshape(-1)
        
        sample = {
            'id': feat_key,
            'label': torch.tensor(int(label), dtype=torch.long),
            'img': torch.tensor(feature, dtype=torch.float32)
        }
        return sample

# 安全的类别权重计算
def safe_compute_class_weights(labels):
    logger = logging.getLogger()
    try:
        unique_labels = np.unique(labels)
        if len(unique_labels) == 1:
            return np.ones_like(unique_labels)
        
        class_weights = compute_class_weight('balanced', classes=unique_labels, y=labels)
        all_labels = np.arange(max(unique_labels) + 1) if max(unique_labels) > 0 else unique_labels
        weight_map = np.ones(len(all_labels))
        
        for i, label in enumerate(unique_labels):
            if label < len(weight_map):
                weight_map[label] = class_weights[i]
        
        return weight_map
    except Exception as e:
        logger.warning(f"计算类别权重失败: {str(e)}，使用等权重")
        return np.ones(len(np.unique(labels)))

# 改进的加权采样器（纯PyTorch实现）
def create_balanced_sampler(dataset):
    """创建平衡采样器，解决类别不平衡问题"""
    logger = logging.getLogger()
    try:
        # 获取标签
        labels = dataset.train_labels
        # 计算类别权重
        class_weights = safe_compute_class_weights(labels)
        
        # 创建样本权重
        sample_weights = []
        unique_labels = np.unique(labels)
        label_to_weight = {label: class_weights[i] for i, label in enumerate(unique_labels)}
        
        for label in labels:
            sample_weights.append(label_to_weight.get(label, 1.0))
        
        # 创建加权采样器
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights) * 2,  # 采样更多样本
            replacement=True
        )
        
        logger.info(f"成功创建平衡采样器，类别数：{len(unique_labels)}")
        logger.info(f"类别权重：{class_weights}")
        return sampler
    except Exception as e:
        logger.warning(f"创建平衡采样器失败: {str(e)}，使用普通采样")
        return None

# 数据加载器
def EnhancedTCMDataloader(root_path="./data", image_path ="", name="", seed=2023, batch_size=16, num_workers=0, k=5, test=0, view_type="closeup"):
    logger = logging.getLogger()
    
    train_set = EnhancedTCMDataset(root_path, image_path, name, mode="train", k=k, test=test, seed=seed, view_type=view_type, augment=True)
    val_set = EnhancedTCMDataset(root_path, image_path, name, mode="val", k=k, test=test, seed=seed, view_type=view_type, augment=False)
    test_set = EnhancedTCMDataset(root_path, image_path, name, mode="test", k=k, test=test, seed=seed, view_type=view_type, augment=False)
    
    # 动态调整批次大小
    train_bs = max(4, min(batch_size, len(train_set))) if len(train_set) > 0 else 1
    val_bs = max(4, min(batch_size, len(val_set))) if len(val_set) > 0 else 1
    test_bs = max(4, min(batch_size, len(test_set))) if len(test_set) > 0 else 1
    
    # 训练集使用加权采样器解决类别不平衡
    sampler = create_balanced_sampler(train_set)
    if sampler is not None:
        train_loader = DataLoader(
            train_set, 
            batch_size=train_bs, 
            sampler=sampler,
            num_workers=num_workers, 
            pin_memory=True,
            drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_set, 
            batch_size=train_bs, 
            shuffle=True,
            num_workers=num_workers, 
            pin_memory=True
        )
    
    val_loader = DataLoader(val_set, batch_size=val_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=test_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # 返回特征维度和实际类别数
    feature_dim = train_set.feature_dim if train_set.feature_dim > 0 else 160
    # 获取实际类别数
    if hasattr(train_set, 'train_labels') and len(train_set.train_labels) > 0:
        num_classes = len(np.unique(train_set.train_labels))
    else:
        num_classes = 2  # 默认2类
    
    return train_loader, val_loader, test_loader, feature_dim, num_classes

# 修复版 Focal Loss + Label Smoothing（解决类别权重索引问题）
class FocalLossWithSmoothing(nn.Module):
    def __init__(self, alpha=None, gamma=2, smoothing=0.1, num_classes=2):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.num_classes = num_classes
        
        # 修复：确保alpha是正确的形状并且放在正确的设备上
        if alpha is not None:
            # 将alpha转换为float并确保在正确设备上
            self.alpha = alpha.float()
        else:
            self.alpha = None

    def forward(self, input, target):
        # 调试信息：打印输入和目标的形状
        logger = logging.getLogger()
        logger.debug(f"Focal Loss - input shape: {input.shape}, target shape: {target.shape}")
        
        # Label smoothing
        with torch.no_grad():
            true_dist = torch.zeros_like(input)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), 1 - self.smoothing)
        
        # Focal loss计算
        log_prob = F.log_softmax(input, dim=-1)
        pt = torch.exp(log_prob)
        
        # 修复：正确获取每个样本的alpha权重
        if self.alpha is not None:
            # 确保alpha的长度匹配类别数
            if len(self.alpha) != self.num_classes:
                logger.warning(f"Alpha长度 {len(self.alpha)} 与类别数 {self.num_classes} 不匹配，忽略alpha")
                alpha_t = torch.ones_like(target).float()
            else:
                # 正确索引：根据target获取对应类别的alpha值
                alpha_t = self.alpha[target]
                # 确保alpha_t的形状正确
                alpha_t = alpha_t.view(-1, 1)  # [batch_size, 1]
            loss = -alpha_t * (1 - pt) ** self.gamma * true_dist * log_prob
        else:
            loss = -(1 - pt) ** self.gamma * true_dist * log_prob
        
        return loss.sum(dim=-1).mean()

# 评估函数
def evaluate_performance(net, dev_loader, loss_fn, device, f1=False):
    logger = logging.getLogger()
    
    if len(dev_loader.dataset) == 0:
        if f1:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        return 0.0, 0.0
    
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
            
            with autocast():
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
        
        # 处理单类别情况
        if len(np.unique(true)) == 1:
            acc = 1.0 if (y_pred_4 == true).all() else 0.0
            precision_weighted = acc
            recall_weighted = acc
            f1_weighted = acc
            kappa = 0.0
            f1_macro = acc
            f1_micro = acc
        else:
            acc = accuracy_score(true, y_pred_4)
            precision_weighted = precision_score(true, y_pred_4, average='weighted', zero_division=0)
            recall_weighted = recall_score(true, y_pred_4, average='weighted', zero_division=0)
            f1_weighted = f1_score(true, y_pred_4, average='weighted', zero_division=0)
            try:
                kappa = cohen_kappa_score(true, y_pred_4)
            except:
                kappa = 0.0
            f1_macro = f1_score(true, y_pred_4, average='macro', zero_division=0)
            f1_micro = f1_score(true, y_pred_4, average='micro', zero_division=0)
        
        return (dev_loss, acc, precision_weighted, 
                recall_weighted, f1_weighted, kappa, f1_macro, f1_micro)
    
    return dev_loss, dev_acc

# 改进的训练函数（添加详细调试信息）
def train_improved_model(net, train_loader, dev_loader, loss_fn, optimizer, n_epochs, device, 
                        early_stop=30, scheduler=None):
    logger = logging.getLogger()
    
    if len(train_loader.dataset) == 0 or len(dev_loader.dataset) == 0:
        logger.warning("训练/验证集为空，跳过训练")
        return net
    
    net = net.to(device)
    scaler = GradScaler()
    logger.info(f"Training on {device}")
    
    # 早停配置
    best_metrics = {
        'dev_acc': 0.0,
        'dev_loss': float('inf'),
        'f1_weighted': 0.0,
        'epoch': 0
    }
    patience_counter = 0
    best_state_dict = None
    
    # 学习率预热
    warmup_epochs = 3
    base_lr = optimizer.param_groups[0]['lr']
    warmup_lr = base_lr / 5
    
    for epoch in range(1, n_epochs+1):
        train_loss_sum, train_acc_sum, n_samples = 0.0, 0.0, 0
        start = time.time()
        net.train()
        
        # 学习率预热
        if epoch <= warmup_epochs:
            lr = warmup_lr + (base_lr - warmup_lr) * epoch / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        
        optimizer.zero_grad()
        
        for batch_idx, batch_data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
            
            # 调试信息：打印批次数据形状
            logger.debug(f"Batch {batch_idx} - img shape: {batch_data['img'].shape}, label shape: {batch_data['label'].shape}")
                
            x = batch_data['img'].to(device, non_blocking=True)
            y = batch_data['label'].to(device, non_blocking=True)
            
            try:
                with autocast():
                    y_hat = net(x)
                    logger.debug(f"Model output shape: {y_hat.shape}")
                    l = loss_fn(y_hat, y)
                
                scaler.scale(l).backward()
                
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                train_loss_sum += l.item() * b_size
                train_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
                n_samples += b_size
            except Exception as e:
                logger.error(f"批次 {batch_idx} 训练出错: {str(e)}")
                logger.error(f"错误详情 - x shape: {x.shape}, y shape: {y.shape}, y_hat shape: {y_hat.shape if 'y_hat' in locals() else 'N/A'}")
                raise e
        
        if n_samples == 0:
            logger.warning(f"Epoch {epoch}: 无有效训练样本")
            continue
            
        train_loss = train_loss_sum / n_samples
        train_acc = train_acc_sum / n_samples

        # 验证集评估
        dev_loss, dev_acc = evaluate_performance(net, dev_loader, loss_fn, device)
        _, _, _, _, f1_weighted, _, _, _ = evaluate_performance(net, dev_loader, loss_fn, device, f1=True)
        
        # 学习率调度
        if epoch > warmup_epochs and scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(dev_loss)
            else:
                scheduler.step()

        logger.info(
            f"Epoch {epoch}: "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"dev_loss: {dev_loss:.4f}, dev_acc: {dev_acc:.4f}, "
            f"f1_weighted: {f1_weighted:.4f}, "
            f"lr: {optimizer.param_groups[0]['lr']:.6f}"
        )
        
        # 多指标早停
        is_better = (dev_acc > best_metrics['dev_acc'] + 0.01) or \
                    (dev_acc >= best_metrics['dev_acc'] and dev_loss < best_metrics['dev_loss']) or \
                    (f1_weighted > best_metrics['f1_weighted'] + 0.01)
        
        if is_better:
            best_metrics['dev_acc'] = dev_acc
            best_metrics['dev_loss'] = dev_loss
            best_metrics['f1_weighted'] = f1_weighted
            best_metrics['epoch'] = epoch
            patience_counter = 0
            best_state_dict = net.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= early_stop:
                logger.info(f"Early Stopped. best_epoch: {best_metrics['epoch']}, "
                            f"best_dev_acc: {best_metrics['dev_acc']:.4f}, "
                            f"best_f1: {best_metrics['f1_weighted']:.4f}")
                break
 
    # 加载最优模型
    if best_state_dict is not None:
        net.load_state_dict(best_state_dict)
    
    return net

# 主函数
def main(label_name ="", seed_list=[2023, 2024, 2025], modality="", path=""):
    # 初始化日志
    logger = init_logger()
    
    # 初始化结果文件
    result_name = f"/home/zhangxiaohan/Picture/mobilevit/{modality}_improved_result.csv"
    summary_name = f"/home/zhangxiaohan/Picture/mobilevit/{modality}_improved_summary.csv"
    Path(result_name).parent.mkdir(parents=True, exist_ok=True)
    
    with open(result_name, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view', 'seed', 'fold', 'acc', 'precision_weighted', 'recall_weighted', 
                         'f1_weighted', 'kappa', 'f1_macro', 'f1_micro', 'status'])
    
    all_results = []
    
    # 遍历随机种子
    for seed in seed_list:
        set_seed(seed)
        
        # 初始化日志
        log_file = f'/home/zhangxiaohan/Picture/mobilevit/train_log/{modality}_improved_seed{seed}.log'
        logger = init_logger(log_file)
        
        # 优化的训练参数
        batch_size = 16  # 减小批次大小
        n_epochs = 200   # 增加训练轮数
        lr = 0.0001      # 降低学习率
        weight_decay = 1e-5  # 增加权重衰减
        early_stop = 30
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 5折交叉验证
        k = 5
        for i in range(k):
            logger.info(f"\n----- {modality} Seed {seed} Fold {i+1} -----")
            
            # 加载数据集（获取实际类别数）
            try:
                train_loader, val_loader, test_loader, feature_dim, num_classes = EnhancedTCMDataloader(
                    image_path=path, 
                    name=label_name,
                    batch_size=batch_size,
                    seed=seed,
                    k=k,
                    test=i,
                    view_type=modality
                )
                logger.info(f"当前折使用类别数: {num_classes}")
                if train_loader.dataset.empty:
                    raise ValueError("训练集为空")
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 数据集加载失败: {str(e)}")
                result_row = [modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"load_error: {str(e)}"]
                all_results.append(result_row)
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(result_row)
                continue
            
            # 计算类别权重
            class_weights = None
            try:
                # 从训练集获取标签计算权重
                if hasattr(train_loader.dataset, 'train_labels'):
                    labels = train_loader.dataset.train_labels
                    weights = safe_compute_class_weights(labels)
                    # 修复：确保类别权重张量形状正确
                    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
                    logger.info(f"类别权重: {class_weights.cpu().numpy()}, 形状: {class_weights.shape}")
            except Exception as e:
                logger.warning(f"计算类别权重失败: {str(e)}")
            
            # 使用改进的损失函数（适配实际类别数）
            loss_fn = FocalLossWithSmoothing(
                alpha=class_weights, 
                gamma=1.5,  # 降低gamma值
                smoothing=0.1,
                num_classes=num_classes
            )
            
            # 初始化改进的模型（使用实际类别数）
            net = ImprovedModel(
                num_classes=num_classes, 
                input_dim=feature_dim,
                dropout_rate=0.1  # 降低dropout
            )
            
            # 优化器配置
            optimizer = optim.AdamW(
                net.parameters(), 
                lr=lr, 
                weight_decay=weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
            
            # 学习率调度器
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5,  # 更平缓的学习率衰减
                patience=10,
                min_lr=1e-7,
                verbose=True
            )

            # 训练模型
            try:
                trained_net = train_improved_model(
                    net, train_loader, val_loader, loss_fn, optimizer, 
                    n_epochs, device, early_stop, scheduler
                )
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 训练失败: {str(e)}")
                result_row = [modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"train_error: {str(e)}"]
                all_results.append(result_row)
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(result_row)
                continue

            # 评估模型
            try:
                if test_loader.dataset.empty:
                    raise ValueError("测试集为空")
                test_loss, test_acc, test_precision, test_recall, test_f1, test_kappa, test_f1_macro, test_f1_micro = evaluate_performance(trained_net, test_loader, loss_fn, device, f1=True)
                
                logger.info(
                    f"{modality} Seed {seed} Fold {i+1} Test Results - "
                    f"acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}, "
                    f"kappa: {test_kappa:.4f}, precision: {test_precision:.4f}"
                )
                
                # 写入结果
                result_row = [modality, seed, i+1, test_acc, test_precision, test_recall, 
                             test_f1, test_kappa, test_f1_macro, test_f1_micro, "success"]
                all_results.append(result_row)
                
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(result_row)
                    
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 评估失败: {str(e)}")
                result_row = [modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"eval_error: {str(e)}"]
                all_results.append(result_row)
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(result_row)
    
    # 生成汇总报告
    valid_results = [r for r in all_results if r[-1] == "success"]
    if valid_results:
        acc_list = [r[3] for r in valid_results]
        f1_list = [r[6] for r in valid_results]
        kappa_list = [r[7] for r in valid_results]
        
        avg_acc = np.mean(acc_list)
        std_acc = np.std(acc_list)
        avg_f1 = np.mean(f1_list)
        avg_kappa = np.mean(kappa_list)
        
        logger.info(f"\n===== 最终结果汇总 =====")
        logger.info(f"有效实验数: {len(valid_results)}")
        logger.info(f"平均准确率: {avg_acc:.4f} ± {std_acc:.4f}")
        logger.info(f"平均F1分数: {avg_f1:.4f}")
        logger.info(f"平均Kappa值: {avg_kappa:.4f}")
        
        # 保存汇总
        with open(summary_name, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['metric', 'mean', 'std', 'min', 'max'])
            writer.writerow(['accuracy', avg_acc, std_acc, np.min(acc_list), np.max(acc_list)])
            writer.writerow(['f1_weighted', avg_f1, np.std(f1_list), np.min(f1_list), np.max(f1_list)])
            writer.writerow(['kappa', avg_kappa, np.std(kappa_list), np.min(kappa_list), np.max(kappa_list)])
    else:
        logger.warning("没有有效结果")
    
    logger.info(f"\n所有训练完成！结果已保存到: {result_name}")


if __name__ == "__main__":
    argument = [("rotated0","/home/zhangxiaohan/Picture/mobilevit/rotated0_moblievit.pkl")]
    modality, path = argument[0]
    main(
        label_name="label", 
        seed_list=[2023, 2024, 2025], 
        modality=modality, 
        path=path
    )