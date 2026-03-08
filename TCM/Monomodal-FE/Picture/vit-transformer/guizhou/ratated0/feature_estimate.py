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
import pickle
from torch.nn import functional as F
from scipy import stats
from collections import Counter
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau

os.chdir(sys.path[0])
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# ===================== 初始化全局日志配置 =====================
def setup_logger():
    """初始化全局日志配置"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 清除已有处理器
    logger.handlers.clear()
    
    # 添加控制台处理器
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)
    
    return logger

# 初始化全局logger
logger = setup_logger()

# ===================== 核心优化：全局配置（针对准确率提升到0.7+） =====================
CONFIG = {
    "BATCH_SIZE": 8,                # 减小批次，提升小样本学习能力
    "LEARNING_RATE": 1e-4,          # 降低学习率，提升稳定性
    "WEIGHT_DECAY": 5e-5,           # 降低权重衰减，避免欠拟合
    "N_EPOCHS": 400,                # 增加训练轮数
    "EARLY_STOP": 80,               # 更长的早停耐心
    "DROPOUT_RATE": 0.1,            # 降低dropout，减少信息丢失
    "SEED_LIST": [2023, 2024, 2025, 2026, 2027,2028,2029,2030],
    "NUM_FOLDS": 5,
    "NUM_CLASSES": 3,
    "FEATURE_DIM": 1536,
    "USE_FOCAL_LOSS": True,        
    "USE_LABEL_SMOOTHING": 0.05,   
    "USE_MIXUP": False,             # 关闭MixUp，避免降低学习信号
    "MIXUP_ALPHA": 0.2,             
    "USE_WEIGHTED_SAMPLER": True,  
    "USE_ENSEMBLE": True,          
    "ENSEMBLE_VOTES": 5,            # 增加集成投票数
    "USE_FEATURE_SCALING": True,   
    "USE_CLASS_WEIGHTS": True,     
    "CLASS_WEIGHT_POWER": 1.5,      # 增强类别权重
    "WARMUP_EPOCHS": 10,           
    "GRADIENT_CLIP": 5.0,           
    "USE_ADASAMPLER": True,         # 使用高级自适应采样
    "USE_LEARNING_RATE_FINDER": False,
    "OPTIMIZER": "AdamW",           # 优化器选择
    "USE_BATCH_NORMALIZATION": True,
    "MODEL_DEPTH": "medium",        # 模型深度
    "USE_TEST_TIME_AUG": True,      # 测试时增强
    # 新增：数据列名配置
    "IMAGE_ID_COLUMN": "closeup",   # 默认的图片ID列名（根据你的数据调整）
    "VALID_IMAGE_COLUMNS": ["closeup", "rotated0", "rotated90", "rotated180", "rotated270"],  # 有效的列名列表
}

# 设置强可复现随机种子
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# ===================== 核心优化1：增强版Focal Loss（解决类别不平衡） =====================
class EnhancedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.5, reduction='mean', label_smoothing=0.05):
        super(EnhancedFocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, input, target):
        n_class = input.size(-1)
        
        # 改进的标签平滑
        if self.label_smoothing > 0:
            one_hot = torch.zeros_like(input).scatter(1, target.view(-1, 1), 1)
            one_hot = one_hot * (1 - self.label_smoothing) + self.label_smoothing / n_class
            log_prob = F.log_softmax(input, dim=-1)
            ce_loss = -(one_hot * log_prob).sum(dim=-1)
        else:
            ce_loss = F.cross_entropy(input, target, reduction='none', weight=self.alpha)
        
        # 改进的Focal Loss核心 - 降低gamma减少对易分样本的抑制
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        
        # 类别权重融合
        if self.alpha is not None and isinstance(self.alpha, torch.Tensor):
            alpha_t = self.alpha[target]
            focal_weight = alpha_t * focal_weight
        
        loss = ce_loss * focal_weight
        
        # 添加L2正则化项
        l2_reg = torch.tensor(0., device=input.device)
        for param in self.parameters():
            l2_reg += torch.norm(param)
        loss = loss + 1e-4 * l2_reg
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

# ===================== 核心优化2：自适应采样器 =====================
def create_ada_sampler(dataset):
    """自适应加权采样器"""
    if dataset.empty or not CONFIG["USE_ADASAMPLER"] or dataset.class_weights is None:
        return None
    
    # 计算自适应权重
    label_counts = Counter(dataset.labels)
    max_count = max(label_counts.values())
    
    # 非线性权重
    weights = []
    for label in dataset.labels:
        weight = (max_count / label_counts[label]) ** CONFIG["CLASS_WEIGHT_POWER"]
        weights.append(weight)
    
    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum() * len(weights)
    
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(dataset) * 3,  # 增加采样数量
        replacement=True
    )
    return sampler

# ===================== 核心优化3：改进的网络结构（更深+残差连接） =====================
class EnhancedModel(nn.Module):
    def __init__(self, num_classes=3, input_dim=1536, dropout_rate=0.1):
        super().__init__()
        
        # 特征提取器（中等深度+残差连接）
        self.fc1 = nn.Linear(input_dim, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.drop1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.drop2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.drop3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(512, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.drop4 = nn.Dropout(dropout_rate/2)
        
        # 残差连接
        self.res1 = nn.Linear(input_dim, 1024)
        self.res2 = nn.Linear(1024, 256)
        
        # 分类头
        self.classifier = nn.Linear(256, num_classes)
        
        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """改进的权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 特征提取 + 残差连接
        out1 = F.relu(self.bn1(self.fc1(x)))
        out1 = self.drop1(out1)
        
        out2 = F.relu(self.bn2(self.fc2(out1)))
        out2 = self.drop2(out2)
        # 残差连接1
        res1 = F.relu(self.res1(x))
        out2 = out2 + 0.1 * res1
        
        out3 = F.relu(self.bn3(self.fc3(out2)))
        out3 = self.drop3(out3)
        
        out4 = F.relu(self.bn4(self.fc4(out3)))
        out4 = self.drop4(out4)
        # 残差连接2
        res2 = F.relu(self.res2(out2))
        out4 = out4 + 0.1 * res2
        
        # 分类
        pred = self.classifier(out4)
        
        return pred

# ===================== 核心优化4：增强型数据集（修复列名问题） =====================
class EnhancedTCMDataset(Dataset):
    def __init__(self, root_path="./data", image_path="", name="", mode="", seed=2023, k=5, test=0, view_type="closeup"):
        super().__init__()
            
        self.root_path = root_path
        self.name = name
        self.view_type = view_type
        self.mode = mode
        self.seed = seed
        self.scaler = None
        self.empty = True
        
        try:
            # 加载数据
            self.data = pd.read_csv(Path('/home/sharing/disk3/zhangxiaohan/chapter3/Guizhoudata/pic_info.csv'), encoding="utf-8")
            
            # 调试：打印数据列名，帮助确认正确的列名
            logger.info(f"数据文件列名: {list(self.data.columns)}")
            logger.info(f"请求的view_type: {view_type}")
            
            # 检查列名是否存在，不存在则使用默认列名
            if view_type not in self.data.columns:
                logger.warning(f"列名 '{view_type}' 不存在！")
                # 尝试从有效列名列表中找可用的列
                valid_cols = [col for col in CONFIG["VALID_IMAGE_COLUMNS"] if col in self.data.columns]
                if valid_cols:
                    self.image_column = valid_cols[0]
                    logger.warning(f"自动切换到可用列: {self.image_column}")
                else:
                    logger.error("没有找到有效的图片ID列！")
                    return
            else:
                self.image_column = view_type
            
            # 加载特征文件
            if not os.path.exists(image_path):
                logger.error(f"特征文件不存在: {image_path}")
                return
            
            with open(image_path, 'rb') as f:
                self.img = pickle.load(f)
            
            # 检查特征文件是否为空
            if not self.img or len(self.img) == 0:
                logger.error("特征文件为空！")
                return
            
            # 特征校验和过滤
            drop_list = []
            for i, v in self.data[self.image_column].items():
                if pd.isna(v) or v not in self.img.keys():
                    drop_list.append(i)
            
            logger.info(f"过滤掉 {len(drop_list)} 个无效样本")
            self.data = self.data.drop(drop_list)
            self.data = self.data.reset_index(drop=True)

            self.empty = len(self.data) == 0
            if self.empty:
                logger.error(f"{self.image_column} 无有效样本！")
                return
            
            logger.info(f"成功加载 {len(self.data)} 个有效样本")

            # 动态调整折数
            min_samples_per_fold = max(4, CONFIG["NUM_CLASSES"] * 3)  # 增加每折最小样本数
            k = min(k, len(self.data) // min_samples_per_fold)
            k = max(2, k)
            
            # 分层K折
            cv_split = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            train_idx, val_idx, test_idx = [], [], []
            
            for fold_idx, (train_val_idx, fold_test_idx) in enumerate(cv_split.split(self.data.index, self.data[self.name])):
                if fold_idx == test:
                    test_idx = fold_test_idx.tolist()
                    # 训练验证集拆分 - 调整比例
                    if len(train_val_idx) > min_samples_per_fold * 2:
                        tr_idx, va_idx = train_test_split(
                            train_val_idx, 
                            test_size=0.2,  # 增加验证集比例到20%
                            random_state=seed, 
                            stratify=self.data.loc[train_val_idx][self.name]
                        )
                        train_idx = tr_idx.tolist()
                        val_idx = va_idx.tolist()
                    else:
                        train_idx = train_val_idx.tolist()
                        val_idx = train_val_idx.tolist()
                elif fold_idx == 0 and test_idx == []:
                    train_idx = train_val_idx.tolist()
                    val_idx = train_val_idx.tolist()
            
            # 分配数据
            if mode == 'train':
                self.data = self.data.loc[train_idx].reset_index(drop=True)
                self.augment = True
                logger.info(f"训练集样本数: {len(self.data)}")
            elif mode == 'val':
                self.data = self.data.loc[val_idx].reset_index(drop=True)
                self.augment = False
                logger.info(f"验证集样本数: {len(self.data)}")
            else:
                self.data = self.data.loc[test_idx].reset_index(drop=True)
                self.augment = False
                logger.info(f"测试集样本数: {len(self.data)}")

            # 加载并预处理所有特征
            self.features = []
            self.labels = []
            self.ids = []
            
            for idx in range(len(self.data)):
                img_id = self.data[self.image_column][idx]
                feature = self.img[img_id]
                
                # 特征格式统一
                if isinstance(feature, np.ndarray):
                    feature = feature.astype(np.float32).flatten()
                elif torch.is_tensor(feature):
                    feature = feature.cpu().numpy().astype(np.float32).flatten()
                
                # 特征标准化 - 使用MinMaxScaler替代StandardScaler，更稳定
                if CONFIG["USE_FEATURE_SCALING"]:
                    if mode == 'train':
                        if self.scaler is None:
                            self.scaler = MinMaxScaler(feature_range=(-1, 1))  # 归一化到[-1,1]
                            all_train_features = []
                            for i in range(len(self.data)):
                                img_id_train = self.data[self.image_column][i]
                                ft = self.img[img_id_train]
                                if isinstance(ft, np.ndarray):
                                    ft = ft.astype(np.float32).flatten()
                                elif torch.is_tensor(ft):
                                    ft = ft.cpu().numpy().astype(np.float32).flatten()
                                all_train_features.append(ft)
                            self.scaler.fit(all_train_features)
                        feature = self.scaler.transform(feature.reshape(1, -1)).flatten()
                    else:
                        if hasattr(self.__class__, '_global_scaler') and self.__class__._global_scaler is not None:
                            feature = self.__class__._global_scaler.transform(feature.reshape(1, -1)).flatten()
                
                self.features.append(feature)
                self.labels.append(int(self.data[self.name][idx]))
                self.ids.append(img_id)
            
            # 保存训练集的scaler
            if mode == 'train' and CONFIG["USE_FEATURE_SCALING"]:
                self.__class__._global_scaler = self.scaler

            # 计算改进的类别权重
            self.class_weights = self._get_class_weights()
            
            # 打印标签分布
            label_dist = Counter(self.labels)
            logger.info(f"标签分布: {dict(label_dist)}")
            
        except Exception as e:
            logger.error(f"数据集初始化失败: {str(e)}", exc_info=True)
            self.empty = True
            return

    def _get_class_weights(self):
        """增强的类别权重计算"""
        if len(self.labels) == 0:
            return None
        
        label_counts = Counter(self.labels)
        total = sum(label_counts.values())
        
        # 非线性权重
        weights = {}
        max_count = max(label_counts.values())
        for cls in range(CONFIG["NUM_CLASSES"]):
            count = label_counts.get(cls, 1)
            weights[cls] = (max_count / count) ** CONFIG["CLASS_WEIGHT_POWER"]
        
        # 转换为样本权重
        sample_weights = [weights[label] for label in self.labels]
        return np.array(sample_weights, dtype=np.float32)

    def _augment_feature(self, feature):
        """温和的特征增强"""
        if not self.augment:
            return feature
        
        # 非常温和的噪声
        noise = np.random.normal(0, 0.001, feature.shape)
        feature = feature + noise
        
        # 随机缩放
        scale = np.random.uniform(0.98, 1.02)
        feature = feature * scale
        
        return feature

    def __len__(self):
        return len(self.labels) if not self.empty else 0
    
    def __getitem__(self, index):
        feature = self.features[index].copy()
        
        # 特征增强
        if self.augment:
            feature = self._augment_feature(feature)
        
        # 转换为tensor
        feature_tensor = torch.from_numpy(feature).float()
        
        sample = {
            'id': self.ids[index],
            'label': torch.tensor(self.labels[index], dtype=torch.long),
            'img': feature_tensor
        }
        
        return sample

# 初始化全局scaler
EnhancedTCMDataset._global_scaler = None

# ===================== 数据加载器 =====================
def EnhancedTCMDataloader(root_path="./data", image_path ="", name="", seed=2023, batch_size=8, num_workers=0, k=5, test=0, view_type="closeup"):
    # 重置全局scaler
    EnhancedTCMDataset._global_scaler = None
    
    train_set = EnhancedTCMDataset(root_path, image_path, name, mode="train", k=k, test=test, seed=seed, view_type=view_type)
    val_set = EnhancedTCMDataset(root_path, image_path, name, mode="val", k=k, test=test, seed=seed, view_type=view_type)
    test_set = EnhancedTCMDataset(root_path, image_path, name, mode="test", k=k, test=test, seed=seed, view_type=view_type)
    
    # 检查数据集是否有效
    if train_set.empty and val_set.empty and test_set.empty:
        logger.error("所有数据集都为空！")
        return None, None, None
    
    # 动态调整批次大小
    train_bs = min(batch_size, len(train_set), 16) if not train_set.empty else 1
    val_bs = min(batch_size * 2, len(val_set), 32) if not val_set.empty else 1
    test_bs = min(batch_size * 2, len(test_set), 32) if not test_set.empty else 1
    
    train_bs = max(2, train_bs)
    val_bs = max(1, val_bs)
    test_bs = max(1, test_bs)
    
    # 训练集使用自适应采样器
    train_sampler = create_ada_sampler(train_set)
    
    # 数据加载器配置
    train_loader = None
    if not train_set.empty:
        train_loader = DataLoader(
            train_set, 
            batch_size=train_bs, 
            sampler=train_sampler if train_sampler else None,
            shuffle=train_sampler is None,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=True
        )
    
    val_loader = None
    if not val_set.empty:
        val_loader = DataLoader(
            val_set, 
            batch_size=val_bs, 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    test_loader = None
    if not test_set.empty:
        test_loader = DataLoader(
            test_set, 
            batch_size=test_bs, 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader

# ===================== 测试时增强 =====================
def test_time_augmentation(model, x, device, n_aug=5):
    """测试时增强"""
    if not CONFIG["USE_TEST_TIME_AUG"] or n_aug <= 1:
        return model(x)
    
    preds = []
    model.eval()
    
    with torch.no_grad():
        # 原始预测
        pred = model(x)
        preds.append(F.softmax(pred, dim=1))
        
        # 增强预测
        for _ in range(n_aug-1):
            # 添加温和噪声
            noise = torch.normal(0, 0.001, size=x.shape).to(device)
            x_aug = x + noise
            pred_aug = model(x_aug)
            preds.append(F.softmax(pred_aug, dim=1))
    
    # 平均预测
    avg_pred = torch.stack(preds).mean(dim=0)
    return torch.log(avg_pred)  # 返回log概率

# ===================== 训练函数 =====================
def train_enhanced_model(net, train_loader, dev_loader, loss_fn, optimizer, n_epochs, device, early_stop=-1, scheduler=None):
    if train_loader is None or dev_loader is None:
        logger.warning("训练/验证加载器为空，跳过训练")
        return net, 0.0, []
    
    if len(train_loader.dataset) == 0 or len(dev_loader.dataset) == 0:
        logger.warning("训练/验证集为空，跳过训练")
        return net, 0.0, []
    
    net = net.to(device)
    best_dev_acc = 0.0
    best_dev_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None
    history = []
    
    # 学习率预热
    warmup_steps = CONFIG["WARMUP_EPOCHS"] * len(train_loader)
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_steps
    )

    for epoch in range(1, n_epochs+1):
        train_loss_sum, train_acc_sum, n_samples = 0.0, 0.0, 0
        start = time.time()
        net.train()
        
        for batch_idx, batch_data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            # 数据准备
            x = batch_data['img'].float().to(device)
            y = batch_data['label'].to(device)
            
            # 前向传播
            y_hat = net(x)
            l = loss_fn(y_hat, y)
            
            optimizer.zero_grad()
            l.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=CONFIG["GRADIENT_CLIP"])
            
            optimizer.step()
            
            # 学习率预热
            if epoch <= CONFIG["WARMUP_EPOCHS"]:
                warmup_scheduler.step()

            # 计算训练指标
            train_loss_sum += l.item() * b_size
            train_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n_samples += b_size
        
        if n_samples == 0:
            continue
            
        train_loss = train_loss_sum / n_samples
        train_acc = train_acc_sum / n_samples

        # 验证集评估
        dev_metrics = evaluate_dev(net, dev_loader, loss_fn, device, f1=True)
        dev_loss, dev_acc, dev_precision, dev_recall, dev_f1, dev_kappa = dev_metrics[:6]
        
        # 学习率调度
        if scheduler is not None and epoch > CONFIG["WARMUP_EPOCHS"]:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(dev_loss)
            else:
                scheduler.step()

        # 记录历史
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'dev_loss': dev_loss,
            'dev_acc': dev_acc,
            'dev_f1': dev_f1,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        logger.info(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.4f} | Dev F1: {dev_f1:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f} | Time: {time.time()-start:.1f}s"
        )
        
        # 保存最优模型（基于F1 + Kappa）
        combined_score = dev_f1 + dev_kappa/2
        if epoch == 1 or combined_score > (best_dev_f1 + (dev_kappa if best_dev_acc > 0 else 0)/2):
            best_dev_acc = dev_acc
            best_dev_f1 = dev_f1
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = net.state_dict().copy()
        else:
            patience_counter += 1
            if early_stop > 0 and patience_counter >= early_stop:
                logger.info(f"Early Stopped at epoch {epoch}. Best epoch: {best_epoch}, Best Dev F1: {best_dev_f1:.4f}")
                break
 
    # 加载最优模型
    if best_state_dict is not None:
        net.load_state_dict(best_state_dict)
    
    logger.info(f"Training finished. Best epoch: {best_epoch}, Best Dev Acc: {best_dev_acc:.4f}, Best Dev F1: {best_dev_f1:.4f}")
    return net, best_dev_acc, history

# ===================== 评估函数 =====================
def evaluate_dev(net, dev_loader, loss_fn, device, f1=False):
    if dev_loader is None or len(dev_loader.dataset) == 0:
        if f1:
            return [0.0]*8
        return 0.0, 0.0
    
    dev_loss_sum, dev_acc_sum, n_samples = 0.0, 0.0, 0
    y_pred, y_true = [], []
    
    with torch.no_grad():
        net.eval()
        for batch_data in dev_loader:
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].float().to(device)
            y = batch_data['label'].to(device)
            
            # 测试时增强
            if CONFIG["USE_TEST_TIME_AUG"] and not net.training:
                y_hat = test_time_augmentation(net, x, device)
            else:
                y_hat = net(x)
            
            l = loss_fn(y_hat, y)
            
            y_pred.append(y_hat.cpu())
            y_true.append(y.cpu())
            dev_loss_sum += l.item() * b_size
            dev_acc_sum += (y_hat.argmax(dim=1) == y).sum().cpu().item()
            n_samples += b_size
    
    if n_samples == 0:
        if f1:
            return [0.0]*8
        return 0.0, 0.0
    
    dev_loss = dev_loss_sum / n_samples
    dev_acc = dev_acc_sum / n_samples
    
    if f1:
        pred = torch.cat(y_pred).numpy()
        true = torch.cat(y_true).numpy()
        y_pred_argmax = np.argmax(pred, axis=1)
        
        # 计算多个评估指标
        acc = accuracy_score(true, y_pred_argmax)
        precision_weighted = precision_score(true, y_pred_argmax, average='weighted', zero_division=0)
        recall_weighted = recall_score(true, y_pred_argmax, average='weighted', zero_division=0)
        f1_weighted = f1_score(true, y_pred_argmax, average='weighted', zero_division=0)
        kappa = cohen_kappa_score(true, y_pred_argmax)
        f1_macro = f1_score(true, y_pred_argmax, average='macro', zero_division=0)
        f1_micro = f1_score(true, y_pred_argmax, average='micro', zero_division=0)
        
        return (dev_loss, acc, precision_weighted, 
                recall_weighted, f1_weighted, kappa, f1_macro, f1_micro)
    
    return dev_loss, dev_acc

# ===================== 集成评估 =====================
def ensemble_evaluate(models, test_loader, device):
    """增强的多模型集成"""
    if test_loader is None or len(test_loader.dataset) == 0 or len(models) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    
    all_pred_probs = []
    all_true = []
    
    with torch.no_grad():
        for batch_data in test_loader:
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
                
            x = batch_data['img'].float().to(device)
            y = batch_data['label'].cpu().numpy()
            
            # 收集所有模型的概率预测
            batch_probs = []
            for model in models:
                model.eval()
                with torch.inference_mode():
                    # 每个模型都使用测试时增强
                    if CONFIG["USE_TEST_TIME_AUG"]:
                        y_hat = test_time_augmentation(model, x, device)
                    else:
                        y_hat = model(x)
                    probs = F.softmax(y_hat, dim=1).cpu().numpy()
                batch_probs.append(probs)
            
            # 概率平均 + 投票融合
            avg_probs = np.mean(batch_probs, axis=0)
            ensemble_preds = np.argmax(avg_probs, axis=1)
            
            all_pred_probs.append(avg_probs)
            all_true.extend(y)
    
    # 计算集成指标
    if len(all_true) == 0 or len(all_pred_probs) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    
    all_preds = np.argmax(np.vstack(all_pred_probs), axis=1)
    all_true = np.array(all_true)
    
    acc = accuracy_score(all_true, all_preds)
    precision_weighted = precision_score(all_true, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_true, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_true, all_preds, average='weighted', zero_division=0)
    kappa = cohen_kappa_score(all_true, all_preds)
    f1_macro = f1_score(all_true, all_preds, average='macro', zero_division=0)
    f1_micro = f1_score(all_true, all_preds, average='micro', zero_division=0)
    
    return acc, precision_weighted, recall_weighted, f1_weighted, kappa, f1_macro, f1_micro

# ===================== 主函数 =====================
def main(label_name="label", seed_list=CONFIG["SEED_LIST"], modality="rotated0", path="/home/zhangxiaohan/Picture/vit-transformer/guizhou/ratated0/closeup.pkl"):
    """
    主训练函数 - 优化参数提升准确率至0.7+
    """
    global logger
    
    if not isinstance(seed_list, list):
        logger.warning(f"seed_list应该是列表类型，当前类型：{type(seed_list)}，已自动转换为列表")
        seed_list = [seed_list] if isinstance(seed_list, int) else CONFIG["SEED_LIST"]
    
    # 初始化结果文件
    result_dir = Path(f'/home/zhangxiaohan/Picture/vit-transformer/guizhou/ratated0/')
    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / f"{modality}_enhanced_results.csv"
    
    # 初始化CSV文件
    with open(result_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'type', 'view', 'seed', 'fold', 'acc', 'precision_weighted', 'recall_weighted',
            'f1_weighted', 'kappa', 'f1_macro', 'f1_micro', 'status'
        ])
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    logger.info(f"Configuration: {CONFIG}")
    logger.info(f"Using seed list: {seed_list}")
    logger.info(f"Feature file path: {path}")
    
    # 存储所有结果
    all_fold_results = []
    seed_summary_results = []
    
    # 遍历种子
    for seed in seed_list:
        set_seed(seed)
        
        # 配置日志文件
        log_dir = result_dir / 'train_log'
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 添加文件处理器
        fh = logging.FileHandler(log_dir / f"{modality}_enhanced_seed{seed}.log", encoding='utf-8')
        fh_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        fh.setFormatter(fh_formatter)
        fh.setLevel(logging.INFO)
        
        # 移除旧的文件处理器
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler):
                logger.removeHandler(handler)
        logger.addHandler(fh)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Start Enhanced Training ({modality}, seed={seed})")
        logger.info(f"{'='*60}")
        
        # K折训练和集成
        k = CONFIG["NUM_FOLDS"]
        fold_models = []
        fold_results = []
        
        for fold_idx in range(k):
            logger.info(f"\n{'-'*40}")
            logger.info(f"Fold {fold_idx+1}/{k} (Seed {seed})")
            logger.info(f"{'-'*40}")
            
            # 初始化增强模型
            net = EnhancedModel(
                num_classes=CONFIG["NUM_CLASSES"],
                input_dim=CONFIG["FEATURE_DIM"],
                dropout_rate=CONFIG["DROPOUT_RATE"]
            )
            
            # 优化器
            if CONFIG["OPTIMIZER"] == "AdamW":
                optimizer = optim.AdamW(
                    net.parameters(), 
                    lr=CONFIG["LEARNING_RATE"], 
                    weight_decay=CONFIG["WEIGHT_DECAY"],
                    betas=(0.9, 0.999),
                    eps=1e-8
                )
            else:
                optimizer = optim.Adam(
                    net.parameters(), 
                    lr=CONFIG["LEARNING_RATE"], 
                    weight_decay=CONFIG["WEIGHT_DECAY"]
                )
            
            # 学习率调度器 - 使用ReduceLROnPlateau更自适应
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min',
                factor=0.5,
                patience=20,
                min_lr=1e-6,
                verbose=True
            )
            
            # 损失函数
            try:
                # 加载临时数据集计算类别权重
                temp_dataset = EnhancedTCMDataset(
                    image_path=path, name=label_name, mode="train", 
                    seed=seed, k=k, test=fold_idx, view_type=modality
                )
                
                class_weights = None
                if CONFIG["USE_CLASS_WEIGHTS"] and not temp_dataset.empty:
                    label_counts = Counter(temp_dataset.labels)
                    class_weights = torch.ones(CONFIG["NUM_CLASSES"], device=device)
                    max_count = max(label_counts.values())
                    for cls in range(CONFIG["NUM_CLASSES"]):
                        count = label_counts.get(cls, 1)
                        # 非线性权重
                        class_weights[cls] = (max_count / count) ** CONFIG["CLASS_WEIGHT_POWER"]
                    # 归一化权重
                    class_weights = class_weights / class_weights.sum() * CONFIG["NUM_CLASSES"]
                
                loss_fn = EnhancedFocalLoss(
                    alpha=class_weights,
                    gamma=1.5,  # 降低gamma值
                    label_smoothing=CONFIG["USE_LABEL_SMOOTHING"]
                ).to(device)
                
            except Exception as e:
                logger.warning(f"使用默认损失函数: {e}")
                loss_fn = EnhancedFocalLoss(
                    alpha=None,
                    gamma=1.5,
                    label_smoothing=CONFIG["USE_LABEL_SMOOTHING"]
                ).to(device)

            # 加载数据集
            try:
                train_loader, val_loader, test_loader = EnhancedTCMDataloader(
                    image_path=path, 
                    name=label_name,
                    batch_size=CONFIG["BATCH_SIZE"],
                    seed=seed,
                    k=k,
                    test=fold_idx,
                    view_type=modality
                )
                
                # 检查加载器是否有效
                if train_loader is None or val_loader is None:
                    raise ValueError("数据加载器初始化失败")
                
                if len(train_loader.dataset) < CONFIG["NUM_CLASSES"] * 2:
                    raise ValueError(f"训练集样本数不足: {len(train_loader.dataset)}")
                    
            except Exception as e:
                logger.error(f"数据集加载失败: {str(e)}")
                # 写入错误结果
                with open(result_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'fold_result', modality, seed, fold_idx+1, 0, 0, 0,
                        0, 0, 0, 0, f"load_error: {str(e)}"
                    ])
                continue

            # 训练模型
            try:
                trained_net, best_dev_acc, history = train_enhanced_model(
                    net, train_loader, val_loader, loss_fn, optimizer, 
                    CONFIG["N_EPOCHS"], device, CONFIG["EARLY_STOP"], scheduler
                )
                fold_models.append(trained_net)
            except Exception as e:
                logger.error(f"训练失败: {str(e)}", exc_info=True)
                # 写入错误结果
                with open(result_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'fold_result', modality, seed, fold_idx+1, 0, 0, 0,
                        0, 0, 0, 0, f"train_error: {str(e)}"
                    ])
                continue

            # 评估
            try:
                if test_loader is None or len(test_loader.dataset) == 0:
                    raise ValueError("测试集为空")
                
                # 单模型评估
                single_metrics = evaluate_dev(trained_net, test_loader, loss_fn, device, f1=True)
                single_acc = single_metrics[1]
                precision = single_metrics[2]
                recall = single_metrics[3]
                f1_weighted = single_metrics[4]
                kappa = single_metrics[5]
                f1_macro = single_metrics[6]
                f1_micro = single_metrics[7]
                
                # 集成评估
                ensemble_acc = single_acc
                if CONFIG["USE_ENSEMBLE"] and len(fold_models) >= CONFIG["ENSEMBLE_VOTES"]:
                    ensemble_metrics = ensemble_evaluate(
                        fold_models[-CONFIG["ENSEMBLE_VOTES"]:], test_loader, device
                    )
                    ensemble_acc, precision, recall, f1_weighted, kappa, f1_macro, f1_micro = ensemble_metrics
                
                logger.info(f"\nFold {fold_idx+1} Results:")
                logger.info(f"Accuracy: {ensemble_acc:.4f} | F1: {f1_weighted:.4f}")
                logger.info(f"Kappa: {kappa:.4f} | F1 Macro: {f1_macro:.4f}")
                
                # 写入单折结果
                with open(result_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'fold_result', modality, seed, fold_idx+1, ensemble_acc, precision, recall,
                        f1_weighted, kappa, f1_macro, f1_micro, "success"
                    ])
                
                fold_results.append({
                    "acc": ensemble_acc,
                    "f1": f1_weighted,
                    "kappa": kappa
                })
                
                all_fold_results.append({
                    "seed": seed,
                    "fold": fold_idx+1,
                    "acc": ensemble_acc
                })
                
            except Exception as e:
                logger.error(f"评估失败: {str(e)}", exc_info=True)
                # 写入错误结果
                with open(result_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'fold_result', modality, seed, fold_idx+1, 0, 0, 0,
                        0, 0, 0, 0, f"eval_error: {str(e)}"
                    ])
                continue
        
        # 种子汇总
        if fold_results:
            avg_acc = np.mean([r["acc"] for r in fold_results])
            avg_f1 = np.mean([r["f1"] for r in fold_results])
            avg_kappa = np.mean([r["kappa"] for r in fold_results])
            
            logger.info(f"\n{'='*40}")
            logger.info(f"Seed {seed} Summary:")
            logger.info(f"Average Accuracy: {avg_acc:.4f}")
            logger.info(f"Average F1: {avg_f1:.4f}")
            logger.info(f"Average Kappa: {avg_kappa:.4f}")
            logger.info(f"{'='*40}")
            
            # 写入种子汇总结果
            with open(result_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'seed_summary', modality, seed, 'average', avg_acc, '', '',
                    avg_f1, avg_kappa, '', '', "success"
                ])
            
            seed_summary_results.append({
                "seed": seed,
                "avg_acc": avg_acc,
                "avg_f1": avg_f1
            })
    
    # 最终汇总
    if seed_summary_results:
        final_acc = np.mean([r["avg_acc"] for r in seed_summary_results])
        final_f1 = np.mean([r["avg_f1"] for r in seed_summary_results])
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Final Results for {modality}:")
        logger.info(f"Average Accuracy: {final_acc:.4f}")
        logger.info(f"Average F1 Score: {final_f1:.4f}")
        logger.info(f"{'='*60}")
        
        # 写入最终汇总结果
        with open(result_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'final_summary', modality, 'all_seeds', 'average', final_acc, '', '',
                final_f1, '', '', '', "success"
            ])
    
    logger.info(f"\n所有实验完成！结果已保存到: {result_file}")
    return seed_summary_results

if __name__ == "__main__":
    # 运行增强版训练
    # 如果你知道正确的列名，可以手动指定，例如：
    # results = main(modality="closeup")  # 使用正确的列名
    
    # 或者保持原有参数，让代码自动检测
    results = main()