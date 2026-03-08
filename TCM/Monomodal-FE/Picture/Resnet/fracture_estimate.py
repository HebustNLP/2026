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
import pickle

os.chdir(sys.path[0])  # 确保当前工作目录就是Python脚本所在的目录

os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # 改动
logger = logging.getLogger()

# 设置随机种子,确保在使用随机数时能够复现结果,增强实验的可复现性
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# 模型构造（适配动态特征维度+角度专属结构）
class Model(nn.Module):
    def __init__(self, num_classes=3, view_type="rotated0", input_dim=1536):
        """
        改进点：增加input_dim参数，支持动态输入维度
        :param num_classes: 分类数
        :param view_type: 角度类型
        :param input_dim: 特征输入维度（ViT/DeiT=1536，ResNet50=2048）
        """
        super().__init__()
        # 不同角度使用不同的网络结构，输入维度动态适配
        view_config = {
            "rotated0": [input_dim, 512, 256],}
        # 获取当前角度的维度配置
        dim = view_config.get(view_type, [input_dim, 256, 128])
        dim.append(num_classes)
        
        layers = []
        for i in range(1, len(dim)): 
            layers.append(nn.Linear(dim[i - 1], dim[i]))
            if i < len(dim) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.3))  # 增加dropout，防止过拟合
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        out = self.fc(x)
        return out

# 初始化数据集（增强鲁棒性+角度校验+特征维度记录）
class TCMDataset(Dataset):
    def __init__(self, root_path="./data", image_path="", name="", mode="", seed=2023, k=5, test=0, view_type="rotated0"):  # 折数改为5，适配小数据
        super().__init__()
            
        self.root_path = root_path
        self.name = name    # 标签名
        self.view_type = view_type  # 记录角度类型
        self.input_dim = 1536  # 默认维度，后续根据特征更新
 
        # 加载问诊数据
        self.data = pd.read_csv(Path('/home/sharing/disk3/zhangxiaohan/chapter3/BoneFractureDataset/pic_info.csv'), encoding="utf-8")
        
        # 打开提取到的特征文件(字典)
        with open(image_path, 'rb') as f:
            self.img = pickle.load(f)
        
        # 校验并记录特征维度（核心修复点）
        if self.img:
            sample_feat = next(iter(self.img.values()))
            self.input_dim = sample_feat.shape[0]  # 动态获取特征维度
            logger.info(f"{view_type} 特征维度校验: {sample_feat.shape}")
            if self.input_dim != 1536:
                logger.warning(f"特征维度非默认值！预期1536，实际{self.input_dim}（已自动适配）")
            else:
                logger.info(f"特征维度符合预期: {self.input_dim}")
        
        # 如果特征文件中没有这个病人对应的图片特征 则把data中对应这个病人的行删去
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
            return
        self.empty = False

        # 动态调整折数（避免样本不足）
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
        
        # 进一步划分训练集为训练+验证（样本不足时复用）
        if len(train_idx) < 2:
            val_idx = train_idx
        else:
            train_idx, val_idx, _, _ = train_test_split(
                train_idx, self.data.loc[train_idx][self.name], 
                test_size=0.2, random_state=seed, stratify=self.data.loc[train_idx][self.name]
            )
        
        if mode == 'train':
            self.data = self.data.loc[train_idx].reset_index(drop=True)
        elif mode == 'val':
            self.data = self.data.loc[val_idx].reset_index(drop=True)
        else:
            self.data = self.data.loc[test_idx].reset_index(drop=True)

    # 返回数据集中的样本数量
    def __len__(self):
        return len(self.data) if not self.empty else 0
    
    # 用于实现索引操作
    def __getitem__(self, index):
        sample = {
            'id': self.data[self.view_type][index],
            'label': torch.tensor(int(self.data[self.name][index]), dtype=torch.long)
        }
        sample['img'] = self.img[self.data[self.view_type][index]]
        return sample
    
    # 新增：获取特征输入维度
    def get_input_dim(self):
        return self.input_dim

# 加载数据集（新增返回特征维度）
def TCMDataloader(root_path="./data", image_path ="", name="", seed=2023, batch_size=8, num_workers=0, k=5, test=0, view_type="closeup"):
    train_set = TCMDataset(root_path, image_path, name, mode="train", k=k, test=test, seed=seed, view_type=view_type)
    val_set = TCMDataset(root_path, image_path, name, mode="val", k=k, test=test, seed=seed, view_type=view_type)
    test_set = TCMDataset(root_path, image_path, name, mode="test", k=k, test=test, seed=seed, view_type=view_type)
    
    # 适配小样本的批次大小
    train_bs = min(batch_size, len(train_set)) if len(train_set) > 0 else 1
    val_bs = min(batch_size, len(val_set)) if len(val_set) > 0 else 1
    test_bs = min(batch_size, len(test_set)) if len(test_set) > 0 else 1
    
    train_loader = DataLoader(train_set, batch_size=train_bs, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=val_bs, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=test_bs, shuffle=False, num_workers=num_workers)
    
    # 获取特征输入维度（从训练集获取）
    input_dim = train_set.get_input_dim() if not train_set.empty else 1536
    
    return train_loader, val_loader, test_loader, input_dim

# 模型评估（修复批次为1的问题+更鲁棒的指标计算）
def evaluate_dev(net, dev_loader, loss, device, f1=False):
    dev_loss_sum, dev_acc_sum, n_samples = 0.0, 0.0, 0
    y_pred, y_true = [], []
    with torch.no_grad():
        net.eval()
        for batch_data in dev_loader:
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
            x = batch_data['img'].view(b_size, -1).to(device)
            y = batch_data['label'].to(device)
            y_hat = net(x)
            l = loss(y_hat, y)
            y_pred.append(y_hat.cpu())
            y_true.append(y.cpu())
            dev_loss_sum += l.item() * b_size  # 按样本数加权loss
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

# 模型训练（优化参数+早停逻辑）
def train_model(net, train_loader, dev_loader, loss, optimizer, n_epochs, device, early_stop=-1, scheduler=None):
    # 空数据检查
    if len(train_loader.dataset) == 0 or len(dev_loader.dataset) == 0:
        logger.warning("训练/验证集为空，跳过训练")
        return net
    
    net = net.to(device)
    logger.info(f"Training on {device}")
    best_dev_acc, best_epoch = 0.0, 0
    patience_counter = 0  # 早停计数器
    
    for epoch in range(1, n_epochs+1):
        train_loss_sum, train_acc_sum, n_samples = 0.0, 0.0, 0
        start = time.time()
        net.train()
        
        for batch_data in tqdm(train_loader):
            b_size = len(batch_data['id'])
            if b_size == 0:
                continue
            x = batch_data['img'].view(b_size, -1).to(device)
            y = batch_data['label'].to(device)
            y_hat = net(x)
            l = loss(y_hat, y)
            optimizer.zero_grad()
            l.backward()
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
        dev_loss, dev_acc = evaluate_dev(net, dev_loader, loss, device)
        if scheduler is not None:
            scheduler.step(dev_loss)  # 基于验证集loss调整学习率

        logger.info(f"Epoch {epoch}: train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, dev_loss: {dev_loss:.4f}, dev_acc: {dev_acc:.4f}, time: {time.time()-start:.1f}")
        
        # 早停逻辑
        if early_stop > 0:
            if dev_acc > best_dev_acc:
                best_dev_acc = dev_acc
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stop:
                    logger.info(f"Early Stopped. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
                    break
 
    logger.info(f"Training finished. best_epoch: {best_epoch}, best_dev_acc: {best_dev_acc:.4f}")
    return net

# 主函数（增加角度区分+优化参数+适配动态维度）
def main(label_name ="", seed_list=[2020,2021,2022, 2023, 2024], modality="", path=""):
    # 初始化CSV文件
    result_name = f"/home/zhangxiaohan/Picture/Resnet/{modality}_result.csv"
    Path(result_name).parent.mkdir(parents=True, exist_ok=True)
    
    with open(result_name, 'w', newline='') as f:
        writer = csv.writer(f)
        # 表头增加角度列，方便对比
        writer.writerow(['view', 'seed', 'fold', 'acc', 'precision_weighted', 'recall_weighted', 
                         'f1_weighted', 'kappa', 'f1_macro', 'f1_micro', 'status', 'input_dim'])
    
    # 遍历不同随机种子
    for seed in seed_list:
        set_seed(seed)
        num_class = 3
        
        # 配置日志（每个种子单独日志）
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        
        log_dir = Path(f'/home/zhangxiaohan/Picture/Resnet/train_log')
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
        
        # 优化后的训练参数（适配小数据）
        batch_size = 4  # 减小批次
        n_epochs = 100  # 减少训练轮数
        lr = 0.0003  # 降低学习率
        early_stop = 15  # 缩短早停
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        loss_fn = nn.CrossEntropyLoss()

        logger.info(f"\n==================== Start Training ({modality}, seed={seed}) ====================")
        
        # 动态折数（最多5折）
        k = 5
        for i in range(k):
            logger.info(f"\n----- {modality} Seed {seed} Fold {i+1} -----")
            
            # 加载数据集（新增获取特征维度）
            try:
                train_loader, val_loader, test_loader, input_dim = TCMDataloader(
                    image_path=path, 
                    name=label_name,
                    batch_size=batch_size,
                    seed=seed,
                    k=k,
                    test=i,
                    view_type=modality
                )
                # 空数据集检查
                if train_loader.dataset.empty:
                    raise ValueError("训练集为空")
                logger.info(f"当前特征输入维度: {input_dim}（适配{path}）")
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 数据集加载失败: {str(e)}")
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"load_error: {str(e)}", 0])
                continue

            # 初始化角度+维度专属模型（核心修复点）
            net = Model(num_classes=num_class, view_type=modality, input_dim=input_dim)
            optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)  # 增加权重衰减
            # 移除verbose参数，消除警告
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5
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
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"train_error: {str(e)}", input_dim])
                continue

            # 评估模型
            try:
                if test_loader.dataset.empty:
                    raise ValueError("测试集为空")
                test_loss, test_acc, test_precision, test_recall, test_f1, test_kappa, test_f1_macro, test_f1_micro = evaluate_dev(trained_net, test_loader, loss_fn, device, f1=True)
                
                logger.info(f"{modality} Seed {seed} Fold {i+1} Test Results - acc: {test_acc:.4f}, f1_weighted: {test_f1:.4f}, kappa: {test_kappa:.4f}")
                
                # 写入结果（增加维度列）
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, test_acc, test_precision, test_recall, 
                                     test_f1, test_kappa, test_f1_macro, test_f1_micro, "success", input_dim])
                    
            except Exception as e:
                logger.error(f"{modality} Seed {seed} Fold {i+1} 评估失败: {str(e)}")
                with open(result_name, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([modality, seed, i+1, 0, 0, 0, 0, 0, 0, 0, f"eval_error: {str(e)}", input_dim])
    
    logger.info(f"\n所有实验完成！{modality} 结果已保存到: {result_name}")


if __name__ == "__main__":
    argument = [("rotated0","/home/zhangxiaohan/Picture/Resnet/rotated0_resnet50.pkl")]
    modality, path = argument[0]
    main(label_name="label", seed_list=[2020,2021,2022, 2023, 2024], modality=modality, path=path)