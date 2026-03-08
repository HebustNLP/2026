#MIntRec
# from torch import nn
# import torch
# import torch.nn.functional as F


# def nt_xent_loss(x, temperature):
    
#     # Cosine similarity
#     xcs = F.cosine_similarity(x[None,:,:], x[:,None,:], dim=-1)
#     xcs[torch.eye(x.size(0)).bool()] = float("-inf")

#     # Ground truth labels
#     target = torch.arange(8)
#     target[0::2] += 1
#     target[1::2] -= 1
    
#     # Standard cross entropy loss
#     return F.cross_entropy(xcs / temperature, target, reduction="mean")



# class NT_Xent(nn.Module):
#     def __init__(self, device, temperature=0.1):
#         super(NT_Xent, self).__init__()
#         self.temperature = temperature
#         self.device = device

#     def forward(self, x):
#         # Cosine similarity
#         xcs = F.cosine_similarity(x[None,:,:], x[:,None,:], dim=-1)
#         xcs[torch.eye(x.shape[0]).bool()] = float("-inf")

#         # Ground truth labels
#         target = torch.arange(x.shape[0]).to(self.device)
#         target[0:(x.shape[0]//2)] += x.shape[0]//2
#         target[(x.shape[0]//2):x.shape[0]] -= x.shape[0]//2
        
        
#         # Standard cross entropy loss
#         return F.cross_entropy(xcs / self.temperature, target, reduction="mean")



# if __name__ == '__main__':
#     # pred = torch.randn((3,5))
#     pred = torch.tensor([[ 0.9980, -0.0575, -0.8232,  0.2742, -0.1500],
#         [ 2.2442, -1.2368, -0.3580, -1.5467,  1.2160],
#         [ 0.4012, -1.0329, -0.7617, -1.5828, -0.2026]])
#     print("pred:",pred)
 
#     label = torch.tensor([2,3,4])
#     print("label:",label)

#     loss_fn = GHMLoss()
#     loss = loss_fn(pred, label)
#     print(loss)



#MELD
from torch import nn
import torch
import torch.nn.functional as F

def nt_xent_loss(x, temperature):
    """
    NT-Xent loss for contrastive learning (输入按<样本1,样本1增强,样本2,样本2增强,...>排列)
    Args:
        x (torch.Tensor): 特征张量，形状为[N, D]（N为偶数，D为特征维度）
        temperature (float): 温度系数
    Returns:
        torch.Tensor: 标量损失值
    """
    # 强制输入为二维张量
    if len(x.shape) > 2:
        x = x.view(x.shape[0], -1)
    N = x.size(0)
    if N % 2 != 0:
        raise ValueError(f"Batch size must be even for NT_Xent loss, got {N}")
    
    # 计算余弦相似度矩阵（形状[N, N]）
    xcs = F.cosine_similarity(x[None, :, :], x[:, None, :], dim=-1)
    xcs[torch.eye(N, dtype=torch.bool, device=x.device)] = float("-inf")
    
    # 生成目标标签（形状[N]）
    target = torch.arange(N, device=x.device)
    target[0::2] += 1
    target[1::2] -= 1
    
    # 校验形状
    assert xcs.shape == (N, N), f"xcs shape must be [{N}, {N}], got {xcs.shape}"
    assert target.shape == (N,), f"target shape must be [{N}], got {target.shape}"
    
    return F.cross_entropy(xcs / temperature, target, reduction="mean")

class NT_Xent(nn.Module):
    """NT-Xent loss模块（对比学习）"""
    def __init__(self, device, temperature=0.1):
        super(NT_Xent, self).__init__()
        self.temperature = temperature
        self.device = device

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 特征张量，形状为[N, D]（N为偶数，D为特征维度）
        Returns:
            torch.Tensor: 标量损失值
        """
        # 强制输入为二维张量（展平多余维度）
        if len(x.shape) > 2:
            x = x.view(x.shape[0], -1)
        N = x.shape[0]
        if N % 2 != 0:
            raise ValueError(f"Batch size must be even for NT_Xent loss, got {N}")
        
        # 计算余弦相似度矩阵（形状[N, N]）
        xcs = F.cosine_similarity(x[None, :, :], x[:, None, :], dim=-1)
        xcs[torch.eye(N, dtype=torch.bool, device=x.device)] = float("-inf")
        
        # 生成目标标签（形状[N]）
        target = torch.arange(N, device=x.device)
        target[0::2] += 1
        target[1::2] -= 1
        
        # 校验形状
        assert xcs.shape == (N, N), f"xcs shape must be [{N}, {N}], got {xcs.shape}"
        assert target.shape == (N,), f"target shape must be [{N}], got {target.shape}"
        
        return F.cross_entropy(xcs / self.temperature, target, reduction="mean")

if __name__ == '__main__':
    # 测试用例（批次大小为偶数）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4
    feat_dim = 768
    x = torch.randn(batch_size, feat_dim, device=device)
    
    # 测试函数版
    loss1 = nt_xent_loss(x, temperature=0.1)
    print(f"nt_xent_loss: {loss1.item():.4f}")
    
    # 测试类版
    loss_fn = NT_Xent(device=device, temperature=0.1)
    loss2 = loss_fn(x)
    print(f"NT_Xent forward: {loss2.item():.4f}")