from torch import nn
import torch
from torch.nn import functional as F


class GHM_Loss(nn.Module):
    def __init__(self, bins, alpha, device):
        super(GHM_Loss, self).__init__()
        self._bins = bins
        self._alpha = alpha
        self.device = device
        self._last_bin_count = None

    def _g2bin(self, g):
        return torch.floor(g * (self._bins - 0.0001)).long()

    def _custom_loss(self, x, target, weight):
        raise NotImplementedError

    def _custom_loss_grad(self, x, target):
        raise NotImplementedError

    def forward(self, x, target):
        g = torch.abs(self._custom_loss_grad(x, target))
        bin_idx = self._g2bin(g)
        bin_count = torch.zeros((self._bins))
        for i in range(self._bins):
            bin_count[i] = (bin_idx == i).sum().item()

        N = x.size(0)

        nonempty_bins = (bin_count > 0).sum().item()
        gd = bin_count * nonempty_bins
        gd = torch.clamp(gd, min=0.0001)
        beta = N / gd
        return self._custom_loss(x, target, beta[bin_idx])
        
class GHMC_Loss(GHM_Loss):
    def __init__(self, bins, alpha, device):
        super(GHMC_Loss, self).__init__(bins, alpha, device)

    def _custom_loss(self, x, target, weight):
        return torch.sum((torch.nn.NLLLoss(reduce=False)(torch.log(x),target)).mul(weight.to(self.device).detach()))/torch.sum(weight.to(self.device).detach())

    def _custom_loss_grad(self, x, target):
        x = x.cpu().detach()
        target = target.cpu()
        return torch.tensor([x[i,target[i]] for i in range(target.shape[0])]) - target
    

class GHMLoss(nn.Module):
    def __init__(self, device='cpu', bins=30, momentum=0.75):
        super(GHMLoss, self).__init__()
        self.bins = bins
        self.momentum = momentum
        self.device = device
        self.edges = torch.arange(bins + 1).float() / bins
        self.edges[-1] += 1e-6
        self.edges = self.edges.to(self.device)

        self.acc_sum = torch.zeros(bins).to(self.device)

    def forward(self, pred, target):
        target_one_hot = torch.zeros_like(pred).scatter_(1, target.unsqueeze(1), 1)
        
        g = torch.abs(F.softmax(pred.detach(), dim=1) - target_one_hot)
        weights = torch.zeros_like(g).view(-1)

        inds = torch.bucketize(g, self.edges)
        inds_flat = inds.view(-1)

        valid = inds_flat > 0
        valid_inds = inds_flat[valid] - 1

        # 计算梯度的均值
        acc_sum = self.acc_sum.clone()
        self.acc_sum = self.momentum * acc_sum + (1 - self.momentum) * torch.bincount(valid_inds, minlength=self.bins).float()
        total = torch.sum(self.acc_sum)

        if total > 0:
            self.acc_sum /= total
            weights[valid] = 1.0 / self.acc_sum[valid_inds]
        # 使用softmax函数计算概率
        pred_softmax = F.softmax(pred, dim=1)
        # 计算加权交叉熵损失
        loss = -(weights.view_as(g) * target_one_hot * torch.log(pred_softmax)).sum(dim=1).mean()

        #print(weights)
        #loss = F.cross_entropy(pred, target, weight=weights.view_as(g), reduction='mean')

        return loss



if __name__ == '__main__':
    pred = torch.randn((3,10))
    """ pred = torch.tensor([[ 0.9980, -0.0575, -0.8232,  0.2742, -0.1500],
        [ 2.2442, -1.2368, -0.3580, -1.5467,  1.2160],
        [ 0.4012, -1.0329, -0.7617, -1.5828, -0.2026]]) """
    print("pred:",pred)

    label = torch.tensor([0,1,2])
    print("label:",label)

    loss_fn = GHMLoss()
    loss = loss_fn(pred, label)
    print(loss)
