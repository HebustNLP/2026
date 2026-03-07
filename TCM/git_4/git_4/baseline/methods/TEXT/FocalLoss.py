from torch import nn
import torch
from torch.nn import functional as F

class FocalLoss(nn.Module):
    def __init__(self, device, gamma=2, alpha=torch.tensor([286, 213, 136, 124, 117, 95, 59, 62, 52, 51, 51, 88, 284, 122, 110,105,85, 73, 60, 51]) / 222):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = torch.Tensor(alpha).to(device)

    def forward(self, input, target):
        logpt = nn.functional.log_softmax(input, dim=1) #计算softmax后在计算log
        pt = torch.exp(logpt) #对log_softmax去exp，把log取消就是概率     
        # alpha = self.alpha[target].unsqueeze(dim=1) # 去取真实索引类别对应的alpha
        alpha = self.alpha.repeat(input.shape[0], 1)      
        
        logpt = alpha*(1 - pt) ** self.gamma * logpt #focal loss计算公式
        loss = nn.functional.nll_loss(logpt, target, reduction='mean') # 最后选择对应位置的元素
        return loss
    


class focal_loss(nn.Module):    
    def __init__(self, alpha=0.25, gamma=2, num_classes = 3, size_average=True):
        """
        focal_loss损失函数, -α(1-yi)**γ *ce_loss(xi,yi)      
        步骤详细的实现了 focal_loss损失函数.
        :param alpha:   阿尔法α,类别权重.      当α是列表时,为各类别权重,当α为常数时,类别权重为[α, 1-α, 1-α, ....],常用于 目标检测算法中抑制背景类 , retainnet中设置为0.25
        :param gamma:   伽马γ,难易样本调节参数. retainnet中设置为2
        :param num_classes:     类别数量
        :param size_average:    损失计算方式,默认取均值
        """

        super(focal_loss,self).__init__()
        self.size_average = size_average
        self.alpha = torch.Tensor(alpha)
        self.gamma = gamma

    def forward(self, preds, labels):
        """
        focal_loss损失计算        
        :param preds:   预测类别. size:[B,N,C] or [B,C]    分别对应与检测与分类任务, B 批次, N检测框数, C类别数        
        :param labels:  实际类别. size:[B,N] or [B]        
        :return:
        """        
        # assert preds.dim()==2 and labels.dim()==1        
        preds = preds.view(-1, preds.size(-1))        
        self.alpha = self.alpha.to(preds.device)        
        preds_softmax = F.softmax(preds, dim=1) # 这里并没有直接使用log_softmax, 因为后面会用到softmax的结果(当然你也可以使用log_softmax,然后进行exp操作)        
        preds_logsoft = torch.log(preds_softmax)
        preds_softmax = preds_softmax.gather(1,labels.view(-1,1))   # 这部分实现nll_loss ( crossempty = log_softmax + nll )        
        preds_logsoft = preds_logsoft.gather(1,labels.view(-1,1))        
        alpha = self.alpha.gather(0,labels.view(-1))        
        loss = -torch.mul(torch.pow((1-preds_softmax), self.gamma), preds_logsoft)  # torch.pow((1-preds_softmax), self.gamma) 为focal loss中 (1-pt)**γ
        loss = torch.mul(alpha, loss.t())        
        if self.size_average:        
            loss = loss.mean()        
        else:            
            loss = loss.sum()        
        return loss
    

if __name__ == '__main__':
    pred = torch.randn((3,5))
    print("pred:",pred)

    label = torch.tensor([2,3,4])
    print("label:",label)

    loss_fn = focal_loss(alpha=[1,2,3,1,2], gamma=2, num_classes=5)
    loss = loss_fn(pred, label)
    print(loss)

    loss_fn_2 = FocalLoss(gamma=2, alpha=[1,2,3,1,2])
    loss_2 = loss_fn_2(pred, label)
    print(loss_2)
