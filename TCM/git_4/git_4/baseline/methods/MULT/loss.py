from torch import nn
import torch
import torch.nn.functional as F


def nt_xent_loss(x, temperature):
    
    # Cosine similarity
    xcs = F.cosine_similarity(x[None,:,:], x[:,None,:], dim=-1)
    xcs[torch.eye(x.size(0)).bool()] = float("-inf")

    # Ground truth labels
    target = torch.arange(8)
    target[0::2] += 1
    target[1::2] -= 1
    
    # Standard cross entropy loss
    return F.cross_entropy(xcs / temperature, target, reduction="mean")



class NT_Xent(nn.Module):
    def __init__(self, device, temperature=0.1):
        super(NT_Xent, self).__init__()
        self.temperature = temperature
        self.device = device

    def forward(self, x):
        # Cosine similarity
        xcs = F.cosine_similarity(x[None,:,:], x[:,None,:], dim=-1)
        xcs[torch.eye(x.shape[0]).bool()] = float("-inf")

        # Ground truth labels
        target = torch.arange(x.shape[0]).to(self.device)
        target[0:(x.shape[0]//2)] += x.shape[0]//2
        target[(x.shape[0]//2):x.shape[0]] -= x.shape[0]//2
        
        
        # Standard cross entropy loss
        return F.cross_entropy(xcs / self.temperature, target, reduction="mean")



if __name__ == '__main__':
    # pred = torch.randn((3,5))
    pred = torch.tensor([[ 0.9980, -0.0575, -0.8232,  0.2742, -0.1500],
        [ 2.2442, -1.2368, -0.3580, -1.5467,  1.2160],
        [ 0.4012, -1.0329, -0.7617, -1.5828, -0.2026]])
    print("pred:",pred)
 
    label = torch.tensor([2,3,4])
    print("label:",label)

    loss_fn = GHMLoss()
    loss = loss_fn(pred, label)
    print(loss)
