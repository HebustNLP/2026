from SubNets.transformers_encoder.transformer import TransformerEncoder
import torch

encoder = TransformerEncoder(300, 4, 2)
x = torch.tensor(torch.rand(20, 37, 300))
y = torch.tensor(torch.rand(20, 37, 300))
z = torch.tensor(torch.rand(20, 37, 300))

print(encoder(x, y, z).shape)