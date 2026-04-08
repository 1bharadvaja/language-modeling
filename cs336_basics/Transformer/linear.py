import torch
from torch import nn
from einops import rearrange, einsum
class Linear(Torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        #nn.Parameter makes this considered trainable and subject to gradient descent
        self.weight = nn.Parameter(nn.init.trunc_normal_(torch.empty(self.out_features, self.in_features)
                    , 0, (2/(self.out_features + self.in_features))**(0.5), 
                    -3*(2/(self.out_features + self.in_features))**(0.5),
                    3*(2/(self.out_features + self.in_features))**(0.5)))
        

    def forward(self, x):
        return self.weight @ x
    