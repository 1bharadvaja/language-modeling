import torch
from torch import nn
from linear import Linear

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device = None, dtype = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.nn.init.trunc_normal_(torch.empty(self.num_embeddings, self.embedding_dim),
        0, 1, -3, 3))
    
    def forward(self, token_ids:torch.Tensor) -> torch.Tensor:
        return token_ids @ self.weight

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.gain = nn.Parameter(torch.ones(self.d_model))
    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)

        RMS_a = torch.sqrt(((1/self.d_model)*torch.sum(torch.square(x), 2, keepdim = True)+self.eps))
        RMS_a_i = torch.mul(torch.div(x, RMS_a), self.gain)

        return RMS_a_i.to(self.dtype or in_dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model, device=None, dtype=None):
        self.d_model = d_model
        self.d_ff = (int((8/3)*d_model))
        self.W1 = Linear(self.d_model, self.d_ff)
        self.W2 = Linear(self.d_ff, self.d_model)
        self.W3 = Linear(self.d_model, self.d_ff)
    
    def forward(self, x):
        #SiLU
        w1_x = self.W1.forward(x)
        w3_x = self.W3.forward(x)
        sig = torch.sigmoid(w1_x)
        silu = torch.mul(x, sig)
        return self.W2.forward(torch.mul(silu, w3_x))
class RoPE(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device = None):
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len



    def forward(self, x, token_positions):
        