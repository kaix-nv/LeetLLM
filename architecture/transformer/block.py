# architecture/transformer/block.py
"""Pre-norm Transformer Block: x = x + Attention(RMSNorm(x)), x = x + FFN(RMSNorm(x))"""
import torch.nn as nn
from architecture.attention.mha import MultiHeadAttention
from architecture.norm.rmsnorm import RMSNorm
from architecture.ffn.swiglu import SwiGLU

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden_dim)

    def forward(self, x, causal: bool = True):
        x = x + self.attn(self.attn_norm(x), causal=causal)
        x = x + self.ffn(self.ffn_norm(x))
        return x
