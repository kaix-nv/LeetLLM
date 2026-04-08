# architecture/transformer/model.py
"""Full Transformer Language Model — assembles all components."""
import torch
import torch.nn as nn
from architecture.embedding.embedding import TokenEmbedding
from architecture.transformer.block import TransformerBlock
from architecture.norm.rmsnorm import RMSNorm

class Transformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, ffn_hidden_dim: int, max_seq_len: int):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, ffn_hidden_dim) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x, causal=True)
        x = self.norm(x)
        return self.embedding.lm_head(x)
