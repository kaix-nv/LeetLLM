"""
Token embedding with weight-tied language model head.

Weight tying (Press & Wolf, 2017) reuses the embedding matrix as the output
projection, reducing parameters. Used in GPT-2, LLaMA, and most modern LLMs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.embedding.weight)
