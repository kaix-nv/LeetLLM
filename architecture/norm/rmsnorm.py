"""
Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

Unlike LayerNorm, RMSNorm does not center the activations (no mean subtraction).
It only rescales by the RMS. Used in LLaMA, Mistral, Gemma, and most modern LLMs.

  RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
"""
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight
