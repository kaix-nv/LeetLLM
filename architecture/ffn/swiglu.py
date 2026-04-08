"""
SwiGLU Feed-Forward Network (Shazeer, 2020).

  SwiGLU(x) = W_down @ (SiLU(W_gate @ x) * (W_up @ x))

Three projections with gating. Hidden dim typically 8/3 * dim rounded to multiple of 64.
Used in LLaMA, Mistral, PaLM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(round(8 / 3 * dim / 64) * 64)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
