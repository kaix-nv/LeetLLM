"""
GeGLU Feed-Forward Network (Shazeer, 2020).

Same gated structure as SwiGLU but uses GELU activation instead of SiLU:
  GeGLU(x) = W_down @ (GELU(W_gate @ x) * (W_up @ x))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class GeGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(round(8 / 3 * dim / 64) * 64)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.gelu(self.w_gate(x)) * self.w_up(x))
