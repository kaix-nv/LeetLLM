"""Column Parallel Linear — splits output features across ranks."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        super().__init__()
        assert out_features % world_size == 0
        self.local_out = out_features // world_size
        self.world_size = world_size
        self.rank = rank
        self.weight = nn.Parameter(torch.randn(self.local_out, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)
