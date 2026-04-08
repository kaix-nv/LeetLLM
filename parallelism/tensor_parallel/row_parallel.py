"""Row Parallel Linear — splits input features across ranks, all-reduces output."""
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F

class RowParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        super().__init__()
        assert in_features % world_size == 0
        self.local_in = in_features // world_size
        self.world_size = world_size
        self.rank = rank
        self.weight = nn.Parameter(torch.randn(out_features, self.local_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        partial = F.linear(x, self.weight)
        dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        return partial
