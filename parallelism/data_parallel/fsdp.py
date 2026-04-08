"""FSDP — Fully Sharded Data Parallel (ZeRO Stage 3)."""
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F

class SimpleFSDP(nn.Module):
    def __init__(self, module: nn.Linear, world_size: int, rank: int):
        super().__init__()
        self.world_size = world_size
        self.rank = rank
        self.out_features = module.out_features
        self.in_features = module.in_features
        flat_weight = module.weight.data.flatten()
        shard_size = (flat_weight.numel() + world_size - 1) // world_size
        if flat_weight.numel() < shard_size * world_size:
            flat_weight = torch.cat([flat_weight, torch.zeros(shard_size * world_size - flat_weight.numel())])
        self.shard_size = shard_size
        self.local_shard = nn.Parameter(flat_weight[rank * shard_size : (rank + 1) * shard_size])
        self.total_numel = module.weight.numel()

    def _all_gather_weight(self):
        gathered = [torch.zeros_like(self.local_shard) for _ in range(self.world_size)]
        dist.all_gather(gathered, self.local_shard)
        full_flat = torch.cat(gathered)
        return full_flat[: self.total_numel].view(self.out_features, self.in_features)

    def forward(self, x):
        full_weight = self._all_gather_weight()
        return F.linear(x, full_weight)
