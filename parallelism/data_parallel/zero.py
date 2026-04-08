"""ZeRO: Zero Redundancy Optimizer (Stages 1 and 2)."""
import torch
import torch.nn as nn
import torch.distributed as dist

class ZeROStage1:
    def __init__(self, model: nn.Module, world_size: int, rank: int):
        self.model = model
        self.world_size = world_size
        self.rank = rank
        all_params = torch.cat([p.data.flatten() for p in model.parameters()])
        total = all_params.numel()
        self.shard_size = (total + world_size - 1) // world_size
        start = rank * self.shard_size
        end = min(start + self.shard_size, total)
        self.local_param_count = end - start
        self.local_shard = all_params[start:end].clone()

class ZeROStage2:
    def __init__(self, model: nn.Module, world_size: int, rank: int):
        self.model = model
        self.world_size = world_size
        self.rank = rank
        self.local_grad_shard = None
        total = sum(p.numel() for p in model.parameters())
        self.shard_size = (total + world_size - 1) // world_size

    def reduce_scatter_gradients(self):
        all_grads = torch.cat([p.grad.flatten() for p in self.model.parameters() if p.grad is not None])
        padded_size = self.shard_size * self.world_size
        if all_grads.numel() < padded_size:
            all_grads = torch.cat([all_grads, torch.zeros(padded_size - all_grads.numel())])
        output = torch.zeros(self.shard_size, dtype=all_grads.dtype)
        input_list = list(all_grads.chunk(self.world_size))
        dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
        self.local_grad_shard = output
