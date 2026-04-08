"""Simple Distributed Data Parallelism — all-reduce gradients after backward."""
import torch
import torch.nn as nn
import torch.distributed as dist

class SimpleDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._sync_grad)

    def _sync_grad(self, param: torch.Tensor):
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(dist.get_world_size())

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
