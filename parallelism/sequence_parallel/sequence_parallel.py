"""Sequence Parallelism — split sequence dimension across ranks."""
import torch
import torch.distributed as dist

def scatter_sequence(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    chunks = x.chunk(world_size, dim=dim)
    return chunks[rank].contiguous()

def gather_sequence(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    world_size = dist.get_world_size()
    gather_list = [torch.zeros_like(x) for _ in range(world_size)]
    dist.all_gather(gather_list, x.contiguous())
    return torch.cat(gather_list, dim=dim)
