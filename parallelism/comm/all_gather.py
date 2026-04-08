"""All-Gather: every rank collects the full data from all ranks."""
import torch
import torch.distributed as dist

def all_gather(tensor: torch.Tensor) -> list[torch.Tensor]:
    world_size = dist.get_world_size()
    gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gather_list, tensor)
    return gather_list
