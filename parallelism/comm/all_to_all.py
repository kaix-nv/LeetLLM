"""All-to-All: each rank sends different data to each other rank."""
import torch
import torch.distributed as dist

def all_to_all(send_tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    world_size = dist.get_world_size()
    recv_tensors = [torch.zeros_like(t) for t in send_tensors]
    dist.all_to_all(recv_tensors, send_tensors)
    return recv_tensors
