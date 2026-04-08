"""Reduce-Scatter: reduces data across all ranks and scatters chunks."""
import torch
import torch.distributed as dist

def reduce_scatter_sum(tensor: torch.Tensor) -> torch.Tensor:
    world_size = dist.get_world_size()
    chunk_size = tensor.shape[0] // world_size
    output = torch.zeros(chunk_size, dtype=tensor.dtype, device=tensor.device)
    input_list = list(tensor.chunk(world_size))
    dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
    return output
