"""All-Reduce: every rank ends up with the sum of all ranks' data."""
import torch
import torch.distributed as dist

def naive_ring_all_reduce(tensor: torch.Tensor, world_size: int, rank: int) -> torch.Tensor:
    result = tensor.clone()
    for step in range(world_size - 1):
        send_to = (rank + 1) % world_size
        recv_from = (rank - 1) % world_size
        recv_buffer = torch.zeros_like(result)
        send_op = dist.isend(result.contiguous(), dst=send_to)
        dist.recv(recv_buffer, src=recv_from)
        send_op.wait()
        result = result + recv_buffer
    return result

def nccl_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    result = tensor.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result
