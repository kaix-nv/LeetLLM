"""Context Parallelism / Ring Attention — rotate K,V around a ring."""
import torch
import torch.distributed as dist

def ring_attention_step(k, v):
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    send_to = (rank + 1) % world_size
    recv_from = (rank - 1) % world_size
    k_recv = torch.zeros_like(k)
    v_recv = torch.zeros_like(v)
    send_k = dist.isend(k.contiguous(), dst=send_to)
    send_v = dist.isend(v.contiguous(), dst=send_to)
    dist.recv(k_recv, src=recv_from)
    dist.recv(v_recv, src=recv_from)
    send_k.wait()
    send_v.wait()
    return k_recv, v_recv
