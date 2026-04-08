"""Utilities for spawning multi-process tests with torch.distributed."""
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank: int, world_size: int):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def run_distributed(fn, world_size: int, *args):
    mp.spawn(fn, args=(world_size, *args), nprocs=world_size, join=True)
