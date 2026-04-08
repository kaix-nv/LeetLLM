import torch
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed

def _test_naive_all_reduce(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_reduce import naive_ring_all_reduce
    tensor = torch.tensor([float(rank + 1)])
    result = naive_ring_all_reduce(tensor, world_size, rank)
    expected = torch.tensor([float(world_size * (world_size + 1) / 2)])
    torch.testing.assert_close(result, expected)
    cleanup()

def _test_all_gather(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_gather import all_gather
    tensor = torch.tensor([float(rank)])
    result = all_gather(tensor)
    expected = [torch.tensor([float(i)]) for i in range(world_size)]
    for r, e in zip(result, expected):
        torch.testing.assert_close(r, e)
    cleanup()

def _test_reduce_scatter(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.reduce_scatter import reduce_scatter_sum
    tensor = torch.ones(world_size) * (rank + 1)
    result = reduce_scatter_sum(tensor)
    expected_sum = sum(i + 1 for i in range(world_size))
    expected = torch.tensor([float(expected_sum)])
    torch.testing.assert_close(result, expected)
    cleanup()

def _test_all_to_all(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_to_all import all_to_all
    send_tensors = [torch.tensor([float(rank * 10 + i)]) for i in range(world_size)]
    recv_tensors = all_to_all(send_tensors)
    for i in range(world_size):
        expected = torch.tensor([float(i * 10 + rank)])
        torch.testing.assert_close(recv_tensors[i], expected)
    cleanup()

def test_naive_ring_all_reduce():
    run_distributed(_test_naive_all_reduce, world_size=2)

def test_all_gather():
    run_distributed(_test_all_gather, world_size=2)

def test_reduce_scatter():
    run_distributed(_test_reduce_scatter, world_size=2)

def test_all_to_all():
    run_distributed(_test_all_to_all, world_size=2)
