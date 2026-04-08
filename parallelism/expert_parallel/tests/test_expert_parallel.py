import torch
import pytest

def test_expert_dispatch_local():
    """Test local dispatch without distributed."""
    from parallelism.expert_parallel.expert_parallel import expert_parallel_dispatch
    tokens = torch.randn(8, 16)
    assignments = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0])
    local = expert_parallel_dispatch(tokens, assignments, world_size=2, rank=0)
    assert local.shape[0] == 5  # 5 tokens assigned to rank 0
    assert local.shape[1] == 16
