import torch
import pytest

def test_zero_stage1_shards():
    """ZeRO Stage 1 shards optimizer state."""
    from parallelism.data_parallel.zero import ZeROStage1
    model = torch.nn.Linear(8, 4, bias=False)
    zero = ZeROStage1(model, world_size=2, rank=0)
    total = sum(p.numel() for p in model.parameters())
    assert zero.local_param_count < total
    assert zero.local_param_count == zero.shard_size or zero.local_param_count <= zero.shard_size

def test_fsdp_shard_size():
    """FSDP shards weight across ranks."""
    from parallelism.data_parallel.fsdp import SimpleFSDP
    model = torch.nn.Linear(8, 4, bias=False)
    fsdp = SimpleFSDP(model, world_size=2, rank=0)
    assert fsdp.local_shard.numel() < model.weight.numel()
