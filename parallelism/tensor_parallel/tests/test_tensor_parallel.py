import torch
import pytest

def test_column_parallel_shape():
    from parallelism.tensor_parallel.column_parallel import ColumnParallelLinear
    layer = ColumnParallelLinear(in_features=16, out_features=8, world_size=2, rank=0)
    x = torch.randn(2, 4, 16)
    out = layer(x)
    assert out.shape == (2, 4, 4)  # 8 // 2 = 4

def test_column_parallel_local_out():
    from parallelism.tensor_parallel.column_parallel import ColumnParallelLinear
    layer = ColumnParallelLinear(in_features=32, out_features=16, world_size=4, rank=0)
    assert layer.local_out == 4
    assert layer.weight.shape == (4, 32)
