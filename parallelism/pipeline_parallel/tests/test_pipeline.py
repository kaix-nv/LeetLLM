import torch
import pytest

def test_gpipe_output_matches_sequential():
    from parallelism.pipeline_parallel.gpipe import gpipe_forward
    stage1 = torch.nn.Linear(16, 16, bias=False)
    stage2 = torch.nn.Linear(16, 16, bias=False)
    x = torch.randn(8, 16)
    expected = stage2(stage1(x))
    result = gpipe_forward([stage1, stage2], x, n_microbatches=4)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

def test_gpipe_microbatch_count():
    from parallelism.pipeline_parallel.gpipe import gpipe_forward
    stage = torch.nn.Linear(8, 8, bias=False)
    x = torch.randn(12, 8)
    result = gpipe_forward([stage], x, n_microbatches=3)
    assert result.shape == (12, 8)

def test_gpipe_gradient_accumulation():
    from parallelism.pipeline_parallel.gpipe import gpipe_forward
    stage1 = torch.nn.Linear(8, 8, bias=False)
    stage2 = torch.nn.Linear(8, 8, bias=False)
    x = torch.randn(4, 8)
    result = gpipe_forward([stage1, stage2], x, n_microbatches=2)
    loss = result.sum()
    loss.backward()
    assert stage1.weight.grad is not None
    assert stage2.weight.grad is not None

def test_1f1b_output_matches_sequential():
    from parallelism.pipeline_parallel.one_f_one_b import one_f_one_b_forward
    stage1 = torch.nn.Linear(16, 16, bias=False)
    stage2 = torch.nn.Linear(16, 16, bias=False)
    x = torch.randn(8, 16)
    expected = stage2(stage1(x))
    result = one_f_one_b_forward([stage1, stage2], x, n_microbatches=4)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

def test_1f1b_schedule_structure():
    from parallelism.pipeline_parallel.one_f_one_b import build_1f1b_schedule
    schedule = build_1f1b_schedule(n_stages=2, n_microbatches=4)
    assert len(schedule) > 0
    has_fwd = any(op[2] for op in schedule)
    has_bwd = any(not op[2] for op in schedule)
    assert has_fwd and has_bwd
