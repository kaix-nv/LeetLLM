# architecture/softmax/tests/test_softmax.py
import torch
import pytest

def test_stable_softmax_matches_pytorch():
    from architecture.softmax.softmax import stable_softmax
    x = torch.randn(2, 8, 64)
    result = stable_softmax(x, dim=-1)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)

def test_stable_softmax_large_values():
    from architecture.softmax.softmax import stable_softmax
    x = torch.tensor([[1000.0, 1001.0, 1002.0]])
    result = stable_softmax(x, dim=-1)
    assert not torch.any(torch.isnan(result))
    assert not torch.any(torch.isinf(result))
    assert torch.allclose(result.sum(dim=-1), torch.ones(1), atol=1e-6)

def test_stable_softmax_sums_to_one():
    from architecture.softmax.softmax import stable_softmax
    x = torch.randn(4, 16)
    result = stable_softmax(x, dim=-1)
    torch.testing.assert_close(result.sum(dim=-1), torch.ones(4), atol=1e-6, rtol=1e-5)

def test_online_softmax_matches_stable():
    from architecture.softmax.softmax import stable_softmax, online_softmax
    x = torch.randn(2, 8, 64)
    result = online_softmax(x, dim=-1)
    expected = stable_softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)

def test_online_softmax_single_pass_structure():
    from architecture.softmax.softmax import online_softmax
    x = torch.randn(128)
    result = online_softmax(x, dim=-1)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
