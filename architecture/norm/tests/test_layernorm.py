# architecture/norm/tests/test_layernorm.py
import torch
import pytest

def test_layernorm_matches_pytorch():
    from architecture.norm.layernorm import LayerNorm
    dim = 64
    ours = LayerNorm(dim)
    ref = torch.nn.LayerNorm(dim)
    ours.weight.data.copy_(ref.weight.data)
    ours.bias.data.copy_(ref.bias.data)
    x = torch.randn(2, 8, dim)
    torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-4)

def test_layernorm_zero_mean_unit_var():
    from architecture.norm.layernorm import LayerNorm
    norm = LayerNorm(64)
    norm.weight.data.fill_(1.0)
    norm.bias.data.fill_(0.0)
    x = torch.randn(4, 16, 64) * 5 + 3
    out = norm(x)
    assert out.mean(dim=-1).abs().max() < 1e-5
    assert (out.var(dim=-1, unbiased=False) - 1.0).abs().max() < 1e-4

def test_layernorm_gradient_flows():
    from architecture.norm.layernorm import LayerNorm
    norm = LayerNorm(64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = norm(x)
    out.sum().backward()
    assert x.grad is not None
    assert norm.weight.grad is not None
    assert norm.bias.grad is not None
