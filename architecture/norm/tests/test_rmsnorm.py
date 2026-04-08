# architecture/norm/tests/test_rmsnorm.py
import torch
import pytest

def test_rmsnorm_output_shape():
    from architecture.norm.rmsnorm import RMSNorm
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.shape == x.shape

def test_rmsnorm_normalization():
    from architecture.norm.rmsnorm import RMSNorm
    norm = RMSNorm(dim=64)
    norm.weight.data.fill_(1.0)
    x = torch.randn(2, 8, 64) * 10
    out = norm(x)
    rms = torch.sqrt(out.pow(2).mean(dim=-1))
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=1e-4)

def test_rmsnorm_learnable_weight():
    from architecture.norm.rmsnorm import RMSNorm
    norm = RMSNorm(dim=64)
    norm.weight.data.fill_(2.0)
    x = torch.randn(2, 8, 64)
    norm_ones = RMSNorm(dim=64)
    norm_ones.weight.data.fill_(1.0)
    out_2 = norm(x)
    out_1 = norm_ones(x)
    torch.testing.assert_close(out_2, out_1 * 2.0, atol=1e-6, rtol=1e-5)

def test_rmsnorm_gradient_flows():
    from architecture.norm.rmsnorm import RMSNorm
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = norm(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert norm.weight.grad is not None
