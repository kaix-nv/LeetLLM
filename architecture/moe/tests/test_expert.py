# architecture/moe/tests/test_expert.py
import torch
import pytest

def test_expert_output_shape():
    from architecture.moe.expert import Expert
    expert = Expert(dim=64, hidden_dim=256)
    x = torch.randn(10, 64)
    out = expert(x)
    assert out.shape == (10, 64)

def test_expert_is_swiglu():
    from architecture.moe.expert import Expert
    expert = Expert(dim=32, hidden_dim=64)
    x = torch.randn(4, 32)
    gate = torch.nn.functional.silu(expert.w_gate(x))
    up = expert.w_up(x)
    expected = expert.w_down(gate * up)
    torch.testing.assert_close(expert(x), expected)

def test_expert_gradient_flows():
    from architecture.moe.expert import Expert
    expert = Expert(dim=64, hidden_dim=128)
    x = torch.randn(5, 64, requires_grad=True)
    out = expert(x)
    out.sum().backward()
    assert x.grad is not None
