# architecture/ffn/tests/test_swiglu.py
import torch
import pytest

def test_swiglu_output_shape():
    from architecture.ffn.swiglu import SwiGLU
    ffn = SwiGLU(dim=64, hidden_dim=172)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)

def test_swiglu_default_hidden_dim():
    from architecture.ffn.swiglu import SwiGLU
    ffn = SwiGLU(dim=768)
    assert ffn.w_gate.out_features == 2048
    assert ffn.w_up.out_features == 2048
    assert ffn.w_down.in_features == 2048

def test_swiglu_computation():
    from architecture.ffn.swiglu import SwiGLU
    ffn = SwiGLU(dim=32, hidden_dim=64)
    x = torch.randn(1, 4, 32)
    gate = torch.nn.functional.silu(ffn.w_gate(x))
    up = ffn.w_up(x)
    expected = ffn.w_down(gate * up)
    torch.testing.assert_close(ffn(x), expected)

def test_swiglu_gradient_flows():
    from architecture.ffn.swiglu import SwiGLU
    ffn = SwiGLU(dim=64, hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = ffn(x)
    out.sum().backward()
    assert x.grad is not None
    assert ffn.w_gate.weight.grad is not None
    assert ffn.w_up.weight.grad is not None
    assert ffn.w_down.weight.grad is not None
