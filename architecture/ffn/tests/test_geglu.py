# architecture/ffn/tests/test_geglu.py
import torch
import pytest

def test_geglu_output_shape():
    from architecture.ffn.geglu import GeGLU
    ffn = GeGLU(dim=64, hidden_dim=172)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)

def test_geglu_uses_gelu():
    from architecture.ffn.geglu import GeGLU
    ffn = GeGLU(dim=32, hidden_dim=64)
    x = torch.randn(1, 4, 32)
    gate = torch.nn.functional.gelu(ffn.w_gate(x))
    up = ffn.w_up(x)
    expected = ffn.w_down(gate * up)
    torch.testing.assert_close(ffn(x), expected)

def test_geglu_gradient_flows():
    from architecture.ffn.geglu import GeGLU
    ffn = GeGLU(dim=64, hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = ffn(x)
    out.sum().backward()
    assert x.grad is not None
