# architecture/attention/tests/test_mha.py
import torch
import pytest

def test_mha_output_shape():
    from architecture.attention.mha import MultiHeadAttention
    mha = MultiHeadAttention(d_model=64, n_heads=4)
    x = torch.randn(2, 16, 64)
    out = mha(x)
    assert out.shape == (2, 16, 64)

def test_mha_causal_mask():
    from architecture.attention.mha import MultiHeadAttention
    mha = MultiHeadAttention(d_model=32, n_heads=2)
    x = torch.randn(1, 8, 32)
    out1 = mha(x, causal=True)
    x_modified = x.clone()
    x_modified[0, 5:] = torch.randn(3, 32)
    out2 = mha(x_modified, causal=True)
    torch.testing.assert_close(out1[0, :5], out2[0, :5], atol=1e-5, rtol=1e-4)

def test_mha_head_dim():
    from architecture.attention.mha import MultiHeadAttention
    mha = MultiHeadAttention(d_model=64, n_heads=8)
    assert mha.head_dim == 8

def test_mha_gradient_flows():
    from architecture.attention.mha import MultiHeadAttention
    mha = MultiHeadAttention(d_model=64, n_heads=4)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = mha(x, causal=True)
    out.sum().backward()
    assert x.grad is not None
    assert mha.wq.weight.grad is not None
    assert mha.wk.weight.grad is not None
    assert mha.wv.weight.grad is not None
    assert mha.wo.weight.grad is not None

def test_mha_different_seq_lens():
    from architecture.attention.mha import MultiHeadAttention
    mha = MultiHeadAttention(d_model=64, n_heads=4)
    for seq_len in [1, 4, 32, 128]:
        x = torch.randn(1, seq_len, 64)
        out = mha(x, causal=True)
        assert out.shape == (1, seq_len, 64)
