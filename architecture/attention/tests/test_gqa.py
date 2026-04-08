# architecture/attention/tests/test_gqa.py
import torch
import pytest

def test_gqa_output_shape():
    from architecture.attention.gqa import GroupedQueryAttention
    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 16, 64)
    out = gqa(x, causal=True)
    assert out.shape == (2, 16, 64)

def test_gqa_reduces_to_mha():
    from architecture.attention.gqa import GroupedQueryAttention
    gqa = GroupedQueryAttention(d_model=64, n_heads=4, n_kv_heads=4)
    assert gqa.n_rep == 1

def test_gqa_reduces_to_mqa():
    from architecture.attention.gqa import GroupedQueryAttention
    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=1)
    assert gqa.n_rep == 8
    x = torch.randn(1, 8, 64)
    out = gqa(x, causal=True)
    assert out.shape == (1, 8, 64)

def test_gqa_fewer_kv_params():
    from architecture.attention.gqa import GroupedQueryAttention
    mha = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=8)
    gqa = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=2)
    mha_params = sum(p.numel() for p in mha.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())
    assert gqa_params < mha_params

def test_gqa_causal_mask():
    from architecture.attention.gqa import GroupedQueryAttention
    gqa = GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=2)
    x = torch.randn(1, 8, 32)
    out1 = gqa(x, causal=True)
    x_mod = x.clone()
    x_mod[0, 5:] = torch.randn(3, 32)
    out2 = gqa(x_mod, causal=True)
    torch.testing.assert_close(out1[0, :5], out2[0, :5], atol=1e-5, rtol=1e-4)
