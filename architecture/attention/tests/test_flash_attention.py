# architecture/attention/tests/test_flash_attention.py
import torch
import math
import pytest

def _naive_attention(q, k, v, causal=False):
    scale = math.sqrt(q.shape[-1])
    attn = (q @ k.transpose(-2, -1)) / scale
    if causal:
        T = q.shape[-2]
        mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        attn = attn.masked_fill(mask, float("-inf"))
    attn = torch.softmax(attn, dim=-1)
    return attn @ v

def test_flash_attention_matches_naive():
    from architecture.attention.flash_attention import flash_attention
    torch.manual_seed(42)
    q = torch.randn(2, 4, 64, 32)
    k = torch.randn(2, 4, 64, 32)
    v = torch.randn(2, 4, 64, 32)
    result = flash_attention(q, k, v, causal=False)
    expected = _naive_attention(q, k, v, causal=False)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)

def test_flash_attention_causal():
    from architecture.attention.flash_attention import flash_attention
    torch.manual_seed(42)
    q = torch.randn(1, 2, 32, 16)
    k = torch.randn(1, 2, 32, 16)
    v = torch.randn(1, 2, 32, 16)
    result = flash_attention(q, k, v, causal=True)
    expected = _naive_attention(q, k, v, causal=True)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)

def test_flash_attention_output_shape():
    from architecture.attention.flash_attention import flash_attention
    q = torch.randn(2, 8, 128, 64)
    k = torch.randn(2, 8, 128, 64)
    v = torch.randn(2, 8, 128, 64)
    out = flash_attention(q, k, v)
    assert out.shape == q.shape

def test_flash_attention_single_query():
    from architecture.attention.flash_attention import flash_attention
    q = torch.randn(1, 4, 1, 32)
    k = torch.randn(1, 4, 16, 32)
    v = torch.randn(1, 4, 16, 32)
    result = flash_attention(q, k, v, causal=False)
    expected = _naive_attention(q, k, v, causal=False)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)

def test_flash_attention_large_values():
    from architecture.attention.flash_attention import flash_attention
    q = torch.randn(1, 2, 16, 32) * 100
    k = torch.randn(1, 2, 16, 32) * 100
    v = torch.randn(1, 2, 16, 32)
    result = flash_attention(q, k, v, causal=False)
    assert not torch.any(torch.isnan(result))
    assert not torch.any(torch.isinf(result))
