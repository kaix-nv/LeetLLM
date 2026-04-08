# architecture/positional/tests/test_alibi.py
import torch
import pytest

def test_alibi_bias_shape():
    from architecture.positional.alibi import build_alibi_bias
    bias = build_alibi_bias(n_heads=8, seq_len=16)
    assert bias.shape == (8, 16, 16)

def test_alibi_bias_is_causal():
    from architecture.positional.alibi import build_alibi_bias
    bias = build_alibi_bias(n_heads=4, seq_len=8)
    for h in range(4):
        for i in range(8):
            assert bias[h, i, i].item() == 0.0
        for i in range(8):
            for j in range(i + 1, 8):
                assert bias[h, i, j].item() == float("-inf")

def test_alibi_slopes_are_geometric():
    from architecture.positional.alibi import get_alibi_slopes
    slopes = get_alibi_slopes(n_heads=8)
    assert len(slopes) == 8
    for i in range(1, len(slopes)):
        ratio = slopes[i] / slopes[i - 1]
        assert abs(ratio - 0.5) < 1e-6

def test_alibi_bias_linearity():
    from architecture.positional.alibi import build_alibi_bias, get_alibi_slopes
    n_heads = 4
    seq_len = 16
    bias = build_alibi_bias(n_heads, seq_len)
    slopes = get_alibi_slopes(n_heads)
    for h in range(n_heads):
        expected = -slopes[h] * 2
        assert abs(bias[h, 5, 3].item() - expected) < 1e-6
