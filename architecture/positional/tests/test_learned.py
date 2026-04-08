# architecture/positional/tests/test_learned.py
import torch
import pytest

def test_learned_pe_output_shape():
    from architecture.positional.learned import LearnedPositionalEmbedding
    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.randn(2, 16, 64)
    out = pe(x)
    assert out.shape == (2, 16, 64)

def test_learned_pe_adds_to_input():
    from architecture.positional.learned import LearnedPositionalEmbedding
    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.zeros(1, 8, 64)
    out = pe(x)
    expected = pe.embedding.weight[:8].unsqueeze(0)
    torch.testing.assert_close(out, expected)

def test_learned_pe_different_positions():
    from architecture.positional.learned import LearnedPositionalEmbedding
    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.zeros(1, 4, 64)
    out = pe(x)
    assert not torch.allclose(out[0, 0], out[0, 1])

def test_learned_pe_gradient_flows():
    from architecture.positional.learned import LearnedPositionalEmbedding
    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = pe(x)
    out.sum().backward()
    assert x.grad is not None
    assert pe.embedding.weight.grad is not None
