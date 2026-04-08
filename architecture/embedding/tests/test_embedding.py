# architecture/embedding/tests/test_embedding.py
import torch
import pytest

def test_embedding_output_shape():
    from architecture.embedding.embedding import TokenEmbedding
    emb = TokenEmbedding(vocab_size=1000, dim=64)
    x = torch.randint(0, 1000, (2, 16))
    out = emb(x)
    assert out.shape == (2, 16, 64)

def test_lm_head_output_shape():
    from architecture.embedding.embedding import TokenEmbedding
    emb = TokenEmbedding(vocab_size=1000, dim=64)
    hidden = torch.randn(2, 16, 64)
    logits = emb.lm_head(hidden)
    assert logits.shape == (2, 16, 1000)

def test_weight_tying():
    from architecture.embedding.embedding import TokenEmbedding
    emb = TokenEmbedding(vocab_size=1000, dim=64)
    x = torch.randint(0, 1000, (1, 4))
    embedded = emb(x)
    logits = emb.lm_head(embedded)
    expected = embedded @ emb.embedding.weight.T
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)

def test_embedding_gradient_flows():
    from architecture.embedding.embedding import TokenEmbedding
    emb = TokenEmbedding(vocab_size=100, dim=32)
    x = torch.randint(0, 100, (2, 8))
    out = emb(x)
    logits = emb.lm_head(out)
    logits.sum().backward()
    assert emb.embedding.weight.grad is not None
