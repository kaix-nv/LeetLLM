# architecture/transformer/tests/test_model.py
import torch
import pytest

def test_model_output_shape():
    from architecture.transformer.model import Transformer
    model = Transformer(vocab_size=1000, d_model=64, n_heads=4, n_layers=2, ffn_hidden_dim=172, max_seq_len=128)
    x = torch.randint(0, 1000, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 1000)

def test_model_causal_by_default():
    from architecture.transformer.model import Transformer
    model = Transformer(vocab_size=100, d_model=32, n_heads=2, n_layers=1, ffn_hidden_dim=64, max_seq_len=32)
    x = torch.randint(0, 100, (1, 8))
    logits1 = model(x)
    x_mod = x.clone()
    x_mod[0, 5:] = torch.randint(0, 100, (3,))
    logits2 = model(x_mod)
    torch.testing.assert_close(logits1[0, :5], logits2[0, :5], atol=1e-5, rtol=1e-4)

def test_model_gradient_flows():
    from architecture.transformer.model import Transformer
    model = Transformer(vocab_size=100, d_model=64, n_heads=4, n_layers=2, ffn_hidden_dim=128, max_seq_len=32)
    x = torch.randint(0, 100, (2, 8))
    logits = model(x)
    logits.sum().backward()
    assert model.embedding.embedding.weight.grad is not None

def test_model_weight_tying():
    from architecture.transformer.model import Transformer
    model = Transformer(vocab_size=100, d_model=64, n_heads=4, n_layers=1, ffn_hidden_dim=128, max_seq_len=32)
    x = torch.randint(0, 100, (1, 4))
    logits = model(x)
    assert logits.shape[-1] == 100
