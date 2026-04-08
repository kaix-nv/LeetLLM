"""Integration tests verifying components work together."""
import torch
import pytest

def test_full_model_forward():
    from architecture.transformer.model import Transformer
    model = Transformer(vocab_size=256, d_model=64, n_heads=4, n_layers=2, ffn_hidden_dim=172, max_seq_len=64)
    x = torch.randint(0, 256, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 256)
    assert not torch.any(torch.isnan(logits))
    assert not torch.any(torch.isinf(logits))

def test_generate_pipeline():
    from examples.mini_gpt.model import create_mini_gpt, generate
    model = create_mini_gpt(vocab_size=256, d_model=64, n_heads=4, n_layers=2, ffn_hidden_dim=172)
    prompt = torch.randint(0, 256, (1, 4))
    output = generate(model, prompt, max_new_tokens=8)
    assert output.shape == (1, 12)
    assert (output >= 0).all()
    assert (output < 256).all()

def test_moe_in_transformer_block():
    from architecture.attention.mha import MultiHeadAttention
    from architecture.norm.rmsnorm import RMSNorm
    from architecture.moe.moe import MoELayer
    attn_norm = RMSNorm(64)
    attn = MultiHeadAttention(64, 4)
    ffn_norm = RMSNorm(64)
    moe = MoELayer(64, 128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64)
    h = x + attn(attn_norm(x), causal=True)
    moe_out, aux_loss = moe(ffn_norm(h))
    out = h + moe_out
    assert out.shape == (2, 8, 64)
    assert aux_loss.shape == ()
