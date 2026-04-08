# architecture/transformer/tests/test_block.py
import torch
import pytest

def test_block_output_shape():
    from architecture.transformer.block import TransformerBlock
    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=172)
    x = torch.randn(2, 16, 64)
    out = block(x)
    assert out.shape == (2, 16, 64)

def test_block_is_prenorm():
    from architecture.transformer.block import TransformerBlock
    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    x = torch.randn(1, 8, 64)
    out = block(x)
    h = x + block.attn(block.attn_norm(x), causal=True)
    expected = h + block.ffn(block.ffn_norm(h))
    torch.testing.assert_close(out, expected)

def test_block_gradient_flows():
    from architecture.transformer.block import TransformerBlock
    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = block(x)
    out.sum().backward()
    assert x.grad is not None

def test_block_residual_connection():
    from architecture.transformer.block import TransformerBlock
    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    block.attn.wo.weight.data.zero_()
    block.ffn.w_down.weight.data.zero_()
    x = torch.randn(1, 4, 64)
    out = block(x)
    torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-5)
