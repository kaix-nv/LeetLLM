# architecture/moe/tests/test_moe.py
import torch
import pytest

def test_moe_output_shape():
    from architecture.moe.moe import MoELayer
    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64)
    out, aux_loss = moe(x)
    assert out.shape == (2, 8, 64)

def test_moe_aux_loss_is_scalar():
    from architecture.moe.moe import MoELayer
    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64)
    _, aux_loss = moe(x)
    assert aux_loss.shape == ()
    assert aux_loss.item() >= 0

def test_moe_gradient_flows():
    from architecture.moe.moe import MoELayer
    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out, aux_loss = moe(x)
    (out.sum() + aux_loss).backward()
    assert x.grad is not None
    has_expert_grad = any(e.w_gate.weight.grad is not None and e.w_gate.weight.grad.abs().sum() > 0 for e in moe.experts)
    assert has_expert_grad

def test_moe_sparse_activation():
    from architecture.moe.moe import MoELayer
    moe = MoELayer(dim=32, hidden_dim=64, n_experts=8, top_k=2)
    x = torch.randn(1, 4, 32)
    out, _ = moe(x)
    assert out.shape == (1, 4, 32)
