# architecture/moe/tests/test_routing.py
import torch
import pytest

def test_topk_router_output_shapes():
    from architecture.moe.routing import TopKRouter
    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(2, 16, 64)
    gate_values, expert_indices = router(x)
    assert gate_values.shape == (32, 2)
    assert expert_indices.shape == (32, 2)

def test_topk_router_selects_k_experts():
    from architecture.moe.routing import TopKRouter
    router = TopKRouter(dim=32, n_experts=4, top_k=2)
    x = torch.randn(1, 8, 32)
    _, indices = router(x)
    assert indices.shape == (8, 2)
    assert (indices >= 0).all()
    assert (indices < 4).all()

def test_topk_router_gate_values_sum_to_one():
    from architecture.moe.routing import TopKRouter
    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(1, 16, 64)
    gate_values, _ = router(x)
    sums = gate_values.sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-5, rtol=1e-4)

def test_topk_router_load_balancing_loss():
    from architecture.moe.routing import TopKRouter
    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(4, 32, 64)
    gate_values, indices = router(x)
    loss = router.load_balancing_loss(gate_values, indices, n_tokens=128)
    assert loss.shape == ()
    assert loss.item() >= 0
