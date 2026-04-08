# architecture/moe/moe.py
"""Full Mixture of Experts layer."""
import torch
import torch.nn as nn
from architecture.moe.routing import TopKRouter
from architecture.moe.expert import Expert

class MoELayer(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, n_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(dim, n_experts, top_k)
        self.experts = nn.ModuleList([Expert(dim, hidden_dim) for _ in range(n_experts)])
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        gate_values, expert_indices = self.router(x_flat.unsqueeze(1))
        # Re-route for gradient flow
        gate_values, expert_indices = self.router(x)
        aux_loss = self.router.load_balancing_loss(gate_values, expert_indices, n_tokens=B * T)
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_idx = expert_indices[:, k]
            gate_k = gate_values[:, k]
            for i, expert in enumerate(self.experts):
                token_mask = expert_idx == i
                if not token_mask.any():
                    continue
                expert_input = x_flat[token_mask]
                expert_output = expert(expert_input)
                output[token_mask] += gate_k[token_mask].unsqueeze(-1) * expert_output
        return output.reshape(B, T, D), aux_loss
