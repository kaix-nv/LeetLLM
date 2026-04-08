# architecture/moe/routing.py
"""Top-K Expert Routing with load balancing loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TopKRouter(nn.Module):
    def __init__(self, dim: int, n_experts: int, top_k: int):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(dim, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)
        logits = self.gate(x_flat)
        top_k_values, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        gate_values = F.softmax(top_k_values, dim=-1)
        return gate_values, top_k_indices

    def load_balancing_loss(self, gate_values, expert_indices, n_tokens):
        one_hot = F.one_hot(expert_indices, self.n_experts).float()
        tokens_per_expert = one_hot.sum(dim=1).sum(dim=0)
        f = tokens_per_expert / n_tokens
        prob_per_expert = torch.zeros(gate_values.shape[0], self.n_experts, device=gate_values.device)
        prob_per_expert.scatter_add_(1, expert_indices, gate_values)
        P = prob_per_expert.mean(dim=0)
        return self.n_experts * (f * P).sum()
