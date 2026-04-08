"""Sampling strategies: temperature, top-k, top-p."""
import torch


def apply_temperature(logits, temperature):
    if temperature == 0:
        return logits
    return logits / temperature


def apply_top_k(logits, k):
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, k, dim=-1)
    min_value = values[..., -1:]
    return logits.masked_fill(logits < min_value, float("-inf"))


def apply_top_p(logits, p):
    if p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative_probs - sorted_probs > p
    sorted_logits[mask] = float("-inf")
    return sorted_logits.scatter(-1, sorted_indices, sorted_logits)


def sample(logits, temperature=1.0, top_k=0, top_p=1.0):
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
