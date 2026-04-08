"""
Attention with Linear Biases (Press et al., 2022).

Adds a static linear bias to attention scores proportional to distance.
Slopes form a geometric sequence giving different heads different attention spans.
"""
import math
import torch

def get_alibi_slopes(n_heads: int) -> list[float]:
    def _get_slopes_power_of_2(n: int) -> list[float]:
        ratio = 2 ** (-8.0 / n)
        return [ratio ** i for i in range(1, n + 1)]
    if math.log2(n_heads).is_integer():
        return _get_slopes_power_of_2(n_heads)
    closest_power = 2 ** math.floor(math.log2(n_heads))
    base_slopes = _get_slopes_power_of_2(closest_power)
    extra_slopes = _get_slopes_power_of_2(2 * closest_power)
    extra_slopes = extra_slopes[0::2][: n_heads - closest_power]
    return base_slopes + extra_slopes

def build_alibi_bias(n_heads: int, seq_len: int) -> torch.Tensor:
    slopes = torch.tensor(get_alibi_slopes(n_heads))
    positions = torch.arange(seq_len)
    distance = positions.unsqueeze(0) - positions.unsqueeze(1)
    bias = -slopes.unsqueeze(1).unsqueeze(2) * distance.unsqueeze(0).abs().float()
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    bias[:, causal_mask] = float("-inf")
    return bias
