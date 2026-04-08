"""
Numerically stable softmax and online softmax.

Standard softmax: softmax(x_i) = exp(x_i) / sum(exp(x_j))
Problem: exp(large number) overflows.
Fix: subtract max(x) first. This is mathematically equivalent.

Online softmax (Milakov & Gimelshein, 2018): computes softmax in a single pass
by maintaining a running maximum and rescaling accumulated sums on the fly.
This is the key insight behind Flash Attention's memory efficiency.
"""
import torch

def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Two-pass numerically stable softmax."""
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)

def online_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Online softmax — single-pass algorithm.

    Maintains running max (m) and running sum of exp (d).
    When a new max is found, rescales the accumulated sum.
    """
    x = x.movedim(dim, -1)
    original_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])
    n = x_flat.shape[-1]

    m = x_flat[:, 0]
    d = torch.ones_like(m)

    for i in range(1, n):
        xi = x_flat[:, i]
        m_new = torch.maximum(m, xi)
        d = d * torch.exp(m - m_new) + torch.exp(xi - m_new)
        m = m_new

    result = torch.exp(x_flat - m.unsqueeze(-1)) / d.unsqueeze(-1)
    result = result.reshape(original_shape)
    return result.movedim(-1, dim)
