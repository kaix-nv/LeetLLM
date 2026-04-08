"""
Rotary Position Embeddings (Su et al., 2021).

RoPE encodes position by rotating pairs of dimensions in Q and K vectors.
The dot product between rotated Q at position i and K at position j depends
only on (i - j), giving relative position awareness.

Uses complex number multiplication:
  (a + bi) * (cos θ + i sin θ) = (a cos θ - b sin θ) + i(a sin θ + b cos θ)
"""
import torch

def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    positions = torch.arange(max_seq_len)
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)

def apply_rotary_emb(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        x_pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        x_complex = torch.view_as_complex(x_pairs)
        freqs = freqs.unsqueeze(0).unsqueeze(0)
        x_rotated = x_complex * freqs
        x_out = torch.view_as_real(x_rotated).flatten(-2)
        return x_out.type_as(x)
    return rotate(q, freqs_cis), rotate(k, freqs_cis)
