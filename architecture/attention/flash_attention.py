"""
Flash Attention (Dao et al., 2022). Tiled attention using online softmax, O(N) memory.
"""
import math
import torch

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False, block_size: int = 32) -> torch.Tensor:
    B, H, N_q, D = q.shape
    _, _, N_kv, _ = k.shape
    scale = 1.0 / math.sqrt(D)

    O = torch.zeros_like(q)
    m = torch.full((B, H, N_q, 1), float("-inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros((B, H, N_q, 1), device=q.device, dtype=q.dtype)

    for j_start in range(0, N_kv, block_size):
        j_end = min(j_start + block_size, N_kv)
        k_block = k[:, :, j_start:j_end, :]
        v_block = v[:, :, j_start:j_end, :]

        s = (q @ k_block.transpose(-2, -1)) * scale

        if causal:
            q_idx = torch.arange(N_q, device=q.device).unsqueeze(1)
            k_idx = torch.arange(j_start, j_end, device=q.device).unsqueeze(0)
            causal_mask = q_idx < k_idx
            s = s.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        m_block = s.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_block)

        exp_diff = torch.exp(m - m_new)
        O = O * exp_diff
        l = l * exp_diff

        p = torch.exp(s - m_new)
        O = O + p @ v_block
        l = l + p.sum(dim=-1, keepdim=True)

        m = m_new

    return O / l
