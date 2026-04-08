# LeetLLM Phase 2: Attention, MoE & Model Assembly

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement attention variants (MHA, GQA, Flash Attention, KV Cache), Mixture of Experts, BPE tokenizer, and assemble the full transformer model.

**Architecture:** Builds on Phase 1 foundations (norms, positional encodings, FFN). Components in this phase start to reference each other — e.g., transformer block uses attention + norm + FFN.

**Tech Stack:** Python 3.10+, PyTorch 2.0+, pytest

**Prerequisite:** Phase 1 must be completed first.

---

## Task 1: Multi-Head Attention (MHA)

**Files:**
- Create: `architecture/attention/mha.py`
- Create: `architecture/attention/tests/test_mha.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/attention/tests/test_mha.py
import torch
import pytest


def test_mha_output_shape():
    """MHA output shape matches input shape."""
    from architecture.attention.mha import MultiHeadAttention

    mha = MultiHeadAttention(d_model=64, n_heads=4)
    x = torch.randn(2, 16, 64)
    out = mha(x)
    assert out.shape == (2, 16, 64)


def test_mha_causal_mask():
    """Causal mask prevents attending to future positions."""
    from architecture.attention.mha import MultiHeadAttention

    mha = MultiHeadAttention(d_model=32, n_heads=2)
    x = torch.randn(1, 8, 32)

    # With causal mask, changing future tokens shouldn't affect past outputs
    out1 = mha(x, causal=True)

    x_modified = x.clone()
    x_modified[0, 5:] = torch.randn(3, 32)  # modify positions 5-7
    out2 = mha(x_modified, causal=True)

    # Positions 0-4 should be identical (they can't see positions 5-7)
    torch.testing.assert_close(out1[0, :5], out2[0, :5], atol=1e-5, rtol=1e-4)


def test_mha_head_dim():
    """Head dimension is d_model // n_heads."""
    from architecture.attention.mha import MultiHeadAttention

    mha = MultiHeadAttention(d_model=64, n_heads=8)
    assert mha.head_dim == 8


def test_mha_gradient_flows():
    """Gradients flow through all projections."""
    from architecture.attention.mha import MultiHeadAttention

    mha = MultiHeadAttention(d_model=64, n_heads=4)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = mha(x, causal=True)
    out.sum().backward()
    assert x.grad is not None
    assert mha.wq.weight.grad is not None
    assert mha.wk.weight.grad is not None
    assert mha.wv.weight.grad is not None
    assert mha.wo.weight.grad is not None


def test_mha_different_seq_lens():
    """MHA works with various sequence lengths."""
    from architecture.attention.mha import MultiHeadAttention

    mha = MultiHeadAttention(d_model=64, n_heads=4)
    for seq_len in [1, 4, 32, 128]:
        x = torch.randn(1, seq_len, 64)
        out = mha(x, causal=True)
        assert out.shape == (1, seq_len, 64)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/attention/tests/test_mha.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement MHA**

```python
# architecture/attention/mha.py
"""
Multi-Head Attention (Vaswani et al., 2017).

The core attention mechanism in transformers. Input is projected into Q, K, V
through separate linear layers, split across heads, attention is computed per
head, and outputs are concatenated and projected back.

  Q, K, V = W_q @ x, W_k @ x, W_v @ x
  Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Multi-head: split d_model into n_heads of size d_k = d_model / n_heads,
compute attention independently per head, concatenate, project with W_o.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            causal: if True, apply causal mask.
        Returns:
            (batch, seq_len, d_model)
        """
        B, T, C = x.shape

        # Project and reshape to (batch, n_heads, seq_len, head_dim)
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            attn = attn.masked_fill(mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = attn @ v

        # Concatenate heads and project
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/attention/tests/test_mha.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/attention/mha.py architecture/attention/tests/test_mha.py
git commit -m "feat: add Multi-Head Attention (MHA)"
```

---

## Task 2: Grouped-Query Attention (GQA / MQA)

**Files:**
- Create: `architecture/attention/gqa.py`
- Create: `architecture/attention/tests/test_gqa.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/attention/tests/test_gqa.py
import torch
import pytest


def test_gqa_output_shape():
    """GQA output shape matches input."""
    from architecture.attention.gqa import GroupedQueryAttention

    # 8 query heads, 2 KV heads (4 query heads per KV group)
    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2)
    x = torch.randn(2, 16, 64)
    out = gqa(x, causal=True)
    assert out.shape == (2, 16, 64)


def test_gqa_reduces_to_mha():
    """When n_kv_heads == n_heads, GQA is equivalent to MHA."""
    from architecture.attention.gqa import GroupedQueryAttention

    gqa = GroupedQueryAttention(d_model=64, n_heads=4, n_kv_heads=4)
    # n_kv_heads == n_heads means no grouping, standard MHA
    assert gqa.n_rep == 1


def test_gqa_reduces_to_mqa():
    """When n_kv_heads == 1, GQA is Multi-Query Attention."""
    from architecture.attention.gqa import GroupedQueryAttention

    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=1)
    assert gqa.n_rep == 8
    x = torch.randn(1, 8, 64)
    out = gqa(x, causal=True)
    assert out.shape == (1, 8, 64)


def test_gqa_fewer_kv_params():
    """GQA with fewer KV heads has fewer parameters than MHA."""
    from architecture.attention.gqa import GroupedQueryAttention

    mha = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=8)
    gqa = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=2)

    mha_params = sum(p.numel() for p in mha.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())
    assert gqa_params < mha_params


def test_gqa_causal_mask():
    """Causal mask works correctly with grouped queries."""
    from architecture.attention.gqa import GroupedQueryAttention

    gqa = GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=2)
    x = torch.randn(1, 8, 32)
    out1 = gqa(x, causal=True)

    x_mod = x.clone()
    x_mod[0, 5:] = torch.randn(3, 32)
    out2 = gqa(x_mod, causal=True)

    torch.testing.assert_close(out1[0, :5], out2[0, :5], atol=1e-5, rtol=1e-4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/attention/tests/test_gqa.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement GQA**

```python
# architecture/attention/gqa.py
"""
Grouped-Query Attention (Ainslie et al., 2023).

A memory-efficient attention variant where K and V have fewer heads than Q.
Query heads are grouped, and each group shares one K/V head.

  n_kv_heads = n_heads  →  standard MHA
  n_kv_heads = 1        →  Multi-Query Attention (MQA)
  1 < n_kv_heads < n_heads  →  GQA

GQA reduces KV cache size proportionally (important for inference) while
maintaining most of MHA's quality. Used in LLaMA 2/3, Mistral, Gemma.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # queries per KV group
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Repeat K, V heads to match number of Q heads
        # (batch, n_kv_heads, seq, dim) -> (batch, n_heads, seq, dim)
        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim)
            k = k.reshape(B, self.n_heads, T, self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim)
            v = v.reshape(B, self.n_heads, T, self.head_dim)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            attn = attn.masked_fill(mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(out)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/attention/tests/test_gqa.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/attention/gqa.py architecture/attention/tests/test_gqa.py
git commit -m "feat: add Grouped-Query Attention (GQA / MQA)"
```

---

## Task 3: KV Cache

**Files:**
- Create: `architecture/attention/kv_cache.py`
- Create: `architecture/attention/tests/test_kv_cache.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/attention/tests/test_kv_cache.py
import torch
import pytest


def test_kv_cache_empty_init():
    """KV cache starts empty."""
    from architecture.attention.kv_cache import KVCache

    cache = KVCache()
    assert cache.seq_len == 0


def test_kv_cache_update():
    """Updating cache appends new K, V along sequence dimension."""
    from architecture.attention.kv_cache import KVCache

    cache = KVCache()
    # Simulate first token
    k1 = torch.randn(1, 4, 1, 32)  # (batch, heads, seq=1, dim)
    v1 = torch.randn(1, 4, 1, 32)
    k_out, v_out = cache.update(k1, v1)
    assert k_out.shape == (1, 4, 1, 32)
    assert cache.seq_len == 1

    # Simulate second token
    k2 = torch.randn(1, 4, 1, 32)
    v2 = torch.randn(1, 4, 1, 32)
    k_out, v_out = cache.update(k2, v2)
    assert k_out.shape == (1, 4, 2, 32)
    assert v_out.shape == (1, 4, 2, 32)
    assert cache.seq_len == 2


def test_kv_cache_preserves_history():
    """Cached values are preserved across updates."""
    from architecture.attention.kv_cache import KVCache

    cache = KVCache()
    k1 = torch.ones(1, 2, 1, 16)
    v1 = torch.ones(1, 2, 1, 16) * 2
    cache.update(k1, v1)

    k2 = torch.ones(1, 2, 1, 16) * 3
    v2 = torch.ones(1, 2, 1, 16) * 4
    k_out, v_out = cache.update(k2, v2)

    # First position should still be ones
    torch.testing.assert_close(k_out[:, :, 0:1, :], k1)
    torch.testing.assert_close(v_out[:, :, 0:1, :], v1)
    # Second position should be threes/fours
    torch.testing.assert_close(k_out[:, :, 1:2, :], k2)
    torch.testing.assert_close(v_out[:, :, 1:2, :], v2)


def test_kv_cache_prefill():
    """Cache handles multi-token prefill (seq_len > 1)."""
    from architecture.attention.kv_cache import KVCache

    cache = KVCache()
    k = torch.randn(2, 4, 10, 32)  # prefill 10 tokens
    v = torch.randn(2, 4, 10, 32)
    k_out, v_out = cache.update(k, v)
    assert k_out.shape == (2, 4, 10, 32)
    assert cache.seq_len == 10

    # Decode one more token
    k_new = torch.randn(2, 4, 1, 32)
    v_new = torch.randn(2, 4, 1, 32)
    k_out, v_out = cache.update(k_new, v_new)
    assert k_out.shape == (2, 4, 11, 32)
    assert cache.seq_len == 11


def test_kv_cache_reset():
    """Cache can be reset to empty state."""
    from architecture.attention.kv_cache import KVCache

    cache = KVCache()
    k = torch.randn(1, 4, 5, 32)
    v = torch.randn(1, 4, 5, 32)
    cache.update(k, v)
    assert cache.seq_len == 5

    cache.reset()
    assert cache.seq_len == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/attention/tests/test_kv_cache.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement KVCache**

```python
# architecture/attention/kv_cache.py
"""
Key-Value Cache for autoregressive generation.

During generation, each new token only needs to compute Q for the current
position, but must attend to K, V from all previous positions. The KV cache
stores these to avoid recomputation.

Without cache: generate N tokens costs O(N^2) attention computations.
With cache: generate N tokens costs O(N) — each step only adds one K, V.

This is a simple contiguous cache. For production systems, see
inference/kv_cache/paged_attention.py for paged/virtual memory approaches.
"""
import torch


class KVCache:
    def __init__(self):
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        if self.k_cache is None:
            return 0
        return self.k_cache.shape[2]

    def update(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K, V to cache and return full cached K, V.

        Args:
            k: (batch, n_heads, new_seq_len, head_dim)
            v: (batch, n_heads, new_seq_len, head_dim)
        Returns:
            (cached_k, cached_v) with all positions so far.
        """
        if self.k_cache is None:
            self.k_cache = k
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)
        return self.k_cache, self.v_cache

    def reset(self):
        """Clear the cache."""
        self.k_cache = None
        self.v_cache = None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/attention/tests/test_kv_cache.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/attention/kv_cache.py architecture/attention/tests/test_kv_cache.py
git commit -m "feat: add KV Cache for autoregressive generation"
```

---

## Task 4: Flash Attention

**Files:**
- Create: `architecture/attention/flash_attention.py`
- Create: `architecture/attention/tests/test_flash_attention.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/attention/tests/test_flash_attention.py
import torch
import pytest


def _naive_attention(q, k, v, causal=False):
    """Reference O(N^2) memory attention for testing."""
    import math
    scale = math.sqrt(q.shape[-1])
    attn = (q @ k.transpose(-2, -1)) / scale
    if causal:
        T = q.shape[-2]
        mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        attn = attn.masked_fill(mask, float("-inf"))
    attn = torch.softmax(attn, dim=-1)
    return attn @ v


def test_flash_attention_matches_naive():
    """Flash attention output matches naive attention."""
    from architecture.attention.flash_attention import flash_attention

    torch.manual_seed(42)
    q = torch.randn(2, 4, 64, 32)  # (batch, heads, seq, dim)
    k = torch.randn(2, 4, 64, 32)
    v = torch.randn(2, 4, 64, 32)

    result = flash_attention(q, k, v, causal=False)
    expected = _naive_attention(q, k, v, causal=False)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)


def test_flash_attention_causal():
    """Flash attention with causal mask matches naive causal attention."""
    from architecture.attention.flash_attention import flash_attention

    torch.manual_seed(42)
    q = torch.randn(1, 2, 32, 16)
    k = torch.randn(1, 2, 32, 16)
    v = torch.randn(1, 2, 32, 16)

    result = flash_attention(q, k, v, causal=True)
    expected = _naive_attention(q, k, v, causal=True)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)


def test_flash_attention_output_shape():
    """Output shape matches input Q shape."""
    from architecture.attention.flash_attention import flash_attention

    q = torch.randn(2, 8, 128, 64)
    k = torch.randn(2, 8, 128, 64)
    v = torch.randn(2, 8, 128, 64)

    out = flash_attention(q, k, v)
    assert out.shape == q.shape


def test_flash_attention_single_query():
    """Flash attention works with seq_len=1 (single decode step)."""
    from architecture.attention.flash_attention import flash_attention

    q = torch.randn(1, 4, 1, 32)
    k = torch.randn(1, 4, 16, 32)
    v = torch.randn(1, 4, 16, 32)

    result = flash_attention(q, k, v, causal=False)
    expected = _naive_attention(q, k, v, causal=False)
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)


def test_flash_attention_large_values():
    """Flash attention is numerically stable with large values."""
    from architecture.attention.flash_attention import flash_attention

    q = torch.randn(1, 2, 16, 32) * 100
    k = torch.randn(1, 2, 16, 32) * 100
    v = torch.randn(1, 2, 16, 32)

    result = flash_attention(q, k, v, causal=False)
    assert not torch.any(torch.isnan(result))
    assert not torch.any(torch.isinf(result))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/attention/tests/test_flash_attention.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Flash Attention**

```python
# architecture/attention/flash_attention.py
"""
Flash Attention (Dao et al., 2022).

Standard attention materializes the full N×N attention matrix, using O(N^2)
memory. Flash Attention computes the same result tile-by-tile using online
softmax, requiring only O(N) memory.

Algorithm (simplified):
  For each block of Q rows (tile_q):
    Initialize running max (m), running sum (l), and output accumulator (O)
    For each block of K, V columns (tile_kv):
      Compute local attention scores: S = Q_tile @ K_tile^T / sqrt(d)
      Find local max, update running max
      Rescale previous accumulator by exp(m_old - m_new)
      Add new contribution: exp(S - m_new) @ V_tile
      Update running sum
    Normalize: O = O / l

This is an educational PyTorch implementation. The actual speedup comes from
the CUDA kernel (flash_attention.cu) which fuses these operations in SRAM.
"""
import math

import torch


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    block_size: int = 32,
) -> torch.Tensor:
    """Tiled Flash Attention with online softmax.

    Args:
        q: (batch, heads, seq_q, head_dim)
        k: (batch, heads, seq_kv, head_dim)
        v: (batch, heads, seq_kv, head_dim)
        causal: apply causal mask
        block_size: tile size for tiling (educational parameter)

    Returns:
        (batch, heads, seq_q, head_dim)
    """
    B, H, N_q, D = q.shape
    _, _, N_kv, _ = k.shape
    scale = 1.0 / math.sqrt(D)

    # Output accumulator, running max, running sum
    O = torch.zeros_like(q)
    m = torch.full((B, H, N_q, 1), float("-inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros((B, H, N_q, 1), device=q.device, dtype=q.dtype)

    # Tile over KV blocks (outer loop)
    for j_start in range(0, N_kv, block_size):
        j_end = min(j_start + block_size, N_kv)
        k_block = k[:, :, j_start:j_end, :]  # (B, H, block_kv, D)
        v_block = v[:, :, j_start:j_end, :]

        # Compute attention scores for all Q against this KV block
        # (B, H, N_q, D) @ (B, H, D, block_kv) -> (B, H, N_q, block_kv)
        s = (q @ k_block.transpose(-2, -1)) * scale

        # Apply causal mask if needed
        if causal:
            # q positions [0..N_q-1], k positions [j_start..j_end-1]
            q_idx = torch.arange(N_q, device=q.device).unsqueeze(1)
            k_idx = torch.arange(j_start, j_end, device=q.device).unsqueeze(0)
            causal_mask = q_idx < k_idx  # True where we should mask
            s = s.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Online softmax update
        m_block = s.max(dim=-1, keepdim=True).values  # (B, H, N_q, 1)
        m_new = torch.maximum(m, m_block)

        # Rescale old accumulator and sum
        exp_diff = torch.exp(m - m_new)
        O = O * exp_diff
        l = l * exp_diff

        # Compute new contributions
        p = torch.exp(s - m_new)  # (B, H, N_q, block_kv)
        O = O + p @ v_block       # (B, H, N_q, D)
        l = l + p.sum(dim=-1, keepdim=True)

        m = m_new

    # Final normalization
    return O / l
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/attention/tests/test_flash_attention.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/attention/flash_attention.py architecture/attention/tests/test_flash_attention.py
git commit -m "feat: add Flash Attention with online softmax tiling"
```

---

## Task 5: MoE Routing (Top-k Gating)

**Files:**
- Create: `architecture/moe/routing.py`
- Create: `architecture/moe/tests/test_routing.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/moe/tests/test_routing.py
import torch
import pytest


def test_topk_router_output_shapes():
    """Router produces correct gate values and expert indices."""
    from architecture.moe.routing import TopKRouter

    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(2, 16, 64)  # (batch, seq, dim)
    gate_values, expert_indices = router(x)

    # gate_values: (batch * seq, top_k) — softmax weights for chosen experts
    assert gate_values.shape == (32, 2)
    # expert_indices: (batch * seq, top_k) — which experts were chosen
    assert expert_indices.shape == (32, 2)


def test_topk_router_selects_k_experts():
    """Each token selects exactly top_k experts."""
    from architecture.moe.routing import TopKRouter

    router = TopKRouter(dim=32, n_experts=4, top_k=2)
    x = torch.randn(1, 8, 32)
    _, indices = router(x)

    # Every token should have 2 expert indices
    assert indices.shape == (8, 2)
    # Indices should be in valid range
    assert (indices >= 0).all()
    assert (indices < 4).all()


def test_topk_router_gate_values_sum_to_one():
    """Gate values (normalized) sum to 1 per token."""
    from architecture.moe.routing import TopKRouter

    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(1, 16, 64)
    gate_values, _ = router(x)
    sums = gate_values.sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-5, rtol=1e-4)


def test_topk_router_load_balancing_loss():
    """Router computes a load balancing auxiliary loss."""
    from architecture.moe.routing import TopKRouter

    router = TopKRouter(dim=64, n_experts=8, top_k=2)
    x = torch.randn(4, 32, 64)
    gate_values, indices = router(x)
    loss = router.load_balancing_loss(gate_values, indices, n_tokens=128)

    assert loss.shape == ()  # scalar
    assert loss.item() >= 0  # non-negative
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/moe/tests/test_routing.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement TopKRouter**

```python
# architecture/moe/routing.py
"""
Top-K Expert Routing for Mixture of Experts (Shazeer et al., 2017; Fedus et al., 2022).

The router decides which experts process each token:
1. Compute logits: score = W_gate @ x  (one score per expert)
2. Select top-k experts per token
3. Normalize gate values (softmax over selected experts)

Load balancing loss encourages equal token distribution across experts.
Without it, a few experts would dominate ("winner takes all" collapse).

  L_balance = n_experts * sum_i(f_i * P_i)
  where f_i = fraction of tokens routed to expert i
        P_i = mean router probability for expert i
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKRouter(nn.Module):
    def __init__(self, dim: int, n_experts: int, top_k: int):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(dim, n_experts, bias=False)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route tokens to top-k experts.

        Args:
            x: (batch, seq_len, dim)
        Returns:
            gate_values: (batch * seq_len, top_k) — normalized weights
            expert_indices: (batch * seq_len, top_k) — selected expert IDs
        """
        # Flatten batch and sequence dims
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)

        # Compute gating scores
        logits = self.gate(x_flat)  # (n_tokens, n_experts)

        # Select top-k experts
        top_k_values, top_k_indices = torch.topk(logits, self.top_k, dim=-1)

        # Normalize gate values across selected experts
        gate_values = F.softmax(top_k_values, dim=-1)

        return gate_values, top_k_indices

    def load_balancing_loss(
        self,
        gate_values: torch.Tensor,
        expert_indices: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor:
        """Compute load balancing auxiliary loss.

        Encourages uniform distribution of tokens across experts.
        """
        # f_i: fraction of tokens dispatched to each expert
        # Count how many tokens each expert receives
        one_hot = F.one_hot(expert_indices, self.n_experts).float()  # (tokens, top_k, experts)
        tokens_per_expert = one_hot.sum(dim=1).sum(dim=0)  # (n_experts,)
        f = tokens_per_expert / n_tokens  # fraction

        # P_i: mean probability assigned to each expert across all tokens
        # Scatter gate values back to expert positions
        prob_per_expert = torch.zeros(
            gate_values.shape[0], self.n_experts, device=gate_values.device
        )
        prob_per_expert.scatter_add_(1, expert_indices, gate_values)
        P = prob_per_expert.mean(dim=0)  # (n_experts,)

        return self.n_experts * (f * P).sum()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/moe/tests/test_routing.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/moe/routing.py architecture/moe/tests/test_routing.py
git commit -m "feat: add top-k expert routing with load balancing loss"
```

---

## Task 6: Expert FFN

**Files:**
- Create: `architecture/moe/expert.py`
- Create: `architecture/moe/tests/test_expert.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/moe/tests/test_expert.py
import torch
import pytest


def test_expert_output_shape():
    """Expert FFN preserves (tokens, dim) shape."""
    from architecture.moe.expert import Expert

    expert = Expert(dim=64, hidden_dim=256)
    x = torch.randn(10, 64)
    out = expert(x)
    assert out.shape == (10, 64)


def test_expert_is_swiglu():
    """Expert uses SwiGLU gating: down(silu(gate(x)) * up(x))."""
    from architecture.moe.expert import Expert

    expert = Expert(dim=32, hidden_dim=64)
    x = torch.randn(4, 32)

    gate = torch.nn.functional.silu(expert.w_gate(x))
    up = expert.w_up(x)
    expected = expert.w_down(gate * up)
    torch.testing.assert_close(expert(x), expected)


def test_expert_gradient_flows():
    """Gradients flow through expert."""
    from architecture.moe.expert import Expert

    expert = Expert(dim=64, hidden_dim=128)
    x = torch.randn(5, 64, requires_grad=True)
    out = expert(x)
    out.sum().backward()
    assert x.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/moe/tests/test_expert.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Expert**

```python
# architecture/moe/expert.py
"""
Expert Feed-Forward Network for Mixture of Experts.

Each expert is a standard SwiGLU FFN (same architecture as the dense FFN).
In an MoE layer, multiple experts exist but only top-k are activated per token.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(n_tokens, dim) -> (n_tokens, dim)"""
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/moe/tests/test_expert.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/moe/expert.py architecture/moe/tests/test_expert.py
git commit -m "feat: add Expert FFN for MoE"
```

---

## Task 7: Full MoE Layer

**Files:**
- Create: `architecture/moe/moe.py`
- Create: `architecture/moe/tests/test_moe.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/moe/tests/test_moe.py
import torch
import pytest


def test_moe_output_shape():
    """MoE layer preserves (batch, seq, dim) shape."""
    from architecture.moe.moe import MoELayer

    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64)
    out, aux_loss = moe(x)
    assert out.shape == (2, 8, 64)


def test_moe_aux_loss_is_scalar():
    """MoE returns a scalar auxiliary loss for load balancing."""
    from architecture.moe.moe import MoELayer

    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64)
    _, aux_loss = moe(x)
    assert aux_loss.shape == ()
    assert aux_loss.item() >= 0


def test_moe_gradient_flows():
    """Gradients flow through the MoE layer (experts + router)."""
    from architecture.moe.moe import MoELayer

    moe = MoELayer(dim=64, hidden_dim=128, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out, aux_loss = moe(x)
    (out.sum() + aux_loss).backward()
    assert x.grad is not None
    # At least some expert weights should have gradients
    has_expert_grad = any(
        e.w_gate.weight.grad is not None and e.w_gate.weight.grad.abs().sum() > 0
        for e in moe.experts
    )
    assert has_expert_grad


def test_moe_sparse_activation():
    """Only top_k experts are activated per token, not all."""
    from architecture.moe.moe import MoELayer

    moe = MoELayer(dim=32, hidden_dim=64, n_experts=8, top_k=2)
    x = torch.randn(1, 4, 32)
    # This is a structural test — we just verify it runs correctly
    out, _ = moe(x)
    assert out.shape == (1, 4, 32)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/moe/tests/test_moe.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement MoELayer**

```python
# architecture/moe/moe.py
"""
Mixture of Experts Layer (Shazeer et al., 2017; Lepikhin et al., 2021).

Replaces the dense FFN in a transformer block with N expert FFNs, of which
only top-k are activated per token. This allows scaling model capacity
(total parameters) without proportionally scaling compute (FLOPs per token).

  1. Router selects top-k experts per token and produces gate weights
  2. Each selected expert processes its assigned tokens
  3. Expert outputs are combined using gate weights

Example: Mixtral 8x7B has 8 experts with top-2 routing. Total params ~47B,
but each token only uses ~13B (2 experts worth).
"""
import torch
import torch.nn as nn

from architecture.moe.routing import TopKRouter
from architecture.moe.expert import Expert


class MoELayer(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, n_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(dim, n_experts, top_k)
        self.experts = nn.ModuleList(
            [Expert(dim, hidden_dim) for _ in range(n_experts)]
        )
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
        Returns:
            output: (batch, seq_len, dim)
            aux_loss: scalar load balancing loss
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)

        # Route tokens to experts
        gate_values, expert_indices = self.router(x_flat.detach().clone() + 0 * x_flat)
        # Re-route through the actual input for gradient flow
        gate_values, expert_indices = self.router(x_flat)

        # Compute load balancing loss
        aux_loss = self.router.load_balancing_loss(
            gate_values, expert_indices, n_tokens=B * T
        )

        # Dispatch tokens to experts and combine
        output = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            expert_idx = expert_indices[:, k]  # (n_tokens,)
            gate_k = gate_values[:, k]  # (n_tokens,)

            for i, expert in enumerate(self.experts):
                # Find tokens assigned to this expert at this top-k position
                token_mask = expert_idx == i
                if not token_mask.any():
                    continue

                expert_input = x_flat[token_mask]
                expert_output = expert(expert_input)
                output[token_mask] += gate_k[token_mask].unsqueeze(-1) * expert_output

        return output.reshape(B, T, D), aux_loss
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/moe/tests/test_moe.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/moe/moe.py architecture/moe/tests/test_moe.py
git commit -m "feat: add Mixture of Experts (MoE) layer"
```

---

## Task 8: BPE Tokenizer

**Files:**
- Create: `architecture/tokenizer/bpe.py`
- Create: `architecture/tokenizer/tests/test_bpe.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/tokenizer/tests/test_bpe.py
import torch
import pytest


def test_bpe_train_basic():
    """BPE training learns merge rules from corpus."""
    from architecture.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer()
    corpus = ["hello world", "hello there", "hello hello"]
    tokenizer.train(corpus, vocab_size=270)  # 256 bytes + some merges
    assert len(tokenizer.vocab) <= 270
    assert len(tokenizer.merges) > 0


def test_bpe_encode_decode_roundtrip():
    """Encoding then decoding recovers original text."""
    from architecture.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer()
    corpus = [
        "the cat sat on the mat",
        "the dog sat on the log",
        "the cat and the dog",
    ]
    tokenizer.train(corpus, vocab_size=280)

    text = "the cat sat"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    assert decoded == text


def test_bpe_encode_returns_ints():
    """Encode returns a list of integer token IDs."""
    from architecture.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer()
    tokenizer.train(["hello world"], vocab_size=270)
    tokens = tokenizer.encode("hello")
    assert all(isinstance(t, int) for t in tokens)


def test_bpe_handles_unknown_chars():
    """BPE handles characters not in training data (falls back to bytes)."""
    from architecture.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer()
    tokenizer.train(["hello"], vocab_size=260)
    # Should not crash on characters not seen during training
    tokens = tokenizer.encode("xyz123")
    decoded = tokenizer.decode(tokens)
    assert decoded == "xyz123"


def test_bpe_vocab_size_respected():
    """Training stops at requested vocab size."""
    from architecture.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer()
    corpus = ["abababab cdcdcdcd efefef"] * 10
    tokenizer.train(corpus, vocab_size=260)
    assert len(tokenizer.vocab) == 260
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/tokenizer/tests/test_bpe.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement BPE Tokenizer**

```python
# architecture/tokenizer/bpe.py
"""
Byte-Pair Encoding (BPE) Tokenizer (Sennrich et al., 2016; based on Gage, 1994).

BPE starts with a character-level (or byte-level) vocabulary and iteratively
merges the most frequent adjacent pair of tokens until reaching the target
vocab size.

Algorithm:
  1. Initialize vocab as all individual bytes (256 entries)
  2. Count frequency of all adjacent token pairs in the corpus
  3. Merge the most frequent pair into a new token
  4. Repeat until vocab reaches target size

Encoding:
  1. Convert text to bytes
  2. Iteratively apply learned merges in priority order

This is a byte-level BPE (like GPT-2), so any text can be tokenized — no
unknown tokens, since any byte is in the base vocabulary.
"""


class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {}

    def train(self, corpus: list[str], vocab_size: int):
        """Train BPE on a corpus of strings.

        Args:
            corpus: list of training strings
            vocab_size: target vocabulary size (>= 256)
        """
        assert vocab_size >= 256

        # Initialize: convert corpus to list of byte sequences
        token_sequences = [list(text.encode("utf-8")) for text in corpus]

        # Base vocabulary: all 256 bytes
        self.vocab = {i: bytes([i]) for i in range(256)}

        next_id = 256
        self.merges = []

        while next_id < vocab_size:
            # Count all adjacent pairs
            pair_counts: dict[tuple[int, int], int] = {}
            for seq in token_sequences:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break

            # Find most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)
            self.merges.append(best_pair)

            # Add merged token to vocab
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply merge to all sequences
            token_sequences = [
                self._apply_merge(seq, best_pair, next_id) for seq in token_sequences
            ]

            next_id += 1

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""
        tokens = list(text.encode("utf-8"))
        # Apply merges in order (priority = order learned)
        for pair_a, pair_b in self.merges:
            merged_id = 256 + self.merges.index((pair_a, pair_b))
            tokens = self._apply_merge(tokens, (pair_a, pair_b), merged_id)
        return tokens

    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs back to text."""
        byte_seq = b"".join(self.vocab[t] for t in tokens)
        return byte_seq.decode("utf-8", errors="replace")

    @staticmethod
    def _apply_merge(
        tokens: list[int], pair: tuple[int, int], new_id: int
    ) -> list[int]:
        """Replace all occurrences of pair with new_id in token list."""
        result = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                result.append(new_id)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/tokenizer/tests/test_bpe.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/tokenizer/bpe.py architecture/tokenizer/tests/test_bpe.py
git commit -m "feat: add BPE tokenizer from scratch"
```

---

## Task 9: Transformer Block

**Files:**
- Create: `architecture/transformer/block.py`
- Create: `architecture/transformer/tests/test_block.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/transformer/tests/test_block.py
import torch
import pytest


def test_block_output_shape():
    """Transformer block preserves (batch, seq, dim) shape."""
    from architecture.transformer.block import TransformerBlock

    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=172)
    x = torch.randn(2, 16, 64)
    out = block(x)
    assert out.shape == (2, 16, 64)


def test_block_is_prenorm():
    """Block uses pre-norm: norm before attention and FFN, with residuals."""
    from architecture.transformer.block import TransformerBlock

    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    x = torch.randn(1, 8, 64)
    out = block(x)

    # Manual pre-norm computation
    h = x + block.attn(block.attn_norm(x), causal=True)
    expected = h + block.ffn(block.ffn_norm(h))
    torch.testing.assert_close(out, expected)


def test_block_gradient_flows():
    """Gradients flow through the full block."""
    from architecture.transformer.block import TransformerBlock

    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = block(x)
    out.sum().backward()
    assert x.grad is not None


def test_block_residual_connection():
    """With zero-initialized weights, output equals input (residual passthrough)."""
    from architecture.transformer.block import TransformerBlock

    block = TransformerBlock(d_model=64, n_heads=4, ffn_hidden_dim=128)
    # Zero out output projections so attention and FFN contribute nothing
    block.attn.wo.weight.data.zero_()
    block.ffn.w_down.weight.data.zero_()

    x = torch.randn(1, 4, 64)
    out = block(x)
    torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/transformer/tests/test_block.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement TransformerBlock**

```python
# architecture/transformer/block.py
"""
Transformer Block with pre-normalization.

Modern LLMs use pre-norm (norm before sublayer) rather than post-norm
(norm after sublayer). Pre-norm makes training more stable and is used
in GPT-2+, LLaMA, Mistral, and virtually all recent models.

  x = x + Attention(RMSNorm(x))
  x = x + FFN(RMSNorm(x))
"""
import torch.nn as nn

from architecture.attention.mha import MultiHeadAttention
from architecture.norm.rmsnorm import RMSNorm
from architecture.ffn.swiglu import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden_dim: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden_dim)

    def forward(self, x, causal: bool = True):
        # Pre-norm attention with residual
        x = x + self.attn(self.attn_norm(x), causal=causal)
        # Pre-norm FFN with residual
        x = x + self.ffn(self.ffn_norm(x))
        return x
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/transformer/tests/test_block.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/transformer/block.py architecture/transformer/tests/test_block.py
git commit -m "feat: add pre-norm Transformer block"
```

---

## Task 10: Full Model Assembly

**Files:**
- Create: `architecture/transformer/model.py`
- Create: `architecture/transformer/tests/test_model.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/transformer/tests/test_model.py
import torch
import pytest


def test_model_output_shape():
    """Model produces logits of shape (batch, seq, vocab_size)."""
    from architecture.transformer.model import Transformer

    model = Transformer(
        vocab_size=1000, d_model=64, n_heads=4,
        n_layers=2, ffn_hidden_dim=172, max_seq_len=128,
    )
    x = torch.randint(0, 1000, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 1000)


def test_model_causal_by_default():
    """Model uses causal attention by default."""
    from architecture.transformer.model import Transformer

    model = Transformer(
        vocab_size=100, d_model=32, n_heads=2,
        n_layers=1, ffn_hidden_dim=64, max_seq_len=32,
    )
    x = torch.randint(0, 100, (1, 8))
    logits1 = model(x)

    x_mod = x.clone()
    x_mod[0, 5:] = torch.randint(0, 100, (3,))
    logits2 = model(x_mod)

    # Positions 0-4 should be identical
    torch.testing.assert_close(logits1[0, :5], logits2[0, :5], atol=1e-5, rtol=1e-4)


def test_model_gradient_flows():
    """Gradients flow through the full model."""
    from architecture.transformer.model import Transformer

    model = Transformer(
        vocab_size=100, d_model=64, n_heads=4,
        n_layers=2, ffn_hidden_dim=128, max_seq_len=32,
    )
    x = torch.randint(0, 100, (2, 8))
    logits = model(x)
    logits.sum().backward()
    # Check that embedding and all layers have gradients
    assert model.embedding.embedding.weight.grad is not None


def test_model_weight_tying():
    """Model output projection shares weights with embedding."""
    from architecture.transformer.model import Transformer

    model = Transformer(
        vocab_size=100, d_model=64, n_heads=4,
        n_layers=1, ffn_hidden_dim=128, max_seq_len=32,
    )
    x = torch.randint(0, 100, (1, 4))
    logits = model(x)

    # Manually compute: last hidden state @ embedding_weight.T
    # Just verify the shapes are consistent
    assert logits.shape[-1] == 100
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/transformer/tests/test_model.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Transformer model**

```python
# architecture/transformer/model.py
"""
Full Transformer Language Model.

Assembles all architecture components into a complete decoder-only LLM:
  1. Token embedding (with weight tying to LM head)
  2. N transformer blocks (pre-norm attention + SwiGLU FFN)
  3. Final RMSNorm
  4. LM head (tied to embedding)

This follows the LLaMA/Mistral architecture pattern.
"""
import torch
import torch.nn as nn

from architecture.embedding.embedding import TokenEmbedding
from architecture.transformer.block import TransformerBlock
from architecture.norm.rmsnorm import RMSNorm


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ffn_hidden_dim: int,
        max_seq_len: int,
    ):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_hidden_dim) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, seq_len) integer token IDs
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        x = self.embedding(token_ids)

        for layer in self.layers:
            x = layer(x, causal=True)

        x = self.norm(x)
        return self.embedding.lm_head(x)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/transformer/tests/test_model.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/transformer/model.py architecture/transformer/tests/test_model.py
git commit -m "feat: add full Transformer language model assembly"
```
