# LeetLLM Phase 1: Repository Setup & Architecture Foundations

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Set up the LeetLLM repository structure and implement foundational architecture components (softmax, norms, embedding, positional encodings, FFN).

**Architecture:** Each component is a standalone PyTorch `nn.Module` (or function) with tests. No inter-component dependencies in this phase — each can be understood in isolation.

**Tech Stack:** Python 3.10+, PyTorch 2.0+, pytest

---

## Task 1: Repository Scaffolding

**Files:**
- Create: `setup.py`
- Create: `requirements.txt`
- Create: `README.md`
- Create: `architecture/__init__.py`
- Create: `parallelism/__init__.py`
- Create: `inference/__init__.py`
- Create: `examples/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
torch>=2.0.0
pytest>=7.0.0
```

- [ ] **Step 2: Create setup.py**

```python
from setuptools import setup, find_packages

setup(
    name="leetllm",
    version="0.1.0",
    description="Educational implementations of LLM components",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
    ],
    extras_require={
        "test": ["pytest>=7.0.0"],
    },
)
```

- [ ] **Step 3: Create directory structure and __init__.py files**

```bash
mkdir -p architecture/{attention,positional,ffn,moe,norm,embedding,softmax,tokenizer,transformer}/tests
mkdir -p parallelism/{comm,tensor_parallel,pipeline_parallel,expert_parallel,sequence_parallel,data_parallel}/tests
mkdir -p inference/{kv_cache,batching,quantization,speculative,sampling}/tests
mkdir -p examples/{mini_gpt,inference_demo}
mkdir -p third_party

touch architecture/__init__.py
touch architecture/{attention,positional,ffn,moe,norm,embedding,softmax,tokenizer,transformer}/__init__.py
touch architecture/{attention,positional,ffn,moe,norm,embedding,softmax,tokenizer,transformer}/tests/__init__.py
touch parallelism/__init__.py
touch parallelism/{comm,tensor_parallel,pipeline_parallel,expert_parallel,sequence_parallel,data_parallel}/__init__.py
touch parallelism/{comm,tensor_parallel,pipeline_parallel,expert_parallel,sequence_parallel,data_parallel}/tests/__init__.py
touch inference/__init__.py
touch inference/{kv_cache,batching,quantization,speculative,sampling}/__init__.py
touch inference/{kv_cache,batching,quantization,speculative,sampling}/tests/__init__.py
touch examples/__init__.py
touch examples/{mini_gpt,inference_demo}/__init__.py
```

- [ ] **Step 4: Create README.md**

```markdown
# LeetLLM

Educational implementations of every major Large Language Model component, from scratch.

Each component is a standalone PyTorch module with optional CuTe DSL (CUTLASS) kernel implementations.

## Structure

- `architecture/` — Core model components (attention, FFN, MoE, norms, embeddings, etc.)
- `parallelism/` — Distributed training strategies (TP, PP, EP, SP, DP, communication primitives)
- `inference/` — Serving infrastructure (paged attention, batching, quantization, sampling)
- `examples/` — End-to-end demos showing how components compose

## Install

```bash
pip install -e .
```

## Test

```bash
pytest
```
```

- [ ] **Step 5: Install in editable mode and verify**

Run: `pip install -e . && python -c "import architecture; import parallelism; import inference; print('OK')"`
Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: scaffold LeetLLM repository structure"
```

---

## Task 2: Numerically Stable Softmax & Online Softmax

**Files:**
- Create: `architecture/softmax/softmax.py`
- Create: `architecture/softmax/tests/test_softmax.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/softmax/tests/test_softmax.py
import torch
import pytest


def test_stable_softmax_matches_pytorch():
    """Numerically stable softmax matches torch.softmax."""
    from architecture.softmax.softmax import stable_softmax

    x = torch.randn(2, 8, 64)
    result = stable_softmax(x, dim=-1)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)


def test_stable_softmax_large_values():
    """Softmax handles large values without overflow."""
    from architecture.softmax.softmax import stable_softmax

    x = torch.tensor([[1000.0, 1001.0, 1002.0]])
    result = stable_softmax(x, dim=-1)
    assert not torch.any(torch.isnan(result))
    assert not torch.any(torch.isinf(result))
    assert torch.allclose(result.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_stable_softmax_sums_to_one():
    """Softmax output sums to 1 along the specified dim."""
    from architecture.softmax.softmax import stable_softmax

    x = torch.randn(4, 16)
    result = stable_softmax(x, dim=-1)
    torch.testing.assert_close(result.sum(dim=-1), torch.ones(4), atol=1e-6, rtol=1e-5)


def test_online_softmax_matches_stable():
    """Online softmax produces same result as two-pass stable softmax."""
    from architecture.softmax.softmax import stable_softmax, online_softmax

    x = torch.randn(2, 8, 64)
    result = online_softmax(x, dim=-1)
    expected = stable_softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)


def test_online_softmax_single_pass_structure():
    """Online softmax works on 1D input."""
    from architecture.softmax.softmax import online_softmax

    x = torch.randn(128)
    result = online_softmax(x, dim=-1)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/softmax/tests/test_softmax.py -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Implement softmax**

```python
# architecture/softmax/softmax.py
"""
Numerically stable softmax and online softmax.

Standard softmax: softmax(x_i) = exp(x_i) / sum(exp(x_j))
Problem: exp(large number) overflows.
Fix: subtract max(x) first. This is mathematically equivalent:
  softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))

Online softmax (Milakov & Gimelshein, 2018): computes softmax in a single pass
by maintaining a running maximum and rescaling accumulated sums on the fly.
This is the key insight behind Flash Attention's memory efficiency.
"""
import torch


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Two-pass numerically stable softmax.

    Pass 1: find max for numerical stability.
    Pass 2: compute exp and normalize.
    """
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def online_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Online softmax — single-pass algorithm.

    Maintains running max (m) and running sum of exp (d).
    When a new max is found, rescales the accumulated sum:
      d_new = d_old * exp(m_old - m_new) + exp(x_i - m_new)

    After the pass, normalizes: softmax(x_i) = exp(x_i - m_final) / d_final

    In practice on GPU, this fuses the two passes of stable_softmax into one,
    reducing memory reads. Here we implement it explicitly for clarity.
    """
    # Move the target dim to the last position for iteration
    x = x.movedim(dim, -1)
    original_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])  # (batch, seq)

    n = x_flat.shape[-1]

    # Initialize with first element
    m = x_flat[:, 0]  # running max
    d = torch.ones_like(m)  # running sum of exp (starts at exp(x_0 - m) = 1)

    # Single pass: update running max and sum
    for i in range(1, n):
        xi = x_flat[:, i]
        m_new = torch.maximum(m, xi)
        d = d * torch.exp(m - m_new) + torch.exp(xi - m_new)
        m = m_new

    # Compute final softmax values
    result = torch.exp(x_flat - m.unsqueeze(-1)) / d.unsqueeze(-1)
    result = result.reshape(original_shape)
    return result.movedim(-1, dim)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/softmax/tests/test_softmax.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/softmax/softmax.py architecture/softmax/tests/test_softmax.py
git commit -m "feat: add numerically stable softmax and online softmax"
```

---

## Task 3: RMSNorm

**Files:**
- Create: `architecture/norm/rmsnorm.py`
- Create: `architecture/norm/tests/test_rmsnorm.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/norm/tests/test_rmsnorm.py
import torch
import pytest


def test_rmsnorm_output_shape():
    """RMSNorm preserves input shape."""
    from architecture.norm.rmsnorm import RMSNorm

    norm = RMSNorm(dim=64)
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.shape == x.shape


def test_rmsnorm_normalization():
    """RMSNorm output has approximately unit RMS along last dim."""
    from architecture.norm.rmsnorm import RMSNorm

    norm = RMSNorm(dim=64)
    # Set weight to ones so normalization effect is clear
    norm.weight.data.fill_(1.0)
    x = torch.randn(2, 8, 64) * 10  # large values
    out = norm(x)
    rms = torch.sqrt(out.pow(2).mean(dim=-1))
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=1e-4)


def test_rmsnorm_learnable_weight():
    """RMSNorm weight parameter scales output."""
    from architecture.norm.rmsnorm import RMSNorm

    norm = RMSNorm(dim=64)
    norm.weight.data.fill_(2.0)
    x = torch.randn(2, 8, 64)

    norm_ones = RMSNorm(dim=64)
    norm_ones.weight.data.fill_(1.0)

    out_2 = norm(x)
    out_1 = norm_ones(x)
    torch.testing.assert_close(out_2, out_1 * 2.0, atol=1e-6, rtol=1e-5)


def test_rmsnorm_gradient_flows():
    """Gradients flow through RMSNorm."""
    from architecture.norm.rmsnorm import RMSNorm

    norm = RMSNorm(dim=64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = norm(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert norm.weight.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/norm/tests/test_rmsnorm.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement RMSNorm**

```python
# architecture/norm/rmsnorm.py
"""
Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

Unlike LayerNorm, RMSNorm does not center the activations (no mean subtraction).
It only rescales by the RMS, which is simpler and empirically works just as well
for transformers. Used in LLaMA, Mistral, Gemma, and most modern LLMs.

  RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
"""
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/norm/tests/test_rmsnorm.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/norm/rmsnorm.py architecture/norm/tests/test_rmsnorm.py
git commit -m "feat: add RMSNorm"
```

---

## Task 4: LayerNorm

**Files:**
- Create: `architecture/norm/layernorm.py`
- Create: `architecture/norm/tests/test_layernorm.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/norm/tests/test_layernorm.py
import torch
import pytest


def test_layernorm_matches_pytorch():
    """Our LayerNorm matches torch.nn.LayerNorm output."""
    from architecture.norm.layernorm import LayerNorm

    dim = 64
    ours = LayerNorm(dim)
    ref = torch.nn.LayerNorm(dim)

    # Copy weights so outputs are comparable
    ours.weight.data.copy_(ref.weight.data)
    ours.bias.data.copy_(ref.bias.data)

    x = torch.randn(2, 8, dim)
    torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-4)


def test_layernorm_zero_mean_unit_var():
    """LayerNorm output (with weight=1, bias=0) has ~zero mean and ~unit variance."""
    from architecture.norm.layernorm import LayerNorm

    norm = LayerNorm(64)
    norm.weight.data.fill_(1.0)
    norm.bias.data.fill_(0.0)
    x = torch.randn(4, 16, 64) * 5 + 3
    out = norm(x)
    assert out.mean(dim=-1).abs().max() < 1e-5
    assert (out.var(dim=-1, unbiased=False) - 1.0).abs().max() < 1e-4


def test_layernorm_gradient_flows():
    """Gradients flow through LayerNorm."""
    from architecture.norm.layernorm import LayerNorm

    norm = LayerNorm(64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = norm(x)
    out.sum().backward()
    assert x.grad is not None
    assert norm.weight.grad is not None
    assert norm.bias.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/norm/tests/test_layernorm.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement LayerNorm**

```python
# architecture/norm/layernorm.py
"""
Layer Normalization (Ba et al., 2016).

Normalizes activations across the feature dimension to have zero mean and unit
variance, then applies a learnable affine transform:

  LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias

Older transformer models (GPT-2, BERT) use LayerNorm. Modern LLMs mostly
switched to RMSNorm for simplicity, but LayerNorm remains foundational.
"""
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/norm/tests/test_layernorm.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/norm/layernorm.py architecture/norm/tests/test_layernorm.py
git commit -m "feat: add LayerNorm"
```

---

## Task 5: Token Embedding with Weight-Tied LM Head

**Files:**
- Create: `architecture/embedding/embedding.py`
- Create: `architecture/embedding/tests/test_embedding.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/embedding/tests/test_embedding.py
import torch
import pytest


def test_embedding_output_shape():
    """Embedding produces (batch, seq_len, dim) output."""
    from architecture.embedding.embedding import TokenEmbedding

    emb = TokenEmbedding(vocab_size=1000, dim=64)
    x = torch.randint(0, 1000, (2, 16))
    out = emb(x)
    assert out.shape == (2, 16, 64)


def test_lm_head_output_shape():
    """LM head produces (batch, seq_len, vocab_size) logits."""
    from architecture.embedding.embedding import TokenEmbedding

    emb = TokenEmbedding(vocab_size=1000, dim=64)
    hidden = torch.randn(2, 16, 64)
    logits = emb.lm_head(hidden)
    assert logits.shape == (2, 16, 1000)


def test_weight_tying():
    """LM head shares the same weight matrix as the embedding (transposed)."""
    from architecture.embedding.embedding import TokenEmbedding

    emb = TokenEmbedding(vocab_size=1000, dim=64)
    # The lm_head should use the same weight as the embedding
    x = torch.randint(0, 1000, (1, 4))
    embedded = emb(x)  # (1, 4, 64)
    logits = emb.lm_head(embedded)  # (1, 4, 1000)
    # Manual weight-tied projection: hidden @ embedding_weight.T
    expected = embedded @ emb.embedding.weight.T
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)


def test_embedding_gradient_flows():
    """Gradients flow through embedding and LM head."""
    from architecture.embedding.embedding import TokenEmbedding

    emb = TokenEmbedding(vocab_size=100, dim=32)
    x = torch.randint(0, 100, (2, 8))
    out = emb(x)
    logits = emb.lm_head(out)
    logits.sum().backward()
    assert emb.embedding.weight.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/embedding/tests/test_embedding.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement TokenEmbedding**

```python
# architecture/embedding/embedding.py
"""
Token embedding with weight-tied language model head.

The embedding layer maps token IDs to dense vectors. Weight tying (Press &
Wolf, 2017) reuses the embedding matrix as the output projection, reducing
parameters and often improving performance. Used in GPT-2, LLaMA, and most
modern LLMs.

  embed(token_id) = embedding_weight[token_id]
  lm_head(hidden) = hidden @ embedding_weight.T
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map token IDs to embeddings: (batch, seq) -> (batch, seq, dim)."""
        return self.embedding(token_ids)

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocab logits using tied weights.

        (batch, seq, dim) -> (batch, seq, vocab_size)
        """
        return F.linear(hidden, self.embedding.weight)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/embedding/tests/test_embedding.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/embedding/embedding.py architecture/embedding/tests/test_embedding.py
git commit -m "feat: add token embedding with weight-tied LM head"
```

---

## Task 6: Rotary Position Embeddings (RoPE)

**Files:**
- Create: `architecture/positional/rope.py`
- Create: `architecture/positional/tests/test_rope.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/positional/tests/test_rope.py
import torch
import pytest


def test_rope_output_shape():
    """RoPE preserves input shape for Q and K."""
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb

    freqs_cis = precompute_freqs_cis(dim=64, max_seq_len=128)
    q = torch.randn(2, 4, 16, 64)  # (batch, heads, seq, head_dim)
    k = torch.randn(2, 4, 16, 64)
    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis[:16])
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_rope_relative_position():
    """RoPE encodes relative positions: dot product depends only on relative distance.

    For positions i and j, the dot product q_i . k_j should depend only on (i - j),
    not on the absolute values of i and j.
    """
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb

    freqs_cis = precompute_freqs_cis(dim=64, max_seq_len=256)

    # Create identical q and k vectors
    vec = torch.randn(1, 1, 1, 64)
    q = vec.expand(1, 1, 256, 64).clone()
    k = vec.expand(1, 1, 256, 64).clone()

    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis[:256])

    # Dot product at positions (10, 15) should equal (100, 105) — same relative distance
    dot_a = (q_rot[0, 0, 10] * k_rot[0, 0, 15]).sum()
    dot_b = (q_rot[0, 0, 100] * k_rot[0, 0, 105]).sum()
    torch.testing.assert_close(dot_a, dot_b, atol=1e-4, rtol=1e-3)


def test_freqs_cis_shape():
    """Precomputed frequency tensor has correct shape."""
    from architecture.positional.rope import precompute_freqs_cis

    freqs = precompute_freqs_cis(dim=64, max_seq_len=128)
    assert freqs.shape == (128, 32)  # (seq_len, dim // 2)


def test_rope_no_nan():
    """RoPE output contains no NaN values."""
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb

    freqs_cis = precompute_freqs_cis(dim=128, max_seq_len=2048)
    q = torch.randn(1, 8, 2048, 128)
    k = torch.randn(1, 8, 2048, 128)
    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis)
    assert not torch.any(torch.isnan(q_rot))
    assert not torch.any(torch.isnan(k_rot))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/positional/tests/test_rope.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement RoPE**

```python
# architecture/positional/rope.py
"""
Rotary Position Embeddings (Su et al., 2021).

RoPE encodes position by rotating pairs of dimensions in Q and K vectors.
The key property: the dot product between rotated Q at position i and rotated K
at position j depends only on (i - j), giving relative position awareness.

For each pair of dimensions (2d, 2d+1) at position p:
  [q_2d, q_2d+1] -> [q_2d * cos(p*θ_d) - q_2d+1 * sin(p*θ_d),
                      q_2d * sin(p*θ_d) + q_2d+1 * cos(p*θ_d)]

where θ_d = 1 / (10000^(2d/dim)).

Implementation uses complex number multiplication for clarity:
  (a + bi) * (cos θ + i sin θ) = (a cos θ - b sin θ) + i(a sin θ + b cos θ)
"""
import torch


def precompute_freqs_cis(
    dim: int, max_seq_len: int, theta: float = 10000.0
) -> torch.Tensor:
    """Precompute complex rotation factors for RoPE.

    Returns: (max_seq_len, dim // 2) complex tensor.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    positions = torch.arange(max_seq_len)
    angles = torch.outer(positions, freqs)  # (seq_len, dim // 2)
    return torch.polar(torch.ones_like(angles), angles)  # e^(i * angle)


def apply_rotary_emb(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to Q and K tensors.

    Args:
        q: (batch, heads, seq_len, head_dim)
        k: (batch, heads, seq_len, head_dim)
        freqs_cis: (seq_len, head_dim // 2) complex tensor from precompute_freqs_cis

    Returns:
        Rotated (q, k) with same shapes.
    """

    def rotate(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        # Reshape to pairs of consecutive dims: (..., dim) -> (..., dim//2, 2)
        x_pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        # View as complex: real=x[2d], imag=x[2d+1]
        x_complex = torch.view_as_complex(x_pairs)
        # Broadcast freqs to match: (seq, dim//2) -> (1, 1, seq, dim//2)
        freqs = freqs.unsqueeze(0).unsqueeze(0)
        # Rotate by complex multiplication
        x_rotated = x_complex * freqs
        # Back to real pairs, then flatten
        x_out = torch.view_as_real(x_rotated).flatten(-2)
        return x_out.type_as(x)

    return rotate(q, freqs_cis), rotate(k, freqs_cis)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/positional/tests/test_rope.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/positional/rope.py architecture/positional/tests/test_rope.py
git commit -m "feat: add Rotary Position Embeddings (RoPE)"
```

---

## Task 7: ALiBi (Attention with Linear Biases)

**Files:**
- Create: `architecture/positional/alibi.py`
- Create: `architecture/positional/tests/test_alibi.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/positional/tests/test_alibi.py
import torch
import pytest


def test_alibi_bias_shape():
    """ALiBi produces bias of shape (n_heads, seq_len, seq_len)."""
    from architecture.positional.alibi import build_alibi_bias

    bias = build_alibi_bias(n_heads=8, seq_len=16)
    assert bias.shape == (8, 16, 16)


def test_alibi_bias_is_causal():
    """ALiBi bias is zero on the diagonal and negative below (more negative = farther)."""
    from architecture.positional.alibi import build_alibi_bias

    bias = build_alibi_bias(n_heads=4, seq_len=8)
    # Diagonal should be 0 (distance 0)
    for h in range(4):
        for i in range(8):
            assert bias[h, i, i].item() == 0.0
    # Future positions should be -inf (causal)
    for h in range(4):
        for i in range(8):
            for j in range(i + 1, 8):
                assert bias[h, i, j].item() == float("-inf")


def test_alibi_slopes_are_geometric():
    """ALiBi slopes form a geometric sequence across heads."""
    from architecture.positional.alibi import get_alibi_slopes

    slopes = get_alibi_slopes(n_heads=8)
    assert len(slopes) == 8
    # Each slope should be half the previous (geometric ratio = 0.5 for power-of-2 heads)
    for i in range(1, len(slopes)):
        ratio = slopes[i] / slopes[i - 1]
        assert abs(ratio - 0.5) < 1e-6


def test_alibi_bias_linearity():
    """Bias decreases linearly with distance for each head."""
    from architecture.positional.alibi import build_alibi_bias, get_alibi_slopes

    n_heads = 4
    seq_len = 16
    bias = build_alibi_bias(n_heads, seq_len)
    slopes = get_alibi_slopes(n_heads)

    for h in range(n_heads):
        # Check row 5: bias[h, 5, 3] should be -slopes[h] * 2
        expected = -slopes[h] * 2
        assert abs(bias[h, 5, 3].item() - expected) < 1e-6
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/positional/tests/test_alibi.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement ALiBi**

```python
# architecture/positional/alibi.py
"""
Attention with Linear Biases (Press et al., 2022).

Instead of adding positional embeddings to token representations, ALiBi adds a
static linear bias to attention scores. The bias is proportional to the distance
between query and key positions, with a different slope per head.

  attn_score[h, i, j] += -slope_h * |i - j|   (with causal mask: j > i → -inf)

Slopes form a geometric sequence: 2^(-8/n_heads), 2^(-16/n_heads), ...
This gives different heads different "attention spans" — some focus locally,
others attend more broadly.
"""
import math
import torch


def get_alibi_slopes(n_heads: int) -> list[float]:
    """Compute ALiBi slopes as a geometric sequence.

    For n_heads that is a power of 2: slopes = 2^(-8/n * i) for i in 1..n
    For non-power-of-2: use closest power of 2 and interpolate.
    """
    def _get_slopes_power_of_2(n: int) -> list[float]:
        ratio = 2 ** (-8.0 / n)
        return [ratio ** i for i in range(1, n + 1)]

    if math.log2(n_heads).is_integer():
        return _get_slopes_power_of_2(n_heads)

    # For non-power-of-2, use slopes from nearest power of 2 and interleave
    closest_power = 2 ** math.floor(math.log2(n_heads))
    base_slopes = _get_slopes_power_of_2(closest_power)
    extra_slopes = _get_slopes_power_of_2(2 * closest_power)
    extra_slopes = extra_slopes[0::2][: n_heads - closest_power]
    return base_slopes + extra_slopes


def build_alibi_bias(n_heads: int, seq_len: int) -> torch.Tensor:
    """Build ALiBi attention bias matrix.

    Returns: (n_heads, seq_len, seq_len) tensor of biases.
    """
    slopes = torch.tensor(get_alibi_slopes(n_heads))

    # Distance matrix: distance[i, j] = i - j (negative for past positions)
    positions = torch.arange(seq_len)
    distance = positions.unsqueeze(0) - positions.unsqueeze(1)  # (seq, seq)

    # Bias = -slope * distance (only for past/current positions)
    bias = -slopes.unsqueeze(1).unsqueeze(2) * distance.unsqueeze(0).abs().float()

    # Causal mask: future positions get -inf
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    bias[:, causal_mask] = float("-inf")

    return bias
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/positional/tests/test_alibi.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/positional/alibi.py architecture/positional/tests/test_alibi.py
git commit -m "feat: add ALiBi (Attention with Linear Biases)"
```

---

## Task 8: Learned Positional Embeddings

**Files:**
- Create: `architecture/positional/learned.py`
- Create: `architecture/positional/tests/test_learned.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/positional/tests/test_learned.py
import torch
import pytest


def test_learned_pe_output_shape():
    """Learned PE adds position info, output shape matches input."""
    from architecture.positional.learned import LearnedPositionalEmbedding

    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.randn(2, 16, 64)
    out = pe(x)
    assert out.shape == (2, 16, 64)


def test_learned_pe_adds_to_input():
    """Learned PE adds a position-dependent offset to the input."""
    from architecture.positional.learned import LearnedPositionalEmbedding

    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.zeros(1, 8, 64)
    out = pe(x)
    # With zero input, output is just the positional embeddings
    expected = pe.embedding.weight[:8].unsqueeze(0)
    torch.testing.assert_close(out, expected)


def test_learned_pe_different_positions():
    """Different positions get different embeddings."""
    from architecture.positional.learned import LearnedPositionalEmbedding

    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.zeros(1, 4, 64)
    out = pe(x)
    # Positions 0 and 1 should have different embeddings (with high probability)
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_learned_pe_gradient_flows():
    """Gradients flow through positional embedding."""
    from architecture.positional.learned import LearnedPositionalEmbedding

    pe = LearnedPositionalEmbedding(max_seq_len=128, dim=64)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = pe(x)
    out.sum().backward()
    assert x.grad is not None
    assert pe.embedding.weight.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/positional/tests/test_learned.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement LearnedPositionalEmbedding**

```python
# architecture/positional/learned.py
"""
Learned Positional Embeddings.

The simplest approach to positional encoding: learn a separate embedding vector
for each position. Used in GPT-2, BERT, and other early transformer models.

  output = token_embedding + position_embedding[0:seq_len]

Limitation: maximum sequence length is fixed at initialization.
Modern alternatives (RoPE, ALiBi) handle arbitrary lengths.
"""
import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add learned positional embeddings to input.

        Args:
            x: (batch, seq_len, dim) token embeddings.
        Returns:
            (batch, seq_len, dim) with position information added.
        """
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device)
        return x + self.embedding(positions)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/positional/tests/test_learned.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/positional/learned.py architecture/positional/tests/test_learned.py
git commit -m "feat: add learned positional embeddings"
```

---

## Task 9: SwiGLU Feed-Forward Network

**Files:**
- Create: `architecture/ffn/swiglu.py`
- Create: `architecture/ffn/tests/test_swiglu.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/ffn/tests/test_swiglu.py
import torch
import pytest


def test_swiglu_output_shape():
    """SwiGLU FFN preserves (batch, seq, dim) shape."""
    from architecture.ffn.swiglu import SwiGLU

    ffn = SwiGLU(dim=64, hidden_dim=172)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)


def test_swiglu_default_hidden_dim():
    """Default hidden_dim is 8/3 * dim, rounded to nearest multiple of 64."""
    from architecture.ffn.swiglu import SwiGLU

    ffn = SwiGLU(dim=768)
    # 8/3 * 768 = 2048, nearest multiple of 64 = 2048
    assert ffn.w_gate.out_features == 2048
    assert ffn.w_up.out_features == 2048
    assert ffn.w_down.in_features == 2048


def test_swiglu_computation():
    """SwiGLU computes: down(silu(gate(x)) * up(x))."""
    from architecture.ffn.swiglu import SwiGLU

    ffn = SwiGLU(dim=32, hidden_dim=64)
    x = torch.randn(1, 4, 32)

    # Manual computation
    gate = torch.nn.functional.silu(ffn.w_gate(x))
    up = ffn.w_up(x)
    expected = ffn.w_down(gate * up)

    torch.testing.assert_close(ffn(x), expected)


def test_swiglu_gradient_flows():
    """Gradients flow through all three projections."""
    from architecture.ffn.swiglu import SwiGLU

    ffn = SwiGLU(dim=64, hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = ffn(x)
    out.sum().backward()
    assert x.grad is not None
    assert ffn.w_gate.weight.grad is not None
    assert ffn.w_up.weight.grad is not None
    assert ffn.w_down.weight.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/ffn/tests/test_swiglu.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement SwiGLU**

```python
# architecture/ffn/swiglu.py
"""
SwiGLU Feed-Forward Network (Shazeer, 2020).

A gated FFN variant that uses SiLU (Swish) activation with a gating mechanism:

  SwiGLU(x) = W_down @ (SiLU(W_gate @ x) * (W_up @ x))

Three projections instead of the standard FFN's two. The gating mechanism
allows the network to learn which features to pass through. Used in LLaMA,
Mistral, PaLM, and most modern LLMs.

Hidden dim is typically 8/3 * model_dim (to match parameter count of a standard
2-projection FFN with 4x expansion), rounded to a multiple of 64 for efficiency.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            # 8/3 * dim, rounded to nearest multiple of 64
            hidden_dim = int(round(8 / 3 * dim / 64) * 64)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/ffn/tests/test_swiglu.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/ffn/swiglu.py architecture/ffn/tests/test_swiglu.py
git commit -m "feat: add SwiGLU feed-forward network"
```

---

## Task 10: GeGLU Feed-Forward Network

**Files:**
- Create: `architecture/ffn/geglu.py`
- Create: `architecture/ffn/tests/test_geglu.py`

- [ ] **Step 1: Write the failing tests**

```python
# architecture/ffn/tests/test_geglu.py
import torch
import pytest


def test_geglu_output_shape():
    """GeGLU FFN preserves (batch, seq, dim) shape."""
    from architecture.ffn.geglu import GeGLU

    ffn = GeGLU(dim=64, hidden_dim=172)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)


def test_geglu_uses_gelu():
    """GeGLU computes: down(gelu(gate(x)) * up(x))."""
    from architecture.ffn.geglu import GeGLU

    ffn = GeGLU(dim=32, hidden_dim=64)
    x = torch.randn(1, 4, 32)

    gate = torch.nn.functional.gelu(ffn.w_gate(x))
    up = ffn.w_up(x)
    expected = ffn.w_down(gate * up)

    torch.testing.assert_close(ffn(x), expected)


def test_geglu_gradient_flows():
    """Gradients flow through GeGLU."""
    from architecture.ffn.geglu import GeGLU

    ffn = GeGLU(dim=64, hidden_dim=128)
    x = torch.randn(2, 8, 64, requires_grad=True)
    out = ffn(x)
    out.sum().backward()
    assert x.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest architecture/ffn/tests/test_geglu.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement GeGLU**

```python
# architecture/ffn/geglu.py
"""
GeGLU Feed-Forward Network (Shazeer, 2020).

Same gated structure as SwiGLU but uses GELU activation instead of SiLU:

  GeGLU(x) = W_down @ (GELU(W_gate @ x) * (W_up @ x))

Some models (e.g., Gemma) prefer GeGLU over SwiGLU. The difference is minor —
SiLU is smooth everywhere while GELU has a slight non-monotonicity near 0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(round(8 / 3 * dim / 64) * 64)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.gelu(self.w_gate(x)) * self.w_up(x))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest architecture/ffn/tests/test_geglu.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add architecture/ffn/geglu.py architecture/ffn/tests/test_geglu.py
git commit -m "feat: add GeGLU feed-forward network"
```
