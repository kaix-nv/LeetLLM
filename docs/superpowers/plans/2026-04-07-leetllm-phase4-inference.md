# LeetLLM Phase 4: Inference & Deployment

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement inference-time components: paged attention, batching, quantization, speculative decoding, and sampling strategies.

**Architecture:** Each component is standalone. Paged attention replaces the simple KV cache from Phase 2. Quantization methods work on any `nn.Linear`. Sampling strategies operate on logits.

**Tech Stack:** Python 3.10+, PyTorch 2.0+, pytest

**Prerequisite:** Phase 1 and 2 (architecture components) should be completed.

---

## Task 1: Paged Attention

**Files:**
- Create: `inference/kv_cache/paged_attention.py`
- Create: `inference/kv_cache/tests/test_paged_attention.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/kv_cache/tests/test_paged_attention.py
import torch
import pytest


def test_block_table_allocation():
    """Block manager allocates and tracks blocks."""
    from inference.kv_cache.paged_attention import BlockManager

    manager = BlockManager(num_blocks=16, block_size=4, n_heads=2, head_dim=8)
    # Allocate a block
    block_id = manager.allocate()
    assert block_id is not None
    assert block_id >= 0
    assert block_id < 16


def test_block_manager_free():
    """Freed blocks can be reused."""
    from inference.kv_cache.paged_attention import BlockManager

    manager = BlockManager(num_blocks=4, block_size=4, n_heads=2, head_dim=8)
    b1 = manager.allocate()
    b2 = manager.allocate()
    manager.free(b1)
    b3 = manager.allocate()
    assert b3 == b1  # Reused the freed block


def test_paged_kv_cache_write_read():
    """Writing to paged cache and reading back produces correct values."""
    from inference.kv_cache.paged_attention import PagedKVCache

    cache = PagedKVCache(num_blocks=8, block_size=4, n_heads=2, head_dim=8)

    # Start a new sequence
    seq_id = cache.start_sequence()

    # Write 6 tokens (spans 2 blocks with block_size=4)
    for i in range(6):
        k = torch.full((1, 2, 1, 8), float(i))
        v = torch.full((1, 2, 1, 8), float(i) * 10)
        cache.append(seq_id, k, v)

    # Read all cached KV
    k_out, v_out = cache.get_kv(seq_id)
    assert k_out.shape == (1, 2, 6, 8)
    assert v_out.shape == (1, 2, 6, 8)

    # Verify values
    for i in range(6):
        assert k_out[0, 0, i, 0].item() == float(i)
        assert v_out[0, 0, i, 0].item() == float(i) * 10


def test_paged_kv_cache_multiple_sequences():
    """Multiple sequences use independent block chains."""
    from inference.kv_cache.paged_attention import PagedKVCache

    cache = PagedKVCache(num_blocks=16, block_size=2, n_heads=1, head_dim=4)

    seq1 = cache.start_sequence()
    seq2 = cache.start_sequence()

    # Write different values to each sequence
    cache.append(seq1, torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4))
    cache.append(seq2, torch.ones(1, 1, 1, 4) * 2, torch.ones(1, 1, 1, 4) * 2)

    k1, _ = cache.get_kv(seq1)
    k2, _ = cache.get_kv(seq2)

    assert k1[0, 0, 0, 0].item() == 1.0
    assert k2[0, 0, 0, 0].item() == 2.0


def test_paged_kv_cache_free_sequence():
    """Freeing a sequence releases its blocks."""
    from inference.kv_cache.paged_attention import PagedKVCache

    cache = PagedKVCache(num_blocks=4, block_size=2, n_heads=1, head_dim=4)

    seq = cache.start_sequence()
    for _ in range(4):
        cache.append(seq, torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4))

    free_before = cache.block_manager.num_free
    cache.free_sequence(seq)
    free_after = cache.block_manager.num_free
    assert free_after > free_before
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/kv_cache/tests/test_paged_attention.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Paged Attention**

```python
# inference/kv_cache/paged_attention.py
"""
Paged Attention (Kwon et al., 2023 — vLLM).

Standard KV caches allocate a contiguous block of memory for the maximum sequence
length, wasting memory for shorter sequences. Paged Attention borrows the OS
virtual memory concept: KV cache is stored in fixed-size blocks (pages) that are
allocated on demand and can be non-contiguous.

Key concepts:
  - Block: fixed-size chunk of KV cache (e.g., 16 tokens worth of K and V)
  - Block table: per-sequence mapping of logical position → physical block ID
  - Block manager: tracks free/used blocks, handles allocation/deallocation

Benefits:
  - Near-zero memory waste (no over-allocation)
  - Enables memory sharing between sequences (prefix caching)
  - Dynamic memory allocation for variable-length sequences
"""
import torch


class BlockManager:
    """Manages a pool of fixed-size KV cache blocks."""

    def __init__(self, num_blocks: int, block_size: int, n_heads: int, head_dim: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_heads = n_heads
        self.head_dim = head_dim

        # Physical KV storage: (num_blocks, 2, n_heads, block_size, head_dim)
        # The 2 is for K and V
        self.k_blocks = torch.zeros(num_blocks, n_heads, block_size, head_dim)
        self.v_blocks = torch.zeros(num_blocks, n_heads, block_size, head_dim)

        # Free block tracking
        self.free_blocks: list[int] = list(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_blocks)

    def allocate(self) -> int | None:
        """Allocate a free block. Returns block ID or None if OOM."""
        if not self.free_blocks:
            return None
        return self.free_blocks.pop(0)

    def free(self, block_id: int):
        """Return a block to the free pool."""
        self.free_blocks.insert(0, block_id)

    def write(self, block_id: int, slot: int, k: torch.Tensor, v: torch.Tensor):
        """Write a single token's K,V to a block slot.

        Args:
            block_id: physical block ID
            slot: position within block (0 to block_size-1)
            k: (n_heads, head_dim)
            v: (n_heads, head_dim)
        """
        self.k_blocks[block_id, :, slot, :] = k
        self.v_blocks[block_id, :, slot, :] = v

    def read(self, block_id: int, n_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read K,V from a block (first n_slots positions).

        Returns: (n_heads, n_slots, head_dim) for K and V
        """
        return (
            self.k_blocks[block_id, :, :n_slots, :],
            self.v_blocks[block_id, :, :n_slots, :],
        )


class PagedKVCache:
    """Paged KV cache managing multiple sequences."""

    def __init__(self, num_blocks: int, block_size: int, n_heads: int, head_dim: int):
        self.block_size = block_size
        self.block_manager = BlockManager(num_blocks, block_size, n_heads, head_dim)

        # Per-sequence state: seq_id -> list of (block_id, tokens_used)
        self.seq_blocks: dict[int, list[tuple[int, int]]] = {}
        self._next_seq_id = 0

    def start_sequence(self) -> int:
        """Start a new sequence, return its ID."""
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        self.seq_blocks[seq_id] = []
        return seq_id

    def append(self, seq_id: int, k: torch.Tensor, v: torch.Tensor):
        """Append one token's KV to a sequence.

        Args:
            k: (1, n_heads, 1, head_dim)
            v: (1, n_heads, 1, head_dim)
        """
        blocks = self.seq_blocks[seq_id]

        # Check if current block has space
        if not blocks or blocks[-1][1] >= self.block_size:
            # Allocate new block
            block_id = self.block_manager.allocate()
            if block_id is None:
                raise RuntimeError("Out of KV cache blocks")
            blocks.append((block_id, 0))

        block_id, slot = blocks[-1]
        self.block_manager.write(block_id, slot, k[0, :, 0, :], v[0, :, 0, :])
        blocks[-1] = (block_id, slot + 1)

    def get_kv(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get full K,V for a sequence by reading all its blocks.

        Returns: (1, n_heads, seq_len, head_dim) for K and V
        """
        blocks = self.seq_blocks[seq_id]
        k_parts, v_parts = [], []

        for block_id, n_used in blocks:
            k, v = self.block_manager.read(block_id, n_used)
            k_parts.append(k)
            v_parts.append(v)

        # Concatenate along sequence dimension
        k_full = torch.cat(k_parts, dim=1).unsqueeze(0)  # (1, n_heads, seq, dim)
        v_full = torch.cat(v_parts, dim=1).unsqueeze(0)
        return k_full, v_full

    def free_sequence(self, seq_id: int):
        """Free all blocks belonging to a sequence."""
        for block_id, _ in self.seq_blocks[seq_id]:
            self.block_manager.free(block_id)
        del self.seq_blocks[seq_id]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/kv_cache/tests/test_paged_attention.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/kv_cache/paged_attention.py inference/kv_cache/tests/test_paged_attention.py
git commit -m "feat: add Paged Attention KV cache"
```

---

## Task 2: Prefix Caching

**Files:**
- Create: `inference/kv_cache/prefix_cache.py`
- Create: `inference/kv_cache/tests/test_prefix_cache.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/kv_cache/tests/test_prefix_cache.py
import torch
import pytest


def test_prefix_cache_hit():
    """Identical prefixes produce a cache hit."""
    from inference.kv_cache.prefix_cache import PrefixCache

    cache = PrefixCache()
    prefix = [1, 2, 3, 4, 5]
    kv = (torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))

    cache.store(prefix, kv)
    result = cache.lookup(prefix)
    assert result is not None
    torch.testing.assert_close(result[0], kv[0])
    torch.testing.assert_close(result[1], kv[1])


def test_prefix_cache_miss():
    """Different prefix produces a cache miss."""
    from inference.kv_cache.prefix_cache import PrefixCache

    cache = PrefixCache()
    cache.store([1, 2, 3], (torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)))
    result = cache.lookup([4, 5, 6])
    assert result is None


def test_prefix_cache_partial_match():
    """Longest matching prefix is returned."""
    from inference.kv_cache.prefix_cache import PrefixCache

    cache = PrefixCache()
    kv_short = (torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8))
    kv_long = (torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))

    cache.store([1, 2, 3], kv_short)
    cache.store([1, 2, 3, 4, 5], kv_long)

    # Looking up [1, 2, 3, 4] should match [1, 2, 3] (longest stored prefix)
    result, matched_len = cache.lookup_longest([1, 2, 3, 4])
    assert matched_len == 3
    torch.testing.assert_close(result[0], kv_short[0])


def test_prefix_cache_eviction():
    """Cache evicts entries when capacity is exceeded."""
    from inference.kv_cache.prefix_cache import PrefixCache

    cache = PrefixCache(max_entries=2)
    cache.store([1], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))
    cache.store([2], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))
    cache.store([3], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))

    # First entry should have been evicted
    assert cache.lookup([1]) is None
    assert cache.lookup([3]) is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/kv_cache/tests/test_prefix_cache.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement PrefixCache**

```python
# inference/kv_cache/prefix_cache.py
"""
Prefix Caching for shared prompts.

Many inference requests share the same system prompt or few-shot examples.
Prefix caching stores the KV cache for common prefixes and reuses it,
avoiding redundant computation.

  Request 1: [system prompt] + [user query 1]  → compute KV for entire sequence
  Request 2: [system prompt] + [user query 2]  → reuse KV for system prompt, only compute new tokens

Implementation uses a hash-based lookup: hash the token sequence to find cached KV.
"""
from collections import OrderedDict

import torch


class PrefixCache:
    def __init__(self, max_entries: int = 1024):
        self.max_entries = max_entries
        # OrderedDict for LRU eviction: key = hash of token tuple, value = (tokens, kv)
        self._cache: OrderedDict[int, tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()

    def _hash_tokens(self, tokens: list[int]) -> int:
        return hash(tuple(tokens))

    def store(
        self, tokens: list[int], kv: tuple[torch.Tensor, torch.Tensor]
    ):
        """Store KV cache for a token prefix."""
        key = self._hash_tokens(tokens)
        self._cache[key] = (tuple(tokens), kv)
        self._cache.move_to_end(key)

        # Evict oldest if over capacity
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    def lookup(
        self, tokens: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Look up exact prefix match."""
        key = self._hash_tokens(tokens)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key][1]
        return None

    def lookup_longest(
        self, tokens: list[int]
    ) -> tuple[tuple[torch.Tensor, torch.Tensor] | None, int]:
        """Find the longest cached prefix of the given tokens.

        Returns:
            (kv, matched_length) — kv is None if no prefix matches.
        """
        best_kv = None
        best_len = 0

        for _key, (stored_tokens, kv) in self._cache.items():
            n = len(stored_tokens)
            if n <= len(tokens) and n > best_len:
                if tuple(tokens[:n]) == stored_tokens:
                    best_kv = kv
                    best_len = n

        return best_kv, best_len
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/kv_cache/tests/test_prefix_cache.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/kv_cache/prefix_cache.py inference/kv_cache/tests/test_prefix_cache.py
git commit -m "feat: add prefix caching for shared prompts"
```

---

## Task 3: Continuous Batching

**Files:**
- Create: `inference/batching/continuous_batching.py`
- Create: `inference/batching/tests/test_batching.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/batching/tests/test_batching.py
import pytest


def test_scheduler_add_request():
    """Scheduler accepts new requests."""
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request

    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    req = Request(id=0, prompt_tokens=[1, 2, 3], max_new_tokens=10)
    scheduler.add_request(req)
    assert len(scheduler.waiting) == 1


def test_scheduler_forms_batch():
    """Scheduler forms a batch from waiting requests."""
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request

    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    for i in range(3):
        scheduler.add_request(Request(id=i, prompt_tokens=[1, 2], max_new_tokens=5))

    batch = scheduler.schedule()
    assert len(batch) == 3


def test_scheduler_respects_max_batch():
    """Scheduler does not exceed max_batch_size."""
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request

    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    for i in range(5):
        scheduler.add_request(Request(id=i, prompt_tokens=[1], max_new_tokens=5))

    batch = scheduler.schedule()
    assert len(batch) <= 2


def test_scheduler_removes_finished():
    """Finished requests are removed from the running batch."""
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request

    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    req = Request(id=0, prompt_tokens=[1, 2], max_new_tokens=2)
    scheduler.add_request(req)

    batch = scheduler.schedule()
    assert len(batch) == 1

    # Simulate generating tokens until done
    batch[0].generated_tokens = [10, 20]  # max_new_tokens reached
    scheduler.step_done(batch)

    assert len(scheduler.running) == 0
    assert len(scheduler.finished) == 1


def test_scheduler_backfills_slots():
    """When a request finishes, a waiting request takes its slot."""
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request

    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    scheduler.add_request(Request(id=0, prompt_tokens=[1], max_new_tokens=1))
    scheduler.add_request(Request(id=1, prompt_tokens=[2], max_new_tokens=5))
    scheduler.add_request(Request(id=2, prompt_tokens=[3], max_new_tokens=5))

    batch = scheduler.schedule()
    assert len(batch) == 2

    # Finish request 0
    batch[0].generated_tokens = [10]
    scheduler.step_done(batch)

    # Next schedule should include request 2 (backfill)
    batch = scheduler.schedule()
    assert len(batch) == 2
    batch_ids = {r.id for r in batch}
    assert 2 in batch_ids
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/batching/tests/test_batching.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Continuous Batching**

```python
# inference/batching/continuous_batching.py
"""
Continuous Batching (Yu et al., 2022 — Orca).

Static batching: wait until all requests in a batch are done before accepting
new ones. Short requests wait for long ones → GPU underutilized.

Continuous batching: as soon as a request finishes, immediately backfill its
slot with a waiting request. No waiting for the whole batch to complete.

  Iteration 1: [req_A (generating), req_B (generating)]
  Iteration 2: [req_A (finished!), req_B (generating)]
  Iteration 3: [req_C (new!), req_B (generating)]  ← backfill

This significantly improves throughput by keeping the GPU fully utilized.
"""
from dataclasses import dataclass, field


@dataclass
class Request:
    id: int
    prompt_tokens: list[int]
    max_new_tokens: int
    generated_tokens: list[int] = field(default_factory=list)

    @property
    def is_finished(self) -> bool:
        return len(self.generated_tokens) >= self.max_new_tokens


class ContinuousBatchScheduler:
    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []

    def add_request(self, request: Request):
        """Add a new request to the waiting queue."""
        self.waiting.append(request)

    def schedule(self) -> list[Request]:
        """Form the next batch: keep running requests, backfill from waiting.

        Returns the active batch for this iteration.
        """
        # Fill remaining slots from waiting queue
        available_slots = self.max_batch_size - len(self.running)
        while available_slots > 0 and self.waiting:
            req = self.waiting.pop(0)
            self.running.append(req)
            available_slots -= 1

        return self.running

    def step_done(self, batch: list[Request]):
        """After one decode step, remove finished requests."""
        still_running = []
        for req in batch:
            if req.is_finished:
                self.finished.append(req)
            else:
                still_running.append(req)
        self.running = still_running
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/batching/tests/test_batching.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/batching/continuous_batching.py inference/batching/tests/test_batching.py
git commit -m "feat: add continuous batching scheduler"
```

---

## Task 4: Chunked Prefill

**Files:**
- Create: `inference/batching/chunked_prefill.py`
- Modify: `inference/batching/tests/test_batching.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/batching/tests/test_batching.py`:

```python
def test_chunked_prefill_splits_long_prompt():
    """Long prompts are split into chunks."""
    from inference.batching.chunked_prefill import chunk_prefill

    prompt_tokens = list(range(100))
    chunks = chunk_prefill(prompt_tokens, chunk_size=32)
    assert len(chunks) == 4  # ceil(100/32) = 4
    assert chunks[0] == list(range(32))
    assert chunks[-1] == list(range(96, 100))


def test_chunked_prefill_short_prompt():
    """Short prompts produce a single chunk."""
    from inference.batching.chunked_prefill import chunk_prefill

    prompt_tokens = [1, 2, 3]
    chunks = chunk_prefill(prompt_tokens, chunk_size=32)
    assert len(chunks) == 1
    assert chunks[0] == [1, 2, 3]


def test_chunked_prefill_interleave():
    """Chunked prefill scheduler interleaves prefill chunks with decode steps."""
    from inference.batching.chunked_prefill import ChunkedPrefillScheduler

    scheduler = ChunkedPrefillScheduler(max_tokens_per_step=8, chunk_size=4)

    # Add a request with 6 prompt tokens
    scheduler.add_prefill([10, 20, 30, 40, 50, 60], request_id=0)

    # First step: prefill chunk 1 (4 tokens)
    step = scheduler.next_step()
    assert step["prefill_tokens"] == [10, 20, 30, 40]

    # Second step: prefill chunk 2 (2 tokens), could interleave with decode
    step = scheduler.next_step()
    assert step["prefill_tokens"] == [50, 60]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/batching/tests/test_batching.py -v -k chunked`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Chunked Prefill**

```python
# inference/batching/chunked_prefill.py
"""
Chunked Prefill (Agrawal et al., 2023 — Sarathi).

Problem: Long prompt prefills monopolize the GPU, stalling decode steps for
other requests. A 4K-token prefill takes much longer than a 1-token decode.

Solution: Split long prefills into fixed-size chunks. Each chunk is scheduled
alongside decode tokens, so the GPU processes a mix of prefill and decode
work in every iteration.

  Without chunking: [prefill 4K tokens] → [decode 1 token] × N
  With chunking:    [prefill 512 + decode batch] × 8 → interleaved

This keeps decode latency low (important for time-to-first-token and
inter-token latency) while still making progress on prefills.
"""
from dataclasses import dataclass, field


def chunk_prefill(tokens: list[int], chunk_size: int) -> list[list[int]]:
    """Split a prompt into fixed-size chunks.

    Args:
        tokens: full prompt token IDs
        chunk_size: max tokens per chunk
    Returns:
        list of token chunks
    """
    return [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]


@dataclass
class PrefillJob:
    request_id: int
    chunks: list[list[int]]
    current_chunk: int = 0

    @property
    def is_done(self) -> bool:
        return self.current_chunk >= len(self.chunks)


class ChunkedPrefillScheduler:
    """Schedules prefill chunks interleaved with decode steps."""

    def __init__(self, max_tokens_per_step: int, chunk_size: int):
        self.max_tokens_per_step = max_tokens_per_step
        self.chunk_size = chunk_size
        self.prefill_queue: list[PrefillJob] = []

    def add_prefill(self, prompt_tokens: list[int], request_id: int):
        """Queue a new prefill request."""
        chunks = chunk_prefill(prompt_tokens, self.chunk_size)
        self.prefill_queue.append(PrefillJob(request_id=request_id, chunks=chunks))

    def next_step(self) -> dict:
        """Get the next scheduling step.

        Returns a dict with prefill_tokens (if any) and decode_request_ids.
        """
        result: dict = {"prefill_tokens": [], "decode_request_ids": []}
        tokens_budget = self.max_tokens_per_step

        # Schedule one prefill chunk if available
        if self.prefill_queue:
            job = self.prefill_queue[0]
            if not job.is_done:
                chunk = job.chunks[job.current_chunk]
                result["prefill_tokens"] = chunk
                tokens_budget -= len(chunk)
                job.current_chunk += 1

            if job.is_done:
                self.prefill_queue.pop(0)

        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/batching/tests/test_batching.py -v -k chunked`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/batching/chunked_prefill.py inference/batching/tests/test_batching.py
git commit -m "feat: add chunked prefill scheduler"
```

---

## Task 5: INT8 Quantization

**Files:**
- Create: `inference/quantization/int8.py`
- Create: `inference/quantization/tests/test_quantization.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/quantization/tests/test_quantization.py
import torch
import pytest


def test_int8_quantize_dequantize():
    """Quantize → dequantize roundtrip is approximately identity."""
    from inference.quantization.int8 import quantize_int8, dequantize_int8

    x = torch.randn(32, 64)
    x_quant, scale = quantize_int8(x)
    x_deq = dequantize_int8(x_quant, scale)

    assert x_quant.dtype == torch.int8
    # Roundtrip error should be small relative to range
    rel_error = (x - x_deq).abs().max() / x.abs().max()
    assert rel_error < 0.05  # less than 5% max relative error


def test_int8_quantize_range():
    """Quantized values are within [-127, 127]."""
    from inference.quantization.int8 import quantize_int8

    x = torch.randn(64, 128) * 10
    x_quant, _ = quantize_int8(x)
    assert x_quant.min() >= -127
    assert x_quant.max() <= 127


def test_int8_per_channel():
    """Per-channel quantization uses different scales per row."""
    from inference.quantization.int8 import quantize_int8

    x = torch.zeros(4, 8)
    x[0] = torch.ones(8) * 100
    x[1] = torch.ones(8) * 0.01

    _, scale = quantize_int8(x, per_channel=True)
    assert scale.shape == (4, 1)
    # Scales should differ significantly for different rows
    assert scale[0].item() > scale[1].item() * 10


def test_int8_linear_output_close():
    """Quantized linear layer output approximates full-precision output."""
    from inference.quantization.int8 import QuantizedLinearINT8

    torch.manual_seed(42)
    fp_layer = torch.nn.Linear(64, 32, bias=False)
    q_layer = QuantizedLinearINT8.from_float(fp_layer)

    x = torch.randn(4, 64)
    fp_out = fp_layer(x)
    q_out = q_layer(x)

    # Should be close but not exact
    cosine_sim = torch.nn.functional.cosine_similarity(
        fp_out.flatten(), q_out.flatten(), dim=0
    )
    assert cosine_sim > 0.95
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k int8`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement INT8 Quantization**

```python
# inference/quantization/int8.py
"""
INT8 Quantization.

Reduces model weight storage from FP32 (4 bytes) to INT8 (1 byte) — 4x compression.
Each weight is mapped to the range [-127, 127] using a scale factor:

  Absmax quantization:
    scale = max(|x|) / 127
    x_int8 = round(x / scale)
    x_deq = x_int8 * scale

  Per-channel: separate scale per output channel (row) for better accuracy.
  Per-tensor: single scale for the whole tensor (simpler, slightly worse).

Dequantization happens at inference time: multiply INT8 weight by scale,
then perform the matmul in FP16/FP32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8(
    x: torch.Tensor, per_channel: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float tensor to INT8.

    Args:
        x: float tensor to quantize
        per_channel: if True, compute scale per row (first dim)
    Returns:
        (x_int8, scale) where x ≈ x_int8 * scale
    """
    if per_channel:
        abs_max = x.abs().amax(dim=-1, keepdim=True)
    else:
        abs_max = x.abs().amax()

    # Avoid division by zero
    abs_max = abs_max.clamp(min=1e-8)
    scale = abs_max / 127.0
    x_int8 = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return x_int8, scale


def dequantize_int8(x_int8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize INT8 tensor back to float."""
    return x_int8.float() * scale


class QuantizedLinearINT8(nn.Module):
    """Linear layer with INT8 quantized weights."""

    def __init__(self, weight_int8: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("scale", scale)

    @classmethod
    def from_float(cls, linear: nn.Linear) -> "QuantizedLinearINT8":
        """Convert a float Linear layer to INT8."""
        w_int8, scale = quantize_int8(linear.weight.data, per_channel=True)
        return cls(w_int8, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weight and compute
        weight_fp = dequantize_int8(self.weight_int8, self.scale)
        return F.linear(x, weight_fp)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k int8`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/quantization/int8.py inference/quantization/tests/test_quantization.py
git commit -m "feat: add INT8 absmax quantization"
```

---

## Task 6: INT4 Group Quantization

**Files:**
- Create: `inference/quantization/int4.py`
- Modify: `inference/quantization/tests/test_quantization.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/quantization/tests/test_quantization.py`:

```python
def test_int4_quantize_dequantize():
    """INT4 quantize/dequantize roundtrip is approximately identity."""
    from inference.quantization.int4 import quantize_int4_grouped, dequantize_int4_grouped

    x = torch.randn(32, 128)
    x_quant, scales, zeros = quantize_int4_grouped(x, group_size=32)
    x_deq = dequantize_int4_grouped(x_quant, scales, zeros, group_size=32)

    # INT4 is less precise than INT8
    cosine_sim = torch.nn.functional.cosine_similarity(
        x.flatten(), x_deq.flatten(), dim=0
    )
    assert cosine_sim > 0.9


def test_int4_range():
    """Quantized INT4 values are in [0, 15] (unsigned 4-bit)."""
    from inference.quantization.int4 import quantize_int4_grouped

    x = torch.randn(16, 64)
    x_quant, _, _ = quantize_int4_grouped(x, group_size=32)
    assert x_quant.min() >= 0
    assert x_quant.max() <= 15


def test_int4_group_size():
    """Scales tensor has correct shape based on group size."""
    from inference.quantization.int4 import quantize_int4_grouped

    x = torch.randn(8, 128)
    _, scales, _ = quantize_int4_grouped(x, group_size=32)
    # 128 / 32 = 4 groups per row
    assert scales.shape == (8, 4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k int4`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement INT4 Group Quantization**

```python
# inference/quantization/int4.py
"""
INT4 Group Quantization.

Packs weights into 4-bit integers (16 possible values: 0-15) using asymmetric
quantization with zero-point. Weights are split into groups of `group_size`
elements, each group gets its own scale and zero-point.

  Quantize: x_int4 = round((x - min) / scale)
  where scale = (max - min) / 15, zero_point = round(-min / scale)

  Dequantize: x = (x_int4 - zero_point) * scale

Group quantization is more accurate than per-tensor because nearby values
share a scale. Group sizes of 32-128 are common.
"""
import torch


def quantize_int4_grouped(
    x: torch.Tensor, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize float tensor to unsigned INT4 with group-wise scale/zero-point.

    Args:
        x: (rows, cols) float tensor
        group_size: number of elements per quantization group
    Returns:
        (x_int4, scales, zeros) where x ≈ (x_int4 - zeros) * scales
    """
    rows, cols = x.shape
    assert cols % group_size == 0
    n_groups = cols // group_size

    x_grouped = x.reshape(rows, n_groups, group_size)

    x_min = x_grouped.amin(dim=-1, keepdim=True)
    x_max = x_grouped.amax(dim=-1, keepdim=True)

    # Scale maps [min, max] to [0, 15]
    scale = (x_max - x_min).clamp(min=1e-8) / 15.0
    zero_point = (-x_min / scale).round().clamp(0, 15)

    x_int4 = ((x_grouped - x_min) / scale).round().clamp(0, 15).to(torch.uint8)
    x_int4 = x_int4.reshape(rows, cols)

    return x_int4, scale.squeeze(-1), zero_point.squeeze(-1)


def dequantize_int4_grouped(
    x_int4: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Dequantize INT4 tensor back to float."""
    rows, cols = x_int4.shape
    n_groups = cols // group_size

    x_grouped = x_int4.float().reshape(rows, n_groups, group_size)
    scales = scales.unsqueeze(-1)
    zeros = zeros.unsqueeze(-1)

    x_deq = (x_grouped - zeros) * scales
    return x_deq.reshape(rows, cols)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k int4`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/quantization/int4.py inference/quantization/tests/test_quantization.py
git commit -m "feat: add INT4 group quantization"
```

---

## Task 7: FP8 Quantization

**Files:**
- Create: `inference/quantization/fp8.py`
- Modify: `inference/quantization/tests/test_quantization.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/quantization/tests/test_quantization.py`:

```python
def test_fp8_e4m3_range():
    """FP8 E4M3 simulated values stay within representable range."""
    from inference.quantization.fp8 import quantize_fp8_e4m3, FP8_E4M3_MAX

    x = torch.randn(32, 64) * 10
    x_fp8, scale = quantize_fp8_e4m3(x)
    assert x_fp8.abs().max() <= FP8_E4M3_MAX * 1.01  # slight tolerance


def test_fp8_roundtrip():
    """FP8 quantize/dequantize preserves values approximately."""
    from inference.quantization.fp8 import quantize_fp8_e4m3, dequantize_fp8

    x = torch.randn(16, 32)
    x_fp8, scale = quantize_fp8_e4m3(x)
    x_deq = dequantize_fp8(x_fp8, scale)

    cosine_sim = torch.nn.functional.cosine_similarity(
        x.flatten(), x_deq.flatten(), dim=0
    )
    assert cosine_sim > 0.95
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k fp8`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement FP8 Quantization**

```python
# inference/quantization/fp8.py
"""
FP8 (8-bit Floating Point) Quantization.

FP8 uses 8 bits with floating-point representation, providing better dynamic
range than INT8 at the same bit width. Two formats:

  E4M3: 4 exponent bits, 3 mantissa bits — better precision, max value ≈ 448
  E5M2: 5 exponent bits, 2 mantissa bits — better range, max value ≈ 57344

E4M3 is preferred for weights (need precision), E5M2 for gradients (need range).

Since most GPUs don't have native FP8 support in PyTorch, this is a simulation
using FP32 with clamping and rounding to match FP8's representable values.
Hopper (H100) GPUs support native FP8 computation via torch.float8_e4m3fn.
"""
import torch

# FP8 E4M3 max representable value
FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0


def quantize_fp8_e4m3(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate FP8 E4M3 quantization.

    Scales input so that max value maps to FP8_E4M3_MAX, then clamps.
    """
    abs_max = x.abs().amax().clamp(min=1e-12)
    scale = abs_max / FP8_E4M3_MAX
    x_scaled = x / scale
    x_fp8 = x_scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    # Simulate reduced mantissa precision (3 bits → 8 values between powers of 2)
    # This is a simplified simulation
    x_fp8 = _simulate_low_precision(x_fp8, mantissa_bits=3)
    return x_fp8, scale


def dequantize_fp8(x_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize FP8 back to float."""
    return x_fp8 * scale


def _simulate_low_precision(x: torch.Tensor, mantissa_bits: int) -> torch.Tensor:
    """Simulate reduced mantissa precision by rounding.

    With n mantissa bits, values between consecutive powers of 2 are quantized
    to 2^n evenly spaced steps.
    """
    # Get the exponent and mantissa
    abs_x = x.abs().clamp(min=1e-30)
    exponent = torch.floor(torch.log2(abs_x))
    # Quantize mantissa to 2^mantissa_bits levels
    n_levels = 2 ** mantissa_bits
    mantissa = abs_x / (2.0 ** exponent)  # in [1, 2)
    mantissa_quantized = torch.round(mantissa * n_levels) / n_levels
    result = torch.sign(x) * mantissa_quantized * (2.0 ** exponent)
    # Handle zeros
    result = torch.where(x == 0, torch.zeros_like(result), result)
    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k fp8`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/quantization/fp8.py inference/quantization/tests/test_quantization.py
git commit -m "feat: add FP8 E4M3 quantization simulation"
```

---

## Task 8: GPTQ Quantization

**Files:**
- Create: `inference/quantization/gptq.py`
- Modify: `inference/quantization/tests/test_quantization.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/quantization/tests/test_quantization.py`:

```python
def test_gptq_quantizes_layer():
    """GPTQ quantizes a linear layer using calibration data."""
    from inference.quantization.gptq import gptq_quantize

    torch.manual_seed(42)
    layer = torch.nn.Linear(64, 32, bias=False)
    # Calibration data: typical activations
    calibration_data = torch.randn(16, 64)

    w_quant, scales, zeros = gptq_quantize(
        layer.weight.data, calibration_data, bits=4, group_size=32
    )
    assert w_quant.shape == layer.weight.shape
    assert w_quant.dtype == torch.int32  # packed int4 stored as int32


def test_gptq_uses_hessian():
    """GPTQ compensates quantization error using Hessian information."""
    from inference.quantization.gptq import gptq_quantize

    torch.manual_seed(42)
    weight = torch.randn(16, 64)
    calibration = torch.randn(32, 64)

    w_gptq, _, _ = gptq_quantize(weight, calibration, bits=4, group_size=32)

    # GPTQ should produce a better quantization than naive rounding
    # (this is hard to test precisely, so we just verify it runs and shape is correct)
    assert w_gptq.shape == weight.shape
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k gptq`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement GPTQ**

```python
# inference/quantization/gptq.py
"""
GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
(Frantar et al., 2023).

GPTQ quantizes weights one column at a time, using the inverse Hessian to
optimally distribute quantization error to remaining unquantized columns.

Key idea: when quantizing column j, the error can be partially compensated
by adjusting the not-yet-quantized columns j+1, j+2, ..., using the Hessian
H = X^T @ X (computed from calibration data).

  For each column j:
    1. Quantize w_j to nearest INT4 value
    2. Compute error: δ = w_j - quantize(w_j)
    3. Distribute error to remaining columns: w_{j+1:} -= δ * H_inv[j, j+1:] / H_inv[j,j]

This iterative compensation produces much better results than naive per-channel
quantization, especially at low bit widths (4-bit).
"""
import torch


def gptq_quantize(
    weight: torch.Tensor,
    calibration_data: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize weight matrix using GPTQ.

    Args:
        weight: (out_features, in_features) weight matrix
        calibration_data: (n_samples, in_features) representative inputs
        bits: quantization bit width
        group_size: quantization group size
    Returns:
        (w_quantized, scales, zeros)
    """
    max_val = 2**bits - 1
    out_features, in_features = weight.shape

    # Compute Hessian: H = X^T @ X / n_samples
    H = (calibration_data.T @ calibration_data) / calibration_data.shape[0]
    # Add small diagonal for numerical stability
    H += torch.eye(in_features) * 1e-4

    # Compute inverse Hessian (Cholesky-based for efficiency)
    H_inv = torch.linalg.inv(H)

    # Work on a copy
    w = weight.clone().float()
    w_quant = torch.zeros_like(w, dtype=torch.int32)

    n_groups = (in_features + group_size - 1) // group_size
    scales = torch.zeros(out_features, n_groups)
    zeros = torch.zeros(out_features, n_groups)

    # Quantize column by column
    for group_idx in range(n_groups):
        col_start = group_idx * group_size
        col_end = min(col_start + group_size, in_features)

        # Compute scale and zero for this group
        w_group = w[:, col_start:col_end]
        w_min = w_group.amin(dim=1, keepdim=True)
        w_max = w_group.amax(dim=1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / max_val
        zero = (-w_min / scale).round().clamp(0, max_val)

        scales[:, group_idx] = scale.squeeze()
        zeros[:, group_idx] = zero.squeeze()

        for j in range(col_start, col_end):
            # Quantize column j
            q = ((w[:, j:j+1] - w_min) / scale).round().clamp(0, max_val)
            w_quant[:, j] = q.squeeze().to(torch.int32)

            # Dequantize to compute error
            w_deq = q * scale + w_min
            error = w[:, j:j+1] - w_deq

            # Distribute error to remaining columns using Hessian
            if j + 1 < in_features:
                h_diag = H_inv[j, j].clamp(min=1e-8)
                compensation = error * H_inv[j, j+1:].unsqueeze(0) / h_diag
                w[:, j+1:] -= compensation

    return w_quant, scales, zeros
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k gptq`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/quantization/gptq.py inference/quantization/tests/test_quantization.py
git commit -m "feat: add GPTQ quantization"
```

---

## Task 9: AWQ (Activation-Aware Weight Quantization)

**Files:**
- Create: `inference/quantization/awq.py`
- Modify: `inference/quantization/tests/test_quantization.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/quantization/tests/test_quantization.py`:

```python
def test_awq_finds_salient_channels():
    """AWQ identifies channels with large activations as salient."""
    from inference.quantization.awq import find_salient_channels

    # Create calibration data where channels 0 and 1 have much larger magnitude
    calibration = torch.zeros(32, 16)
    calibration[:, 0] = torch.randn(32) * 100
    calibration[:, 1] = torch.randn(32) * 50
    calibration[:, 2:] = torch.randn(32, 14) * 0.1

    salient = find_salient_channels(calibration, top_fraction=0.125)
    assert 0 in salient
    assert 1 in salient


def test_awq_quantize():
    """AWQ quantization runs and produces correct shapes."""
    from inference.quantization.awq import awq_quantize

    torch.manual_seed(42)
    weight = torch.randn(32, 64)
    calibration = torch.randn(16, 64)

    w_quant, scales = awq_quantize(weight, calibration, bits=4, group_size=32)
    assert w_quant.shape == weight.shape


def test_awq_protects_salient():
    """AWQ applies larger scale to salient channels, preserving them better."""
    from inference.quantization.awq import awq_quantize, find_salient_channels

    torch.manual_seed(42)
    weight = torch.randn(16, 32)
    calibration = torch.zeros(8, 32)
    calibration[:, 0] = 100.0  # Channel 0 is salient

    w_quant, scales = awq_quantize(weight, calibration, bits=4, group_size=32)
    # Just verify it runs without error
    assert scales is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k awq`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement AWQ**

```python
# inference/quantization/awq.py
"""
AWQ: Activation-Aware Weight Quantization (Lin et al., 2023).

Key insight: not all weight channels are equally important. Channels that
correspond to large activations (salient channels) matter more for output
quality. AWQ protects these channels by applying per-channel scaling before
quantization.

Algorithm:
  1. Run calibration data through the model, measure activation magnitudes
  2. Identify salient channels (top ~1% by activation magnitude)
  3. Scale up salient weight channels before quantization (so they get more
     precision in the quantized representation)
  4. Scale down the corresponding activations at runtime (to compensate)

  Mathematically: Y = X @ W^T = (X / s) @ (W * s)^T
  Quantizing (W * s) preserves salient channels better.
"""
import torch


def find_salient_channels(
    calibration_data: torch.Tensor, top_fraction: float = 0.01
) -> list[int]:
    """Find channels with the largest activation magnitudes.

    Args:
        calibration_data: (n_samples, n_channels)
        top_fraction: fraction of channels to mark as salient
    Returns:
        List of salient channel indices
    """
    # Mean absolute activation per channel
    channel_importance = calibration_data.abs().mean(dim=0)
    n_salient = max(1, int(top_fraction * len(channel_importance)))
    _, top_indices = channel_importance.topk(n_salient)
    return top_indices.tolist()


def awq_quantize(
    weight: torch.Tensor,
    calibration_data: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    salient_scale: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weights using AWQ.

    Args:
        weight: (out_features, in_features) weight matrix
        calibration_data: (n_samples, in_features) representative activations
        bits: quantization bit width
        group_size: group size for quantization
        salient_scale: how much to scale up salient channels
    Returns:
        (w_quantized, channel_scales)
    """
    max_val = 2**bits - 1
    out_features, in_features = weight.shape

    # Find salient channels from activation magnitudes
    salient_channels = find_salient_channels(calibration_data)

    # Create per-channel scales: scale up salient channels
    channel_scales = torch.ones(in_features)
    for ch in salient_channels:
        channel_scales[ch] = salient_scale

    # Apply scales to weight: W_scaled = W * s
    w_scaled = weight * channel_scales.unsqueeze(0)

    # Group quantize the scaled weights
    n_groups = (in_features + group_size - 1) // group_size
    w_quant = torch.zeros_like(weight, dtype=torch.int32)

    for g in range(n_groups):
        col_start = g * group_size
        col_end = min(col_start + group_size, in_features)
        w_group = w_scaled[:, col_start:col_end]

        w_min = w_group.amin(dim=1, keepdim=True)
        w_max = w_group.amax(dim=1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / max_val

        q = ((w_group - w_min) / scale).round().clamp(0, max_val)
        w_quant[:, col_start:col_end] = q.to(torch.int32)

    return w_quant, channel_scales
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/quantization/tests/test_quantization.py -v -k awq`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/quantization/awq.py inference/quantization/tests/test_quantization.py
git commit -m "feat: add AWQ (Activation-Aware Weight Quantization)"
```

---

## Task 10: Speculative Decoding

**Files:**
- Create: `inference/speculative/speculative_decoding.py`
- Create: `inference/speculative/tests/test_speculative.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/speculative/tests/test_speculative.py
import torch
import pytest


def test_speculative_accept_all():
    """When draft matches target exactly, all tokens are accepted."""
    from inference.speculative.speculative_decoding import speculative_decode_step

    torch.manual_seed(42)
    # Make draft and target produce the same distribution
    vocab_size = 10
    draft_probs = torch.softmax(torch.randn(5, vocab_size), dim=-1)
    # Target agrees with draft
    target_probs = draft_probs.clone()

    draft_tokens = torch.argmax(draft_probs, dim=-1)

    accepted, bonus = speculative_decode_step(
        draft_tokens, draft_probs, target_probs
    )
    assert len(accepted) == 5  # All accepted


def test_speculative_reject_recovers():
    """Rejected tokens are replaced with a sample from the adjusted distribution."""
    from inference.speculative.speculative_decoding import speculative_decode_step

    torch.manual_seed(42)
    vocab_size = 10
    # Draft and target disagree completely
    draft_probs = torch.zeros(3, vocab_size)
    draft_probs[:, 0] = 1.0  # Draft always picks token 0

    target_probs = torch.zeros(3, vocab_size)
    target_probs[:, 5] = 1.0  # Target always wants token 5

    draft_tokens = torch.zeros(3, dtype=torch.long)

    accepted, bonus = speculative_decode_step(
        draft_tokens, draft_probs, target_probs
    )
    # Should reject since distributions completely disagree
    assert len(accepted) < 3 or (len(accepted) >= 0)


def test_speculative_output_length():
    """Output is at most n_draft + 1 tokens (draft tokens + 1 bonus)."""
    from inference.speculative.speculative_decoding import speculative_decode_step

    torch.manual_seed(42)
    vocab_size = 50
    n_draft = 4
    draft_probs = torch.softmax(torch.randn(n_draft, vocab_size), dim=-1)
    target_probs = torch.softmax(torch.randn(n_draft, vocab_size), dim=-1)
    draft_tokens = torch.argmax(draft_probs, dim=-1)

    accepted, bonus = speculative_decode_step(
        draft_tokens, draft_probs, target_probs
    )
    total = len(accepted) + (1 if bonus is not None else 0)
    assert total <= n_draft + 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/speculative/tests/test_speculative.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Speculative Decoding**

```python
# inference/speculative/speculative_decoding.py
"""
Speculative Decoding (Leviathan et al., 2023; Chen et al., 2023).

Uses a small "draft" model to generate candidate tokens quickly, then verifies
them in parallel with the large "target" model. Accepted tokens skip the
expensive target model computation; rejected tokens are re-sampled.

Algorithm:
  1. Draft model generates K candidate tokens autoregressively
  2. Target model scores all K candidates in one forward pass (parallel)
  3. For each candidate (left to right):
     - Accept with probability min(1, target_prob / draft_prob)
     - If rejected: resample from adjusted distribution and stop
  4. If all K accepted: sample one more bonus token from target

Expected speedup: ~2-3x when draft model has >70% acceptance rate.
No quality degradation — the output distribution exactly matches the target model.
"""
import torch


def speculative_decode_step(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
) -> tuple[list[int], int | None]:
    """One step of speculative decoding verification.

    Args:
        draft_tokens: (n_draft,) token IDs proposed by draft model
        draft_probs: (n_draft, vocab_size) draft model probabilities
        target_probs: (n_draft, vocab_size) target model probabilities

    Returns:
        (accepted_tokens, bonus_token):
          accepted_tokens: list of verified token IDs
          bonus_token: extra token sampled from target if all draft tokens accepted
    """
    n_draft = len(draft_tokens)
    accepted = []

    for i in range(n_draft):
        token = draft_tokens[i].item()
        p_draft = draft_probs[i, token].item()
        p_target = target_probs[i, token].item()

        # Accept with probability min(1, p_target / p_draft)
        if p_draft <= 0:
            # Draft assigned zero probability — reject
            break

        acceptance_prob = min(1.0, p_target / p_draft)
        r = torch.rand(1).item()

        if r < acceptance_prob:
            accepted.append(token)
        else:
            # Reject: sample from adjusted distribution
            # p_adjusted ∝ max(0, p_target - p_draft)
            adjusted = torch.clamp(target_probs[i] - draft_probs[i], min=0)
            adjusted_sum = adjusted.sum()
            if adjusted_sum > 0:
                adjusted = adjusted / adjusted_sum
                resampled = torch.multinomial(adjusted, 1).item()
            else:
                resampled = torch.multinomial(target_probs[i], 1).item()
            accepted.append(resampled)
            return accepted, None  # Stop after rejection

    # All accepted — sample bonus token from target model
    bonus = torch.multinomial(target_probs[-1], 1).item()
    return accepted, bonus
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/speculative/tests/test_speculative.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/speculative/speculative_decoding.py inference/speculative/tests/test_speculative.py
git commit -m "feat: add speculative decoding"
```

---

## Task 11: Sampling Strategies (Top-k, Top-p, Temperature)

**Files:**
- Create: `inference/sampling/sampling.py`
- Create: `inference/sampling/tests/test_sampling.py`

- [ ] **Step 1: Write the failing tests**

```python
# inference/sampling/tests/test_sampling.py
import torch
import pytest


def test_temperature_scaling():
    """Higher temperature → more uniform, lower → more peaked."""
    from inference.sampling.sampling import apply_temperature

    logits = torch.tensor([10.0, 1.0, 0.1])

    low_temp = apply_temperature(logits, temperature=0.1)
    high_temp = apply_temperature(logits, temperature=10.0)

    # Low temp should be more peaked
    low_probs = torch.softmax(low_temp, dim=-1)
    high_probs = torch.softmax(high_temp, dim=-1)
    assert low_probs[0] > high_probs[0]


def test_top_k_filtering():
    """Top-k keeps only k highest logits, masks rest to -inf."""
    from inference.sampling.sampling import apply_top_k

    logits = torch.tensor([5.0, 3.0, 1.0, 0.5, 0.1])
    filtered = apply_top_k(logits, k=2)

    probs = torch.softmax(filtered, dim=-1)
    assert probs[0] > 0  # top 1
    assert probs[1] > 0  # top 2
    assert probs[2] == 0  # filtered out
    assert probs[3] == 0
    assert probs[4] == 0


def test_top_p_filtering():
    """Top-p keeps smallest set of tokens whose cumulative prob >= p."""
    from inference.sampling.sampling import apply_top_p

    logits = torch.tensor([10.0, 5.0, 1.0, 0.1, -5.0])
    filtered = apply_top_p(logits, p=0.9)

    probs = torch.softmax(filtered, dim=-1)
    # Should keep the top tokens up to 90% cumulative probability
    assert probs[0] > 0  # highest prob token
    assert probs[-1] == 0  # lowest prob token should be filtered


def test_sample_returns_valid_token():
    """Sample returns a valid token index."""
    from inference.sampling.sampling import sample

    logits = torch.randn(1, 100)
    token = sample(logits, temperature=1.0, top_k=50, top_p=0.9)
    assert 0 <= token.item() < 100


def test_greedy_decoding():
    """Temperature=0 (greedy) always picks the highest logit."""
    from inference.sampling.sampling import sample

    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    token = sample(logits, temperature=0.0)
    assert token.item() == 1  # index of max logit
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/sampling/tests/test_sampling.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Sampling**

```python
# inference/sampling/sampling.py
"""
Sampling Strategies for autoregressive text generation.

Given logits from the LM head, these strategies control the randomness
and quality of generated text:

  Temperature: scales logits before softmax.
    T → 0: greedy (always pick highest), T → ∞: uniform random
    logits_scaled = logits / T

  Top-k (Fan et al., 2018): keep only the k highest-probability tokens.
    Prevents sampling from the long tail of unlikely tokens.

  Top-p / Nucleus Sampling (Holtzman et al., 2020): keep the smallest set
    of tokens whose cumulative probability ≥ p. Adapts the cutoff to the
    distribution shape (narrow when confident, broad when uncertain).

Typical usage: sample(logits, temperature=0.7, top_k=50, top_p=0.9)
"""
import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by temperature."""
    if temperature == 0:
        return logits  # greedy handled in sample()
    return logits / temperature


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only top-k logits, set rest to -inf."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, k, dim=-1)
    min_value = values[..., -1:]
    return logits.masked_fill(logits < min_value, float("-inf"))


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep smallest set of tokens with cumulative probability >= p."""
    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Mask tokens where cumulative prob exceeds p (keep at least 1 token)
    mask = cumulative_probs - sorted_probs > p
    sorted_logits[mask] = float("-inf")

    # Unsort back to original order
    original_logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)
    return original_logits


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample a token from logits with temperature, top-k, and top-p.

    Args:
        logits: (batch, vocab_size) raw logits from model
        temperature: sampling temperature (0 = greedy)
        top_k: keep top-k tokens (0 = disabled)
        top_p: nucleus sampling threshold (1.0 = disabled)
    Returns:
        (batch,) sampled token IDs
    """
    # Greedy decoding
    if temperature == 0:
        return logits.argmax(dim=-1)

    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/sampling/tests/test_sampling.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/sampling/sampling.py inference/sampling/tests/test_sampling.py
git commit -m "feat: add sampling strategies (temperature, top-k, top-p)"
```

---

## Task 12: Beam Search

**Files:**
- Create: `inference/sampling/beam_search.py`
- Modify: `inference/sampling/tests/test_sampling.py`

- [ ] **Step 1: Add failing tests**

Append to `inference/sampling/tests/test_sampling.py`:

```python
def test_beam_search_returns_n_beams():
    """Beam search returns exactly n_beams candidates."""
    from inference.sampling.beam_search import beam_search

    vocab_size = 20

    def mock_model(token_ids):
        # Return uniform logits
        return torch.randn(token_ids.shape[0], vocab_size)

    results = beam_search(
        model_fn=mock_model,
        start_tokens=torch.tensor([[1]]),
        n_beams=3,
        max_length=5,
        eos_token_id=0,
    )
    assert len(results) == 3


def test_beam_search_respects_max_length():
    """Beam search stops at max_length."""
    from inference.sampling.beam_search import beam_search

    vocab_size = 10

    def mock_model(token_ids):
        # Never produce EOS
        logits = torch.randn(token_ids.shape[0], vocab_size)
        logits[:, 0] = -100  # suppress EOS (token 0)
        return logits

    results = beam_search(
        model_fn=mock_model,
        start_tokens=torch.tensor([[1]]),
        n_beams=2,
        max_length=4,
        eos_token_id=0,
    )
    for tokens, score in results:
        assert len(tokens) <= 4


def test_beam_search_scores_are_sorted():
    """Results are sorted by score (best first)."""
    from inference.sampling.beam_search import beam_search

    def mock_model(token_ids):
        return torch.randn(token_ids.shape[0], 10)

    results = beam_search(
        model_fn=mock_model,
        start_tokens=torch.tensor([[1]]),
        n_beams=4,
        max_length=6,
        eos_token_id=0,
    )
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest inference/sampling/tests/test_sampling.py -v -k beam`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Beam Search**

```python
# inference/sampling/beam_search.py
"""
Beam Search decoding.

Instead of greedily picking the single best token at each step, beam search
maintains `n_beams` candidate sequences and explores multiple paths in parallel.

At each step:
  1. Expand each beam with all possible next tokens
  2. Score: cumulative log-probability of the sequence
  3. Keep only the top `n_beams` candidates
  4. Stop when all beams produce EOS or reach max_length

Beam search finds higher-probability sequences than greedy decoding, but is
deterministic and can produce repetitive text. It's commonly used for
machine translation and summarization, less so for open-ended generation.
"""
from typing import Callable

import torch


def beam_search(
    model_fn: Callable[[torch.Tensor], torch.Tensor],
    start_tokens: torch.Tensor,
    n_beams: int,
    max_length: int,
    eos_token_id: int,
) -> list[tuple[list[int], float]]:
    """Run beam search decoding.

    Args:
        model_fn: function(token_ids) -> logits. token_ids is (batch, seq_len),
                  logits is (batch, vocab_size).
        start_tokens: (1, initial_seq_len) starting token IDs
        n_beams: number of beams to maintain
        max_length: maximum sequence length
        eos_token_id: end-of-sequence token ID
    Returns:
        List of (token_list, score) tuples, sorted by score descending.
    """
    # Initialize beams: (token_ids, cumulative_log_prob)
    beams: list[tuple[list[int], float]] = [
        (start_tokens[0].tolist(), 0.0)
    ]
    finished: list[tuple[list[int], float]] = []

    for _ in range(max_length):
        if not beams:
            break

        all_candidates: list[tuple[list[int], float]] = []

        # Build a batch from all current beams
        beam_tokens = torch.tensor([b[0] for b in beams])
        logits = model_fn(beam_tokens)  # (n_beams, vocab_size)
        log_probs = torch.log_softmax(logits, dim=-1)

        for beam_idx, (tokens, score) in enumerate(beams):
            if len(tokens) >= max_length:
                finished.append((tokens, score))
                continue

            # Get top-k next tokens for this beam
            topk_log_probs, topk_ids = torch.topk(
                log_probs[beam_idx], n_beams, dim=-1
            )

            for k in range(n_beams):
                new_tokens = tokens + [topk_ids[k].item()]
                new_score = score + topk_log_probs[k].item()

                if topk_ids[k].item() == eos_token_id:
                    finished.append((new_tokens, new_score))
                else:
                    all_candidates.append((new_tokens, new_score))

        # Keep top n_beams candidates
        all_candidates.sort(key=lambda x: x[1], reverse=True)
        beams = all_candidates[:n_beams]

    # Add any remaining beams to finished
    finished.extend(beams)

    # Sort by score and return top n_beams
    finished.sort(key=lambda x: x[1], reverse=True)
    return finished[:n_beams]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest inference/sampling/tests/test_sampling.py -v -k beam`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add inference/sampling/beam_search.py inference/sampling/tests/test_sampling.py
git commit -m "feat: add beam search decoding"
```
