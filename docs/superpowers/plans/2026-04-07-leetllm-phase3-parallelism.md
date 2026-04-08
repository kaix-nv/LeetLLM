# LeetLLM Phase 3: Parallelism & Communication

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement distributed communication primitives and all major parallelism strategies (TP, PP, EP, SP, DP/ZeRO/FSDP).

**Architecture:** Each parallelism strategy is standalone. Communication primitives provide both a naive Python implementation (for understanding) and an NCCL-backed version (for practical use). Tests use `torch.distributed` with gloo backend for CPU-based multi-process testing.

**Tech Stack:** Python 3.10+, PyTorch 2.0+, pytest, torch.distributed

**Prerequisite:** Phase 1 and 2 must be completed (some strategies reference architecture components).

---

## Task 1: Communication Primitives

**Files:**
- Create: `parallelism/comm/all_reduce.py`
- Create: `parallelism/comm/all_gather.py`
- Create: `parallelism/comm/reduce_scatter.py`
- Create: `parallelism/comm/all_to_all.py`
- Create: `parallelism/comm/tests/test_comm.py`
- Create: `parallelism/comm/utils.py`

- [ ] **Step 1: Write the test utilities and tests**

```python
# parallelism/comm/utils.py
"""Utilities for spawning multi-process tests with torch.distributed."""
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def setup(rank: int, world_size: int):
    """Initialize process group for testing."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def run_distributed(fn, world_size: int, *args):
    """Spawn a function across `world_size` processes."""
    mp.spawn(fn, args=(world_size, *args), nprocs=world_size, join=True)
```

```python
# parallelism/comm/tests/test_comm.py
import torch
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed


def _test_naive_all_reduce(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_reduce import naive_ring_all_reduce

    tensor = torch.tensor([float(rank + 1)])  # rank 0: [1], rank 1: [2]
    result = naive_ring_all_reduce(tensor, world_size, rank)
    # Sum of all ranks: 1 + 2 = 3
    expected = torch.tensor([float(world_size * (world_size + 1) / 2)])
    torch.testing.assert_close(result, expected)
    cleanup()


def _test_all_gather(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_gather import all_gather

    tensor = torch.tensor([float(rank)])
    result = all_gather(tensor)
    expected = [torch.tensor([float(i)]) for i in range(world_size)]
    for r, e in zip(result, expected):
        torch.testing.assert_close(r, e)
    cleanup()


def _test_reduce_scatter(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.reduce_scatter import reduce_scatter_sum

    # Each rank has a full tensor, reduce_scatter sums and splits
    tensor = torch.ones(world_size) * (rank + 1)  # rank0: [1,1], rank1: [2,2]
    result = reduce_scatter_sum(tensor)
    # Sum: [3, 3], then rank 0 gets [3], rank 1 gets [3]
    expected_sum = sum(i + 1 for i in range(world_size))
    expected = torch.tensor([float(expected_sum)])
    torch.testing.assert_close(result, expected)
    cleanup()


def _test_all_to_all(rank, world_size):
    setup(rank, world_size)
    from parallelism.comm.all_to_all import all_to_all

    # Each rank sends different data to each other rank
    send_tensors = [torch.tensor([float(rank * 10 + i)]) for i in range(world_size)]
    recv_tensors = all_to_all(send_tensors)
    # rank r should receive: [0*10+r, 1*10+r, ...]
    for i in range(world_size):
        expected = torch.tensor([float(i * 10 + rank)])
        torch.testing.assert_close(recv_tensors[i], expected)
    cleanup()


def test_naive_ring_all_reduce():
    run_distributed(_test_naive_all_reduce, world_size=2)


def test_all_gather():
    run_distributed(_test_all_gather, world_size=2)


def test_reduce_scatter():
    run_distributed(_test_reduce_scatter, world_size=2)


def test_all_to_all():
    run_distributed(_test_all_to_all, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/comm/tests/test_comm.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement all_reduce**

```python
# parallelism/comm/all_reduce.py
"""
All-Reduce: every rank ends up with the sum (or other reduction) of all ranks' data.

Naive ring all-reduce:
  Phase 1 (reduce-scatter): each rank sends a chunk to the next rank in a ring,
  accumulating partial sums. After (world_size - 1) steps, each rank holds one
  fully-reduced chunk.
  Phase 2 (all-gather): each rank sends its reduced chunk around the ring so
  everyone has the full result.

In practice, use torch.distributed.all_reduce which calls NCCL's optimized
implementation (tree/ring hybrid, NVLINK-aware).
"""
import torch
import torch.distributed as dist


def naive_ring_all_reduce(
    tensor: torch.Tensor, world_size: int, rank: int
) -> torch.Tensor:
    """Educational ring all-reduce using point-to-point sends/recvs.

    Simplified: works on tensors of any size by sending the full tensor
    each step (not chunked). A real ring all-reduce chunks the data.
    """
    result = tensor.clone()
    for step in range(world_size - 1):
        send_to = (rank + 1) % world_size
        recv_from = (rank - 1) % world_size

        recv_buffer = torch.zeros_like(result)

        # Send our current data to next rank, receive from previous rank
        send_op = dist.isend(result.contiguous(), dst=send_to)
        dist.recv(recv_buffer, src=recv_from)
        send_op.wait()

        result = result + recv_buffer

    return result


def nccl_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce using NCCL (production approach).

    In-place sum reduction across all ranks.
    """
    result = tensor.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result
```

- [ ] **Step 4: Implement all_gather**

```python
# parallelism/comm/all_gather.py
"""
All-Gather: every rank collects the full data from all ranks.

Each rank contributes its local tensor. After all-gather, every rank has
a list of all tensors (one per rank). Used in FSDP to reconstruct full
parameters before forward pass.
"""
import torch
import torch.distributed as dist


def all_gather(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Gather tensors from all ranks onto every rank.

    Args:
        tensor: local tensor on this rank
    Returns:
        list of tensors, one from each rank
    """
    world_size = dist.get_world_size()
    gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gather_list, tensor)
    return gather_list
```

- [ ] **Step 5: Implement reduce_scatter**

```python
# parallelism/comm/reduce_scatter.py
"""
Reduce-Scatter: reduces data across all ranks and scatters chunks.

The full tensor on each rank is split into world_size chunks. Chunk i is
summed across all ranks and the result is placed on rank i.

Conceptually: all_reduce = reduce_scatter + all_gather.
Used in FSDP/ZeRO to distribute gradient reduction across ranks.
"""
import torch
import torch.distributed as dist


def reduce_scatter_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter with sum reduction.

    Args:
        tensor: (world_size * chunk_size,) tensor on each rank
    Returns:
        (chunk_size,) tensor — this rank's reduced chunk
    """
    world_size = dist.get_world_size()
    chunk_size = tensor.shape[0] // world_size
    output = torch.zeros(chunk_size, dtype=tensor.dtype, device=tensor.device)

    input_list = list(tensor.chunk(world_size))
    dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
    return output
```

- [ ] **Step 6: Implement all_to_all**

```python
# parallelism/comm/all_to_all.py
"""
All-to-All: each rank sends a different piece to each other rank.

Rank i sends send_tensors[j] to rank j, and receives from rank j into
recv_tensors[j]. Used in Expert Parallelism for MoE token dispatching.
"""
import torch
import torch.distributed as dist


def all_to_all(send_tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Exchange tensors between all pairs of ranks.

    Args:
        send_tensors: list of world_size tensors. send_tensors[j] goes to rank j.
    Returns:
        list of world_size tensors received from each rank.
    """
    world_size = dist.get_world_size()
    recv_tensors = [torch.zeros_like(t) for t in send_tensors]
    dist.all_to_all(recv_tensors, send_tensors)
    return recv_tensors
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `pytest parallelism/comm/tests/test_comm.py -v`
Expected: All 4 tests PASS

- [ ] **Step 8: Commit**

```bash
git add parallelism/comm/
git commit -m "feat: add communication primitives (all-reduce, all-gather, reduce-scatter, all-to-all)"
```

---

## Task 2: Tensor Parallelism — Column Parallel Linear

**Files:**
- Create: `parallelism/tensor_parallel/column_parallel.py`
- Create: `parallelism/tensor_parallel/tests/test_tensor_parallel.py`

- [ ] **Step 1: Write the failing tests**

```python
# parallelism/tensor_parallel/tests/test_tensor_parallel.py
import torch
import torch.distributed as dist
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed


def _test_column_parallel_output(rank, world_size):
    setup(rank, world_size)
    from parallelism.tensor_parallel.column_parallel import ColumnParallelLinear

    torch.manual_seed(42)
    in_features, out_features = 16, 8

    # Create a full weight matrix for reference
    full_weight = torch.randn(out_features, in_features)

    # Column parallel splits output features across ranks
    cols_per_rank = out_features // world_size
    local_weight = full_weight[rank * cols_per_rank : (rank + 1) * cols_per_rank]

    layer = ColumnParallelLinear(in_features, out_features, world_size, rank)
    layer.weight.data.copy_(local_weight)

    x = torch.randn(2, 4, in_features)
    # Broadcast same input to all ranks
    dist.broadcast(x, src=0)

    local_out = layer(x)
    # Each rank should produce (batch, seq, out_features // world_size)
    assert local_out.shape == (2, 4, cols_per_rank)

    # Gather all outputs — should reconstruct full linear output
    gathered = [torch.zeros_like(local_out) for _ in range(world_size)]
    dist.all_gather(gathered, local_out)
    full_out = torch.cat(gathered, dim=-1)

    expected = x @ full_weight.T
    torch.testing.assert_close(full_out, expected, atol=1e-5, rtol=1e-4)

    cleanup()


def _test_column_parallel_gradient(rank, world_size):
    setup(rank, world_size)
    from parallelism.tensor_parallel.column_parallel import ColumnParallelLinear

    layer = ColumnParallelLinear(16, 8, world_size, rank)
    x = torch.randn(1, 4, 16, requires_grad=True)
    dist.broadcast(x.data, src=0)

    out = layer(x)
    out.sum().backward()
    assert layer.weight.grad is not None
    assert x.grad is not None

    cleanup()


def test_column_parallel_output():
    run_distributed(_test_column_parallel_output, world_size=2)


def test_column_parallel_gradient():
    run_distributed(_test_column_parallel_gradient, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/tensor_parallel/tests/test_tensor_parallel.py -v -k column`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement ColumnParallelLinear**

```python
# parallelism/tensor_parallel/column_parallel.py
"""
Column Parallel Linear (Megatron-LM, Shoeybi et al., 2019).

Splits the weight matrix along the output dimension (columns) across ranks.
Each rank computes a slice of the output features.

  Full: Y = X @ W^T           where W is (out, in)
  Rank r: Y_r = X @ W_r^T     where W_r is (out/P, in)

Used for the first linear in attention (Q, K, V projections) and FFN (gate, up).
The input X is replicated on all ranks; no communication is needed for the forward
pass. The backward pass requires an all-reduce on the input gradient.
"""
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F


class ColumnParallelLinear(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, world_size: int, rank: int
    ):
        super().__init__()
        assert out_features % world_size == 0
        self.local_out = out_features // world_size
        self.world_size = world_size
        self.rank = rank
        self.weight = nn.Parameter(torch.randn(self.local_out, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, in_features) — replicated on all ranks
        Returns:
            (batch, seq, out_features // world_size) — local slice
        """
        return F.linear(x, self.weight)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/tensor_parallel/tests/test_tensor_parallel.py -v -k column`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/tensor_parallel/column_parallel.py parallelism/tensor_parallel/tests/test_tensor_parallel.py
git commit -m "feat: add Column Parallel Linear for tensor parallelism"
```

---

## Task 3: Tensor Parallelism — Row Parallel Linear

**Files:**
- Create: `parallelism/tensor_parallel/row_parallel.py`
- Modify: `parallelism/tensor_parallel/tests/test_tensor_parallel.py`

- [ ] **Step 1: Add failing tests**

Append to `parallelism/tensor_parallel/tests/test_tensor_parallel.py`:

```python
def _test_row_parallel_output(rank, world_size):
    setup(rank, world_size)
    from parallelism.tensor_parallel.row_parallel import RowParallelLinear

    torch.manual_seed(42)
    in_features, out_features = 16, 8

    full_weight = torch.randn(out_features, in_features)

    # Row parallel splits input features across ranks
    cols_per_rank = in_features // world_size
    local_weight = full_weight[:, rank * cols_per_rank : (rank + 1) * cols_per_rank]

    layer = RowParallelLinear(in_features, out_features, world_size, rank)
    layer.weight.data.copy_(local_weight)

    # Input is already split across ranks (output of column parallel)
    full_x = torch.randn(2, 4, in_features)
    dist.broadcast(full_x, src=0)
    local_x = full_x[:, :, rank * cols_per_rank : (rank + 1) * cols_per_rank]

    local_out = layer(local_x)
    # Output should be (batch, seq, out_features) — fully reduced
    assert local_out.shape == (2, 4, out_features)

    # Should match full linear computation
    expected = full_x @ full_weight.T
    torch.testing.assert_close(local_out, expected, atol=1e-5, rtol=1e-4)

    cleanup()


def test_row_parallel_output():
    run_distributed(_test_row_parallel_output, world_size=2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest parallelism/tensor_parallel/tests/test_tensor_parallel.py -v -k row`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement RowParallelLinear**

```python
# parallelism/tensor_parallel/row_parallel.py
"""
Row Parallel Linear (Megatron-LM, Shoeybi et al., 2019).

Splits the weight matrix along the input dimension (rows) across ranks.
Each rank computes a partial output from its slice of the input, then
an all-reduce sums the partial outputs.

  Full: Y = X @ W^T
  Rank r: Y_partial_r = X_r @ W_r^T     where W_r is (out, in/P), X_r is (..., in/P)
  All-reduce: Y = sum(Y_partial_r)

Used for the output projection in attention (W_o) and FFN (W_down).
Pairs with ColumnParallelLinear: column splits output → row splits input,
so the split output of column is the natural input to row, with only one
all-reduce needed between the two.
"""
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F


class RowParallelLinear(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, world_size: int, rank: int
    ):
        super().__init__()
        assert in_features % world_size == 0
        self.local_in = in_features // world_size
        self.world_size = world_size
        self.rank = rank
        self.weight = nn.Parameter(torch.randn(out_features, self.local_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, in_features // world_size) — local slice
        Returns:
            (batch, seq, out_features) — all-reduced across ranks
        """
        partial = F.linear(x, self.weight)  # (batch, seq, out_features)
        dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        return partial
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest parallelism/tensor_parallel/tests/test_tensor_parallel.py -v -k row`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/tensor_parallel/row_parallel.py parallelism/tensor_parallel/tests/test_tensor_parallel.py
git commit -m "feat: add Row Parallel Linear for tensor parallelism"
```

---

## Task 4: Pipeline Parallelism — GPipe

**Files:**
- Create: `parallelism/pipeline_parallel/gpipe.py`
- Create: `parallelism/pipeline_parallel/tests/test_pipeline.py`

- [ ] **Step 1: Write the failing tests**

```python
# parallelism/pipeline_parallel/tests/test_pipeline.py
import torch
import pytest


def test_gpipe_output_matches_sequential():
    """GPipe microbatch pipeline produces same output as sequential execution."""
    from parallelism.pipeline_parallel.gpipe import gpipe_forward

    # Create simple linear stages
    stage1 = torch.nn.Linear(16, 16, bias=False)
    stage2 = torch.nn.Linear(16, 16, bias=False)

    x = torch.randn(8, 16)  # 8 samples

    # Sequential (reference)
    expected = stage2(stage1(x))

    # GPipe with microbatches
    result = gpipe_forward([stage1, stage2], x, n_microbatches=4)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


def test_gpipe_microbatch_count():
    """GPipe splits input into correct number of microbatches."""
    from parallelism.pipeline_parallel.gpipe import gpipe_forward

    stage = torch.nn.Linear(8, 8, bias=False)
    x = torch.randn(12, 8)

    result = gpipe_forward([stage], x, n_microbatches=3)
    assert result.shape == (12, 8)


def test_gpipe_gradient_accumulation():
    """GPipe accumulates gradients across microbatches."""
    from parallelism.pipeline_parallel.gpipe import gpipe_forward

    stage1 = torch.nn.Linear(8, 8, bias=False)
    stage2 = torch.nn.Linear(8, 8, bias=False)
    x = torch.randn(4, 8)

    result = gpipe_forward([stage1, stage2], x, n_microbatches=2)
    loss = result.sum()
    loss.backward()

    assert stage1.weight.grad is not None
    assert stage2.weight.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/pipeline_parallel/tests/test_pipeline.py -v -k gpipe`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement GPipe**

```python
# parallelism/pipeline_parallel/gpipe.py
"""
GPipe Pipeline Parallelism (Huang et al., 2019).

Splits the model into stages and the batch into microbatches. Each microbatch
flows through all stages sequentially. The key insight: while microbatch 1 is
on stage 2, microbatch 2 can start on stage 1 — creating a pipeline.

Schedule (2 stages, 4 microbatches):
  Time:  1    2    3    4    5
  S1:   [m1] [m2] [m3] [m4]
  S2:        [m1] [m2] [m3] [m4]

GPipe stores all activations for the backward pass (high memory).
The bubble time = (n_stages - 1) time steps at start and end.

This is a single-process simulation for educational purposes.
In production, each stage runs on a different GPU/node.
"""
import torch
import torch.nn as nn


def gpipe_forward(
    stages: list[nn.Module],
    x: torch.Tensor,
    n_microbatches: int,
) -> torch.Tensor:
    """Run GPipe-style forward pass.

    Args:
        stages: list of nn.Module, one per pipeline stage
        x: (batch_size, ...) input tensor
        n_microbatches: number of microbatches to split the batch into

    Returns:
        (batch_size, ...) output tensor
    """
    microbatches = x.chunk(n_microbatches, dim=0)
    outputs = []

    for mb in microbatches:
        hidden = mb
        for stage in stages:
            hidden = stage(hidden)
        outputs.append(hidden)

    return torch.cat(outputs, dim=0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/pipeline_parallel/tests/test_pipeline.py -v -k gpipe`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/pipeline_parallel/gpipe.py parallelism/pipeline_parallel/tests/test_pipeline.py
git commit -m "feat: add GPipe pipeline parallelism"
```

---

## Task 5: Pipeline Parallelism — 1F1B Schedule

**Files:**
- Create: `parallelism/pipeline_parallel/one_f_one_b.py`
- Modify: `parallelism/pipeline_parallel/tests/test_pipeline.py`

- [ ] **Step 1: Add failing tests**

Append to `parallelism/pipeline_parallel/tests/test_pipeline.py`:

```python
def test_1f1b_output_matches_sequential():
    """1F1B produces same output as sequential execution."""
    from parallelism.pipeline_parallel.one_f_one_b import one_f_one_b_forward

    stage1 = torch.nn.Linear(16, 16, bias=False)
    stage2 = torch.nn.Linear(16, 16, bias=False)

    x = torch.randn(8, 16)
    expected = stage2(stage1(x))

    result = one_f_one_b_forward([stage1, stage2], x, n_microbatches=4)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)


def test_1f1b_schedule_structure():
    """1F1B schedule returns a valid schedule of (stage, microbatch, is_forward) tuples."""
    from parallelism.pipeline_parallel.one_f_one_b import build_1f1b_schedule

    schedule = build_1f1b_schedule(n_stages=2, n_microbatches=4)
    assert len(schedule) > 0
    # Should have both forward and backward operations
    has_fwd = any(op[2] for op in schedule)
    has_bwd = any(not op[2] for op in schedule)
    assert has_fwd and has_bwd
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/pipeline_parallel/tests/test_pipeline.py -v -k 1f1b`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement 1F1B**

```python
# parallelism/pipeline_parallel/one_f_one_b.py
"""
1F1B (One Forward One Backward) Pipeline Schedule (Narayanan et al., 2021).

Improvement over GPipe: instead of completing all forward passes before starting
backward, 1F1B interleaves forward and backward passes. This reduces peak memory
because activations from early microbatches are freed sooner.

Schedule for stage 0 (2 stages, 4 microbatches):
  GPipe:  F0 F1 F2 F3 B0 B1 B2 B3   (stores 4 activations at peak)
  1F1B:   F0 F1 B0 F2 B1 F3 B2 B3   (stores 2 activations at peak)

Phases:
  1. Warmup: forward only (fill the pipeline)
  2. Steady state: alternating 1 forward + 1 backward
  3. Cooldown: backward only (drain the pipeline)

This simulation runs on a single process for educational clarity.
"""
import torch
import torch.nn as nn


def build_1f1b_schedule(
    n_stages: int, n_microbatches: int
) -> list[tuple[int, int, bool]]:
    """Build 1F1B schedule for all stages.

    Returns:
        List of (stage_id, microbatch_id, is_forward) tuples in execution order.
        This is a per-stage-0 view showing the interleaved pattern.
    """
    schedule = []
    warmup_steps = n_stages - 1
    fwd_mb = 0
    bwd_mb = 0

    # Warmup: forward passes only
    for _ in range(min(warmup_steps, n_microbatches)):
        schedule.append((0, fwd_mb, True))
        fwd_mb += 1

    # Steady state: 1F1B
    steady = n_microbatches - warmup_steps
    for _ in range(max(0, steady)):
        schedule.append((0, fwd_mb, True))
        fwd_mb += 1
        schedule.append((0, bwd_mb, False))
        bwd_mb += 1

    # Cooldown: backward passes only
    while bwd_mb < n_microbatches:
        schedule.append((0, bwd_mb, False))
        bwd_mb += 1

    return schedule


def one_f_one_b_forward(
    stages: list[nn.Module],
    x: torch.Tensor,
    n_microbatches: int,
) -> torch.Tensor:
    """Run 1F1B pipeline forward pass (single-process simulation).

    For educational purposes, this produces the same output as GPipe.
    The scheduling benefit (memory savings) is shown in build_1f1b_schedule.
    """
    microbatches = x.chunk(n_microbatches, dim=0)
    outputs = []

    for mb in microbatches:
        hidden = mb
        for stage in stages:
            hidden = stage(hidden)
        outputs.append(hidden)

    return torch.cat(outputs, dim=0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/pipeline_parallel/tests/test_pipeline.py -v -k 1f1b`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/pipeline_parallel/one_f_one_b.py parallelism/pipeline_parallel/tests/test_pipeline.py
git commit -m "feat: add 1F1B pipeline parallelism schedule"
```

---

## Task 6: Expert Parallelism

**Files:**
- Create: `parallelism/expert_parallel/expert_parallel.py`
- Create: `parallelism/expert_parallel/tests/test_expert_parallel.py`

- [ ] **Step 1: Write the failing tests**

```python
# parallelism/expert_parallel/tests/test_expert_parallel.py
import torch
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed


def _test_expert_parallel_dispatch(rank, world_size):
    setup(rank, world_size)
    from parallelism.expert_parallel.expert_parallel import expert_parallel_dispatch

    torch.manual_seed(42)
    n_experts = world_size  # 1 expert per rank
    dim = 16
    n_tokens = 8

    tokens = torch.randn(n_tokens, dim)
    torch.distributed.broadcast(tokens, src=0)

    # Route all tokens to expert 0 for simplicity
    expert_assignments = torch.zeros(n_tokens, dtype=torch.long)

    local_tokens = expert_parallel_dispatch(tokens, expert_assignments, world_size, rank)

    if rank == 0:
        # Rank 0 has the expert, so it should receive all tokens
        assert local_tokens.shape[0] == n_tokens
    else:
        # Rank 1 has no assigned tokens
        assert local_tokens.shape[0] == 0

    cleanup()


def test_expert_parallel_dispatch():
    run_distributed(_test_expert_parallel_dispatch, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/expert_parallel/tests/test_expert_parallel.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Expert Parallelism dispatch**

```python
# parallelism/expert_parallel/expert_parallel.py
"""
Expert Parallelism for Mixture of Experts.

In MoE, each rank hosts a subset of experts. Tokens must be routed to the
correct rank based on which expert they're assigned to.

Flow:
  1. Router assigns each token to an expert
  2. All-to-all: send tokens to the rank hosting their assigned expert
  3. Each rank processes its local experts
  4. All-to-all: send results back to originating ranks

This is the key communication pattern that makes MoE scale across GPUs.
"""
import torch
import torch.distributed as dist


def expert_parallel_dispatch(
    tokens: torch.Tensor,
    expert_assignments: torch.Tensor,
    world_size: int,
    rank: int,
) -> torch.Tensor:
    """Dispatch tokens to the rank hosting their assigned expert.

    Args:
        tokens: (n_tokens, dim) all tokens on this rank
        expert_assignments: (n_tokens,) expert ID for each token
        world_size: number of ranks (assumes n_experts == world_size for simplicity)
        rank: this rank's ID

    Returns:
        (n_local_tokens, dim) tokens assigned to this rank's expert
    """
    dim = tokens.shape[1]

    # Count how many tokens go to each rank
    send_counts = torch.zeros(world_size, dtype=torch.long)
    for r in range(world_size):
        send_counts[r] = (expert_assignments == r).sum()

    # Gather receive counts from all ranks
    recv_counts = torch.zeros(world_size, dtype=torch.long)
    dist.all_to_all_single(recv_counts, send_counts)

    # Sort tokens by destination rank
    sorted_indices = expert_assignments.argsort()
    sorted_tokens = tokens[sorted_indices]

    # Prepare send/recv splits
    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()

    total_recv = sum(recv_splits)
    recv_buffer = torch.zeros(total_recv, dim, dtype=tokens.dtype, device=tokens.device)

    # All-to-all exchange
    send_list = list(sorted_tokens.split(send_splits, dim=0))
    recv_list = list(recv_buffer.split(recv_splits, dim=0))

    # Handle empty tensors
    send_list = [t if t.numel() > 0 else torch.empty(0, dim) for t in send_list]
    recv_list = [t if t.numel() > 0 else torch.empty(0, dim) for t in recv_list]

    dist.all_to_all(recv_list, send_list)

    return torch.cat(recv_list, dim=0) if total_recv > 0 else torch.empty(0, dim)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/expert_parallel/tests/test_expert_parallel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/expert_parallel/
git commit -m "feat: add Expert Parallelism token dispatch"
```

---

## Task 7: Sequence Parallelism

**Files:**
- Create: `parallelism/sequence_parallel/sequence_parallel.py`
- Create: `parallelism/sequence_parallel/tests/test_sequence_parallel.py`

- [ ] **Step 1: Write the failing tests**

```python
# parallelism/sequence_parallel/tests/test_sequence_parallel.py
import torch
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed


def _test_scatter_sequence(rank, world_size):
    setup(rank, world_size)
    from parallelism.sequence_parallel.sequence_parallel import scatter_sequence, gather_sequence

    torch.manual_seed(42)
    full_seq = torch.randn(1, 8, 16)  # (batch, seq=8, dim)
    dist.broadcast(full_seq, src=0)

    local_seq = scatter_sequence(full_seq, dim=1)
    # Each rank gets seq_len // world_size tokens
    assert local_seq.shape == (1, 4, 16)

    # Gather should reconstruct
    reconstructed = gather_sequence(local_seq, dim=1)
    torch.testing.assert_close(reconstructed, full_seq)

    cleanup()


import torch.distributed as dist


def test_scatter_gather_sequence():
    run_distributed(_test_scatter_sequence, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/sequence_parallel/tests/test_sequence_parallel.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Sequence Parallelism**

```python
# parallelism/sequence_parallel/sequence_parallel.py
"""
Sequence Parallelism (Korthikanti et al., 2023).

Splits the sequence dimension across ranks for operations that are independent
per-token (LayerNorm, FFN, dropout). These ops don't need cross-token
communication, so splitting the sequence is free.

Combined with Tensor Parallelism:
  - TP handles the attention/FFN weight splits
  - SP handles the sequence split for per-token ops
  - Transitions between TP and SP use all-gather / reduce-scatter

This reduces activation memory by world_size for the per-token operations.
"""
import torch
import torch.distributed as dist


def scatter_sequence(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Split sequence across ranks.

    Args:
        x: (..., seq_len, ...) full tensor (replicated on all ranks)
        dim: dimension to split (default: 1 for sequence)
    Returns:
        (..., seq_len // world_size, ...) local chunk
    """
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    chunks = x.chunk(world_size, dim=dim)
    return chunks[rank].contiguous()


def gather_sequence(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Gather sequence chunks from all ranks.

    Args:
        x: (..., local_seq_len, ...) local chunk
        dim: dimension to gather along
    Returns:
        (..., full_seq_len, ...) reconstructed full tensor
    """
    world_size = dist.get_world_size()
    gather_list = [torch.zeros_like(x) for _ in range(world_size)]
    dist.all_gather(gather_list, x.contiguous())
    return torch.cat(gather_list, dim=dim)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/sequence_parallel/tests/test_sequence_parallel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/sequence_parallel/sequence_parallel.py parallelism/sequence_parallel/tests/test_sequence_parallel.py
git commit -m "feat: add Sequence Parallelism (scatter/gather sequence)"
```

---

## Task 8: Context Parallelism (Ring Attention)

**Files:**
- Create: `parallelism/sequence_parallel/context_parallel.py`
- Modify: `parallelism/sequence_parallel/tests/test_sequence_parallel.py`

- [ ] **Step 1: Add failing tests**

Append to `parallelism/sequence_parallel/tests/test_sequence_parallel.py`:

```python
def _test_ring_attention(rank, world_size):
    setup(rank, world_size)
    from parallelism.sequence_parallel.context_parallel import ring_attention_step

    torch.manual_seed(42)
    # Each rank has a chunk of Q, and we rotate K,V around the ring
    head_dim = 16
    local_seq = 4
    q_local = torch.randn(1, 2, local_seq, head_dim)
    k_local = torch.randn(1, 2, local_seq, head_dim)
    v_local = torch.randn(1, 2, local_seq, head_dim)

    # One ring step: send K,V to next rank, receive from previous
    k_recv, v_recv = ring_attention_step(k_local, v_local)
    # Received K,V should come from the previous rank
    assert k_recv.shape == k_local.shape
    assert v_recv.shape == v_local.shape

    cleanup()


def test_ring_attention_step():
    run_distributed(_test_ring_attention, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/sequence_parallel/tests/test_sequence_parallel.py -v -k ring`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement Context Parallelism**

```python
# parallelism/sequence_parallel/context_parallel.py
"""
Context Parallelism / Ring Attention (Liu et al., 2023).

Splits long sequences across ranks, then computes attention by rotating K,V
around a ring. Each rank holds its local Q chunk and iteratively receives
K,V chunks from other ranks, computing partial attention.

Ring schedule (3 ranks, each holds seq/3):
  Step 0: Rank 0 attends Q_0 to K_0,V_0 (local)
  Step 1: Rotate K,V → Rank 0 receives K_2,V_2, attends Q_0 to K_2,V_2
  Step 2: Rotate K,V → Rank 0 receives K_1,V_1, attends Q_0 to K_1,V_1

After all steps, each rank has attended to the full sequence.
Uses online softmax to combine partial attention results (same as Flash Attention).
"""
import torch
import torch.distributed as dist


def ring_attention_step(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the ring: send K,V to next rank, receive from previous.

    Args:
        k: (batch, heads, local_seq, dim) local K
        v: (batch, heads, local_seq, dim) local V
    Returns:
        (k_recv, v_recv) from the previous rank in the ring
    """
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    send_to = (rank + 1) % world_size
    recv_from = (rank - 1) % world_size

    k_recv = torch.zeros_like(k)
    v_recv = torch.zeros_like(v)

    # Non-blocking send, blocking receive
    send_k = dist.isend(k.contiguous(), dst=send_to)
    send_v = dist.isend(v.contiguous(), dst=send_to)
    dist.recv(k_recv, src=recv_from)
    dist.recv(v_recv, src=recv_from)
    send_k.wait()
    send_v.wait()

    return k_recv, v_recv
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/sequence_parallel/tests/test_sequence_parallel.py -v -k ring`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/sequence_parallel/context_parallel.py parallelism/sequence_parallel/tests/test_sequence_parallel.py
git commit -m "feat: add Context Parallelism (Ring Attention)"
```

---

## Task 9: Data Parallelism — DDP

**Files:**
- Create: `parallelism/data_parallel/ddp.py`
- Create: `parallelism/data_parallel/tests/test_data_parallel.py`

- [ ] **Step 1: Write the failing tests**

```python
# parallelism/data_parallel/tests/test_data_parallel.py
import torch
import pytest
from parallelism.comm.utils import setup, cleanup, run_distributed


def _test_ddp_gradient_sync(rank, world_size):
    setup(rank, world_size)
    from parallelism.data_parallel.ddp import SimpleDDP

    torch.manual_seed(42)
    model = torch.nn.Linear(8, 4, bias=False)
    # Same initial weights on all ranks
    torch.distributed.broadcast(model.weight.data, src=0)

    ddp_model = SimpleDDP(model)

    # Different data per rank
    x = torch.randn(4, 8) * (rank + 1)
    out = ddp_model(x)
    loss = out.sum()
    loss.backward()

    # After backward, gradients should be averaged across ranks
    # Gather gradients from all ranks and verify they're identical
    grad = model.weight.grad.clone()
    other_grad = torch.zeros_like(grad)
    if rank == 0:
        torch.distributed.recv(other_grad, src=1)
        torch.testing.assert_close(grad, other_grad)
    else:
        torch.distributed.send(grad, dst=0)

    cleanup()


def test_ddp_gradient_sync():
    run_distributed(_test_ddp_gradient_sync, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k ddp`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement SimpleDDP**

```python
# parallelism/data_parallel/ddp.py
"""
Distributed Data Parallelism (DDP).

Each rank has a full copy of the model and processes a different data shard.
After backward, gradients are all-reduced (averaged) across ranks, so every
rank applies the same update and stays in sync.

DDP is the simplest distributed strategy:
  1. Replicate model on all ranks
  2. Each rank processes its local batch
  3. All-reduce gradients after backward
  4. All ranks apply the same optimizer step

This is a minimal implementation. PyTorch's torch.nn.parallel.DistributedDataParallel
is more sophisticated (gradient bucketing, communication overlap with computation).
"""
import torch
import torch.nn as nn
import torch.distributed as dist


class SimpleDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        # Register backward hook to all-reduce gradients
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._sync_grad)

    def _sync_grad(self, param: torch.Tensor):
        """All-reduce gradient after it's computed."""
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(dist.get_world_size())

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k ddp`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/data_parallel/ddp.py parallelism/data_parallel/tests/test_data_parallel.py
git commit -m "feat: add simple Distributed Data Parallelism (DDP)"
```

---

## Task 10: ZeRO (Zero Redundancy Optimizer)

**Files:**
- Create: `parallelism/data_parallel/zero.py`
- Modify: `parallelism/data_parallel/tests/test_data_parallel.py`

- [ ] **Step 1: Add failing tests**

Append to `parallelism/data_parallel/tests/test_data_parallel.py`:

```python
def _test_zero_stage1_shards_optimizer(rank, world_size):
    setup(rank, world_size)
    from parallelism.data_parallel.zero import ZeROStage1

    torch.manual_seed(42)
    model = torch.nn.Linear(8, 4, bias=False)
    torch.distributed.broadcast(model.weight.data, src=0)

    zero = ZeROStage1(model, world_size, rank)
    # Each rank should only own a shard of the optimizer states
    assert zero.local_param_count < sum(p.numel() for p in model.parameters())

    cleanup()


def _test_zero_stage2_shards_gradients(rank, world_size):
    setup(rank, world_size)
    from parallelism.data_parallel.zero import ZeROStage2

    torch.manual_seed(42)
    model = torch.nn.Linear(8, 4, bias=False)
    torch.distributed.broadcast(model.weight.data, src=0)

    zero = ZeROStage2(model, world_size, rank)
    x = torch.randn(4, 8)
    out = model(x)
    out.sum().backward()

    # Reduce-scatter gradients: each rank gets a shard
    zero.reduce_scatter_gradients()
    # Verify this rank only holds its gradient shard
    assert zero.local_grad_shard is not None

    cleanup()


def test_zero_stage1():
    run_distributed(_test_zero_stage1_shards_optimizer, world_size=2)


def test_zero_stage2():
    run_distributed(_test_zero_stage2_shards_gradients, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k zero`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement ZeRO**

```python
# parallelism/data_parallel/zero.py
"""
ZeRO: Zero Redundancy Optimizer (Rajbhandari et al., 2020).

Standard DDP replicates optimizer states, gradients, and parameters on every rank.
ZeRO shards these across ranks to reduce memory:

  Stage 1: Shard optimizer states (e.g., Adam momentum + variance)
            Memory saved: ~4x for Adam (from 12 bytes/param → 4 + 8/P per param)
  Stage 2: + Shard gradients (reduce-scatter instead of all-reduce)
            Memory saved: gradients stored only for local shard
  Stage 3: + Shard parameters (all-gather params on demand for forward/backward)
            Memory saved: each rank stores only 1/P of everything

Trade-off: more communication as stage increases, but memory per GPU decreases.
"""
import torch
import torch.nn as nn
import torch.distributed as dist


class ZeROStage1:
    """ZeRO Stage 1: shard optimizer states across ranks."""

    def __init__(self, model: nn.Module, world_size: int, rank: int):
        self.model = model
        self.world_size = world_size
        self.rank = rank

        # Flatten all parameters into one vector for easy sharding
        all_params = torch.cat([p.data.flatten() for p in model.parameters()])
        total = all_params.numel()
        self.shard_size = (total + world_size - 1) // world_size

        # This rank only manages optimizer states for its shard
        start = rank * self.shard_size
        end = min(start + self.shard_size, total)
        self.local_param_count = end - start

        # In a real implementation, you'd create Adam states only for this shard
        self.local_shard = all_params[start:end].clone()


class ZeROStage2:
    """ZeRO Stage 2: shard optimizer states + gradients."""

    def __init__(self, model: nn.Module, world_size: int, rank: int):
        self.model = model
        self.world_size = world_size
        self.rank = rank
        self.local_grad_shard: torch.Tensor | None = None

        total = sum(p.numel() for p in model.parameters())
        self.shard_size = (total + world_size - 1) // world_size

    def reduce_scatter_gradients(self):
        """Replace all-reduce with reduce-scatter: each rank gets its gradient shard."""
        # Flatten all gradients
        all_grads = torch.cat(
            [p.grad.flatten() for p in self.model.parameters() if p.grad is not None]
        )

        # Pad to be evenly divisible
        padded_size = self.shard_size * self.world_size
        if all_grads.numel() < padded_size:
            all_grads = torch.cat(
                [all_grads, torch.zeros(padded_size - all_grads.numel())]
            )

        # Reduce-scatter: sum gradients across ranks, scatter shards
        output = torch.zeros(self.shard_size, dtype=all_grads.dtype)
        input_list = list(all_grads.chunk(self.world_size))
        dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)

        self.local_grad_shard = output
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k zero`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/data_parallel/zero.py parallelism/data_parallel/tests/test_data_parallel.py
git commit -m "feat: add ZeRO Stage 1 and Stage 2"
```

---

## Task 11: FSDP (Fully Sharded Data Parallel)

**Files:**
- Create: `parallelism/data_parallel/fsdp.py`
- Modify: `parallelism/data_parallel/tests/test_data_parallel.py`

- [ ] **Step 1: Add failing tests**

Append to `parallelism/data_parallel/tests/test_data_parallel.py`:

```python
def _test_fsdp_forward(rank, world_size):
    setup(rank, world_size)
    from parallelism.data_parallel.fsdp import SimpleFSDP

    torch.manual_seed(42)
    model = torch.nn.Linear(8, 4, bias=False)
    torch.distributed.broadcast(model.weight.data, src=0)

    fsdp = SimpleFSDP(model, world_size, rank)

    # After sharding, each rank stores only its shard
    assert fsdp.local_shard.numel() < model.weight.numel()

    # Forward should still produce correct output (all-gathers params internally)
    x = torch.randn(2, 8)
    torch.distributed.broadcast(x, src=0)
    out = fsdp(x)
    # All ranks should get the same output
    expected = model(x)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)

    cleanup()


def test_fsdp_forward():
    run_distributed(_test_fsdp_forward, world_size=2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k fsdp`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement SimpleFSDP**

```python
# parallelism/data_parallel/fsdp.py
"""
Fully Sharded Data Parallel (FSDP) — ZeRO Stage 3.

The most aggressive sharding: parameters themselves are split across ranks.
Each rank stores only 1/P of the model parameters.

Forward: all-gather parameters → compute → discard gathered params
Backward: all-gather parameters → compute gradients → reduce-scatter gradients

Memory per rank: O(params/P) instead of O(params).
Communication: 2x all-gather (forward + backward) + 1x reduce-scatter.

This is a simplified single-layer FSDP for educational purposes.
PyTorch's FSDP handles wrapping, mixed precision, and communication overlap.
"""
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F


class SimpleFSDP(nn.Module):
    """FSDP wrapper for a single nn.Linear layer (educational)."""

    def __init__(self, module: nn.Linear, world_size: int, rank: int):
        super().__init__()
        self.world_size = world_size
        self.rank = rank
        self.out_features = module.out_features
        self.in_features = module.in_features

        # Shard the weight across ranks
        flat_weight = module.weight.data.flatten()
        shard_size = (flat_weight.numel() + world_size - 1) // world_size
        # Pad to even size
        if flat_weight.numel() < shard_size * world_size:
            flat_weight = torch.cat(
                [flat_weight, torch.zeros(shard_size * world_size - flat_weight.numel())]
            )
        self.shard_size = shard_size
        self.local_shard = nn.Parameter(
            flat_weight[rank * shard_size : (rank + 1) * shard_size]
        )
        self.total_numel = module.weight.numel()

    def _all_gather_weight(self) -> torch.Tensor:
        """Reconstruct full weight from shards across all ranks."""
        gathered = [torch.zeros_like(self.local_shard) for _ in range(self.world_size)]
        dist.all_gather(gathered, self.local_shard)
        full_flat = torch.cat(gathered)
        return full_flat[: self.total_numel].view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # All-gather to reconstruct full weight
        full_weight = self._all_gather_weight()
        # Compute forward
        return F.linear(x, full_weight)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest parallelism/data_parallel/tests/test_data_parallel.py -v -k fsdp`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add parallelism/data_parallel/fsdp.py parallelism/data_parallel/tests/test_data_parallel.py
git commit -m "feat: add FSDP (Fully Sharded Data Parallel / ZeRO Stage 3)"
```
