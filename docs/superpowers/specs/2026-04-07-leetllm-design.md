# LeetLLM Design Spec

**Date:** 2026-04-07
**Status:** Draft

## Overview

LeetLLM is an educational repository implementing all major components of a large language model from scratch. Each component is a standalone, clean PyTorch `nn.Module` with optional CuTe DSL (CUTLASS) kernel implementations. Target audience: ML engineers who understand transformers conceptually and want clean reference implementations.

## Goals

- Clean, self-documenting reference implementations of every major LLM component
- CuTe DSL kernel versions for performance-critical components showing GPU-level details
- Each component is standalone and importable — no hidden dependencies between components
- Tests serve as both verification and usage examples
- Examples show how components compose into real models

## Non-Goals

- Production training framework (no optimizer, scheduler, training loop)
- Notebook-driven tutorials
- Raw CUDA C++ kernels (CuTe DSL only)

## Repository Structure

```
LeetLLM/
├── README.md
├── setup.py
├── requirements.txt
├── third_party/
│   └── cutlass/                  # Git submodule (CUTLASS 3.x for CuTe)
│
├── architecture/
│   ├── attention/
│   │   ├── README.md
│   │   ├── mha.py                # Multi-Head Attention
│   │   ├── gqa.py                # Grouped-Query Attention / MQA
│   │   ├── flash_attention.py    # Flash Attention (PyTorch)
│   │   ├── flash_attention.cu    # Flash Attention (CuTe DSL)
│   │   ├── kv_cache.py           # KV Cache
│   │   └── tests/
│   │
│   ├── positional/
│   │   ├── README.md
│   │   ├── rope.py               # Rotary Position Embeddings
│   │   ├── rope.cu               # RoPE (CuTe DSL)
│   │   ├── alibi.py              # ALiBi
│   │   ├── learned.py            # Learned positional embeddings
│   │   └── tests/
│   │
│   ├── ffn/
│   │   ├── README.md
│   │   ├── swiglu.py             # SwiGLU FFN
│   │   ├── geglu.py              # GeGLU FFN
│   │   └── tests/
│   │
│   ├── moe/
│   │   ├── README.md
│   │   ├── moe.py                # Full MoE layer
│   │   ├── routing.py            # Top-k gating, load balancing
│   │   ├── expert.py             # Expert FFN
│   │   └── tests/
│   │
│   ├── norm/
│   │   ├── README.md
│   │   ├── rmsnorm.py            # RMSNorm
│   │   ├── rmsnorm.cu            # RMSNorm (CuTe DSL)
│   │   ├── layernorm.py          # LayerNorm
│   │   └── tests/
│   │
│   ├── embedding/
│   │   ├── README.md
│   │   ├── embedding.py          # Token embedding + weight-tied LM head
│   │   └── tests/
│   │
│   ├── softmax/
│   │   ├── README.md
│   │   ├── softmax.py            # Numerically stable + online softmax
│   │   ├── softmax.cu            # Softmax (CuTe DSL)
│   │   └── tests/
│   │
│   ├── tokenizer/
│   │   ├── README.md
│   │   ├── bpe.py                # BPE from scratch
│   │   └── tests/
│   │
│   └── transformer/
│       ├── README.md
│       ├── block.py              # Single transformer block (pre-norm)
│       ├── model.py              # Full model assembly
│       └── tests/
│
├── parallelism/
│   ├── comm/
│   │   ├── README.md
│   │   ├── all_reduce.py         # All-reduce
│   │   ├── all_gather.py         # All-gather
│   │   ├── reduce_scatter.py     # Reduce-scatter
│   │   ├── all_to_all.py         # All-to-all
│   │   └── tests/
│   │
│   ├── tensor_parallel/
│   │   ├── README.md
│   │   ├── column_parallel.py    # Column-parallel linear
│   │   ├── row_parallel.py       # Row-parallel linear
│   │   └── tests/
│   │
│   ├── pipeline_parallel/
│   │   ├── README.md
│   │   ├── gpipe.py              # GPipe schedule
│   │   ├── 1f1b.py               # 1F1B schedule
│   │   └── tests/
│   │
│   ├── expert_parallel/
│   │   ├── README.md
│   │   ├── expert_parallel.py    # Expert parallelism
│   │   └── tests/
│   │
│   ├── sequence_parallel/
│   │   ├── README.md
│   │   ├── sequence_parallel.py  # Sequence parallelism
│   │   ├── context_parallel.py   # Context parallelism
│   │   └── tests/
│   │
│   └── data_parallel/
│       ├── README.md
│       ├── ddp.py                # Distributed Data Parallel
│       ├── zero.py               # ZeRO Stage 1/2/3
│       ├── fsdp.py               # Fully Sharded Data Parallel
│       └── tests/
│
├── inference/
│   ├── kv_cache/
│   │   ├── README.md
│   │   ├── paged_attention.py    # Paged attention (PyTorch)
│   │   ├── paged_attention.cu    # Paged attention (CuTe DSL)
│   │   ├── prefix_cache.py       # Prefix caching
│   │   └── tests/
│   │
│   ├── batching/
│   │   ├── README.md
│   │   ├── continuous_batching.py
│   │   ├── chunked_prefill.py
│   │   └── tests/
│   │
│   ├── quantization/
│   │   ├── README.md
│   │   ├── int8.py               # INT8 quantization
│   │   ├── int4.py               # INT4 quantization
│   │   ├── fp8.py                # FP8 quantization
│   │   ├── gptq.py               # GPTQ
│   │   ├── awq.py                # AWQ
│   │   └── tests/
│   │
│   ├── speculative/
│   │   ├── README.md
│   │   ├── speculative_decoding.py
│   │   └── tests/
│   │
│   └── sampling/
│       ├── README.md
│       ├── sampling.py           # Top-k, top-p, temperature
│       ├── beam_search.py        # Beam search
│       └── tests/
│
└── examples/
    ├── mini_gpt/
    │   ├── README.md
    │   ├── model.py              # Assembles components into small GPT
    │   └── generate.py           # Autoregressive generation demo
    │
    └── inference_demo/
        ├── README.md
        └── demo.py               # Paged attention + batching + speculative decoding
```

## Component Implementation Pattern

Every component follows a consistent structure:

### PyTorch Module (`*.py`)
- Pure `torch.nn.Module` subclass (or standalone function where appropriate)
- No external dependencies beyond PyTorch
- Inline comments only where the math is non-obvious
- One concept per file, typically 50-200 lines

### CuTe DSL Kernel (`*.cu`)
- Written with CUTLASS CuTe abstractions (layouts, partitions, TiledMMA)
- PyTorch C++ extension binding so it's a drop-in replacement for the PyTorch version
- Comments explain memory layout, tiling strategy, and GPU-specific decisions

### README per Component
- What this component does (1-2 sentences)
- The core math/algorithm (equations or pseudocode)
- Key design choices and why
- Paper references
- Relationship to other components in the repo

### Tests
- Correctness: CuTe kernel output matches PyTorch output within tolerance
- Shape tests: verify output dimensions for various input configs
- Edge cases: empty sequences, single head, batch size 1, etc.
- Tests double as usage examples

## Build System

### `setup.py` with `torch.utils.cpp_extension.BuildExtension`
- CUTLASS included as git submodule under `third_party/cutlass/`
- Kernels are optional — all PyTorch implementations work standalone

### Usage Modes
1. **PyTorch-only:** `pip install -e .` — works on CPU or GPU, no compilation needed
2. **With CuTe kernels:** `pip install -e . --config-settings="--build-option=--cuda"` — compiles `.cu` files, requires CUTLASS submodule

### Requirements
- Python 3.10+
- PyTorch 2.0+
- CUDA Toolkit 12.0+ (for kernel builds)
- CUTLASS 3.x (git submodule, for CuTe)
- pytest (for tests)

## Examples

### `examples/mini_gpt/`
Assembles architecture components into a small GPT-2-style model:
- `model.py` — wires together embedding, transformer block (attention + RoPE + RMSNorm + SwiGLU FFN), LM head
- `generate.py` — autoregressive generation with KV cache + sampling
- Demonstrates how standalone components compose into a full model

### `examples/inference_demo/`
Shows the inference stack working together:
- `demo.py` — paged attention + continuous batching + speculative decoding on a toy model
- Demonstrates how inference components compose into a serving pipeline

Both examples are minimal — just enough to show composition, not production code.

## Component Index

### Architecture (11 components)
| Component | PyTorch | CuTe | Description |
|-----------|---------|------|-------------|
| MHA | `mha.py` | - | Multi-Head Attention |
| GQA/MQA | `gqa.py` | - | Grouped-Query / Multi-Query Attention |
| Flash Attention | `flash_attention.py` | `flash_attention.cu` | Tiled attention with online softmax |
| KV Cache | `kv_cache.py` | - | Key-value cache for autoregressive decoding |
| RoPE | `rope.py` | `rope.cu` | Rotary Position Embeddings |
| ALiBi | `alibi.py` | - | Attention with Linear Biases |
| Learned PE | `learned.py` | - | Learned positional embeddings |
| SwiGLU | `swiglu.py` | - | SwiGLU feed-forward network |
| GeGLU | `geglu.py` | - | GeGLU feed-forward network |
| MoE | `moe.py` | - | Mixture of Experts with top-k routing |
| RMSNorm | `rmsnorm.py` | `rmsnorm.cu` | Root Mean Square Normalization |
| LayerNorm | `layernorm.py` | - | Layer Normalization |
| Embedding | `embedding.py` | - | Token embedding + weight-tied LM head |
| Softmax | `softmax.py` | `softmax.cu` | Numerically stable + online softmax |
| BPE Tokenizer | `bpe.py` | - | Byte-Pair Encoding from scratch |
| Transformer Block | `block.py` | - | Single pre-norm transformer block |
| Full Model | `model.py` | - | Complete model assembly |

### Parallelism (6 areas)
| Component | Files | Description |
|-----------|-------|-------------|
| Communication | `all_reduce.py`, `all_gather.py`, `reduce_scatter.py`, `all_to_all.py` | NCCL-backed communication primitives |
| Tensor Parallel | `column_parallel.py`, `row_parallel.py` | Column/row parallel linear layers |
| Pipeline Parallel | `gpipe.py`, `1f1b.py` | GPipe and 1F1B schedules |
| Expert Parallel | `expert_parallel.py` | Expert parallelism for MoE |
| Sequence Parallel | `sequence_parallel.py`, `context_parallel.py` | Sequence and context parallelism |
| Data Parallel | `ddp.py`, `zero.py`, `fsdp.py` | DDP, ZeRO 1/2/3, FSDP |

### Inference (5 areas)
| Component | PyTorch | CuTe | Description |
|-----------|---------|------|-------------|
| Paged Attention | `paged_attention.py` | `paged_attention.cu` | Paged KV cache management |
| Prefix Cache | `prefix_cache.py` | - | Prefix caching for shared prompts |
| Continuous Batching | `continuous_batching.py` | - | Dynamic request batching |
| Chunked Prefill | `chunked_prefill.py` | - | Chunked prefill scheduling |
| Quantization | `int8.py`, `int4.py`, `fp8.py`, `gptq.py`, `awq.py` | - | Weight/activation quantization |
| Speculative Decoding | `speculative_decoding.py` | - | Draft-verify speculative decoding |
| Sampling | `sampling.py`, `beam_search.py` | - | Top-k, top-p, temperature, beam search |
