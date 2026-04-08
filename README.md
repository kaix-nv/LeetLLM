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
