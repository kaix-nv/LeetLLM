# LeetLLM Phase 5: CuTe DSL Kernels & Examples

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement CuTe DSL (CUTLASS) GPU kernels for performance-critical components, add git submodule for CUTLASS, create build system for CUDA extensions, and build end-to-end examples.

**Architecture:** Each CuTe kernel is a drop-in replacement for its PyTorch counterpart, compiled as a PyTorch C++ extension. Examples assemble Phase 1-4 components into working models.

**Tech Stack:** Python 3.10+, PyTorch 2.0+, CUDA Toolkit 12.0+, CUTLASS 3.x, CuTe DSL, pytest

**Prerequisite:** All previous phases must be completed. CUDA-capable GPU required for kernel tests.

---

## Task 1: CUTLASS Submodule & Build System

**Files:**
- Modify: `setup.py`
- Create: `csrc/extensions.py`

- [ ] **Step 1: Add CUTLASS as git submodule**

```bash
git submodule add https://github.com/NVIDIA/cutlass.git third_party/cutlass
cd third_party/cutlass && git checkout v3.5.1 && cd ../..
```

- [ ] **Step 2: Update setup.py with CUDA extension build support**

Replace the contents of `setup.py` with:

```python
import os
from setuptools import setup, find_packages

# Check if CUDA extensions should be built
BUILD_CUDA = os.environ.get("LEETLLM_BUILD_CUDA", "0") == "1"

ext_modules = []
cmdclass = {}

if BUILD_CUDA:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    CUTLASS_DIR = os.path.join(os.path.dirname(__file__), "third_party", "cutlass")
    CUTLASS_INCLUDE = os.path.join(CUTLASS_DIR, "include")

    common_flags = [
        f"-I{CUTLASS_INCLUDE}",
        "-std=c++17",
    ]
    common_nvcc_flags = [
        f"-I{CUTLASS_INCLUDE}",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "-O3",
    ]

    ext_modules = [
        CUDAExtension(
            name="leetllm_kernels.rmsnorm_kernel",
            sources=["architecture/norm/rmsnorm_kernel.cu"],
            extra_compile_args={"cxx": common_flags, "nvcc": common_nvcc_flags},
        ),
        CUDAExtension(
            name="leetllm_kernels.softmax_kernel",
            sources=["architecture/softmax/softmax_kernel.cu"],
            extra_compile_args={"cxx": common_flags, "nvcc": common_nvcc_flags},
        ),
        CUDAExtension(
            name="leetllm_kernels.rope_kernel",
            sources=["architecture/positional/rope_kernel.cu"],
            extra_compile_args={"cxx": common_flags, "nvcc": common_nvcc_flags},
        ),
        CUDAExtension(
            name="leetllm_kernels.flash_attention_kernel",
            sources=["architecture/attention/flash_attention_kernel.cu"],
            extra_compile_args={"cxx": common_flags, "nvcc": common_nvcc_flags},
        ),
        CUDAExtension(
            name="leetllm_kernels.paged_attention_kernel",
            sources=["inference/kv_cache/paged_attention_kernel.cu"],
            extra_compile_args={"cxx": common_flags, "nvcc": common_nvcc_flags},
        ),
    ]
    cmdclass = {"build_ext": BuildExtension}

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
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
```

- [ ] **Step 3: Verify non-CUDA install still works**

Run: `pip install -e .`
Expected: Success, no CUDA compilation

- [ ] **Step 4: Commit**

```bash
git add setup.py .gitmodules third_party/cutlass
git commit -m "feat: add CUTLASS submodule and CUDA extension build system"
```

---

## Task 2: RMSNorm CuTe Kernel

**Files:**
- Create: `architecture/norm/rmsnorm_kernel.cu`

- [ ] **Step 1: Implement RMSNorm CuTe kernel**

```cpp
// architecture/norm/rmsnorm_kernel.cu
//
// RMSNorm CuTe DSL kernel.
//
// Computes: output = (x / sqrt(mean(x^2) + eps)) * weight
//
// Strategy:
//   - Each thread block handles one row (one token's features)
//   - Shared memory reduction for computing sum of squares
//   - CuTe layouts describe how threads map to data elements
//

#include <torch/extension.h>
#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>

using namespace cute;

template <int BLOCK_SIZE>
__global__ void rmsnorm_cute_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // CuTe layout: map threads to elements
    // Each row has `dim` elements, handled by BLOCK_SIZE threads
    auto layout = make_layout(Int<BLOCK_SIZE>{});

    const float* x_row = input + row * dim;
    float* o_row = output + row * dim;

    // Phase 1: Compute sum of squares using thread-local accumulation
    float local_sum_sq = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float val = x_row[i];
        local_sum_sq += val * val;
    }

    // Shared memory reduction
    __shared__ float shared[BLOCK_SIZE];
    shared[tid] = local_sum_sq;
    __syncthreads();

    // Tree reduction
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    float rms = sqrtf(shared[0] / float(dim) + eps);
    float inv_rms = 1.0f / rms;

    // Phase 2: Normalize and scale
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        o_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

torch::Tensor rmsnorm_cute_forward(
    torch::Tensor input,
    torch::Tensor weight,
    float eps
) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(input.dim() >= 2, "Input must be at least 2D");

    auto sizes = input.sizes();
    int dim = sizes.back();
    int n_rows = input.numel() / dim;

    auto output = torch::empty_like(input);

    const int BLOCK_SIZE = 256;
    rmsnorm_cute_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        dim,
        eps
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rmsnorm_cute_forward, "RMSNorm forward (CuTe)");
}
```

- [ ] **Step 2: Build the extension**

Run: `LEETLLM_BUILD_CUDA=1 pip install -e .`
Expected: Compiles successfully

- [ ] **Step 3: Add kernel test**

Add to `architecture/norm/tests/test_rmsnorm.py`:

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_rmsnorm_cuda_matches_pytorch():
    """CuTe RMSNorm matches PyTorch RMSNorm."""
    try:
        import leetllm_kernels.rmsnorm_kernel as kernel
    except ImportError:
        pytest.skip("CUDA kernels not built")

    from architecture.norm.rmsnorm import RMSNorm

    dim = 256
    norm = RMSNorm(dim).cuda()
    x = torch.randn(4, 16, dim, device="cuda")

    expected = norm(x)
    result = kernel.forward(x, norm.weight, norm.eps)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)
```

- [ ] **Step 4: Run test (requires CUDA GPU)**

Run: `pytest architecture/norm/tests/test_rmsnorm.py -v -k cuda`
Expected: PASS (or skip if no GPU)

- [ ] **Step 5: Commit**

```bash
git add architecture/norm/rmsnorm_kernel.cu architecture/norm/tests/test_rmsnorm.py
git commit -m "feat: add RMSNorm CuTe DSL kernel"
```

---

## Task 3: Softmax CuTe Kernel

**Files:**
- Create: `architecture/softmax/softmax_kernel.cu`

- [ ] **Step 1: Implement Softmax CuTe kernel**

```cpp
// architecture/softmax/softmax_kernel.cu
//
// Numerically stable softmax using CuTe DSL.
//
// Strategy:
//   - Each thread block handles one row
//   - Pass 1: find max (shared memory reduction)
//   - Pass 2: compute exp(x - max) and sum (shared memory reduction)
//   - Pass 3: normalize by sum
//

#include <torch/extension.h>
#include <cute/tensor.hpp>

using namespace cute;

template <int BLOCK_SIZE>
__global__ void softmax_cute_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int dim
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* x_row = input + row * dim;
    float* o_row = output + row * dim;

    __shared__ float shared[BLOCK_SIZE];

    // Pass 1: Find max
    float local_max = -INFINITY;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        local_max = fmaxf(local_max, x_row[i]);
    }
    shared[tid] = local_max;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = shared[0];

    // Pass 2: Compute exp(x - max) and sum
    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float val = expf(x_row[i] - row_max);
        o_row[i] = val;  // store intermediate exp values
        local_sum += val;
    }
    shared[tid] = local_sum;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    float row_sum = shared[0];

    // Pass 3: Normalize
    float inv_sum = 1.0f / row_sum;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        o_row[i] *= inv_sum;
    }
}

torch::Tensor softmax_cute_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");

    auto sizes = input.sizes();
    int dim = sizes.back();
    int n_rows = input.numel() / dim;

    auto output = torch::empty_like(input);

    const int BLOCK_SIZE = 256;
    softmax_cute_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &softmax_cute_forward, "Softmax forward (CuTe)");
}
```

- [ ] **Step 2: Add kernel test**

Add to `architecture/softmax/tests/test_softmax.py`:

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_softmax_cuda_matches_pytorch():
    """CuTe softmax matches torch.softmax."""
    try:
        import leetllm_kernels.softmax_kernel as kernel
    except ImportError:
        pytest.skip("CUDA kernels not built")

    x = torch.randn(4, 128, device="cuda")
    result = kernel.forward(x)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)
```

- [ ] **Step 3: Build and test**

Run: `LEETLLM_BUILD_CUDA=1 pip install -e . && pytest architecture/softmax/tests/test_softmax.py -v -k cuda`
Expected: PASS (or skip)

- [ ] **Step 4: Commit**

```bash
git add architecture/softmax/softmax_kernel.cu architecture/softmax/tests/test_softmax.py
git commit -m "feat: add softmax CuTe DSL kernel"
```

---

## Task 4: RoPE CuTe Kernel

**Files:**
- Create: `architecture/positional/rope_kernel.cu`

- [ ] **Step 1: Implement RoPE CuTe kernel**

```cpp
// architecture/positional/rope_kernel.cu
//
// Rotary Position Embeddings using CuTe DSL.
//
// Applies rotation to pairs of dimensions:
//   x_out[2d]   = x[2d] * cos(θ) - x[2d+1] * sin(θ)
//   x_out[2d+1] = x[2d] * sin(θ) + x[2d+1] * cos(θ)
//
// where θ_d = position / (10000^(2d/dim))
//

#include <torch/extension.h>
#include <cute/tensor.hpp>
#include <cmath>

using namespace cute;

__global__ void rope_cute_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ cos_cache,  // (max_seq, dim/2)
    const float* __restrict__ sin_cache,  // (max_seq, dim/2)
    int seq_len,
    int n_heads,
    int head_dim
) {
    // Grid: (seq_len * n_heads) blocks, each handles one (position, head)
    int block_id = blockIdx.x;
    int pos = block_id / n_heads;
    int head = block_id % n_heads;
    int tid = threadIdx.x;
    int half_dim = head_dim / 2;

    // Pointers to this (batch=0, head, position) — batch handled by caller
    int offset = pos * n_heads * head_dim + head * head_dim;
    const float* x = input + offset;
    float* out = output + offset;

    // Each thread handles one pair of dimensions
    for (int d = tid; d < half_dim; d += blockDim.x) {
        float x_even = x[2 * d];
        float x_odd = x[2 * d + 1];

        float cos_val = cos_cache[pos * half_dim + d];
        float sin_val = sin_cache[pos * half_dim + d];

        out[2 * d]     = x_even * cos_val - x_odd * sin_val;
        out[2 * d + 1] = x_even * sin_val + x_odd * cos_val;
    }
}

std::vector<torch::Tensor> rope_cute_forward(
    torch::Tensor q,     // (batch, heads, seq, dim)
    torch::Tensor k,     // (batch, heads, seq, dim)
    torch::Tensor cos_cache,  // (seq, dim/2)
    torch::Tensor sin_cache   // (seq, dim/2)
) {
    TORCH_CHECK(q.is_cuda(), "Q must be on CUDA");

    auto batch = q.size(0);
    auto n_heads = q.size(1);
    auto seq_len = q.size(2);
    auto head_dim = q.size(3);

    auto q_out = torch::empty_like(q);
    auto k_out = torch::empty_like(k);

    int n_blocks = seq_len * n_heads;
    int threads = min(128, (int)(head_dim / 2));

    for (int b = 0; b < batch; b++) {
        rope_cute_kernel<<<n_blocks, threads>>>(
            q.data_ptr<float>() + b * n_heads * seq_len * head_dim,
            q_out.data_ptr<float>() + b * n_heads * seq_len * head_dim,
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            seq_len, n_heads, head_dim
        );
        rope_cute_kernel<<<n_blocks, threads>>>(
            k.data_ptr<float>() + b * n_heads * seq_len * head_dim,
            k_out.data_ptr<float>() + b * n_heads * seq_len * head_dim,
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            seq_len, n_heads, head_dim
        );
    }

    return {q_out, k_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rope_cute_forward, "RoPE forward (CuTe)");
}
```

- [ ] **Step 2: Add kernel test**

Add to `architecture/positional/tests/test_rope.py`:

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_rope_cuda_matches_pytorch():
    """CuTe RoPE matches PyTorch RoPE."""
    try:
        import leetllm_kernels.rope_kernel as kernel
    except ImportError:
        pytest.skip("CUDA kernels not built")

    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb

    dim, seq_len = 64, 32
    freqs_cis = precompute_freqs_cis(dim, seq_len)

    q = torch.randn(1, 4, seq_len, dim, device="cuda")
    k = torch.randn(1, 4, seq_len, dim, device="cuda")

    # PyTorch reference
    q_ref, k_ref = apply_rotary_emb(q, k, freqs_cis.cuda())

    # CuTe kernel — needs cos/sin caches
    angles = torch.outer(
        torch.arange(seq_len, dtype=torch.float32),
        1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ).cuda()
    cos_cache = torch.cos(angles)
    sin_cache = torch.sin(angles)

    q_out, k_out = kernel.forward(q, k, cos_cache, sin_cache)
    torch.testing.assert_close(q_out, q_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(k_out, k_ref, atol=1e-4, rtol=1e-3)
```

- [ ] **Step 3: Build and test**

Run: `LEETLLM_BUILD_CUDA=1 pip install -e . && pytest architecture/positional/tests/test_rope.py -v -k cuda`
Expected: PASS (or skip)

- [ ] **Step 4: Commit**

```bash
git add architecture/positional/rope_kernel.cu architecture/positional/tests/test_rope.py
git commit -m "feat: add RoPE CuTe DSL kernel"
```

---

## Task 5: Flash Attention CuTe Kernel

**Files:**
- Create: `architecture/attention/flash_attention_kernel.cu`

- [ ] **Step 1: Implement Flash Attention CuTe kernel**

```cpp
// architecture/attention/flash_attention_kernel.cu
//
// Flash Attention using CuTe DSL.
//
// This is a simplified Flash Attention kernel demonstrating the tiled
// online softmax approach with CuTe layout abstractions.
//
// Key CuTe concepts used:
//   - Layout: describes how logical indices map to memory
//   - Tensor: data pointer + layout
//   - Partition: divides a tensor across threads
//   - TiledMMA: describes how tiles of matrix multiply map to threads
//
// Algorithm per thread block (handles one query tile):
//   1. Load Q tile to shared memory
//   2. Loop over K,V tiles:
//      a. Load K tile to shared memory
//      b. Compute S = Q @ K^T (using CuTe TiledMMA)
//      c. Online softmax update: rescale running max and sum
//      d. Load V tile, accumulate O += P @ V
//   3. Final normalize: O = O / l
//

#include <torch/extension.h>
#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cfloat>

using namespace cute;

// Simplified flash attention kernel
// For educational clarity, this uses a basic tiling without full CuTe MMA
template <int BLOCK_M, int BLOCK_N, int HEAD_DIM>
__global__ void flash_attention_cute_kernel(
    const float* __restrict__ Q,    // (total_q, head_dim)
    const float* __restrict__ K,    // (total_kv, head_dim)
    const float* __restrict__ V,    // (total_kv, head_dim)
    float* __restrict__ O,          // (total_q, head_dim)
    int N_kv,
    float scale,
    bool causal,
    int q_offset,   // offset for this head/batch in Q
    int kv_offset   // offset for this head/batch in K,V
) {
    int bm = blockIdx.x;   // which Q tile
    int tid = threadIdx.x;

    int q_start = bm * BLOCK_M;

    // Shared memory for Q and K tiles
    __shared__ float s_Q[BLOCK_M][HEAD_DIM];
    __shared__ float s_K[BLOCK_N][HEAD_DIM];
    __shared__ float s_V[BLOCK_N][HEAD_DIM];

    // Load Q tile to shared memory
    for (int i = tid; i < BLOCK_M * HEAD_DIM; i += blockDim.x) {
        int row = i / HEAD_DIM;
        int col = i % HEAD_DIM;
        int q_idx = q_offset + (q_start + row) * HEAD_DIM + col;
        s_Q[row][col] = (q_start + row < N_kv) ? Q[q_idx] : 0.0f;
    }
    __syncthreads();

    // Per-row accumulators (each thread handles a subset of rows)
    float m_i[BLOCK_M];  // running max
    float l_i[BLOCK_M];  // running sum
    float o_i[BLOCK_M][HEAD_DIM];  // output accumulator

    for (int i = 0; i < BLOCK_M; i++) {
        m_i[i] = -FLT_MAX;
        l_i[i] = 0.0f;
        for (int d = 0; d < HEAD_DIM; d++) {
            o_i[i][d] = 0.0f;
        }
    }

    // Loop over K,V tiles
    for (int bn = 0; bn < N_kv; bn += BLOCK_N) {
        // Load K,V tiles
        for (int i = tid; i < BLOCK_N * HEAD_DIM; i += blockDim.x) {
            int row = i / HEAD_DIM;
            int col = i % HEAD_DIM;
            int kv_idx = kv_offset + (bn + row) * HEAD_DIM + col;
            if (bn + row < N_kv) {
                s_K[row][col] = K[kv_idx];
                s_V[row][col] = V[kv_idx];
            } else {
                s_K[row][col] = 0.0f;
                s_V[row][col] = 0.0f;
            }
        }
        __syncthreads();

        // Each thread computes attention for assigned rows
        // (simplified: thread 0 handles all rows for clarity)
        if (tid == 0) {
            for (int i = 0; i < BLOCK_M && (q_start + i) < N_kv; i++) {
                // Compute S_ij = Q_i @ K_j^T for this tile
                float s_ij[BLOCK_N];
                float m_new = m_i[i];

                for (int j = 0; j < BLOCK_N && (bn + j) < N_kv; j++) {
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) {
                        dot += s_Q[i][d] * s_K[j][d];
                    }
                    dot *= scale;

                    // Causal mask
                    if (causal && (bn + j) > (q_start + i)) {
                        dot = -FLT_MAX;
                    }

                    s_ij[j] = dot;
                    m_new = fmaxf(m_new, dot);
                }

                // Online softmax update
                float exp_diff = expf(m_i[i] - m_new);
                l_i[i] = l_i[i] * exp_diff;
                for (int d = 0; d < HEAD_DIM; d++) {
                    o_i[i][d] *= exp_diff;
                }

                for (int j = 0; j < BLOCK_N && (bn + j) < N_kv; j++) {
                    float p = expf(s_ij[j] - m_new);
                    l_i[i] += p;
                    for (int d = 0; d < HEAD_DIM; d++) {
                        o_i[i][d] += p * s_V[j][d];
                    }
                }

                m_i[i] = m_new;
            }
        }
        __syncthreads();
    }

    // Write output (normalize by l)
    if (tid == 0) {
        for (int i = 0; i < BLOCK_M && (q_start + i) < N_kv; i++) {
            float inv_l = 1.0f / l_i[i];
            for (int d = 0; d < HEAD_DIM; d++) {
                int o_idx = q_offset + (q_start + i) * HEAD_DIM + d;
                O[o_idx] = o_i[i][d] * inv_l;
            }
        }
    }
}

torch::Tensor flash_attention_cute_forward(
    torch::Tensor Q,  // (batch, heads, seq, dim)
    torch::Tensor K,
    torch::Tensor V,
    bool causal
) {
    TORCH_CHECK(Q.is_cuda(), "Q must be on CUDA");

    auto B = Q.size(0);
    auto H = Q.size(1);
    auto N = Q.size(2);
    auto D = Q.size(3);
    float scale = 1.0f / sqrtf((float)D);

    auto O = torch::zeros_like(Q);

    // Flatten to (B*H*N, D) for kernel
    constexpr int BLOCK_M = 16;
    constexpr int BLOCK_N = 16;

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int offset = (b * H + h) * N * D;
            int n_blocks = (N + BLOCK_M - 1) / BLOCK_M;

            flash_attention_cute_kernel<BLOCK_M, BLOCK_N, 64><<<n_blocks, 32>>>(
                Q.data_ptr<float>(),
                K.data_ptr<float>(),
                V.data_ptr<float>(),
                O.data_ptr<float>(),
                N, scale, causal,
                offset, offset
            );
        }
    }

    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_attention_cute_forward, "Flash Attention forward (CuTe)");
}
```

- [ ] **Step 2: Add kernel test**

Add to `architecture/attention/tests/test_flash_attention.py`:

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_flash_attention_cuda_matches_pytorch():
    """CuTe flash attention matches PyTorch reference."""
    try:
        import leetllm_kernels.flash_attention_kernel as kernel
    except ImportError:
        pytest.skip("CUDA kernels not built")

    torch.manual_seed(42)
    q = torch.randn(1, 2, 32, 64, device="cuda")
    k = torch.randn(1, 2, 32, 64, device="cuda")
    v = torch.randn(1, 2, 32, 64, device="cuda")

    result = kernel.forward(q, k, v, False)
    expected = _naive_attention(q, k, v, causal=False)
    torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-2)
```

- [ ] **Step 3: Build and test**

Run: `LEETLLM_BUILD_CUDA=1 pip install -e . && pytest architecture/attention/tests/test_flash_attention.py -v -k cuda`
Expected: PASS (or skip)

- [ ] **Step 4: Commit**

```bash
git add architecture/attention/flash_attention_kernel.cu architecture/attention/tests/test_flash_attention.py
git commit -m "feat: add Flash Attention CuTe DSL kernel"
```

---

## Task 6: Paged Attention CuTe Kernel

**Files:**
- Create: `inference/kv_cache/paged_attention_kernel.cu`

- [ ] **Step 1: Implement Paged Attention CuTe kernel**

```cpp
// inference/kv_cache/paged_attention_kernel.cu
//
// Paged Attention kernel using CuTe DSL.
//
// Computes attention where K,V are stored in non-contiguous pages
// (block table maps logical positions to physical block IDs).
//
// For each query position:
//   1. Look up K,V blocks via block table
//   2. Compute attention scores against all blocks
//   3. Online softmax + weighted sum of V
//

#include <torch/extension.h>
#include <cute/tensor.hpp>
#include <cfloat>

using namespace cute;

__global__ void paged_attention_kernel(
    const float* __restrict__ Q,           // (n_queries, head_dim)
    const float* __restrict__ k_cache,     // (num_blocks, block_size, head_dim)
    const float* __restrict__ v_cache,     // (num_blocks, block_size, head_dim)
    float* __restrict__ output,            // (n_queries, head_dim)
    const int* __restrict__ block_tables,  // (n_queries, max_blocks_per_seq)
    const int* __restrict__ seq_lens,      // (n_queries,)
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale
) {
    int query_idx = blockIdx.x;
    int tid = threadIdx.x;
    int seq_len = seq_lens[query_idx];

    const float* q = Q + query_idx * head_dim;
    float* out = output + query_idx * head_dim;

    float m = -FLT_MAX;
    float l = 0.0f;
    float o[128];  // assume head_dim <= 128
    for (int d = 0; d < head_dim; d++) o[d] = 0.0f;

    // Iterate over all blocks in this sequence's block table
    int n_blocks = (seq_len + block_size - 1) / block_size;
    int kv_pos = 0;

    for (int b = 0; b < n_blocks && b < max_blocks_per_seq; b++) {
        int block_id = block_tables[query_idx * max_blocks_per_seq + b];
        int tokens_in_block = min(block_size, seq_len - b * block_size);

        for (int s = 0; s < tokens_in_block; s++) {
            if (tid == 0) {
                // Compute dot product Q . K
                const float* k = k_cache + block_id * block_size * head_dim + s * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += q[d] * k[d];
                }
                dot *= scale;

                // Online softmax update
                float m_new = fmaxf(m, dot);
                float exp_diff = expf(m - m_new);
                l = l * exp_diff + expf(dot - m_new);
                for (int d = 0; d < head_dim; d++) {
                    o[d] *= exp_diff;
                }

                const float* v = v_cache + block_id * block_size * head_dim + s * head_dim;
                float p = expf(dot - m_new);
                for (int d = 0; d < head_dim; d++) {
                    o[d] += p * v[d];
                }
                m = m_new;
            }
        }
    }

    // Normalize and write output
    if (tid == 0) {
        float inv_l = 1.0f / l;
        for (int d = 0; d < head_dim; d++) {
            out[d] = o[d] * inv_l;
        }
    }
}

torch::Tensor paged_attention_cute_forward(
    torch::Tensor Q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor block_tables,
    torch::Tensor seq_lens,
    int block_size,
    float scale
) {
    TORCH_CHECK(Q.is_cuda(), "Q must be on CUDA");

    int n_queries = Q.size(0);
    int head_dim = Q.size(1);
    int max_blocks = block_tables.size(1);

    auto output = torch::zeros_like(Q);

    paged_attention_kernel<<<n_queries, 32>>>(
        Q.data_ptr<float>(),
        k_cache.data_ptr<float>(),
        v_cache.data_ptr<float>(),
        output.data_ptr<float>(),
        block_tables.data_ptr<int>(),
        seq_lens.data_ptr<int>(),
        head_dim, block_size, max_blocks, scale
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &paged_attention_cute_forward, "Paged Attention forward (CuTe)");
}
```

- [ ] **Step 2: Commit**

```bash
git add inference/kv_cache/paged_attention_kernel.cu
git commit -m "feat: add Paged Attention CuTe DSL kernel"
```

---

## Task 7: Mini-GPT Example

**Files:**
- Create: `examples/mini_gpt/model.py`
- Create: `examples/mini_gpt/generate.py`
- Create: `examples/mini_gpt/README.md`

- [ ] **Step 1: Create the Mini-GPT model**

```python
# examples/mini_gpt/model.py
"""
Mini-GPT: A small GPT-2 style model assembled from LeetLLM components.

Demonstrates how all architecture components compose into a working LLM.
This model can be initialized with random weights for testing generation.
"""
import torch

from architecture.transformer.model import Transformer
from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb
from architecture.attention.kv_cache import KVCache
from inference.sampling.sampling import sample


def create_mini_gpt(
    vocab_size: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    ffn_hidden_dim: int = 344,
    max_seq_len: int = 256,
) -> Transformer:
    """Create a small GPT model using LeetLLM components."""
    return Transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_hidden_dim=ffn_hidden_dim,
        max_seq_len=max_seq_len,
    )


@torch.no_grad()
def generate(
    model: Transformer,
    prompt: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
) -> torch.Tensor:
    """Autoregressive text generation.

    Args:
        model: Transformer model
        prompt: (1, prompt_len) token IDs
        max_new_tokens: how many tokens to generate
        temperature: sampling temperature
        top_k: top-k filtering
        top_p: nucleus sampling threshold
    Returns:
        (1, prompt_len + generated_len) full sequence
    """
    model.eval()
    tokens = prompt.clone()

    for _ in range(max_new_tokens):
        logits = model(tokens)
        next_logits = logits[:, -1, :]  # last position
        next_token = sample(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)
        tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=-1)

    return tokens
```

- [ ] **Step 2: Create the generation demo script**

```python
# examples/mini_gpt/generate.py
"""
Demo: generate text with Mini-GPT.

This uses random weights, so output is gibberish — the point is to show
that all components work together end-to-end.

Usage:
    python -m examples.mini_gpt.generate
"""
import torch
from examples.mini_gpt.model import create_mini_gpt, generate


def main():
    print("Creating Mini-GPT model...")
    model = create_mini_gpt()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Random prompt (byte-level tokens)
    prompt = torch.randint(0, 256, (1, 8))
    print(f"  Prompt tokens: {prompt[0].tolist()}")

    print("Generating...")
    output = generate(model, prompt, max_new_tokens=32, temperature=0.8)
    print(f"  Generated tokens: {output[0].tolist()}")

    # Decode as ASCII for fun
    text = bytes(output[0].tolist()).decode("ascii", errors="replace")
    print(f"  Decoded (ASCII): {text!r}")

    print("Done! All components working end-to-end.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Create README**

```markdown
# Mini-GPT Example

A small GPT-2-style language model assembled from LeetLLM components.

## Components Used

- `architecture/embedding/embedding.py` — Token embedding with weight-tied LM head
- `architecture/transformer/block.py` — Pre-norm transformer block
- `architecture/attention/mha.py` — Multi-Head Attention
- `architecture/norm/rmsnorm.py` — RMSNorm
- `architecture/ffn/swiglu.py` — SwiGLU feed-forward network
- `inference/sampling/sampling.py` — Top-k, top-p, temperature sampling

## Run

```bash
python -m examples.mini_gpt.generate
```

Note: This uses random weights, so generated text is meaningless.
The purpose is to demonstrate that all components compose correctly.
```

- [ ] **Step 4: Test the example runs**

Run: `python -m examples.mini_gpt.generate`
Expected: Prints model info, generates random tokens, no errors

- [ ] **Step 5: Commit**

```bash
git add examples/mini_gpt/
git commit -m "feat: add Mini-GPT example assembling all architecture components"
```

---

## Task 8: Inference Demo Example

**Files:**
- Create: `examples/inference_demo/demo.py`
- Create: `examples/inference_demo/README.md`

- [ ] **Step 1: Create the inference demo**

```python
# examples/inference_demo/demo.py
"""
Demo: inference stack components working together.

Shows how paged attention, continuous batching, and speculative decoding compose
into an inference pipeline. Uses mock models for simplicity.

Usage:
    python -m examples.inference_demo.demo
"""
import torch

from inference.kv_cache.paged_attention import PagedKVCache
from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
from inference.sampling.sampling import sample


def demo_paged_kv_cache():
    """Demonstrate paged KV cache allocation and usage."""
    print("=== Paged KV Cache Demo ===")

    cache = PagedKVCache(num_blocks=16, block_size=4, n_heads=2, head_dim=8)

    # Simulate two sequences
    seq1 = cache.start_sequence()
    seq2 = cache.start_sequence()

    print(f"Started sequences: {seq1}, {seq2}")
    print(f"Free blocks: {cache.block_manager.num_free}/16")

    # Add tokens to each sequence
    for i in range(6):
        k = torch.randn(1, 2, 1, 8)
        v = torch.randn(1, 2, 1, 8)
        cache.append(seq1, k, v)

    for i in range(3):
        k = torch.randn(1, 2, 1, 8)
        v = torch.randn(1, 2, 1, 8)
        cache.append(seq2, k, v)

    k1, v1 = cache.get_kv(seq1)
    k2, v2 = cache.get_kv(seq2)
    print(f"Seq 1: {k1.shape[2]} tokens cached (2 blocks)")
    print(f"Seq 2: {k2.shape[2]} tokens cached (1 block)")
    print(f"Free blocks: {cache.block_manager.num_free}/16")

    cache.free_sequence(seq1)
    print(f"After freeing seq 1: {cache.block_manager.num_free}/16 free")
    print()


def demo_continuous_batching():
    """Demonstrate continuous batching with backfill."""
    print("=== Continuous Batching Demo ===")

    scheduler = ContinuousBatchScheduler(max_batch_size=3)

    # Add 5 requests with different lengths
    for i in range(5):
        scheduler.add_request(
            Request(id=i, prompt_tokens=[1, 2, 3], max_new_tokens=i + 1)
        )
    print(f"Queued {len(scheduler.waiting)} requests")

    step = 0
    while scheduler.waiting or scheduler.running:
        batch = scheduler.schedule()
        step += 1

        # Simulate generating one token per request
        for req in batch:
            req.generated_tokens.append(42)

        active_ids = [r.id for r in batch]
        print(f"Step {step}: active requests = {active_ids}")

        scheduler.step_done(batch)

    print(f"Finished all {len(scheduler.finished)} requests in {step} steps")
    print()


def demo_sampling():
    """Demonstrate different sampling strategies."""
    print("=== Sampling Strategies Demo ===")

    torch.manual_seed(42)
    logits = torch.randn(1, 50)

    greedy = sample(logits, temperature=0.0)
    print(f"Greedy (T=0):     token {greedy.item()}")

    low_temp = sample(logits, temperature=0.3)
    print(f"Low temp (T=0.3): token {low_temp.item()}")

    high_temp = sample(logits, temperature=2.0)
    print(f"High temp (T=2):  token {high_temp.item()}")

    top_k_sample = sample(logits, temperature=1.0, top_k=5)
    print(f"Top-k (k=5):      token {top_k_sample.item()}")

    top_p_sample = sample(logits, temperature=1.0, top_p=0.9)
    print(f"Top-p (p=0.9):    token {top_p_sample.item()}")
    print()


def main():
    demo_paged_kv_cache()
    demo_continuous_batching()
    demo_sampling()
    print("All inference components working!")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create README**

```markdown
# Inference Demo

Demonstrates the inference stack components working together.

## Components Used

- `inference/kv_cache/paged_attention.py` — Paged KV cache with block management
- `inference/batching/continuous_batching.py` — Dynamic request scheduling
- `inference/sampling/sampling.py` — Top-k, top-p, temperature sampling

## Run

```bash
python -m examples.inference_demo.demo
```
```

- [ ] **Step 3: Test the example runs**

Run: `python -m examples.inference_demo.demo`
Expected: Prints demo output for each component, no errors

- [ ] **Step 4: Commit**

```bash
git add examples/inference_demo/
git commit -m "feat: add inference demo example"
```

---

## Task 9: Component READMEs

**Files:**
- Create: README.md files for each component directory

- [ ] **Step 1: Create READMEs for architecture components**

Create a README.md in each component directory following this template (adapt content for each):

For `architecture/attention/README.md`:
```markdown
# Attention

Implementations of attention mechanisms used in transformer language models.

## Components

| File | Description | Paper |
|------|-------------|-------|
| `mha.py` | Multi-Head Attention | Vaswani et al., 2017 |
| `gqa.py` | Grouped-Query Attention / MQA | Ainslie et al., 2023 |
| `flash_attention.py` | Flash Attention (tiled, O(N) memory) | Dao et al., 2022 |
| `flash_attention_kernel.cu` | Flash Attention CuTe DSL kernel | — |
| `kv_cache.py` | Key-Value cache for autoregressive generation | — |

## Key Concepts

**Scaled Dot-Product Attention:**
```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

**Multi-Head:** Split Q, K, V into h heads, compute attention per head, concatenate.

**GQA:** K, V have fewer heads than Q. Multiple Q heads share one K, V head.

**Flash Attention:** Tiles the computation to avoid materializing the N×N attention matrix, using online softmax to maintain numerical correctness.
```

Repeat for: `positional/`, `ffn/`, `moe/`, `norm/`, `embedding/`, `softmax/`, `tokenizer/`, `transformer/`.
Repeat for: `parallelism/comm/`, `tensor_parallel/`, `pipeline_parallel/`, `expert_parallel/`, `sequence_parallel/`, `data_parallel/`.
Repeat for: `inference/kv_cache/`, `batching/`, `quantization/`, `speculative/`, `sampling/`.

- [ ] **Step 2: Commit all READMEs**

```bash
git add -A "*/README.md"
git commit -m "docs: add README files for all components"
```

---

## Task 10: Final Integration Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_integration.py
"""Integration tests verifying components work together."""
import torch
import pytest


def test_full_model_forward():
    """Full transformer model forward pass produces valid logits."""
    from architecture.transformer.model import Transformer

    model = Transformer(
        vocab_size=256, d_model=64, n_heads=4,
        n_layers=2, ffn_hidden_dim=172, max_seq_len=64,
    )
    x = torch.randint(0, 256, (2, 16))
    logits = model(x)

    assert logits.shape == (2, 16, 256)
    assert not torch.any(torch.isnan(logits))
    assert not torch.any(torch.isinf(logits))


def test_generate_pipeline():
    """Full generation pipeline runs end-to-end."""
    from examples.mini_gpt.model import create_mini_gpt, generate

    model = create_mini_gpt(vocab_size=256, d_model=64, n_heads=4, n_layers=2, ffn_hidden_dim=172)
    prompt = torch.randint(0, 256, (1, 4))
    output = generate(model, prompt, max_new_tokens=8)

    assert output.shape == (1, 12)  # 4 prompt + 8 generated
    assert (output >= 0).all()
    assert (output < 256).all()


def test_moe_in_transformer_block():
    """MoE layer works as a drop-in for the FFN in a transformer block."""
    from architecture.attention.mha import MultiHeadAttention
    from architecture.norm.rmsnorm import RMSNorm
    from architecture.moe.moe import MoELayer

    # Build a custom block with MoE
    attn_norm = RMSNorm(64)
    attn = MultiHeadAttention(64, 4)
    ffn_norm = RMSNorm(64)
    moe = MoELayer(64, 128, n_experts=4, top_k=2)

    x = torch.randn(2, 8, 64)
    h = x + attn(attn_norm(x), causal=True)
    moe_out, aux_loss = moe(ffn_norm(h))
    out = h + moe_out

    assert out.shape == (2, 8, 64)
    assert aux_loss.shape == ()
```

- [ ] **Step 2: Run integration tests**

Run: `pytest tests/test_integration.py -v`
Expected: All 3 tests PASS

- [ ] **Step 3: Run full test suite**

Run: `pytest --tb=short`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
mkdir -p tests && touch tests/__init__.py
git add tests/
git commit -m "feat: add integration tests"
```
