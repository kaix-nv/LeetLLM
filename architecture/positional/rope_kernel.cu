#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

// RoPE: rotate pairs of dimensions by position-dependent angles
// Each block handles one (position, head) pair

__global__ void rope_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    int seq_len,
    int n_heads,
    int head_dim
) {
    int block_id = blockIdx.x;
    int pos = block_id / n_heads;
    int head = block_id % n_heads;
    int tid = threadIdx.x;
    int half_dim = head_dim / 2;

    int offset = pos * n_heads * head_dim + head * head_dim;
    const float* x = input + offset;
    float* out = output + offset;

    for (int d = tid; d < half_dim; d += blockDim.x) {
        float x_even = x[2 * d];
        float x_odd  = x[2 * d + 1];
        float cos_val = cos_cache[pos * half_dim + d];
        float sin_val = sin_cache[pos * half_dim + d];

        out[2 * d]     = x_even * cos_val - x_odd * sin_val;
        out[2 * d + 1] = x_even * sin_val + x_odd * cos_val;
    }
}

std::vector<torch::Tensor> rope_cuda_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache
) {
    TORCH_CHECK(q.is_cuda(), "Q must be on CUDA");

    int batch = q.size(0);
    int n_heads_q = q.size(1);
    int n_heads_k = k.size(1);
    int seq_len = q.size(2);
    int head_dim = q.size(3);

    auto q_out = torch::empty_like(q);
    auto k_out = torch::empty_like(k);

    int threads = std::min(128, head_dim / 2);

    for (int b = 0; b < batch; b++) {
        int n_blocks_q = seq_len * n_heads_q;
        rope_kernel<<<n_blocks_q, threads>>>(
            q.data_ptr<float>() + b * n_heads_q * seq_len * head_dim,
            q_out.data_ptr<float>() + b * n_heads_q * seq_len * head_dim,
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            seq_len, n_heads_q, head_dim
        );

        int n_blocks_k = seq_len * n_heads_k;
        rope_kernel<<<n_blocks_k, threads>>>(
            k.data_ptr<float>() + b * n_heads_k * seq_len * head_dim,
            k_out.data_ptr<float>() + b * n_heads_k * seq_len * head_dim,
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            seq_len, n_heads_k, head_dim
        );
    }

    return {q_out, k_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rope_cuda_forward, "RoPE forward (CUDA)");
}
