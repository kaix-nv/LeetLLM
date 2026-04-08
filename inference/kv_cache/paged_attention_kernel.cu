#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

// Paged attention: compute attention where KV is stored in non-contiguous blocks
// Each thread handles one query position

__global__ void paged_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ output,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale
) {
    int query_idx = blockIdx.x;
    int seq_len = seq_lens[query_idx];

    const float* q = Q + query_idx * head_dim;
    float* out = output + query_idx * head_dim;

    float m = -FLT_MAX;
    float l = 0.0f;
    float o_acc[128];
    for (int d = 0; d < head_dim; d++) o_acc[d] = 0.0f;

    int n_blocks = (seq_len + block_size - 1) / block_size;

    for (int b = 0; b < n_blocks && b < max_blocks_per_seq; b++) {
        int block_id = block_tables[query_idx * max_blocks_per_seq + b];
        int tokens_in_block = min(block_size, seq_len - b * block_size);

        for (int s = 0; s < tokens_in_block; s++) {
            const float* k = k_cache + (block_id * block_size + s) * head_dim;

            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += q[d] * k[d];
            }
            dot *= scale;

            float m_new = fmaxf(m, dot);
            float exp_diff = expf(m - m_new);
            float p = expf(dot - m_new);

            l = l * exp_diff + p;

            const float* v = v_cache + (block_id * block_size + s) * head_dim;
            for (int d = 0; d < head_dim; d++) {
                o_acc[d] = o_acc[d] * exp_diff + p * v[d];
            }
            m = m_new;
        }
    }

    float inv_l = 1.0f / l;
    for (int d = 0; d < head_dim; d++) {
        out[d] = o_acc[d] * inv_l;
    }
}

torch::Tensor paged_attention_cuda_forward(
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

    // One block per query (single thread for simplicity in educational kernel)
    paged_attention_kernel<<<n_queries, 1>>>(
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
    m.def("forward", &paged_attention_cuda_forward, "Paged Attention forward (CUDA)");
}
