#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

// Simplified flash attention: one thread per query position (not optimized,
// but demonstrates the online softmax tiling algorithm clearly).
// Each thread computes attention for one query position across all KV.

__global__ void flash_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N,
    int D,
    float scale,
    bool causal
) {
    // Each thread handles one query position
    int q_pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_pos >= N) return;

    const float* q = Q + q_pos * D;
    float* o = O + q_pos * D;

    float m = -FLT_MAX;
    float l = 0.0f;

    // Temporary output accumulator (in registers for small D)
    // For educational clarity, we limit D to 128
    float o_acc[128];
    for (int d = 0; d < D; d++) o_acc[d] = 0.0f;

    for (int kv_pos = 0; kv_pos < N; kv_pos++) {
        if (causal && kv_pos > q_pos) break;

        const float* k = K + kv_pos * D;
        const float* v = V + kv_pos * D;

        // Dot product Q . K
        float dot = 0.0f;
        for (int d = 0; d < D; d++) {
            dot += q[d] * k[d];
        }
        dot *= scale;

        // Online softmax update
        float m_new = fmaxf(m, dot);
        float exp_diff = expf(m - m_new);
        float p = expf(dot - m_new);

        l = l * exp_diff + p;
        for (int d = 0; d < D; d++) {
            o_acc[d] = o_acc[d] * exp_diff + p * v[d];
        }
        m = m_new;
    }

    // Normalize
    float inv_l = 1.0f / l;
    for (int d = 0; d < D; d++) {
        o[d] = o_acc[d] * inv_l;
    }
}

torch::Tensor flash_attention_cuda_forward(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
) {
    TORCH_CHECK(Q.is_cuda(), "Q must be on CUDA");

    int B = Q.size(0);
    int H = Q.size(1);
    int N = Q.size(2);
    int D = Q.size(3);
    TORCH_CHECK(D <= 128, "Head dim must be <= 128 for this educational kernel");

    float scale = 1.0f / sqrtf((float)D);
    auto O = torch::zeros_like(Q);

    int threads = 256;
    int blocks_per_head = (N + threads - 1) / threads;

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int offset = (b * H + h) * N * D;
            flash_attention_kernel<<<blocks_per_head, threads>>>(
                Q.data_ptr<float>() + offset,
                K.data_ptr<float>() + offset,
                V.data_ptr<float>() + offset,
                O.data_ptr<float>() + offset,
                N, D, scale, causal
            );
        }
    }

    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_attention_cuda_forward, "Flash Attention forward (CUDA)");
}
