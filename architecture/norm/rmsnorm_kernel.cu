#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

// RMSNorm: output = (x / sqrt(mean(x^2) + eps)) * weight
// Each block handles one row (one token's features)

template <int BLOCK_SIZE>
__global__ void rmsnorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* x_row = input + row * dim;
    float* o_row = output + row * dim;

    // Compute sum of squares
    float local_sum_sq = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float val = x_row[i];
        local_sum_sq += val * val;
    }

    __shared__ float shared[BLOCK_SIZE];
    shared[tid] = local_sum_sq;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    float rms = sqrtf(shared[0] / float(dim) + eps);
    float inv_rms = 1.0f / rms;

    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        o_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

torch::Tensor rmsnorm_cuda_forward(
    torch::Tensor input,
    torch::Tensor weight,
    float eps
) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(input.dim() >= 2, "Input must be at least 2D");

    int dim = input.size(-1);
    int n_rows = input.numel() / dim;
    auto output = torch::empty_like(input);

    const int BLOCK_SIZE = 256;
    rmsnorm_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        dim, eps
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rmsnorm_cuda_forward, "RMSNorm forward (CUDA)");
}
