#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

// Numerically stable softmax: each block handles one row
// Pass 1: find max, Pass 2: exp and sum, Pass 3: normalize

template <int BLOCK_SIZE>
__global__ void softmax_kernel(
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
    float local_max = -FLT_MAX;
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
        o_row[i] = val;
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

torch::Tensor softmax_cuda_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");

    int dim = input.size(-1);
    int n_rows = input.numel() / dim;
    auto output = torch::empty_like(input);

    const int BLOCK_SIZE = 256;
    softmax_kernel<BLOCK_SIZE><<<n_rows, BLOCK_SIZE>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim
    );

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &softmax_cuda_forward, "Softmax forward (CUDA)");
}
