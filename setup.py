import os
from setuptools import setup, find_packages

BUILD_CUDA = os.environ.get("LEETLLM_BUILD_CUDA", "0") == "1"

ext_modules = []
cmdclass = {}

if BUILD_CUDA:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    CUTLASS_DIR = os.path.join(os.path.dirname(__file__), "third_party", "cutlass")
    CUTLASS_INCLUDE = os.path.join(CUTLASS_DIR, "include")

    common_flags = [f"-I{CUTLASS_INCLUDE}", "-std=c++17"]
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
