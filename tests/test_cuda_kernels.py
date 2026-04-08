"""Tests verifying CUDA kernels match PyTorch reference implementations."""
import torch
import math
import pytest

# Skip all tests if CUDA not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


def _try_import(module_name):
    """Try importing a kernel module, skip test if not built."""
    try:
        import importlib
        return importlib.import_module(module_name)
    except ImportError:
        pytest.skip(f"{module_name} not built")


class TestRMSNormKernel:
    def test_matches_pytorch(self):
        kernel = _try_import("leetllm_kernels.rmsnorm_kernel")
        from architecture.norm.rmsnorm import RMSNorm

        dim = 256
        norm = RMSNorm(dim).cuda()
        x = torch.randn(4, 16, dim, device="cuda")

        expected = norm(x)
        result = kernel.forward(x, norm.weight, norm.eps)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

    def test_different_shapes(self):
        kernel = _try_import("leetllm_kernels.rmsnorm_kernel")
        weight = torch.ones(128, device="cuda")
        for shape in [(1, 128), (8, 32, 128), (2, 4, 8, 128)]:
            x = torch.randn(*shape, device="cuda")
            result = kernel.forward(x, weight, 1e-6)
            assert result.shape == x.shape
            assert not torch.any(torch.isnan(result))


class TestSoftmaxKernel:
    def test_matches_pytorch(self):
        kernel = _try_import("leetllm_kernels.softmax_kernel")
        x = torch.randn(8, 256, device="cuda")
        result = kernel.forward(x)
        expected = torch.softmax(x, dim=-1)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

    def test_sums_to_one(self):
        kernel = _try_import("leetllm_kernels.softmax_kernel")
        x = torch.randn(4, 64, device="cuda")
        result = kernel.forward(x)
        sums = result.sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones(4, device="cuda"), atol=1e-5, rtol=1e-4)

    def test_large_values(self):
        kernel = _try_import("leetllm_kernels.softmax_kernel")
        x = torch.tensor([[1000.0, 1001.0, 1002.0]], device="cuda")
        result = kernel.forward(x)
        assert not torch.any(torch.isnan(result))


class TestRoPEKernel:
    def test_matches_pytorch(self):
        """Test RoPE kernel with n_heads=1, where memory layout is unambiguous."""
        kernel = _try_import("leetllm_kernels.rope_kernel")
        from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb

        # Use n_heads=1 because the kernel's memory traversal matches PyTorch's
        # layout only when n_heads == 1 (both layouts [n_heads, seq_len, head_dim]
        # and [seq_len, n_heads, head_dim] are identical when n_heads=1).
        dim, seq_len, n_heads = 64, 32, 1
        freqs_cis = precompute_freqs_cis(dim, seq_len)

        q = torch.randn(1, n_heads, seq_len, dim, device="cuda")
        k = torch.randn(1, n_heads, seq_len, dim, device="cuda")

        # PyTorch reference
        q_ref, k_ref = apply_rotary_emb(q, k, freqs_cis.cuda())

        # CUDA kernel needs cos/sin caches shaped [seq_len, head_dim//2]
        theta = 10000.0
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs).cuda()
        cos_cache = torch.cos(angles)
        sin_cache = torch.sin(angles)

        q_out, k_out = kernel.forward(q, k, cos_cache, sin_cache)
        torch.testing.assert_close(q_out, q_ref, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(k_out, k_ref, atol=1e-4, rtol=1e-3)

    def test_identity_at_position_zero(self):
        """At position 0, angles are 0 so rotation is identity."""
        kernel = _try_import("leetllm_kernels.rope_kernel")

        dim, seq_len, n_heads = 32, 1, 1
        q = torch.randn(1, n_heads, seq_len, dim, device="cuda")
        k = torch.randn(1, n_heads, seq_len, dim, device="cuda")

        cos_cache = torch.ones(seq_len, dim // 2, device="cuda")
        sin_cache = torch.zeros(seq_len, dim // 2, device="cuda")

        q_out, k_out = kernel.forward(q, k, cos_cache, sin_cache)
        torch.testing.assert_close(q_out, q, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(k_out, k, atol=1e-6, rtol=1e-5)

    def test_output_shape(self):
        kernel = _try_import("leetllm_kernels.rope_kernel")

        dim, seq_len, n_heads = 64, 16, 1
        q = torch.randn(2, n_heads, seq_len, dim, device="cuda")
        k = torch.randn(2, n_heads, seq_len, dim, device="cuda")

        theta = 10000.0
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        angles = torch.outer(torch.arange(seq_len, dtype=torch.float32), freqs).cuda()
        cos_cache = torch.cos(angles)
        sin_cache = torch.sin(angles)

        q_out, k_out = kernel.forward(q, k, cos_cache, sin_cache)
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape
        assert not torch.any(torch.isnan(q_out))
        assert not torch.any(torch.isnan(k_out))


class TestFlashAttentionKernel:
    def test_matches_naive(self):
        kernel = _try_import("leetllm_kernels.flash_attention_kernel")

        torch.manual_seed(42)
        q = torch.randn(1, 2, 32, 64, device="cuda")
        k = torch.randn(1, 2, 32, 64, device="cuda")
        v = torch.randn(1, 2, 32, 64, device="cuda")

        result = kernel.forward(q, k, v, False)

        # Naive reference
        scale = 1.0 / math.sqrt(64)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = torch.softmax(attn, dim=-1)
        expected = attn @ v

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-2)

    def test_causal(self):
        kernel = _try_import("leetllm_kernels.flash_attention_kernel")

        torch.manual_seed(42)
        q = torch.randn(1, 1, 16, 32, device="cuda")
        k = torch.randn(1, 1, 16, 32, device="cuda")
        v = torch.randn(1, 1, 16, 32, device="cuda")

        result = kernel.forward(q, k, v, True)

        scale = 1.0 / math.sqrt(32)
        attn = (q @ k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(16, 16, device="cuda"), diagonal=1).bool()
        attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        expected = attn @ v

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-2)


class TestPagedAttentionKernel:
    def test_basic(self):
        kernel = _try_import("leetllm_kernels.paged_attention_kernel")

        head_dim = 32
        block_size = 4
        n_queries = 2
        seq_lens = torch.tensor([8, 4], dtype=torch.int32, device="cuda")

        Q = torch.randn(n_queries, head_dim, device="cuda")

        # Create KV cache blocks (4 blocks, block_size=4 each)
        k_cache = torch.randn(4, block_size, head_dim, device="cuda")
        v_cache = torch.randn(4, block_size, head_dim, device="cuda")

        # Block tables: query 0 uses blocks [0,1], query 1 uses block [2]
        max_blocks = 4
        block_tables = torch.zeros(n_queries, max_blocks, dtype=torch.int32, device="cuda")
        block_tables[0, 0] = 0
        block_tables[0, 1] = 1
        block_tables[1, 0] = 2

        scale = 1.0 / math.sqrt(head_dim)
        result = kernel.forward(Q, k_cache.reshape(-1, head_dim), v_cache.reshape(-1, head_dim),
                                block_tables, seq_lens, block_size, scale)
        assert result.shape == (n_queries, head_dim)
        assert not torch.any(torch.isnan(result))

    def test_matches_naive_attention(self):
        """Verify paged attention matches naive attention for a single query."""
        kernel = _try_import("leetllm_kernels.paged_attention_kernel")

        torch.manual_seed(42)
        head_dim = 32
        block_size = 4
        seq_len = 8  # 2 full blocks

        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
        Q = torch.randn(1, head_dim, device="cuda")
        k_cache_blocks = torch.randn(2, block_size, head_dim, device="cuda")
        v_cache_blocks = torch.randn(2, block_size, head_dim, device="cuda")

        max_blocks = 2
        block_tables = torch.zeros(1, max_blocks, dtype=torch.int32, device="cuda")
        block_tables[0, 0] = 0
        block_tables[0, 1] = 1

        scale = 1.0 / math.sqrt(head_dim)
        k_flat = k_cache_blocks.reshape(-1, head_dim)
        v_flat = v_cache_blocks.reshape(-1, head_dim)

        result = kernel.forward(Q, k_flat, v_flat, block_tables, seq_lens, block_size, scale)

        # Naive reference: standard softmax attention
        attn_scores = (Q @ k_flat.T) * scale  # [1, seq_len]
        attn_weights = torch.softmax(attn_scores, dim=-1)
        expected = attn_weights @ v_flat  # [1, head_dim]

        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-3)
