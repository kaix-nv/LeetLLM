# architecture/attention/tests/test_kv_cache.py
import torch
import pytest

def test_kv_cache_empty_init():
    from architecture.attention.kv_cache import KVCache
    cache = KVCache()
    assert cache.seq_len == 0

def test_kv_cache_update():
    from architecture.attention.kv_cache import KVCache
    cache = KVCache()
    k1 = torch.randn(1, 4, 1, 32)
    v1 = torch.randn(1, 4, 1, 32)
    k_out, v_out = cache.update(k1, v1)
    assert k_out.shape == (1, 4, 1, 32)
    assert cache.seq_len == 1
    k2 = torch.randn(1, 4, 1, 32)
    v2 = torch.randn(1, 4, 1, 32)
    k_out, v_out = cache.update(k2, v2)
    assert k_out.shape == (1, 4, 2, 32)
    assert v_out.shape == (1, 4, 2, 32)
    assert cache.seq_len == 2

def test_kv_cache_preserves_history():
    from architecture.attention.kv_cache import KVCache
    cache = KVCache()
    k1 = torch.ones(1, 2, 1, 16)
    v1 = torch.ones(1, 2, 1, 16) * 2
    cache.update(k1, v1)
    k2 = torch.ones(1, 2, 1, 16) * 3
    v2 = torch.ones(1, 2, 1, 16) * 4
    k_out, v_out = cache.update(k2, v2)
    torch.testing.assert_close(k_out[:, :, 0:1, :], k1)
    torch.testing.assert_close(v_out[:, :, 0:1, :], v1)
    torch.testing.assert_close(k_out[:, :, 1:2, :], k2)
    torch.testing.assert_close(v_out[:, :, 1:2, :], v2)

def test_kv_cache_prefill():
    from architecture.attention.kv_cache import KVCache
    cache = KVCache()
    k = torch.randn(2, 4, 10, 32)
    v = torch.randn(2, 4, 10, 32)
    k_out, v_out = cache.update(k, v)
    assert k_out.shape == (2, 4, 10, 32)
    assert cache.seq_len == 10
    k_new = torch.randn(2, 4, 1, 32)
    v_new = torch.randn(2, 4, 1, 32)
    k_out, v_out = cache.update(k_new, v_new)
    assert k_out.shape == (2, 4, 11, 32)
    assert cache.seq_len == 11

def test_kv_cache_reset():
    from architecture.attention.kv_cache import KVCache
    cache = KVCache()
    k = torch.randn(1, 4, 5, 32)
    v = torch.randn(1, 4, 5, 32)
    cache.update(k, v)
    assert cache.seq_len == 5
    cache.reset()
    assert cache.seq_len == 0
