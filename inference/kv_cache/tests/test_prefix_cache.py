import torch
import pytest


def test_prefix_cache_hit():
    from inference.kv_cache.prefix_cache import PrefixCache
    cache = PrefixCache()
    prefix = [1, 2, 3, 4, 5]
    kv = (torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))
    cache.store(prefix, kv)
    result = cache.lookup(prefix)
    assert result is not None
    torch.testing.assert_close(result[0], kv[0])


def test_prefix_cache_miss():
    from inference.kv_cache.prefix_cache import PrefixCache
    cache = PrefixCache()
    cache.store([1, 2, 3], (torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)))
    assert cache.lookup([4, 5, 6]) is None


def test_prefix_cache_partial_match():
    from inference.kv_cache.prefix_cache import PrefixCache
    cache = PrefixCache()
    kv_short = (torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8))
    kv_long = (torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))
    cache.store([1, 2, 3], kv_short)
    cache.store([1, 2, 3, 4, 5], kv_long)
    result, matched_len = cache.lookup_longest([1, 2, 3, 4])
    assert matched_len == 3
    torch.testing.assert_close(result[0], kv_short[0])


def test_prefix_cache_eviction():
    from inference.kv_cache.prefix_cache import PrefixCache
    cache = PrefixCache(max_entries=2)
    cache.store([1], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))
    cache.store([2], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))
    cache.store([3], (torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4)))
    assert cache.lookup([1]) is None
    assert cache.lookup([3]) is not None
