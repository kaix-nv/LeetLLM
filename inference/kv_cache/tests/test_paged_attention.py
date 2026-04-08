import torch
import pytest


def test_block_table_allocation():
    from inference.kv_cache.paged_attention import BlockManager
    manager = BlockManager(num_blocks=16, block_size=4, n_heads=2, head_dim=8)
    block_id = manager.allocate()
    assert block_id is not None and 0 <= block_id < 16


def test_block_manager_free():
    from inference.kv_cache.paged_attention import BlockManager
    manager = BlockManager(num_blocks=4, block_size=4, n_heads=2, head_dim=8)
    b1 = manager.allocate()
    b2 = manager.allocate()
    manager.free(b1)
    b3 = manager.allocate()
    assert b3 == b1


def test_paged_kv_cache_write_read():
    from inference.kv_cache.paged_attention import PagedKVCache
    cache = PagedKVCache(num_blocks=8, block_size=4, n_heads=2, head_dim=8)
    seq_id = cache.start_sequence()
    for i in range(6):
        k = torch.full((1, 2, 1, 8), float(i))
        v = torch.full((1, 2, 1, 8), float(i) * 10)
        cache.append(seq_id, k, v)
    k_out, v_out = cache.get_kv(seq_id)
    assert k_out.shape == (1, 2, 6, 8)
    for i in range(6):
        assert k_out[0, 0, i, 0].item() == float(i)


def test_paged_kv_cache_multiple_sequences():
    from inference.kv_cache.paged_attention import PagedKVCache
    cache = PagedKVCache(num_blocks=16, block_size=2, n_heads=1, head_dim=4)
    seq1 = cache.start_sequence()
    seq2 = cache.start_sequence()
    cache.append(seq1, torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4))
    cache.append(seq2, torch.ones(1, 1, 1, 4) * 2, torch.ones(1, 1, 1, 4) * 2)
    k1, _ = cache.get_kv(seq1)
    k2, _ = cache.get_kv(seq2)
    assert k1[0, 0, 0, 0].item() == 1.0
    assert k2[0, 0, 0, 0].item() == 2.0


def test_paged_kv_cache_free_sequence():
    from inference.kv_cache.paged_attention import PagedKVCache
    cache = PagedKVCache(num_blocks=4, block_size=2, n_heads=1, head_dim=4)
    seq = cache.start_sequence()
    for _ in range(4):
        cache.append(seq, torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4))
    free_before = cache.block_manager.num_free
    cache.free_sequence(seq)
    assert cache.block_manager.num_free > free_before
