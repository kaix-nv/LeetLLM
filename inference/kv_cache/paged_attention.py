"""Paged Attention (vLLM) — virtual memory-style KV cache."""
import torch


class BlockManager:
    def __init__(self, num_blocks, block_size, n_heads, head_dim):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.k_blocks = torch.zeros(num_blocks, n_heads, block_size, head_dim)
        self.v_blocks = torch.zeros(num_blocks, n_heads, block_size, head_dim)
        self.free_blocks = list(range(num_blocks))

    @property
    def num_free(self):
        return len(self.free_blocks)

    def allocate(self):
        if not self.free_blocks:
            return None
        return self.free_blocks.pop(0)

    def free(self, block_id):
        self.free_blocks.insert(0, block_id)

    def write(self, block_id, slot, k, v):
        self.k_blocks[block_id, :, slot, :] = k
        self.v_blocks[block_id, :, slot, :] = v

    def read(self, block_id, n_slots):
        return self.k_blocks[block_id, :, :n_slots, :], self.v_blocks[block_id, :, :n_slots, :]


class PagedKVCache:
    def __init__(self, num_blocks, block_size, n_heads, head_dim):
        self.block_size = block_size
        self.block_manager = BlockManager(num_blocks, block_size, n_heads, head_dim)
        self.seq_blocks: dict[int, list[tuple[int, int]]] = {}
        self._next_seq_id = 0

    def start_sequence(self):
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        self.seq_blocks[seq_id] = []
        return seq_id

    def append(self, seq_id, k, v):
        blocks = self.seq_blocks[seq_id]
        if not blocks or blocks[-1][1] >= self.block_size:
            block_id = self.block_manager.allocate()
            if block_id is None:
                raise RuntimeError("Out of KV cache blocks")
            blocks.append((block_id, 0))
        block_id, slot = blocks[-1]
        self.block_manager.write(block_id, slot, k[0, :, 0, :], v[0, :, 0, :])
        blocks[-1] = (block_id, slot + 1)

    def get_kv(self, seq_id):
        blocks = self.seq_blocks[seq_id]
        k_parts, v_parts = [], []
        for block_id, n_used in blocks:
            k, v = self.block_manager.read(block_id, n_used)
            k_parts.append(k)
            v_parts.append(v)
        k_full = torch.cat(k_parts, dim=1).unsqueeze(0)
        v_full = torch.cat(v_parts, dim=1).unsqueeze(0)
        return k_full, v_full

    def free_sequence(self, seq_id):
        for block_id, _ in self.seq_blocks[seq_id]:
            self.block_manager.free(block_id)
        del self.seq_blocks[seq_id]
