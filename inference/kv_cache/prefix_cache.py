"""Prefix Caching for shared prompts."""
from collections import OrderedDict
import torch


class PrefixCache:
    def __init__(self, max_entries=1024):
        self.max_entries = max_entries
        self._cache: OrderedDict[int, tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()

    def _hash_tokens(self, tokens):
        return hash(tuple(tokens))

    def store(self, tokens, kv):
        key = self._hash_tokens(tokens)
        self._cache[key] = (tuple(tokens), kv)
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    def lookup(self, tokens):
        key = self._hash_tokens(tokens)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key][1]
        return None

    def lookup_longest(self, tokens):
        best_kv = None
        best_len = 0
        for _key, (stored_tokens, kv) in self._cache.items():
            n = len(stored_tokens)
            if n <= len(tokens) and n > best_len:
                if tuple(tokens[:n]) == stored_tokens:
                    best_kv = kv
                    best_len = n
        return best_kv, best_len
