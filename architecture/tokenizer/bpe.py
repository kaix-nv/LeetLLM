# architecture/tokenizer/bpe.py
"""Byte-Pair Encoding (BPE) Tokenizer from scratch."""

class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {}

    def train(self, corpus: list[str], vocab_size: int):
        assert vocab_size >= 256
        token_sequences = [list(text.encode("utf-8")) for text in corpus]
        self.vocab = {i: bytes([i]) for i in range(256)}
        next_id = 256
        self.merges = []
        while next_id < vocab_size:
            pair_counts: dict[tuple[int, int], int] = {}
            for seq in token_sequences:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            self.merges.append(best_pair)
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            token_sequences = [self._apply_merge(seq, best_pair, next_id) for seq in token_sequences]
            next_id += 1

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for pair_a, pair_b in self.merges:
            merged_id = 256 + self.merges.index((pair_a, pair_b))
            tokens = self._apply_merge(tokens, (pair_a, pair_b), merged_id)
        return tokens

    def decode(self, tokens: list[int]) -> str:
        byte_seq = b"".join(self.vocab[t] for t in tokens)
        return byte_seq.decode("utf-8", errors="replace")

    @staticmethod
    def _apply_merge(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        result = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                result.append(new_id)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result
