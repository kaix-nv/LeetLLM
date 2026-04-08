# architecture/tokenizer/tests/test_bpe.py
import torch
import pytest

def test_bpe_train_basic():
    from architecture.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer()
    corpus = ["hello world", "hello there", "hello hello"]
    tokenizer.train(corpus, vocab_size=270)
    assert len(tokenizer.vocab) <= 270
    assert len(tokenizer.merges) > 0

def test_bpe_encode_decode_roundtrip():
    from architecture.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer()
    corpus = ["the cat sat on the mat", "the dog sat on the log", "the cat and the dog"]
    tokenizer.train(corpus, vocab_size=280)
    text = "the cat sat"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    assert decoded == text

def test_bpe_encode_returns_ints():
    from architecture.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer()
    tokenizer.train(["hello world"], vocab_size=270)
    tokens = tokenizer.encode("hello")
    assert all(isinstance(t, int) for t in tokens)

def test_bpe_handles_unknown_chars():
    from architecture.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer()
    tokenizer.train(["hello"], vocab_size=260)
    tokens = tokenizer.encode("xyz123")
    decoded = tokenizer.decode(tokens)
    assert decoded == "xyz123"

def test_bpe_vocab_size_respected():
    from architecture.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer()
    corpus = ["abababab cdcdcdcd efefef"] * 10
    tokenizer.train(corpus, vocab_size=260)
    assert len(tokenizer.vocab) == 260
