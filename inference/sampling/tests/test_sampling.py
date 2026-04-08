import torch
import pytest


def test_temperature_scaling():
    from inference.sampling.sampling import apply_temperature
    logits = torch.tensor([10.0, 1.0, 0.1])
    low_temp = apply_temperature(logits, temperature=0.1)
    high_temp = apply_temperature(logits, temperature=10.0)
    low_probs = torch.softmax(low_temp, dim=-1)
    high_probs = torch.softmax(high_temp, dim=-1)
    assert low_probs[0] > high_probs[0]


def test_top_k_filtering():
    from inference.sampling.sampling import apply_top_k
    logits = torch.tensor([5.0, 3.0, 1.0, 0.5, 0.1])
    filtered = apply_top_k(logits, k=2)
    probs = torch.softmax(filtered, dim=-1)
    assert probs[0] > 0 and probs[1] > 0
    assert probs[2] == 0 and probs[3] == 0


def test_top_p_filtering():
    from inference.sampling.sampling import apply_top_p
    logits = torch.tensor([10.0, 5.0, 1.0, 0.1, -5.0])
    filtered = apply_top_p(logits, p=0.9)
    probs = torch.softmax(filtered, dim=-1)
    assert probs[0] > 0
    assert probs[-1] == 0


def test_sample_returns_valid_token():
    from inference.sampling.sampling import sample
    logits = torch.randn(1, 100)
    token = sample(logits, temperature=1.0, top_k=50, top_p=0.9)
    assert 0 <= token.item() < 100


def test_greedy_decoding():
    from inference.sampling.sampling import sample
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    token = sample(logits, temperature=0.0)
    assert token.item() == 1


def test_beam_search_returns_n_beams():
    from inference.sampling.beam_search import beam_search
    def mock_model(token_ids):
        return torch.randn(token_ids.shape[0], 20)
    results = beam_search(mock_model, torch.tensor([[1]]), n_beams=3, max_length=5, eos_token_id=0)
    assert len(results) == 3


def test_beam_search_respects_max_length():
    from inference.sampling.beam_search import beam_search
    def mock_model(token_ids):
        logits = torch.randn(token_ids.shape[0], 10)
        logits[:, 0] = -100
        return logits
    results = beam_search(mock_model, torch.tensor([[1]]), n_beams=2, max_length=4, eos_token_id=0)
    for tokens, score in results:
        assert len(tokens) <= 4


def test_beam_search_scores_sorted():
    from inference.sampling.beam_search import beam_search
    def mock_model(token_ids):
        return torch.randn(token_ids.shape[0], 10)
    results = beam_search(mock_model, torch.tensor([[1]]), n_beams=4, max_length=6, eos_token_id=0)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)
