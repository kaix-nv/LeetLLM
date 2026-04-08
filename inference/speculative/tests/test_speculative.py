import torch
import pytest


def test_speculative_accept_all():
    from inference.speculative.speculative_decoding import speculative_decode_step
    torch.manual_seed(42)
    vocab_size = 10
    draft_probs = torch.softmax(torch.randn(5, vocab_size), dim=-1)
    target_probs = draft_probs.clone()
    draft_tokens = torch.argmax(draft_probs, dim=-1)
    accepted, bonus = speculative_decode_step(draft_tokens, draft_probs, target_probs)
    assert len(accepted) == 5


def test_speculative_output_length():
    from inference.speculative.speculative_decoding import speculative_decode_step
    torch.manual_seed(42)
    n_draft = 4
    draft_probs = torch.softmax(torch.randn(n_draft, 50), dim=-1)
    target_probs = torch.softmax(torch.randn(n_draft, 50), dim=-1)
    draft_tokens = torch.argmax(draft_probs, dim=-1)
    accepted, bonus = speculative_decode_step(draft_tokens, draft_probs, target_probs)
    total = len(accepted) + (1 if bonus is not None else 0)
    assert total <= n_draft + 1
