# architecture/positional/tests/test_rope.py
import torch
import pytest

def test_rope_output_shape():
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb
    freqs_cis = precompute_freqs_cis(dim=64, max_seq_len=128)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 4, 16, 64)
    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis[:16])
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

def test_rope_relative_position():
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb
    freqs_cis = precompute_freqs_cis(dim=64, max_seq_len=256)
    vec = torch.randn(1, 1, 1, 64)
    q = vec.expand(1, 1, 256, 64).clone()
    k = vec.expand(1, 1, 256, 64).clone()
    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis[:256])
    dot_a = (q_rot[0, 0, 10] * k_rot[0, 0, 15]).sum()
    dot_b = (q_rot[0, 0, 100] * k_rot[0, 0, 105]).sum()
    torch.testing.assert_close(dot_a, dot_b, atol=1e-4, rtol=1e-3)

def test_freqs_cis_shape():
    from architecture.positional.rope import precompute_freqs_cis
    freqs = precompute_freqs_cis(dim=64, max_seq_len=128)
    assert freqs.shape == (128, 32)

def test_rope_no_nan():
    from architecture.positional.rope import precompute_freqs_cis, apply_rotary_emb
    freqs_cis = precompute_freqs_cis(dim=128, max_seq_len=2048)
    q = torch.randn(1, 8, 2048, 128)
    k = torch.randn(1, 8, 2048, 128)
    q_rot, k_rot = apply_rotary_emb(q, k, freqs_cis)
    assert not torch.any(torch.isnan(q_rot))
    assert not torch.any(torch.isnan(k_rot))
