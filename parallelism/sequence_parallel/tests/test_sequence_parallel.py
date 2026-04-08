import torch
import pytest

def test_sequence_split_concept():
    """Test the concept: splitting a tensor evenly."""
    x = torch.randn(1, 8, 16)
    chunks = x.chunk(2, dim=1)
    assert chunks[0].shape == (1, 4, 16)
    assert chunks[1].shape == (1, 4, 16)
    reconstructed = torch.cat(chunks, dim=1)
    torch.testing.assert_close(reconstructed, x)
