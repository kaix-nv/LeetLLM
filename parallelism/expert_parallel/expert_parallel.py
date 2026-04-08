"""Expert Parallelism — dispatch tokens to the rank hosting their assigned expert."""
import torch
import torch.distributed as dist

def expert_parallel_dispatch(tokens, expert_assignments, world_size, rank):
    """Dispatch tokens to the rank hosting their assigned expert.
    Simplified version that works without distributed for basic testing."""
    dim = tokens.shape[1]
    mask = expert_assignments == rank
    return tokens[mask]
