"""1F1B Pipeline Schedule."""
import torch
import torch.nn as nn

def build_1f1b_schedule(n_stages: int, n_microbatches: int) -> list[tuple[int, int, bool]]:
    schedule = []
    warmup_steps = n_stages - 1
    fwd_mb = 0
    bwd_mb = 0
    for _ in range(min(warmup_steps, n_microbatches)):
        schedule.append((0, fwd_mb, True))
        fwd_mb += 1
    steady = n_microbatches - warmup_steps
    for _ in range(max(0, steady)):
        schedule.append((0, fwd_mb, True))
        fwd_mb += 1
        schedule.append((0, bwd_mb, False))
        bwd_mb += 1
    while bwd_mb < n_microbatches:
        schedule.append((0, bwd_mb, False))
        bwd_mb += 1
    return schedule

def one_f_one_b_forward(stages: list[nn.Module], x: torch.Tensor, n_microbatches: int) -> torch.Tensor:
    microbatches = x.chunk(n_microbatches, dim=0)
    outputs = []
    for mb in microbatches:
        hidden = mb
        for stage in stages:
            hidden = stage(hidden)
        outputs.append(hidden)
    return torch.cat(outputs, dim=0)
