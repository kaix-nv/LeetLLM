"""GPipe: microbatch pipeline parallelism."""
import torch
import torch.nn as nn

def gpipe_forward(stages: list[nn.Module], x: torch.Tensor, n_microbatches: int) -> torch.Tensor:
    microbatches = x.chunk(n_microbatches, dim=0)
    outputs = []
    for mb in microbatches:
        hidden = mb
        for stage in stages:
            hidden = stage(hidden)
        outputs.append(hidden)
    return torch.cat(outputs, dim=0)
