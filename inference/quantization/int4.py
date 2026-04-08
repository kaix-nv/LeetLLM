"""INT4 group quantization."""
import torch


def quantize_int4_grouped(x, group_size=128):
    rows, cols = x.shape
    assert cols % group_size == 0
    n_groups = cols // group_size
    x_grouped = x.reshape(rows, n_groups, group_size)
    x_min = x_grouped.amin(dim=-1, keepdim=True)
    x_max = x_grouped.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp(min=1e-8) / 15.0
    zero_point = (-x_min / scale).round().clamp(0, 15)
    x_int4 = ((x_grouped - x_min) / scale).round().clamp(0, 15).to(torch.uint8)
    return x_int4.reshape(rows, cols), scale.squeeze(-1), zero_point.squeeze(-1)


def dequantize_int4_grouped(x_int4, scales, zeros, group_size=128):
    rows, cols = x_int4.shape
    n_groups = cols // group_size
    x_grouped = x_int4.float().reshape(rows, n_groups, group_size)
    return ((x_grouped - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(rows, cols)
