"""INT8 absmax quantization."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8(x, per_channel=False):
    if per_channel:
        abs_max = x.abs().amax(dim=-1, keepdim=True)
    else:
        abs_max = x.abs().amax()
    abs_max = abs_max.clamp(min=1e-8)
    scale = abs_max / 127.0
    x_int8 = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return x_int8, scale


def dequantize_int8(x_int8, scale):
    return x_int8.float() * scale


class QuantizedLinearINT8(nn.Module):
    def __init__(self, weight_int8, scale):
        super().__init__()
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("scale", scale)

    @classmethod
    def from_float(cls, linear):
        w_int8, scale = quantize_int8(linear.weight.data, per_channel=True)
        return cls(w_int8, scale)

    def forward(self, x):
        weight_fp = dequantize_int8(self.weight_int8, self.scale)
        return F.linear(x, weight_fp)
