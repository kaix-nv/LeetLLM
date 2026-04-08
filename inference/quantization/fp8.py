"""FP8 E4M3 quantization simulation."""
import torch

FP8_E4M3_MAX = 448.0


def quantize_fp8_e4m3(x):
    abs_max = x.abs().amax().clamp(min=1e-12)
    scale = abs_max / FP8_E4M3_MAX
    x_scaled = x / scale
    x_fp8 = x_scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    x_fp8 = _simulate_low_precision(x_fp8, mantissa_bits=3)
    return x_fp8, scale


def dequantize_fp8(x_fp8, scale):
    return x_fp8 * scale


def _simulate_low_precision(x, mantissa_bits):
    abs_x = x.abs().clamp(min=1e-30)
    exponent = torch.floor(torch.log2(abs_x))
    n_levels = 2 ** mantissa_bits
    mantissa = abs_x / (2.0 ** exponent)
    mantissa_quantized = torch.round(mantissa * n_levels) / n_levels
    result = torch.sign(x) * mantissa_quantized * (2.0 ** exponent)
    return torch.where(x == 0, torch.zeros_like(result), result)
