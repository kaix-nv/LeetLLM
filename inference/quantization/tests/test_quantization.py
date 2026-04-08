import torch
import pytest


def test_int8_quantize_dequantize():
    from inference.quantization.int8 import quantize_int8, dequantize_int8
    x = torch.randn(32, 64)
    x_quant, scale = quantize_int8(x)
    x_deq = dequantize_int8(x_quant, scale)
    assert x_quant.dtype == torch.int8
    rel_error = (x - x_deq).abs().max() / x.abs().max()
    assert rel_error < 0.05


def test_int8_per_channel():
    from inference.quantization.int8 import quantize_int8
    x = torch.zeros(4, 8)
    x[0] = 100; x[1] = 0.01
    _, scale = quantize_int8(x, per_channel=True)
    assert scale.shape == (4, 1)
    assert scale[0].item() > scale[1].item() * 10


def test_int8_linear():
    from inference.quantization.int8 import QuantizedLinearINT8
    torch.manual_seed(42)
    fp_layer = torch.nn.Linear(64, 32, bias=False)
    q_layer = QuantizedLinearINT8.from_float(fp_layer)
    x = torch.randn(4, 64)
    cosine_sim = torch.nn.functional.cosine_similarity(fp_layer(x).flatten(), q_layer(x).flatten(), dim=0)
    assert cosine_sim > 0.95


def test_int4_quantize_dequantize():
    from inference.quantization.int4 import quantize_int4_grouped, dequantize_int4_grouped
    x = torch.randn(32, 128)
    x_quant, scales, zeros = quantize_int4_grouped(x, group_size=32)
    x_deq = dequantize_int4_grouped(x_quant, scales, zeros, group_size=32)
    cosine_sim = torch.nn.functional.cosine_similarity(x.flatten(), x_deq.flatten(), dim=0)
    assert cosine_sim > 0.9


def test_int4_range():
    from inference.quantization.int4 import quantize_int4_grouped
    x = torch.randn(16, 64)
    x_quant, _, _ = quantize_int4_grouped(x, group_size=32)
    assert x_quant.min() >= 0
    assert x_quant.max() <= 15


def test_fp8_roundtrip():
    from inference.quantization.fp8 import quantize_fp8_e4m3, dequantize_fp8
    x = torch.randn(16, 32)
    x_fp8, scale = quantize_fp8_e4m3(x)
    x_deq = dequantize_fp8(x_fp8, scale)
    cosine_sim = torch.nn.functional.cosine_similarity(x.flatten(), x_deq.flatten(), dim=0)
    assert cosine_sim > 0.95


def test_gptq_quantizes():
    from inference.quantization.gptq import gptq_quantize
    torch.manual_seed(42)
    weight = torch.randn(16, 64)
    calibration = torch.randn(32, 64)
    w_quant, _, _ = gptq_quantize(weight, calibration, bits=4, group_size=32)
    assert w_quant.shape == weight.shape


def test_awq_finds_salient():
    from inference.quantization.awq import find_salient_channels
    calibration = torch.zeros(32, 16)
    calibration[:, 0] = 100; calibration[:, 1] = 50; calibration[:, 2:] = 0.1
    salient = find_salient_channels(calibration, top_fraction=0.125)
    assert 0 in salient


def test_awq_quantize():
    from inference.quantization.awq import awq_quantize
    torch.manual_seed(42)
    w_quant, scales = awq_quantize(torch.randn(32, 64), torch.randn(16, 64), bits=4, group_size=32)
    assert w_quant.shape == (32, 64)
