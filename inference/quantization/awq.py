"""AWQ: Activation-Aware Weight Quantization."""
import torch


def find_salient_channels(calibration_data, top_fraction=0.01):
    channel_importance = calibration_data.abs().mean(dim=0)
    n_salient = max(1, int(top_fraction * len(channel_importance)))
    _, top_indices = channel_importance.topk(n_salient)
    return top_indices.tolist()


def awq_quantize(weight, calibration_data, bits=4, group_size=128, salient_scale=2.0):
    max_val = 2**bits - 1
    out_features, in_features = weight.shape
    salient_channels = find_salient_channels(calibration_data)
    channel_scales = torch.ones(in_features)
    for ch in salient_channels:
        channel_scales[ch] = salient_scale
    w_scaled = weight * channel_scales.unsqueeze(0)
    n_groups = (in_features + group_size - 1) // group_size
    w_quant = torch.zeros_like(weight, dtype=torch.int32)
    for g in range(n_groups):
        col_start = g * group_size
        col_end = min(col_start + group_size, in_features)
        w_group = w_scaled[:, col_start:col_end]
        w_min = w_group.amin(dim=1, keepdim=True)
        w_max = w_group.amax(dim=1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / max_val
        q = ((w_group - w_min) / scale).round().clamp(0, max_val)
        w_quant[:, col_start:col_end] = q.to(torch.int32)
    return w_quant, channel_scales
