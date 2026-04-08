"""GPTQ quantization using Hessian information."""
import torch


def gptq_quantize(weight, calibration_data, bits=4, group_size=128):
    max_val = 2**bits - 1
    out_features, in_features = weight.shape
    H = (calibration_data.T @ calibration_data) / calibration_data.shape[0]
    H += torch.eye(in_features) * 1e-4
    H_inv = torch.linalg.inv(H)
    w = weight.clone().float()
    w_quant = torch.zeros_like(w, dtype=torch.int32)
    n_groups = (in_features + group_size - 1) // group_size
    scales = torch.zeros(out_features, n_groups)
    zeros = torch.zeros(out_features, n_groups)
    for group_idx in range(n_groups):
        col_start = group_idx * group_size
        col_end = min(col_start + group_size, in_features)
        w_group = w[:, col_start:col_end]
        w_min = w_group.amin(dim=1, keepdim=True)
        w_max = w_group.amax(dim=1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / max_val
        zero = (-w_min / scale).round().clamp(0, max_val)
        scales[:, group_idx] = scale.squeeze()
        zeros[:, group_idx] = zero.squeeze()
        for j in range(col_start, col_end):
            q = ((w[:, j:j+1] - w_min) / scale).round().clamp(0, max_val)
            w_quant[:, j] = q.squeeze().to(torch.int32)
            w_deq = q * scale + w_min
            error = w[:, j:j+1] - w_deq
            if j + 1 < in_features:
                h_diag = H_inv[j, j].clamp(min=1e-8)
                compensation = error * H_inv[j, j+1:].unsqueeze(0) / h_diag
                w[:, j+1:] -= compensation
    return w_quant, scales, zeros
