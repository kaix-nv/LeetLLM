"""Beam Search decoding."""
from typing import Callable
import torch


def beam_search(model_fn, start_tokens, n_beams, max_length, eos_token_id):
    beams = [(start_tokens[0].tolist(), 0.0)]
    finished = []
    for _ in range(max_length):
        if not beams:
            break
        all_candidates = []
        beam_tokens = torch.tensor([b[0] for b in beams])
        logits = model_fn(beam_tokens)
        log_probs = torch.log_softmax(logits, dim=-1)
        for beam_idx, (tokens, score) in enumerate(beams):
            if len(tokens) >= max_length:
                finished.append((tokens, score))
                continue
            topk_log_probs, topk_ids = torch.topk(log_probs[beam_idx], n_beams, dim=-1)
            for k in range(n_beams):
                new_tokens = tokens + [topk_ids[k].item()]
                new_score = score + topk_log_probs[k].item()
                if topk_ids[k].item() == eos_token_id:
                    finished.append((new_tokens, new_score))
                else:
                    all_candidates.append((new_tokens, new_score))
        all_candidates.sort(key=lambda x: x[1], reverse=True)
        beams = all_candidates[:n_beams]
    finished.extend(beams)
    finished.sort(key=lambda x: x[1], reverse=True)
    return finished[:n_beams]
