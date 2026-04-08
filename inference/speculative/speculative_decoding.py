"""Speculative Decoding — draft + verify."""
import torch


def speculative_decode_step(draft_tokens, draft_probs, target_probs):
    n_draft = len(draft_tokens)
    accepted = []
    for i in range(n_draft):
        token = draft_tokens[i].item()
        p_draft = draft_probs[i, token].item()
        p_target = target_probs[i, token].item()
        if p_draft <= 0:
            break
        acceptance_prob = min(1.0, p_target / p_draft)
        if torch.rand(1).item() < acceptance_prob:
            accepted.append(token)
        else:
            adjusted = torch.clamp(target_probs[i] - draft_probs[i], min=0)
            adjusted_sum = adjusted.sum()
            if adjusted_sum > 0:
                adjusted = adjusted / adjusted_sum
                resampled = torch.multinomial(adjusted, 1).item()
            else:
                resampled = torch.multinomial(target_probs[i], 1).item()
            accepted.append(resampled)
            return accepted, None
    bonus = torch.multinomial(target_probs[-1], 1).item()
    return accepted, bonus
