"""Mini-GPT: A small GPT assembled from LeetLLM components."""
import torch
from architecture.transformer.model import Transformer
from inference.sampling.sampling import sample

def create_mini_gpt(vocab_size=256, d_model=128, n_heads=4, n_layers=4, ffn_hidden_dim=344, max_seq_len=256):
    return Transformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, ffn_hidden_dim=ffn_hidden_dim, max_seq_len=max_seq_len)

@torch.no_grad()
def generate(model, prompt, max_new_tokens=50, temperature=1.0, top_k=50, top_p=0.9):
    model.eval()
    tokens = prompt.clone()
    for _ in range(max_new_tokens):
        logits = model(tokens)
        next_logits = logits[:, -1, :]
        next_token = sample(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)
        tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=-1)
    return tokens
