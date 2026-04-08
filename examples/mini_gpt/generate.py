"""Demo: generate text with Mini-GPT. Uses random weights."""
import torch
from examples.mini_gpt.model import create_mini_gpt, generate

def main():
    print("Creating Mini-GPT model...")
    model = create_mini_gpt()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")
    prompt = torch.randint(0, 256, (1, 8))
    print(f"  Prompt tokens: {prompt[0].tolist()}")
    print("Generating...")
    output = generate(model, prompt, max_new_tokens=32, temperature=0.8)
    print(f"  Generated tokens: {output[0].tolist()}")
    text = bytes(output[0].tolist()).decode("ascii", errors="replace")
    print(f"  Decoded (ASCII): {text!r}")
    print("Done! All components working end-to-end.")

if __name__ == "__main__":
    main()
