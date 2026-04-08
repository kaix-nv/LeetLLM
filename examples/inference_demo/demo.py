"""Demo: inference stack components working together."""
import torch
from inference.kv_cache.paged_attention import PagedKVCache
from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
from inference.sampling.sampling import sample

def demo_paged_kv_cache():
    print("=== Paged KV Cache Demo ===")
    cache = PagedKVCache(num_blocks=16, block_size=4, n_heads=2, head_dim=8)
    seq1 = cache.start_sequence()
    seq2 = cache.start_sequence()
    print(f"Started sequences: {seq1}, {seq2}")
    print(f"Free blocks: {cache.block_manager.num_free}/16")
    for i in range(6):
        cache.append(seq1, torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    for i in range(3):
        cache.append(seq2, torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    k1, v1 = cache.get_kv(seq1)
    k2, v2 = cache.get_kv(seq2)
    print(f"Seq 1: {k1.shape[2]} tokens cached")
    print(f"Seq 2: {k2.shape[2]} tokens cached")
    print(f"Free blocks: {cache.block_manager.num_free}/16")
    cache.free_sequence(seq1)
    print(f"After freeing seq 1: {cache.block_manager.num_free}/16 free\n")

def demo_continuous_batching():
    print("=== Continuous Batching Demo ===")
    scheduler = ContinuousBatchScheduler(max_batch_size=3)
    for i in range(5):
        scheduler.add_request(Request(id=i, prompt_tokens=[1, 2, 3], max_new_tokens=i + 1))
    print(f"Queued {len(scheduler.waiting)} requests")
    step = 0
    while scheduler.waiting or scheduler.running:
        batch = scheduler.schedule()
        step += 1
        for req in batch:
            req.generated_tokens.append(42)
        print(f"Step {step}: active requests = {[r.id for r in batch]}")
        scheduler.step_done(batch)
    print(f"Finished all {len(scheduler.finished)} requests in {step} steps\n")

def demo_sampling():
    print("=== Sampling Strategies Demo ===")
    torch.manual_seed(42)
    logits = torch.randn(1, 50)
    print(f"Greedy (T=0):     token {sample(logits, temperature=0.0).item()}")
    print(f"Low temp (T=0.3): token {sample(logits, temperature=0.3).item()}")
    print(f"High temp (T=2):  token {sample(logits, temperature=2.0).item()}")
    print(f"Top-k (k=5):      token {sample(logits, temperature=1.0, top_k=5).item()}")
    print(f"Top-p (p=0.9):    token {sample(logits, temperature=1.0, top_p=0.9).item()}\n")

def main():
    demo_paged_kv_cache()
    demo_continuous_batching()
    demo_sampling()
    print("All inference components working!")

if __name__ == "__main__":
    main()
