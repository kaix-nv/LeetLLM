import pytest


def test_scheduler_add_request():
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    scheduler.add_request(Request(id=0, prompt_tokens=[1, 2, 3], max_new_tokens=10))
    assert len(scheduler.waiting) == 1


def test_scheduler_forms_batch():
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    for i in range(3):
        scheduler.add_request(Request(id=i, prompt_tokens=[1, 2], max_new_tokens=5))
    batch = scheduler.schedule()
    assert len(batch) == 3


def test_scheduler_respects_max_batch():
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    for i in range(5):
        scheduler.add_request(Request(id=i, prompt_tokens=[1], max_new_tokens=5))
    batch = scheduler.schedule()
    assert len(batch) <= 2


def test_scheduler_removes_finished():
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
    scheduler = ContinuousBatchScheduler(max_batch_size=4)
    scheduler.add_request(Request(id=0, prompt_tokens=[1, 2], max_new_tokens=2))
    batch = scheduler.schedule()
    batch[0].generated_tokens = [10, 20]
    scheduler.step_done(batch)
    assert len(scheduler.running) == 0
    assert len(scheduler.finished) == 1


def test_scheduler_backfills_slots():
    from inference.batching.continuous_batching import ContinuousBatchScheduler, Request
    scheduler = ContinuousBatchScheduler(max_batch_size=2)
    scheduler.add_request(Request(id=0, prompt_tokens=[1], max_new_tokens=1))
    scheduler.add_request(Request(id=1, prompt_tokens=[2], max_new_tokens=5))
    scheduler.add_request(Request(id=2, prompt_tokens=[3], max_new_tokens=5))
    batch = scheduler.schedule()
    batch[0].generated_tokens = [10]
    scheduler.step_done(batch)
    batch = scheduler.schedule()
    assert len(batch) == 2
    assert 2 in {r.id for r in batch}


def test_chunked_prefill_splits_long_prompt():
    from inference.batching.chunked_prefill import chunk_prefill
    chunks = chunk_prefill(list(range(100)), chunk_size=32)
    assert len(chunks) == 4
    assert chunks[0] == list(range(32))


def test_chunked_prefill_short_prompt():
    from inference.batching.chunked_prefill import chunk_prefill
    chunks = chunk_prefill([1, 2, 3], chunk_size=32)
    assert len(chunks) == 1


def test_chunked_prefill_interleave():
    from inference.batching.chunked_prefill import ChunkedPrefillScheduler
    scheduler = ChunkedPrefillScheduler(max_tokens_per_step=8, chunk_size=4)
    scheduler.add_prefill([10, 20, 30, 40, 50, 60], request_id=0)
    step = scheduler.next_step()
    assert step["prefill_tokens"] == [10, 20, 30, 40]
    step = scheduler.next_step()
    assert step["prefill_tokens"] == [50, 60]
