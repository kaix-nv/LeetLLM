"""Chunked Prefill (Sarathi) — split long prefills into chunks."""
from dataclasses import dataclass, field


def chunk_prefill(tokens, chunk_size):
    return [tokens[i:i + chunk_size] for i in range(0, len(tokens), chunk_size)]


@dataclass
class PrefillJob:
    request_id: int
    chunks: list[list[int]]
    current_chunk: int = 0

    @property
    def is_done(self):
        return self.current_chunk >= len(self.chunks)


class ChunkedPrefillScheduler:
    def __init__(self, max_tokens_per_step, chunk_size):
        self.max_tokens_per_step = max_tokens_per_step
        self.chunk_size = chunk_size
        self.prefill_queue: list[PrefillJob] = []

    def add_prefill(self, prompt_tokens, request_id):
        chunks = chunk_prefill(prompt_tokens, self.chunk_size)
        self.prefill_queue.append(PrefillJob(request_id=request_id, chunks=chunks))

    def next_step(self):
        result = {"prefill_tokens": [], "decode_request_ids": []}
        if self.prefill_queue:
            job = self.prefill_queue[0]
            if not job.is_done:
                result["prefill_tokens"] = job.chunks[job.current_chunk]
                job.current_chunk += 1
            if job.is_done:
                self.prefill_queue.pop(0)
        return result
