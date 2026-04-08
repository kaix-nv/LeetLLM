"""Continuous Batching (Orca) — dynamic request scheduling."""
from dataclasses import dataclass, field


@dataclass
class Request:
    id: int
    prompt_tokens: list[int]
    max_new_tokens: int
    generated_tokens: list[int] = field(default_factory=list)

    @property
    def is_finished(self):
        return len(self.generated_tokens) >= self.max_new_tokens


class ContinuousBatchScheduler:
    def __init__(self, max_batch_size):
        self.max_batch_size = max_batch_size
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []

    def add_request(self, request):
        self.waiting.append(request)

    def schedule(self):
        available_slots = self.max_batch_size - len(self.running)
        while available_slots > 0 and self.waiting:
            self.running.append(self.waiting.pop(0))
            available_slots -= 1
        return self.running

    def step_done(self, batch):
        still_running = []
        for req in batch:
            if req.is_finished:
                self.finished.append(req)
            else:
                still_running.append(req)
        self.running = still_running
