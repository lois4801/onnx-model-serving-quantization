"""Dynamic micro-batching queue scheduler.

Requests are grouped into a batch as soon as the batch reaches max_batch_size, or when the
oldest queued request has waited max_wait_ms, whichever comes first."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    arrival_ms: float
    features: tuple[float, ...]


@dataclass
class Batch:
    batch_id: int
    requests: list[InferenceRequest]
    dispatched_ms: float
    trigger: str  # "size" | "wait" | "flush"

    @property
    def size(self) -> int:
        return len(self.requests)

    def queue_delays_ms(self) -> list[float]:
        return [self.dispatched_ms - r.arrival_ms for r in self.requests]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "size": self.size,
            "dispatched_ms": round(self.dispatched_ms, 6),
            "trigger": self.trigger,
            "request_ids": [r.request_id for r in self.requests],
        }


@dataclass
class MicroBatchScheduler:
    max_batch_size: int = 8
    max_wait_ms: float = 5.0
    _queue: deque[InferenceRequest] = field(default_factory=deque)
    _batches: list[Batch] = field(default_factory=list)
    _last_arrival_ms: float = field(default=float("-inf"))

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if self.max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")

    def submit(self, request: InferenceRequest) -> list[Batch]:
        if request.arrival_ms < self._last_arrival_ms:
            raise ValueError("requests must be submitted in non-decreasing arrival order")
        self._last_arrival_ms = request.arrival_ms
        dispatched = self.tick(request.arrival_ms)
        self._queue.append(request)
        if len(self._queue) >= self.max_batch_size:
            dispatched.append(self._dispatch(request.arrival_ms, "size"))
        return dispatched

    def tick(self, now_ms: float) -> list[Batch]:
        """Dispatch the queued batch if its oldest request has waited at least max_wait_ms."""
        if self._queue and now_ms - self._queue[0].arrival_ms >= self.max_wait_ms:
            return [self._dispatch(self._queue[0].arrival_ms + self.max_wait_ms, "wait")]
        return []

    def flush(self, now_ms: float) -> list[Batch]:
        if not self._queue:
            return []
        return [self._dispatch(max(now_ms, self._queue[-1].arrival_ms), "flush")]

    def _dispatch(self, at_ms: float, trigger: str) -> Batch:
        requests = [self._queue.popleft() for _ in range(min(len(self._queue), self.max_batch_size))]
        batch = Batch(len(self._batches) + 1, requests, at_ms, trigger)
        self._batches.append(batch)
        return batch

    @property
    def batches(self) -> list[Batch]:
        return list(self._batches)

    @property
    def pending(self) -> int:
        return len(self._queue)


def schedule_stream(requests: list[InferenceRequest], max_batch_size: int, max_wait_ms: float) -> list[Batch]:
    scheduler = MicroBatchScheduler(max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)
    batches: list[Batch] = []
    for request in sorted(requests, key=lambda r: r.arrival_ms):
        batches.extend(scheduler.submit(request))
    end = requests[-1].arrival_ms if requests else 0.0
    # Allow the final partial batch to expire by waiting, otherwise flush at end of stream.
    if scheduler.pending:
        batches.extend(scheduler.tick(end + max_wait_ms) or scheduler.flush(end))
    return batches


def batching_summary(batches: list[Batch]) -> dict[str, Any]:
    if not batches:
        return {"batches": 0, "requests": 0, "average_batch_size": 0.0, "max_queue_delay_ms": 0.0, "triggers": {}}
    delays = [d for b in batches for d in b.queue_delays_ms()]
    triggers: dict[str, int] = {}
    for b in batches:
        triggers[b.trigger] = triggers.get(b.trigger, 0) + 1
    total = sum(b.size for b in batches)
    return {
        "batches": len(batches),
        "requests": total,
        "average_batch_size": round(total / len(batches), 4),
        "max_batch_size_observed": max(b.size for b in batches),
        "average_queue_delay_ms": round(sum(delays) / len(delays), 6),
        "max_queue_delay_ms": round(max(delays), 6),
        "triggers": dict(sorted(triggers.items())),
    }
