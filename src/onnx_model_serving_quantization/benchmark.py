"""Throughput (requests/sec) vs. p50/p95/p99 latency benchmark harness with a deterministic
simulated-clock mode for reproducible Continuous Integration (CI) and a wall-clock mode."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .batching import Batch, InferenceRequest, schedule_stream
from .exporter import GraphModel
from .quantization import dequantized_weights, quantize_model


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct, method="linear"))


def make_request_stream(n: int, input_dim: int, rate_per_second: float, seed: int = 23) -> list[InferenceRequest]:
    """Poisson arrival stream with deterministic seeded inter-arrival gaps."""
    if rate_per_second <= 0:
        raise ValueError("rate_per_second must be > 0")
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1000.0 / rate_per_second, size=n)
    arrivals = np.cumsum(gaps)
    features = rng.standard_normal((n, input_dim)).astype(np.float32)
    return [InferenceRequest(f"req-{i:05d}", float(arrivals[i]), tuple(float(v) for v in features[i])) for i in range(n)]


@dataclass(frozen=True)
class CostModel:
    """Simulated per-batch service time: fixed overhead plus per-request cost scaled by precision."""

    fixed_overhead_ms: float = 0.35
    per_request_ms: float = 0.08
    precision_factor: dict[str, float] | None = None

    def service_ms(self, batch_size: int, scheme: str) -> float:
        factors = self.precision_factor or {"fp32": 1.0, "fp16": 0.72, "int8": 0.5}
        return self.fixed_overhead_ms + self.per_request_ms * batch_size * factors[scheme]


def benchmark_scheme(
    model: GraphModel,
    scheme: str,
    requests: list[InferenceRequest],
    *,
    max_batch_size: int = 8,
    max_wait_ms: float = 5.0,
    cost_model: CostModel | None = None,
    clock: str = "simulated",
) -> dict[str, Any]:
    cost = cost_model or CostModel()
    weights = dequantized_weights(quantize_model(model, scheme))
    batches: list[Batch] = schedule_stream(requests, max_batch_size, max_wait_ms)
    latencies: list[float] = []
    server_free_ms = 0.0
    wall_compute_s = 0.0
    simulated_compute_ms = 0.0
    for batch in batches:
        start = max(batch.dispatched_ms, server_free_ms)
        x = np.asarray([r.features for r in batch.requests], dtype=np.float32)
        t0 = time.perf_counter()
        model.forward(x, weights)
        wall_compute_s += time.perf_counter() - t0
        if clock == "simulated":
            service = cost.service_ms(batch.size, scheme)
        elif clock == "wall":
            service = (time.perf_counter() - t0) * 1000.0
        else:
            raise ValueError("clock must be 'simulated' or 'wall'")
        simulated_compute_ms += service
        finish = start + service
        server_free_ms = finish
        latencies.extend(finish - r.arrival_ms for r in batch.requests)
    if not requests:
        return {"scheme": scheme, "requests": 0}
    first_arrival = min(r.arrival_ms for r in requests)
    horizon_ms = server_free_ms - first_arrival
    return {
        "scheme": scheme,
        "clock": clock,
        "requests": len(requests),
        "batches": len(batches),
        "average_batch_size": round(len(requests) / len(batches), 4),
        "throughput_rps": round(len(requests) / (horizon_ms / 1000.0), 3) if horizon_ms > 0 else 0.0,
        "latency_p50_ms": round(percentile(latencies, 50), 4),
        "latency_p95_ms": round(percentile(latencies, 95), 4),
        "latency_p99_ms": round(percentile(latencies, 99), 4),
        "latency_max_ms": round(max(latencies), 4),
        "measured_compute_seconds": round(wall_compute_s, 6),
        "service_time_total_ms": round(simulated_compute_ms, 4),
    }


def run_benchmark_suite(model: GraphModel, requests: list[InferenceRequest], **kwargs: Any) -> list[dict[str, Any]]:
    return [benchmark_scheme(model, scheme, requests, **kwargs) for scheme in ("fp32", "fp16", "int8")]
