"""Command-line interface with JavaScript Object Notation (JSON) and Markdown reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .batching import batching_summary, schedule_stream
from .benchmark import make_request_stream, run_benchmark_suite
from .exporter import export_synthetic_model, load_model_json, synthetic_inputs
from .quantization import quantization_report


def run_pipeline(seed: int = 7, requests: int = 600, rate: float = 900.0, max_batch_size: int = 8,
                 max_wait_ms: float = 5.0, model_out: Path | None = None) -> dict[str, Any]:
    model = export_synthetic_model(seed=seed)
    reloaded = load_model_json(model.to_json())
    if model_out is not None:
        model_out.write_text(model.to_json(), encoding="utf-8")
    calibration = synthetic_inputs(512, model.input_dim, seed=seed + 1)
    stream = make_request_stream(requests, model.input_dim, rate)
    batches = schedule_stream(stream, max_batch_size, max_wait_ms)
    return {
        "model": {
            "name": model.metadata["name"],
            "seed": seed,
            "input_dim": model.input_dim,
            "output_dim": model.output_dim,
            "graph_sha256": model.sha256(),
            "roundtrip_sha256_matches": reloaded.sha256() == model.sha256(),
            "parameters": int(sum(t.size for t in model.weights.values())),
        },
        "quantization": quantization_report(model, calibration),
        "micro_batching": {
            "max_batch_size": max_batch_size,
            "max_wait_ms": max_wait_ms,
            **batching_summary(batches),
        },
        "benchmarks": run_benchmark_suite(model, stream, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms),
    }


def to_markdown(report: dict[str, Any]) -> str:
    m = report["model"]
    lines = [
        "# Model Serving, Quantization, and Micro-Batching Report",
        "",
        f"- Model: {m['name']} (seed {m['seed']}), {m['parameters']} parameters, input {m['input_dim']} -> output {m['output_dim']}",
        f"- Graph Secure Hash Algorithm 256-bit (SHA-256): {m['graph_sha256']}",
        f"- Export/load round trip identical: {m['roundtrip_sha256_matches']}",
        "",
        "## Post-Training Quantization (PTQ) Comparison",
        "",
        "| Scheme | Output cosine similarity | Output max abs error | Top-1 agreement | Size (bytes) | Compression ratio |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for q in report["quantization"]:
        lines.append(
            f"| {q['scheme'].upper()} | {q['output_cosine_similarity']} | {q['output_max_abs_error']} | "
            f"{q['top1_agreement']} | {q['scheme_bytes']} | {q['compression_ratio']}x |"
        )
    b = report["micro_batching"]
    lines += [
        "",
        "## Dynamic Micro-Batching",
        "",
        f"- Max batch size {b['max_batch_size']}, max wait window {b['max_wait_ms']} ms",
        f"- {b['requests']} requests grouped into {b['batches']} batches (average batch size {b['average_batch_size']})",
        f"- Average / max queue delay (ms): {b['average_queue_delay_ms']} / {b['max_queue_delay_ms']}",
        f"- Dispatch triggers: {b['triggers']}",
        "",
        "## Throughput vs. Latency Benchmark",
        "",
        "| Scheme | Throughput (requests/sec) | p50 (ms) | p95 (ms) | p99 (ms) | Average batch size |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["benchmarks"]:
        lines.append(
            f"| {r['scheme'].upper()} | {r['throughput_rps']} | {r['latency_p50_ms']} | {r['latency_p95_ms']} | "
            f"{r['latency_p99_ms']} | {r['average_batch_size']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export, quantize, micro-batch, and benchmark a synthetic model.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--rate", type=float, default=900.0, help="Arrival rate in requests/sec")
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-wait-ms", type=float, default=5.0)
    parser.add_argument("--model-out", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args(argv)
    report = run_pipeline(args.seed, args.requests, args.rate, args.max_batch_size, args.max_wait_ms, args.model_out)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.write_text(to_markdown(report), encoding="utf-8")
    if not args.json_out and not args.markdown_out:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0
