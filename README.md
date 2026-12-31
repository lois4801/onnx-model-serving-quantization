<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img src="assets/hero-light.svg" alt="onnx-model-serving-quantization — model serving, quantization, micro-batching, and latency benchmarks" width="1000">
</picture>

<br/>

[![CI](https://github.com/lois4801/onnx-model-serving-quantization/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/onnx-model-serving-quantization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-047857?style=flat-square)
![Stack](https://img.shields.io/badge/stack-Python%20%2B%20NumPy-4338CA?style=flat-square)
![Focus](https://img.shields.io/badge/focus-inference%20optimization-0F766E?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p>A production-style <strong>model serving and inference optimization</strong> engine: deterministic Open Neural Network Exchange (<strong>ONNX</strong>)-style model export, <strong>FP32 vs. FP16 vs. INT8</strong> symmetric Post-Training Quantization (PTQ) with accuracy comparison, a <strong>dynamic micro-batching</strong> scheduler, and a throughput vs. p50/p95/p99 latency benchmark harness.</p>

</div>

<img src="assets/divider.svg" alt="" width="100%">

> [!TIP]
> **Recruiter quick check:** inspect the 4 scoped merged [Pull Requests](https://github.com/lois4801/onnx-model-serving-quantization/pulls?q=is%3Apr+is%3Amerged), confirm Continuous Integration (CI) passes on Python 3.10–3.12, and run `python -m onnx_model_serving_quantization --markdown-out report.md`.

## What Is This Repository For? (Plain-English Overview)

A trained model is only useful if it answers quickly and cheaply under real traffic. Machine Learning (ML) engineers make that happen by shrinking the model (quantization), grouping requests together (micro-batching), and measuring the tradeoff between throughput and tail latency.

This repository is a readable, dependency-light reference implementation of that workflow:

1. **Export:** create a deterministic synthetic neural network and serialize it as an ONNX-style graph (inputs, outputs, nodes, initializers) in JavaScript Object Notation (JSON).
2. **Quantize:** convert 32-bit floating point (FP32) weights to 16-bit floating point (FP16) and 8-bit integer (INT8) symmetric quantization, then compare output cosine similarity, maximum absolute error, top-1 agreement, and compression ratio.
3. **Micro-batch:** group incoming requests until the batch reaches a maximum size or the oldest request has waited a maximum window.
4. **Benchmark:** measure throughput (requests/sec) and p50/p95/p99 latency per precision, and write JSON and Markdown reports.

## Animated Workflow

<div align="center">
  <img src="assets/inference-quantization-flow.gif" alt="Model export, quantization, micro-batching, and benchmark workflow" width="850">
</div>

**Plain-English Explanation:** A seeded synthetic model is exported as an ONNX-style graph (Step 01). The same weights are stored as FP32, FP16, and INT8, and each version is scored against the FP32 baseline for accuracy loss and size reduction (Step 02). Incoming requests wait in a queue and are released as a micro-batch when the batch is full or the wait window expires (Step 03). The benchmark harness runs every precision through the same request stream and records throughput and p50/p95/p99 latency (Step 04). The report shows whether the smaller, faster model stayed accurate enough to ship (Step 05).

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v --tb=short
python -m onnx_model_serving_quantization
python -m onnx_model_serving_quantization --json-out report.json --markdown-out report.md --model-out model.json
```

## Design Decisions, Tradeoffs & Known Limitations

- **Pure Python + NumPy:** no onnxruntime, PyTorch, or native quantization kernels, so CI stays fast and deterministic across Python 3.10–3.12.
- **ONNX-style graph, not binary protobuf:** the exported graph mirrors ONNX Intermediate Representation (IR) concepts in JSON. It is a teaching and testing representation, not a drop-in `.onnx` file.
- **Simulated service-time model:** the default benchmark uses a deterministic cost model (fixed overhead plus per-request cost scaled by precision) so latency percentiles are reproducible. A `clock="wall"` mode measures real NumPy compute time.
- **Weight-only symmetric INT8:** activations stay in floating point; asymmetric and per-channel quantization are out of scope for this reference implementation.

## Scoped Pull Request History

| PR | Branch | Scope |
|---|---|---|
| [#1](https://github.com/lois4801/onnx-model-serving-quantization/pull/1) | `feat/core-schemas` | Deterministic ONNX-style graph export, load, and SHA-256 fingerprint + unit tests |
| [#2](https://github.com/lois4801/onnx-model-serving-quantization/pull/2) | `feat/core-engine` | FP16/INT8 quantization comparison, micro-batching scheduler, benchmark harness + tests |
| [#3](https://github.com/lois4801/onnx-model-serving-quantization/pull/3) | `feat/cli-and-reporting` | Command-line interface, JSON and Markdown reports + integration tests |
| [#4](https://github.com/lois4801/onnx-model-serving-quantization/pull/4) | `docs/animated-readme-and-architecture` | Dark/Light animated SVG hero banners, studio-grade workflow GIF, and executive README |
