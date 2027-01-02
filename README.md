<div align="center">

<img src="assets/hero-banner.svg" alt="onnx-model-serving-quantization — Brushed Aluminum & Electric Crimson" width="1000">

<br/>

[![CI](https://github.com/lois4801/onnx-model-serving-quantization/actions/workflows/ci.yml/badge.svg?style=flat-square)](https://github.com/lois4801/onnx-model-serving-quantization/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-F5F6F8?style=flat-square&labelColor=BE123C)
![Dependencies](https://img.shields.io/badge/dependencies-NumPy-1E293B?style=flat-square)
![Tests](https://img.shields.io/badge/tests-24%20passing-10B981?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-334155?style=flat-square)

<p><strong>ONNX Model Serving & Quantization Lab</strong> — Deterministic FP32/FP16/INT8 symmetric quantization, SHA-256 graph IR export, dynamic micro-batch scheduling, and latency/compression benchmarking.</p>

</div>

---

## 1. Architecture & Workflow Visuals

### Visual 1: Inference Quantization Flow

<div align="center">
  <img src="assets/inference-quantization-flow.gif" alt="onnx-model-serving-quantization — Inference Quantization Flow" width="940">
</div>

**What this visual shows and why it matters:** Visualizes model graph export, FP32→FP16→INT8 quantization with cosine-similarity verification, dynamic micro-batch scheduling, and p95 latency benchmarking.

---

## 2. Why This Matters

Deploying ML models at low latency and cost requires balancing quantization compression against numerical fidelity while tuning dynamic micro-batching under live arrival rates. This kit provides an auditable FP32/FP16/INT8 quantization lab, micro-batch queue simulator, and latency/throughput benchmark suite.

---

## 3. Module & Capability Matrix

| Module | Core Primitives | Guarantees & Failure Modes Handled |
| --- | --- | --- |
| `exporter.py` | GraphModel, export_synthetic_model, load_model_json | Deterministic MLP graph IR serialization with SHA-256 checksum verification |
| `quantization.py` | quantize_tensor, quantize_model, compare_scheme | Symmetric INT8 and FP16 quantization with cosine similarity and compression ratios |
| `batching.py` | MicroBatchScheduler, schedule_stream, batching_summary | Deadline-bounded dynamic micro-batching with queue-delay telemetry |
| `benchmark.py / cli.py` | run_benchmark_suite, onnx-serving-demo CLI | End-to-end latency percentile and cost-model comparison across precision schemes |

---

## 4. Quickstart & Runnable Walkthrough

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
onnx-serving-demo --requests 40
```

---

## Multi-Language Implementations (TypeScript, Go, Java, C, C# / .NET 8 & SQLite SQL)

Alongside the primary Python package in `src/`, this repository includes native, zero-dependency domain implementations of **ONNX Int8 Symmetric Quantization & Micro-Batch Engine** under `implementations/` so engineering teams can adopt or benchmark the same core logic across polyglot stacks:

| Language / Runtime | Directory | Run / Verification Command |
| :--- | :--- | :--- |
| **TypeScript (Node 24)** | `implementations/typescript/` | `node --test implementations/typescript/index.test.ts` |
| **Go (1.21+)** | `implementations/go/` | `cd implementations/go && go test -v ./...` |
| **Java (21 LTS)** | `implementations/java/` | `cd implementations/java && javac CoreEngine.java CoreEngineTest.java && java CoreEngineTest` |
| **C (C11 / GCC)** | `implementations/c/` | `gcc -std=c11 -Wall -Wextra -Werror implementations/c/core.c implementations/c/test_core.c -lm -o /tmp/test_core && /tmp/test_core` |
| **C# / .NET 8 (xUnit)** | `implementations/csharp/` | `dotnet test implementations/csharp/CoreEngine.csproj` |
| **SQLite SQL** | `implementations/sql/` | `python3 -c "import sqlite3; c=sqlite3.connect(':memory:'); c.executescript(open('implementations/sql/schema.sql').read()); print('SQLite schema & seed OK')"` |

---

## 5. Verification & Quality Summary

| Check | Status | Details |
| --- | --- | --- |
| Automated Test Suite | Passing (`24` tests) | Covers core paths, boundary conditions, failure/recovery, adversarial inputs, and CLI smoke tests |
| Visual Identity | Bespoke Luxury Theme | `Brushed Aluminum & Electric Crimson` animated SVG hero (`assets/hero-banner.svg`) + animated workflow visual(s) |
| Runtime Footprint | `NumPy` | Deterministic, local-first execution with reproducible seeds |
| Security & IP Hygiene | Verified (`0` leaks) | Zero secrets, zero private URLs, zero external credentials — see [`SECURITY.md`](SECURITY.md) |

---

## 6. Security & Scope Boundary

This repository is strictly a **standalone, synthetic open-source reference kit** designed for reproducible engineering verification, architecture evaluation, and CI testing. It contains **no production credentials, no private endpoints, and no proprietary application internals**. See [`SECURITY.md`](SECURITY.md) for responsible disclosure guidelines and [`LICENSE`](LICENSE) for MIT licensing terms.
