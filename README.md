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
---

## Multi-Language Proof Suite

This repository is part of a **37-repository polyglot open-source engineering suite** spanning 7 production languages and infrastructure stacks. Explore the full [AI Engineering Proof Hub](https://github.com/lois4801/ai-engineering-proof-hub) or jump directly to native flagship repositories:

| Language / Stack | Flagship Repository | Focus Area |
| :--- | :--- | :--- |
| **Python** | [ai-systems-engineering-capstone-kit](https://github.com/lois4801/ai-systems-engineering-capstone-kit) | Unified 6-role AI, ML, Gen AI, Agentic, SWE & FDE primitives |
| **TypeScript** | [ts-agentic-streaming-sdk-kit](https://github.com/lois4801/ts-agentic-streaming-sdk-kit) | SSE/NDJSON streaming, incremental PII redaction & HITL tool sandbox |
| **Go** | [go-ai-gateway-rate-limiter](https://github.com/lois4801/go-ai-gateway-rate-limiter) | Race-free sharded rate limiter, failover router & idempotency middleware |
| **Java 21** | [java-enterprise-ai-workflow-engine](https://github.com/lois4801/java-enterprise-ai-workflow-engine) | Immutable DAG Saga orchestrator, tenant RBAC & SHA-256 audit ledger |
| **C# / .NET 8** | [dotnet-ai-adapter-kit](https://github.com/lois4801/dotnet-ai-adapter-kit) | Enterprise .NET AI provider adapter, circuit breaker & escalation hooks |
| **SQL / dbt** | [sql-dbt-data-quality-kit](https://github.com/lois4801/sql-dbt-data-quality-kit) | ELT runner, data quality gates & dbt staging/mart schema tests |
| **Terraform HCL** | [multicloud-ai-terraform-iac](https://github.com/lois4801/multicloud-ai-terraform-iac) | Multi-cloud AI infrastructure, budget guardrails & policy-as-code |
