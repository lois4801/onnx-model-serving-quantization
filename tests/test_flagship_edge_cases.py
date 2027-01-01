import numpy as np
import pytest

from onnx_model_serving_quantization.batching import (
    InferenceRequest,
    MicroBatchScheduler,
    batching_summary,
    schedule_stream,
)
from onnx_model_serving_quantization.benchmark import percentile
from onnx_model_serving_quantization.cli import main as cli_main, run_pipeline, to_markdown
from onnx_model_serving_quantization.exporter import export_synthetic_model, load_model_json, synthetic_inputs
from onnx_model_serving_quantization.quantization import compare_scheme, cosine_similarity, quantize_model


def test_cosine_similarity_identical_and_orthogonal():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_export_and_load_model_json_preserves_sha256():
    model = export_synthetic_model(seed=11, input_dim=8, hidden_dim=16, output_dim=4)
    reloaded = load_model_json(model.to_json())
    assert model.sha256() == reloaded.sha256()


def test_quantize_model_int8_reduces_storage_bytes():
    model = export_synthetic_model(seed=3, input_dim=8, hidden_dim=16, output_dim=4)
    q_fp32 = quantize_model(model, "fp32")
    q_int8 = quantize_model(model, "int8")
    b_fp32 = sum(t.storage_bytes for t in q_fp32.values())
    b_int8 = sum(t.storage_bytes for t in q_int8.values())
    assert b_int8 < b_fp32


def test_compare_scheme_int8_preserves_high_cosine_similarity():
    model = export_synthetic_model(seed=5, input_dim=8, hidden_dim=16, output_dim=4)
    xs = synthetic_inputs(16, 8, seed=5)
    comp = compare_scheme(model, "int8", xs)
    assert comp["output_cosine_similarity"] > 0.95


def test_micro_batch_scheduler_flush_empty_and_partial():
    sched = MicroBatchScheduler(max_batch_size=4, max_wait_ms=10.0)
    sched.flush(now_ms=0.0)
    assert sched.batches == []
    sched.submit(InferenceRequest("r1", 0.0, (1.0,)))
    sched.submit(InferenceRequest("r2", 1.0, (2.0,)))
    sched.flush(now_ms=5.0)
    assert len(sched.batches) == 1
    assert sched.batches[0].size == 2


def test_schedule_stream_and_summary_metrics():
    reqs = [InferenceRequest(f"r{i}", float(i * 2), (0.5,)) for i in range(10)]
    batches = schedule_stream(reqs, max_batch_size=4, max_wait_ms=10.0)
    summary = batching_summary(batches)
    assert summary["requests"] == 10
    assert summary["batches"] >= 3


def test_percentile_monotonic():
    vals = [1.0, 2.0, 3.0, 4.0, 100.0]
    assert percentile(vals, 50) <= percentile(vals, 95) <= percentile(vals, 99)


def test_cli_pipeline_and_markdown(capsys):
    rep = run_pipeline(seed=7, requests=20, rate=100.0, max_batch_size=4, max_wait_ms=10.0)
    assert len(to_markdown(rep)) > 40
    rc = cli_main(["--requests", "12"])
    assert rc == 0
    assert len(capsys.readouterr().out.strip()) > 0
