
import numpy as np
import pytest

from onnx_model_serving_quantization.batching import (
    InferenceRequest,
    MicroBatchScheduler,
    batching_summary,
    schedule_stream,
)
from onnx_model_serving_quantization.benchmark import make_request_stream, percentile, run_benchmark_suite
from onnx_model_serving_quantization.exporter import export_synthetic_model, load_model_json, synthetic_inputs
from onnx_model_serving_quantization.quantization import (
    compare_scheme,
    cosine_similarity,
    dequantized_weights,
    quantize_model,
    quantize_tensor,
    quantization_report,
)


def req(i, t):
    return InferenceRequest(f"r{i}", t, (0.0,))


def test_int8_symmetric_quantization_bounds_and_zero_point():
    tensor = np.array([-1.0, -0.5, 0.0, 0.25, 1.0], dtype=np.float32)
    q = quantize_tensor("w", tensor, "int8")
    assert q.values.dtype == np.int8
    assert q.values.min() >= -127 and q.values.max() <= 127
    assert q.values[2] == 0  # symmetric quantization maps 0 to 0
    assert q.values[0] == -127 and q.values[-1] == 127
    assert q.scale == pytest.approx(1.0 / 127.0)


def test_fp16_roundtrip_is_close():
    tensor = np.linspace(-2, 2, 101, dtype=np.float32)
    q = quantize_tensor("w", tensor, "fp16")
    assert q.values.dtype == np.float16
    assert np.max(np.abs(q.dequantize() - tensor)) < 2e-3


def test_unknown_scheme_rejected():
    with pytest.raises(ValueError):
        quantize_tensor("w", np.zeros(3), "int4")


def test_quantization_report_accuracy_and_compression():
    model = export_synthetic_model()
    report = {r["scheme"]: r for r in quantization_report(model, synthetic_inputs(256, model.input_dim))}
    assert report["fp32"]["output_max_abs_error"] == 0.0
    assert report["fp32"]["compression_ratio"] == 1.0
    assert report["fp16"]["output_cosine_similarity"] > 0.99999
    assert report["int8"]["output_cosine_similarity"] > 0.999
    assert report["int8"]["top1_agreement"] > 0.95
    assert 1.9 < report["fp16"]["compression_ratio"] <= 2.0
    assert 3.5 < report["int8"]["compression_ratio"] < 4.0
    assert report["int8"]["output_max_abs_error"] >= report["fp16"]["output_max_abs_error"]


def test_dequantized_int8_weights_within_half_scale():
    model = export_synthetic_model()
    q = quantize_model(model, "int8")
    for name, restored in dequantized_weights(q).items():
        assert np.max(np.abs(restored - model.weights[name])) <= q[name].scale / 2 + 1e-7


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [0, 0]) == 1.0


def test_micro_batching_dispatches_on_size():
    batches = schedule_stream([req(i, i * 0.1) for i in range(8)], max_batch_size=4, max_wait_ms=100.0)
    assert [b.size for b in batches] == [4, 4]
    assert all(b.trigger == "size" for b in batches)


def test_micro_batching_dispatches_on_wait_window():
    batches = schedule_stream([req(0, 0.0), req(1, 1.0), req(2, 20.0), req(3, 21.0)], max_batch_size=8, max_wait_ms=5.0)
    assert [b.size for b in batches] == [2, 2]
    assert batches[0].trigger == "wait"
    assert batches[0].dispatched_ms == pytest.approx(5.0)
    assert max(batches[0].queue_delays_ms()) <= 5.0 + 1e-9


def test_micro_batching_flush_and_validation():
    scheduler = MicroBatchScheduler(max_batch_size=4, max_wait_ms=50)
    scheduler.submit(req(0, 0.0))
    scheduler.submit(req(1, 1.0))
    flushed = scheduler.flush(2.0)
    assert flushed[0].trigger == "flush" and flushed[0].size == 2 and scheduler.pending == 0
    with pytest.raises(ValueError):
        scheduler.submit(req(2, 0.5))
    with pytest.raises(ValueError):
        MicroBatchScheduler(max_batch_size=0)
    summary = batching_summary(flushed)
    assert summary["requests"] == 2 and summary["triggers"] == {"flush": 1}


def test_percentile_helper():
    values = list(range(1, 101))
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile([], 95) == 0.0
    assert percentile(values, 99) >= percentile(values, 95) >= percentile(values, 50)


def test_benchmark_suite_orders_latency_percentiles_and_precision_speed():
    model = export_synthetic_model()
    stream = make_request_stream(400, model.input_dim, 800.0)
    results = {r["scheme"]: r for r in run_benchmark_suite(model, stream)}
    for r in results.values():
        assert r["requests"] == 400
        assert r["latency_p50_ms"] <= r["latency_p95_ms"] <= r["latency_p99_ms"] <= r["latency_max_ms"]
        assert r["throughput_rps"] > 0
    assert results["int8"]["throughput_rps"] >= results["fp32"]["throughput_rps"]
    again = {r["scheme"]: r for r in run_benchmark_suite(model, stream)}
    assert again["fp32"]["latency_p95_ms"] == results["fp32"]["latency_p95_ms"]
