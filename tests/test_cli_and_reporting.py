import json


from onnx_model_serving_quantization.batching import (
    InferenceRequest,
    MicroBatchScheduler,
    batching_summary,
    schedule_stream,
)
from onnx_model_serving_quantization.cli import main, run_pipeline, to_markdown
from onnx_model_serving_quantization.exporter import export_synthetic_model, load_model_json, synthetic_inputs


def req(i, t):
    return InferenceRequest(f"r{i}", t, (0.0,))


def test_cli_json_and_markdown_reports(tmp_path, capsys):
    json_out = tmp_path / "r.json"
    md_out = tmp_path / "r.md"
    model_out = tmp_path / "model.json"
    assert main(["--requests", "120", "--json-out", str(json_out), "--markdown-out", str(md_out), "--model-out", str(model_out)]) == 0
    report = json.loads(json_out.read_text())
    assert report["model"]["roundtrip_sha256_matches"] is True
    assert [q["scheme"] for q in report["quantization"]] == ["fp32", "fp16", "int8"]
    assert "Compression ratio" in md_out.read_text()
    assert load_model_json(model_out.read_text()).sha256() == report["model"]["graph_sha256"]
    assert main(["--requests", "50"]) == 0
    assert json.loads(capsys.readouterr().out)["micro_batching"]["requests"] == 50
    assert "Throughput" in to_markdown(run_pipeline(requests=40))
