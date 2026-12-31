import json

import numpy as np
import pytest

from onnx_model_serving_quantization.exporter import export_synthetic_model, load_model_json, synthetic_inputs


def test_export_is_deterministic_and_roundtrips():
    a = export_synthetic_model(seed=7)
    b = export_synthetic_model(seed=7)
    c = export_synthetic_model(seed=8)
    assert a.sha256() == b.sha256()
    assert a.sha256() != c.sha256()
    loaded = load_model_json(a.to_json())
    x = synthetic_inputs(16, a.input_dim)
    np.testing.assert_allclose(a.forward(x), loaded.forward(x), rtol=0, atol=0)
    ir = json.loads(a.to_json())
    assert [n["op_type"] for n in ir["graph"]["nodes"]] == ["Gemm", "Relu", "Gemm"]


def test_forward_shape_and_dimension_check():
    model = export_synthetic_model()
    assert model.forward(synthetic_inputs(5, model.input_dim)).shape == (5, model.output_dim)
    assert model.forward(np.zeros(model.input_dim)).shape == (1, model.output_dim)
    with pytest.raises(ValueError):
        model.forward(np.zeros((2, model.input_dim + 1)))


def test_load_rejects_unknown_format():
    with pytest.raises(ValueError):
        load_model_json(json.dumps({"ir_format": "other"}))
