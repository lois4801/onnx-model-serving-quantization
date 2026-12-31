"""Post-Training Quantization (PTQ): FP32 baseline vs. FP16 vs. INT8 symmetric quantization,
with accuracy and calibration-error comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .exporter import GraphModel

BYTES_PER_VALUE = {"fp32": 4, "fp16": 2, "int8": 1}


@dataclass
class QuantizedTensor:
    name: str
    scheme: str
    values: np.ndarray
    scale: float | None = None

    @property
    def storage_bytes(self) -> int:
        extra = 4 if self.scale is not None else 0  # one FP32 scale per tensor for INT8
        return int(self.values.size) * BYTES_PER_VALUE[self.scheme] + extra

    def dequantize(self) -> np.ndarray:
        if self.scheme == "int8":
            return self.values.astype(np.float64) * float(self.scale)
        return self.values.astype(np.float64)


def quantize_tensor(name: str, tensor: np.ndarray, scheme: str) -> QuantizedTensor:
    arr = np.asarray(tensor, dtype=np.float32)
    if scheme == "fp32":
        return QuantizedTensor(name, scheme, arr.copy())
    if scheme == "fp16":
        return QuantizedTensor(name, scheme, arr.astype(np.float16))
    if scheme == "int8":
        max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return QuantizedTensor(name, scheme, q, scale=scale)
    raise ValueError(f"unsupported scheme '{scheme}' (expected fp32, fp16, or int8)")


def quantize_model(model: GraphModel, scheme: str) -> dict[str, QuantizedTensor]:
    return {name: quantize_tensor(name, tensor, scheme) for name, tensor in model.weights.items()}


def dequantized_weights(quantized: dict[str, QuantizedTensor]) -> dict[str, np.ndarray]:
    return {name: qt.dequantize() for name, qt in quantized.items()}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0.0:
        return 1.0 if np.allclose(x, y) else 0.0
    return float(np.dot(x, y) / denom)


def compare_scheme(model: GraphModel, scheme: str, inputs: np.ndarray) -> dict[str, Any]:
    """Compare a quantized model against the FP32 baseline on the same inputs."""
    baseline_outputs = model.forward(inputs)
    quantized = quantize_model(model, scheme)
    candidate_outputs = model.forward(inputs, dequantized_weights(quantized))
    baseline_bytes = sum(int(t.size) * 4 for t in model.weights.values())
    scheme_bytes = sum(qt.storage_bytes for qt in quantized.values())
    baseline_labels = np.argmax(baseline_outputs, axis=1)
    candidate_labels = np.argmax(candidate_outputs, axis=1)
    weight_errors = {
        name: float(np.max(np.abs(model.weights[name].astype(np.float64) - quantized[name].dequantize())))
        for name in model.weights
    }
    return {
        "scheme": scheme,
        "output_cosine_similarity": round(cosine_similarity(baseline_outputs, candidate_outputs), 8),
        "output_max_abs_error": round(float(np.max(np.abs(baseline_outputs - candidate_outputs))), 8),
        "output_mean_abs_error": round(float(np.mean(np.abs(baseline_outputs - candidate_outputs))), 8),
        "top1_agreement": round(float(np.mean(baseline_labels == candidate_labels)), 6),
        "weight_max_abs_error": round(max(weight_errors.values()), 8),
        "baseline_bytes": baseline_bytes,
        "scheme_bytes": scheme_bytes,
        "compression_ratio": round(baseline_bytes / scheme_bytes, 4),
    }


def quantization_report(model: GraphModel, inputs: np.ndarray) -> list[dict[str, Any]]:
    return [compare_scheme(model, scheme, inputs) for scheme in ("fp32", "fp16", "int8")]
