"""Deterministic synthetic model exporter producing an Open Neural Network Exchange (ONNX)-style
graph in JavaScript Object Notation (JSON).

The graph mirrors the ONNX Intermediate Representation (IR) concepts of inputs, outputs, nodes,
and initializers, without requiring the heavyweight onnx / onnxruntime packages, so Continuous
Integration (CI) stays fast and deterministic."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

IR_FORMAT = "onnx-style-graph-json"
IR_VERSION = 1


@dataclass
class GraphModel:
    """A small feed-forward graph: Gemm -> Relu -> Gemm."""

    weights: dict[str, np.ndarray]
    metadata: dict[str, Any]

    @property
    def input_dim(self) -> int:
        return int(self.weights["W1"].shape[0])

    @property
    def output_dim(self) -> int:
        return int(self.weights["W2"].shape[1])

    def forward(self, x: np.ndarray, weights: dict[str, np.ndarray] | None = None) -> np.ndarray:
        w = weights or self.weights
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != self.input_dim:
            raise ValueError(f"expected input dimension {self.input_dim}, got {x.shape[1]}")
        hidden = np.maximum(x @ w["W1"].astype(np.float64) + w["b1"].astype(np.float64), 0.0)
        return hidden @ w["W2"].astype(np.float64) + w["b2"].astype(np.float64)

    def to_ir(self) -> dict[str, Any]:
        return {
            "ir_format": IR_FORMAT,
            "ir_version": IR_VERSION,
            "metadata": dict(self.metadata),
            "graph": {
                "name": self.metadata.get("name", "synthetic_mlp"),
                "inputs": [{"name": "features", "dtype": "float32", "shape": ["batch", self.input_dim]}],
                "outputs": [{"name": "logits", "dtype": "float32", "shape": ["batch", self.output_dim]}],
                "nodes": [
                    {"op_type": "Gemm", "inputs": ["features", "W1", "b1"], "outputs": ["hidden_linear"]},
                    {"op_type": "Relu", "inputs": ["hidden_linear"], "outputs": ["hidden"]},
                    {"op_type": "Gemm", "inputs": ["hidden", "W2", "b2"], "outputs": ["logits"]},
                ],
                "initializers": {
                    name: {"dtype": "float32", "shape": list(arr.shape), "values": arr.astype(np.float32).tolist()}
                    for name, arr in sorted(self.weights.items())
                },
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_ir(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def export_synthetic_model(seed: int = 7, input_dim: int = 32, hidden_dim: int = 64, output_dim: int = 4) -> GraphModel:
    """Create a deterministic synthetic Multi-Layer Perceptron (MLP) with seeded weights."""
    if min(input_dim, hidden_dim, output_dim) < 1:
        raise ValueError("all dimensions must be >= 1")
    rng = np.random.default_rng(seed)
    weights = {
        "W1": (rng.standard_normal((input_dim, hidden_dim)) / np.sqrt(input_dim)).astype(np.float32),
        "b1": (rng.standard_normal(hidden_dim) * 0.1).astype(np.float32),
        "W2": (rng.standard_normal((hidden_dim, output_dim)) / np.sqrt(hidden_dim)).astype(np.float32),
        "b2": (rng.standard_normal(output_dim) * 0.1).astype(np.float32),
    }
    metadata = {"name": "synthetic_mlp", "seed": seed, "producer": "onnx-model-serving-quantization"}
    return GraphModel(weights=weights, metadata=metadata)


def load_model_json(text: str) -> GraphModel:
    data = json.loads(text)
    if data.get("ir_format") != IR_FORMAT:
        raise ValueError("unsupported graph format")
    initializers = data["graph"]["initializers"]
    weights = {name: np.asarray(spec["values"], dtype=np.float32).reshape(spec["shape"]) for name, spec in initializers.items()}
    missing = {"W1", "b1", "W2", "b2"} - set(weights)
    if missing:
        raise ValueError(f"graph is missing initializers: {sorted(missing)}")
    return GraphModel(weights=weights, metadata=dict(data.get("metadata", {})))


def synthetic_inputs(n: int, input_dim: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, input_dim)).astype(np.float32)
