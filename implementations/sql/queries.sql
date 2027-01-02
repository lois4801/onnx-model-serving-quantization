-- Model Calibration, Quantization & Drift Queries (onnx-model-serving-quantization)
SELECT onnx_artifact_id, ece_score, quant_mae, psi_drift
FROM onnx_quantization_runs
WHERE promoted = 1
ORDER BY ece_score ASC;

SELECT promoted, COUNT(*) AS checkpoints, ROUND(AVG(psi_drift), 3) AS avg_psi
FROM onnx_quantization_runs
GROUP BY promoted;

SELECT COUNT(*) AS drifted_runs
FROM onnx_quantization_runs
WHERE psi_drift > 0.15;
