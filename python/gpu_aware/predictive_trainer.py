"""Offline trace-based trainer for the C++ Predictive GPU Memory Allocator."""

import json
from pathlib import Path
from typing import Any

import numpy as np


def build_supervised_dataset(
    traces: list[list[dict[str, Any]]],
    horizon_ops: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct (X, y) from multiple recorded C++ allocation traces.
    X_t = [1, alloc_mb, delta_alloc_mb, alloc_rate_kops, mean_req_mb, free_ratio]
    y_t = max(alloc_mb[t+1 : t+1+horizon_ops]) — peak memory demand over the next K ops.
    """
    features: list[list[float]] = []
    targets: list[float] = []

    for samples in traces:
        if len(samples) <= horizon_ops + 1:
            continue
        alloc_series = [float(s["alloc_mb"]) for s in samples]
        for i in range(len(samples) - horizon_ops):
            s = samples[i]
            future_peak = max(alloc_series[i + 1 : i + 1 + horizon_ops])
            features.append([
                1.0,
                float(s["alloc_mb"]),
                float(s["delta_alloc_mb"]),
                float(s["alloc_rate_kops"]),
                float(s["mean_req_mb"]),
                float(s["free_ratio"]),
            ])
            targets.append(future_peak)

    if not features:
        raise ValueError("Not enough trace samples to build supervised dataset.")
    return np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)


def train_predictor_from_traces(
    traces: list[list[dict[str, Any]]],
    horizon_ops: int = 12,
    l2_reg: float = 1e-2,
    reclaim_quantile: float = 0.70,
    min_free_ratio_to_reclaim: float = 0.25,
) -> dict[str, Any]:
    """
    Fit a ridge-regularized linear peak-demand predictor on multi-run traces.
    Returns weights + validation metrics ready for gpu_aware.set_predictor_weights().
    """
    X, y = build_supervised_dataset(traces, horizon_ops=horizon_ops)
    n = X.shape[0]
    split = max(1, int(n * 0.8))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = (X[split:], y[split:]) if split < n else (X, y)

    reg = np.eye(X.shape[1], dtype=np.float64) * l2_reg
    reg[0, 0] = 0.0  # do not regularize bias
    w = np.linalg.solve(X_train.T @ X_train + reg, X_train.T @ y_train)

    y_pred = np.maximum(0.0, X_val @ w)
    mae_mb = float(np.mean(np.abs(y_val - y_pred)))
    ss_res = float(np.sum((y_val - y_pred) ** 2))
    ss_tot = float(np.sum((y_val - np.mean(y_val)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 1.0

    reclaim_threshold_mb = float(np.quantile(y, reclaim_quantile))

    return {
        "enabled": True,
        "bias": round(float(w[0]), 6),
        "w_alloc_mb": round(float(w[1]), 6),
        "w_delta_alloc_mb": round(float(w[2]), 6),
        "w_alloc_rate_kops": round(float(w[3]), 6),
        "w_mean_req_mb": round(float(w[4]), 6),
        "w_free_ratio": round(float(w[5]), 6),
        "reclaim_threshold_mb": round(reclaim_threshold_mb, 3),
        "min_free_ratio_to_reclaim": float(min_free_ratio_to_reclaim),
        "sample_interval_ops": 1,
        "training_meta": {
            "num_traces": len(traces),
            "num_samples": int(n),
            "horizon_ops": horizon_ops,
            "val_mae_mb": round(mae_mb, 3),
            "val_r2": round(r2, 4),
        },
    }


def save_weights(weights: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(weights, indent=2), encoding="utf-8")


def load_weights(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
