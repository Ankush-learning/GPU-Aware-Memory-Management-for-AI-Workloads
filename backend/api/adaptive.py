"""Adaptive online-learning predictor endpoints (status, history, accuracy, updates, checkpoint)."""

import json
from pathlib import Path
from typing import Any
from fastapi import APIRouter, HTTPException

from backend.core.config import RESULTS_PROCESSED_DIR
from backend.schemas.experiment import ExperimentRunRequest, ExperimentType
from backend.services.experiment_manager import experiment_manager
from backend.services.results_parser import parse_csv_file

router = APIRouter(prefix="/api/adaptive", tags=["Adaptive Prediction"])

ADAPTIVE_CHECKPOINT_PATH = RESULTS_PROCESSED_DIR / "adaptive_checkpoint.json"
ADAPTIVE_BENCHMARK_CSV = RESULTS_PROCESSED_DIR / "adaptive_benchmark.csv"
ADAPTIVE_ABLATION_CSV = RESULTS_PROCESSED_DIR / "adaptive_ablation.csv"
STATIC_WEIGHTS_PATH = RESULTS_PROCESSED_DIR / "predictor_weights.json"


def _load_checkpoint() -> dict[str, Any]:
    if not ADAPTIVE_CHECKPOINT_PATH.is_file():
        return {}
    try:
        return json.loads(ADAPTIVE_CHECKPOINT_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read adaptive checkpoint: {exc}") from exc


@router.get("/status")
def adaptive_status() -> dict[str, Any]:
    ckpt = _load_checkpoint()
    summary = ckpt.get("summary", {})
    static_w = {}
    if STATIC_WEIGHTS_PATH.is_file():
        try:
            static_w = json.loads(STATIC_WEIGHTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            static_w = {}

    bench_rows = parse_csv_file(ADAPTIVE_BENCHMARK_CSV) if ADAPTIVE_BENCHMARK_CSV.is_file() else []
    ablation_rows = parse_csv_file(ADAPTIVE_ABLATION_CSV) if ADAPTIVE_ABLATION_CSV.is_file() else []

    return {
        "available": bool(ckpt),
        "model_version": ckpt.get("model_version", 1),
        "update_count": ckpt.get("update_count", 0),
        "rollback_count": ckpt.get("rollback_count", 0),
        "horizon_ops": ckpt.get("horizon_ops", 12),
        "l2_reg": ckpt.get("l2_reg", 0.05),
        "forgetting_factor": ckpt.get("forgetting_factor", 0.992),
        "update_interval_samples": ckpt.get("update_interval_samples", 24),
        "reclaim_threshold_mb": ckpt.get("reclaim_threshold_mb", 0.0),
        "rolling_mae_mb": summary.get("rolling_mae_mb", 0.0),
        "last_update_latency_ms": summary.get("last_update_latency_ms", 0.0),
        "completed_observations": summary.get("completed_observations", 0),
        "latest_prediction": summary.get("latest_prediction"),
        "adaptive_weights": ckpt.get("cpp_weights", {}),
        "static_weights": static_w,
        "benchmark_rows": bench_rows,
        "ablation_rows": ablation_rows,
        "data_source": "benchmark_trace_checkpoint",
    }


@router.get("/history")
def adaptive_history() -> dict[str, Any]:
    ckpt = _load_checkpoint()
    summary = ckpt.get("summary", {})
    return {
        "model_version": ckpt.get("model_version", 1),
        "rolling_mae_mb": summary.get("rolling_mae_mb", 0.0),
        "prediction_history": summary.get("prediction_history", []),
        "data_source": "benchmark_trace_checkpoint",
    }


@router.get("/accuracy")
def adaptive_accuracy() -> dict[str, Any]:
    ckpt = _load_checkpoint()
    summary = ckpt.get("summary", {})
    hist = summary.get("prediction_history", [])
    errors = [float(h.get("abs_error_mb", 0.0)) for h in hist]
    mae = (sum(errors) / len(errors)) if errors else 0.0
    sorted_err = sorted(errors)
    p95 = sorted_err[int(0.95 * (len(sorted_err) - 1))] if sorted_err else 0.0
    return {
        "model_version": ckpt.get("model_version", 1),
        "samples": len(errors),
        "mae_mb": round(mae, 3),
        "p95_error_mb": round(p95, 3),
        "update_count": ckpt.get("update_count", 0),
        "rollback_count": ckpt.get("rollback_count", 0),
    }


@router.get("/updates")
def adaptive_updates() -> dict[str, Any]:
    ckpt = _load_checkpoint()
    summary = ckpt.get("summary", {})
    return {
        "model_version": ckpt.get("model_version", 1),
        "update_count": ckpt.get("update_count", 0),
        "rollback_count": ckpt.get("rollback_count", 0),
        "update_history": summary.get("update_history", []),
    }


@router.get("/checkpoint")
def adaptive_checkpoint() -> dict[str, Any]:
    ckpt = _load_checkpoint()
    if not ckpt:
        raise HTTPException(status_code=404, detail="Adaptive predictor checkpoint not found yet. Run adaptive benchmark first.")
    return ckpt


@router.post("/benchmark")
def run_adaptive_benchmark() -> dict[str, Any]:
    req = ExperimentRunRequest(
        experiment_type=ExperimentType.ADAPTIVE,
        allocators=["pytorch_native", "gpu_aware_static", "gpu_aware_adaptive"],
        parameters={"trials": 2},
        label="Adaptive vs Static vs PyTorch Native",
    )
    summary = experiment_manager.submit(req)
    return summary.model_dump()
