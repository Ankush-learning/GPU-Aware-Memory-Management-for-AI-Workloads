"""Experiment execution, logs, results, and cancellation endpoints."""

from fastapi import APIRouter, HTTPException

from backend.core.config import RESULTS_DASHBOARD_DIR
from backend.core.security import ensure_safe_subpath, validate_experiment_id
from backend.schemas.experiment import (
    ExperimentDetail,
    ExperimentLogsResponse,
    ExperimentRunRequest,
    ExperimentSummary,
)
from backend.schemas.results import ExperimentResultsResponse
from backend.services.benchmark_runner import get_experiment_catalog
from backend.services.experiment_manager import experiment_manager
from backend.services.results_parser import load_experiment_results

router = APIRouter(prefix="/api/experiments", tags=["Experiments"])


@router.get("", response_model=list[ExperimentSummary])
def list_experiments() -> list[ExperimentSummary]:
    return experiment_manager.list_experiments()


@router.get("/catalog")
def experiment_catalog() -> list[dict]:
    return get_experiment_catalog()


@router.post("/run", response_model=ExperimentSummary, status_code=202)
def run_experiment(req: ExperimentRunRequest) -> ExperimentSummary:
    return experiment_manager.start_experiment(req)


@router.get("/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: str) -> ExperimentDetail:
    validate_experiment_id(experiment_id)
    return experiment_manager.get_experiment(experiment_id)


@router.get("/{experiment_id}/logs", response_model=ExperimentLogsResponse)
def get_experiment_logs(experiment_id: str) -> ExperimentLogsResponse:
    validate_experiment_id(experiment_id)
    return experiment_manager.get_logs(experiment_id)


@router.get("/{experiment_id}/results", response_model=ExperimentResultsResponse)
def get_experiment_results(experiment_id: str) -> ExperimentResultsResponse:
    validate_experiment_id(experiment_id)
    detail = experiment_manager.get_experiment(experiment_id)
    exp_dir = ensure_safe_subpath(RESULTS_DASHBOARD_DIR, RESULTS_DASHBOARD_DIR / experiment_id)
    parsed = load_experiment_results(exp_dir, detail.experiment_type.value)
    if not parsed["rows"] and parsed["raw_json"] is None:
        raise HTTPException(
            status_code=404,
            detail=f"No result files found for experiment '{experiment_id}' (status={detail.status.value}).",
        )
    return ExperimentResultsResponse(
        experiment_id=experiment_id,
        experiment_type=detail.experiment_type.value,
        csv_filename=parsed["csv_filename"],
        rows=parsed["rows"],
        raw_json=parsed["raw_json"],
        metadata=detail.metadata,
    )


@router.post("/{experiment_id}/cancel", response_model=ExperimentSummary)
def cancel_experiment(experiment_id: str) -> ExperimentSummary:
    validate_experiment_id(experiment_id)
    return experiment_manager.cancel_experiment(experiment_id)
