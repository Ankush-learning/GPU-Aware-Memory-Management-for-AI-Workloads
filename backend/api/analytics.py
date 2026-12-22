"""Research analytics and cross-allocator comparison endpoints."""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from backend.core.config import RESULTS_PROCESSED_DIR
from backend.core.security import validate_experiment_id
from backend.schemas.results import AnalyticsCategoryResponse, ComparisonResponse
from backend.services.results_parser import compute_comparison_findings, load_category_analytics, parse_csv_file, parse_json_file

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


def _safe_load(category: str, experiment_id: Optional[str]) -> AnalyticsCategoryResponse:
    if experiment_id and experiment_id != "baseline":
        validate_experiment_id(experiment_id)
    try:
        data = load_category_analytics(category, experiment_id)
        return AnalyticsCategoryResponse(**data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/comparison", response_model=ComparisonResponse)
def analytics_comparison(
    allocation_id: Optional[str] = Query(default=None),
    fragmentation_id: Optional[str] = Query(default=None),
    reuse_id: Optional[str] = Query(default=None),
    concurrent_id: Optional[str] = Query(default=None),
    training_id: Optional[str] = Query(default=None),
) -> ComparisonResponse:
    alloc = _safe_load("allocation", allocation_id)
    frag = _safe_load("fragmentation", fragmentation_id)
    reuse = _safe_load("reuse", reuse_id)
    conc = _safe_load("concurrent", concurrent_id)
    train = _safe_load("training", training_id)

    findings = compute_comparison_findings(
        alloc.rows, frag.rows, reuse.rows, conc.rows, train.rows
    )
    return ComparisonResponse(
        sources={
            "allocation": alloc.source_experiment_id,
            "fragmentation": frag.source_experiment_id,
            "reuse": reuse.source_experiment_id,
            "concurrent": conc.source_experiment_id,
            "training": train.source_experiment_id,
        },
        allocation=alloc.rows,
        fragmentation=frag.rows,
        reuse=reuse.rows,
        concurrent=conc.rows,
        training=train.rows,
        findings=findings,
    )


@router.get("/ablation")
def analytics_ablation() -> dict:
    csv_path = RESULTS_PROCESSED_DIR / "ablation_studies.csv"
    return {
        "source_file": "results/processed/ablation_studies.csv",
        "rows": parse_csv_file(csv_path),
    }


@router.get("/predictive")
def analytics_predictive() -> dict:
    csv_path = RESULTS_PROCESSED_DIR / "predictive_benchmark.csv"
    weights_path = RESULTS_PROCESSED_DIR / "predictor_weights.json"
    return {
        "source_file": "results/processed/predictive_benchmark.csv",
        "rows": parse_csv_file(csv_path),
        "weights": parse_json_file(weights_path),
    }


@router.get("/allocation", response_model=AnalyticsCategoryResponse)
def analytics_allocation(experiment_id: Optional[str] = Query(default=None)) -> AnalyticsCategoryResponse:
    return _safe_load("allocation", experiment_id)


@router.get("/fragmentation", response_model=AnalyticsCategoryResponse)
def analytics_fragmentation(experiment_id: Optional[str] = Query(default=None)) -> AnalyticsCategoryResponse:
    return _safe_load("fragmentation", experiment_id)


@router.get("/reuse", response_model=AnalyticsCategoryResponse)
def analytics_reuse(experiment_id: Optional[str] = Query(default=None)) -> AnalyticsCategoryResponse:
    return _safe_load("reuse", experiment_id)


@router.get("/concurrent", response_model=AnalyticsCategoryResponse)
def analytics_concurrent(experiment_id: Optional[str] = Query(default=None)) -> AnalyticsCategoryResponse:
    return _safe_load("concurrent", experiment_id)


@router.get("/training", response_model=AnalyticsCategoryResponse)
def analytics_training(experiment_id: Optional[str] = Query(default=None)) -> AnalyticsCategoryResponse:
    return _safe_load("training", experiment_id)
