"""System health and environment detection endpoints."""

from datetime import datetime, timezone
from fastapi import APIRouter

from backend.schemas.gpu import EnvironmentDetectionResponse
from backend.services.gpu_monitor import get_environment_detection, run_environment_validation

router = APIRouter(tags=["System"])


@router.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "gpu-aware-research-platform",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/api/system/environment", response_model=EnvironmentDetectionResponse)
def system_environment() -> EnvironmentDetectionResponse:
    return get_environment_detection()


@router.get("/api/system/validation")
def system_validation() -> dict:
    return run_environment_validation()
