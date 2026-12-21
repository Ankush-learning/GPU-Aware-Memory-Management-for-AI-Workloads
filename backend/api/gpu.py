"""GPU hardware info, live metrics, and memory endpoints."""

from fastapi import APIRouter

from backend.schemas.gpu import GpuInfoResponse, GpuMemorySnapshotResponse, GpuMetricsResponse
from backend.services.gpu_monitor import get_gpu_info, get_gpu_memory_snapshot, get_gpu_metrics

router = APIRouter(prefix="/api/gpu", tags=["GPU"])


@router.get("/info", response_model=GpuInfoResponse)
def gpu_info() -> GpuInfoResponse:
    return get_gpu_info()


@router.get("/metrics", response_model=GpuMetricsResponse)
def gpu_metrics() -> GpuMetricsResponse:
    return get_gpu_metrics()


@router.get("/memory", response_model=GpuMemorySnapshotResponse)
def gpu_memory() -> GpuMemorySnapshotResponse:
    return get_gpu_memory_snapshot()
