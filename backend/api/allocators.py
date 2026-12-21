"""Allocator status and statistics endpoints."""

from fastapi import APIRouter

from backend.core.security import validate_allocator_name
from backend.schemas.gpu import AllocatorStatisticsResponse, AllocatorStatusResponse
from backend.services.gpu_monitor import (
    get_allocator_statistics,
    get_allocator_status,
    list_allocators_status,
)

router = APIRouter(prefix="/api/allocators", tags=["Allocators"])


@router.get("", response_model=list[AllocatorStatusResponse])
def list_allocators() -> list[AllocatorStatusResponse]:
    return list_allocators_status()


@router.get("/{name}/status", response_model=AllocatorStatusResponse)
def allocator_status(name: str) -> AllocatorStatusResponse:
    validate_allocator_name(name)
    return get_allocator_status(name)


@router.get("/{name}/statistics", response_model=AllocatorStatisticsResponse)
def allocator_statistics(name: str) -> AllocatorStatisticsResponse:
    validate_allocator_name(name)
    return get_allocator_statistics(name)
