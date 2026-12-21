"""GPU hardware, environment readiness, and allocator status schemas."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class GpuInfoResponse(BaseModel):
    gpu_available: bool
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    vram_total_mib: Optional[float] = None
    driver_version: Optional[str] = None
    driver_max_cuda_version: Optional[str] = None
    driver_model: Optional[str] = None
    compute_capability: Optional[str] = None
    pci_bus_id: Optional[str] = None
    multi_processor_count: Optional[int] = None
    cuda_runtime_available: bool = False
    pytorch_version: Optional[str] = None
    pytorch_cuda_version: Optional[str] = None
    unavailable_reason: Optional[str] = None


class GpuMetricsResponse(BaseModel):
    timestamp_utc: str
    gpu_available: bool
    gpu_utilization_pct: Optional[float] = None
    memory_utilization_pct: Optional[float] = None
    vram_total_mib: Optional[float] = None
    vram_used_mib: Optional[float] = None
    vram_free_mib: Optional[float] = None
    temperature_c: Optional[float] = None
    power_draw_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    metric_source: str = "nvidia-smi"
    unavailable_fields: list[str] = Field(default_factory=list)


class GpuMemorySnapshotResponse(BaseModel):
    timestamp_utc: str
    gpu_available: bool
    hardware_vram: dict[str, Optional[float]]
    torch_cuda_memory: dict[str, Optional[float]]
    note: str


class EnvironmentDetectionResponse(BaseModel):
    timestamp_utc: str
    os_name: str
    os_release: str
    python_version: str
    python_bits: int
    gpu_manufacturer: Optional[str] = None
    gpu_model: Optional[str] = None
    vram_total_mib: Optional[float] = None
    vram_used_mib: Optional[float] = None
    vram_free_mib: Optional[float] = None
    gpu_utilization_pct: Optional[float] = None
    memory_utilization_pct: Optional[float] = None
    temperature_c: Optional[float] = None
    driver_version: Optional[str] = None
    cuda_runtime_available: bool
    pytorch_version: Optional[str] = None
    pytorch_cuda_version: Optional[str] = None
    cmake_available: bool
    cmake_version: Optional[str] = None
    allocator_dll_available: bool
    allocator_dll_path: Optional[str] = None
    package_installed: bool
    package_version: Optional[str] = None
    readiness: dict[str, Any]


class AllocatorStatusResponse(BaseModel):
    name: str
    display_name: str
    available: bool
    library_path: Optional[str] = None
    description: str
    requires_compiled_dll: bool
    limitations: list[str] = Field(default_factory=list)


class AllocatorStatisticsResponse(BaseModel):
    name: str
    available: bool
    source: str
    is_active_in_backend_process: bool
    note: str
    stats: Optional[dict[str, Any]] = None
