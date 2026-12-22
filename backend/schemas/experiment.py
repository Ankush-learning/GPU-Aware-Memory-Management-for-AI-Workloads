"""Experiment execution, catalog, and status schemas."""

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ExperimentType(str, Enum):
    ALLOCATION = "allocation"
    FRAGMENTATION = "fragmentation"
    REUSE = "reuse"
    CONCURRENT = "concurrent"
    TRAINING = "training"
    ADAPTIVE = "adaptive"


class ExperimentStatus(str, Enum):
    QUEUED = "Queued"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


AllocatorName = Literal["pytorch_native", "gpu_aware_static", "gpu_aware_adaptive"]


class ExperimentRunRequest(BaseModel):
    experiment_type: ExperimentType
    allocators: list[AllocatorName] = Field(
        default_factory=lambda: ["pytorch_native", "gpu_aware_static", "gpu_aware_adaptive"],
        min_length=1,
    )
    parameters: dict[str, Any] = Field(default_factory=dict)
    label: Optional[str] = Field(default=None, max_length=120)


class ExperimentSummary(BaseModel):
    experiment_id: str
    experiment_type: ExperimentType
    allocators: list[str]
    parameters: dict[str, Any]
    status: ExperimentStatus
    created_at_utc: str
    started_at_utc: Optional[str] = None
    ended_at_utc: Optional[str] = None
    duration_seconds: Optional[float] = None
    exit_code: Optional[int] = None
    error_message: Optional[str] = None
    label: Optional[str] = None
    result_dir: str
    has_results: bool = False


class ExperimentDetail(ExperimentSummary):
    metadata: dict[str, Any] = Field(default_factory=dict)
    stdout_tail: str = ""
    stderr_tail: str = ""
    result_files: list[str] = Field(default_factory=list)


class ExperimentLogsResponse(BaseModel):
    experiment_id: str
    status: ExperimentStatus
    stdout: str
    stderr: str
