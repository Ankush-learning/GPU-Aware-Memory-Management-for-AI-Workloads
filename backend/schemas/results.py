"""Analytics, parsed results, and report schemas."""

from typing import Any, Optional
from pydantic import BaseModel


class ExperimentResultsResponse(BaseModel):
    experiment_id: str
    experiment_type: str
    csv_filename: Optional[str] = None
    rows: list[dict[str, Any]]
    raw_json: Optional[dict[str, Any]] = None
    metadata: dict[str, Any]


class AnalyticsCategoryResponse(BaseModel):
    category: str
    source_experiment_id: str
    source_file: str
    is_baseline: bool
    rows: list[dict[str, Any]]
    metadata: dict[str, Any]


class ComparisonResponse(BaseModel):
    sources: dict[str, str]
    allocation: list[dict[str, Any]]
    fragmentation: list[dict[str, Any]]
    reuse: list[dict[str, Any]]
    concurrent: list[dict[str, Any]]
    training: list[dict[str, Any]]
    findings: dict[str, Any]
