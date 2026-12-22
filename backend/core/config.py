"""Application paths and configuration constants."""

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
PYTHON_DIR: Path = REPO_ROOT / "python"
BENCHMARKS_DIR: Path = REPO_ROOT / "benchmarks"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"

RESULTS_DIR: Path = REPO_ROOT / "results"
RESULTS_RAW_DIR: Path = RESULTS_DIR / "raw"
RESULTS_PROCESSED_DIR: Path = RESULTS_DIR / "processed"
RESULTS_GRAPHS_DIR: Path = RESULTS_DIR / "graphs"
RESULTS_DASHBOARD_DIR: Path = RESULTS_DIR / "dashboard"

ALLOWED_ALLOCATORS: tuple[str, ...] = ("naive_cuda", "pytorch_native", "gpu_aware", "gpu_aware_predictive")

CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    ).split(",")
    if origin.strip()
]

BENCHMARK_TIMEOUT_SECONDS: int = int(os.environ.get("BENCHMARK_TIMEOUT_SECONDS", "900"))
