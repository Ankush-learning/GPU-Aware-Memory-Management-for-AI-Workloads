"""Real GPU end-to-end integration tests across all 5 benchmark categories."""

import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.schemas.experiment import ExperimentRunRequest, ExperimentType
from backend.services.experiment_manager import ExperimentManager
from backend.services.gpu_monitor import get_environment_detection
from backend.services.results_parser import load_experiment_results

_ENV = get_environment_detection()
pytestmark = pytest.mark.skipif(
    not (_ENV.cuda_runtime_available and _ENV.allocator_dll_available),
    reason="Real NVIDIA CUDA GPU and compiled gpu_aware_allocator library required.",
)


@pytest.mark.parametrize(
    "exp_type,params",
    [
        (ExperimentType.ALLOCATION, {"sizes": ["4 KiB"], "iters": 10, "trials": 1, "warmup": 2}),
        (ExperimentType.FRAGMENTATION, {"patterns": ["repeated_small"]}),
        (ExperimentType.REUSE, {"workloads": ["64 KiB"], "steps": 10, "trials": 1}),
        (ExperimentType.CONCURRENT, {"streams": [2], "ops_per_stream": 8, "trials": 1}),
        (ExperimentType.TRAINING, {"models": ["transformer"], "timed_steps": 3, "warmup_steps": 1, "trials": 1}),
    ],
)
def test_real_gpu_benchmark_category(exp_type: ExperimentType, params: dict):
    with tempfile.TemporaryDirectory() as tmp:
        mgr = ExperimentManager(dashboard_dir=Path(tmp))
        summary = mgr.start_experiment(
            ExperimentRunRequest(
                experiment_type=exp_type,
                allocators=["pytorch_native", "gpu_aware"],
                parameters=params,
                label=f"gpu-e2e-{exp_type.value}",
            )
        )
        for _ in range(180):
            detail = mgr.get_experiment(summary.experiment_id)
            if detail.status.value in ("Completed", "Failed", "Cancelled") and detail.ended_at_utc is not None:
                break
            time.sleep(0.5)

        time.sleep(0.2)
        detail = mgr.get_experiment(summary.experiment_id)
        assert detail.status.value == "Completed", f"Failed: {detail.error_message}\n{detail.stderr_tail}"
        assert detail.exit_code == 0

        parsed = load_experiment_results(Path(tmp) / summary.experiment_id, exp_type.value)
        assert len(parsed["rows"]) >= 2
        allocs_in_rows = {r["allocator"] for r in parsed["rows"]}
        assert "pytorch_native" in allocs_in_rows
        assert "gpu_aware" in allocs_in_rows
