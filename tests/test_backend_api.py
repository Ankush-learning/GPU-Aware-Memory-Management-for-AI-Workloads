"""Automated unit and API tests for the GPU-Aware Research Platform backend."""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.main import app
from backend.schemas.experiment import ExperimentRunRequest, ExperimentType
from backend.services.benchmark_runner import validate_and_build_command
from backend.services.experiment_manager import ExperimentManager
from backend.services.results_parser import compute_comparison_findings, parse_csv_file, parse_json_file


@pytest.fixture
def client():
    return TestClient(app)


def test_api_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "timestamp_utc" in data


def test_environment_detection_and_gpu_unavailable_mock(client):
    with patch("backend.services.gpu_monitor.query_nvidia_smi_metrics", return_value={"available": False, "error": "no gpu"}), \
         patch("backend.services.gpu_monitor._check_torch_cuda", return_value={"torch_installed": True, "pytorch_version": "2.6.0", "pytorch_cuda_version": None, "cuda_available": False}):
        resp = client.get("/api/system/environment")
        assert resp.status_code == 200
        env = resp.json()
        assert env["cuda_runtime_available"] is False
        assert env["gpu_utilization_pct"] is None
        assert env["temperature_c"] is None
        assert env["readiness"]["ready_for_pytorch_native"] is False

        m_resp = client.get("/api/gpu/metrics")
        assert m_resp.status_code == 200
        metrics = m_resp.json()
        assert metrics["gpu_available"] is False
        assert metrics["gpu_utilization_pct"] is None
        assert metrics["vram_used_mib"] is None
        assert "temperature_c" in metrics["unavailable_fields"]


def test_experiment_config_validation():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cmd, norm = validate_and_build_command(
            ExperimentType.ALLOCATION,
            ["gpu_aware"],
            {"sizes": ["4 KiB"], "iters": 20, "trials": 1, "warmup": 2},
            out_dir,
        )
        assert "--allocators" in cmd
        assert norm["iters"] == 20

        with pytest.raises(ValueError):
            validate_and_build_command(
                ExperimentType.ALLOCATION,
                ["gpu_aware"],
                {"sizes": ["invalid_size"]},
                out_dir,
            )

        with pytest.raises(ValueError):
            validate_and_build_command(
                ExperimentType.TRAINING,
                ["bad_alloc"],
                {"models": ["resnet18"]},
                out_dir,
            )


def test_csv_and_json_parsing_and_comparison():
    with tempfile.TemporaryDirectory() as tmp:
        p_csv = Path(tmp) / "test.csv"
        p_csv.write_text("allocator,mean_alloc_us,mean_free_us\nnaive_cuda,60.0,180.0\ngpu_aware,2.0,0.7\npytorch_native,2.0,0.4\n", encoding="utf-8")
        rows = parse_csv_file(p_csv)
        assert len(rows) == 3
        assert rows[0]["mean_alloc_us"] == 60.0

        p_json = Path(tmp) / "test.json"
        p_json.write_text(json.dumps({"ok": True}), encoding="utf-8")
        assert parse_json_file(p_json) == {"ok": True}

        findings = compute_comparison_findings(
            [{"allocator": "naive_cuda", "size_label": "4 KiB", "mean_alloc_us": 60.0, "mean_free_us": 180.0},
             {"allocator": "pytorch_native", "size_label": "4 KiB", "mean_alloc_us": 2.0, "mean_free_us": 0.4},
             {"allocator": "gpu_aware", "size_label": "4 KiB", "mean_alloc_us": 2.2, "mean_free_us": 0.7}],
            [], [], [], [],
        )
        assert len(findings["gpu_aware_advantages"]) >= 1
        assert len(findings["pytorch_native_advantages"]) >= 1


def test_missing_output_files_and_invalid_experiment_id(client):
    resp = client.get("/api/experiments/../etc/passwd")
    assert resp.status_code in (400, 404)

    resp2 = client.get("/api/experiments/nonexistent_exp_123/results")
    assert resp2.status_code == 404


def test_background_execution_and_cancellation():
    with tempfile.TemporaryDirectory() as tmp:
        mgr = ExperimentManager(dashboard_dir=Path(tmp))
        # Mock environment as ready
        fake_env = type("FakeEnv", (), {
            "cuda_runtime_available": True,
            "allocator_dll_available": True,
            "os_name": "Windows",
            "os_release": "10",
            "python_version": "3.10.6",
            "pytorch_version": "2.6.0",
            "pytorch_cuda_version": "12.4",
            "gpu_model": "Mock GPU",
            "driver_version": "591.74",
            "allocator_dll_path": "mock.dll",
        })()

        # Run a quick python -c script via mocked validate_and_build_command
        script_cmd = [sys.executable, "-c", "import time; print('hello'); time.sleep(5)"]
        with patch("backend.services.experiment_manager.get_environment_detection", return_value=fake_env), \
             patch("backend.services.experiment_manager.validate_and_build_command", return_value=(script_cmd, {"iters": 10})):
            summary = mgr.start_experiment(ExperimentRunRequest(
                experiment_type=ExperimentType.ALLOCATION,
                allocators=["pytorch_native"],
                parameters={"iters": 10},
            ))
            time.sleep(0.5)
            cancelled = mgr.cancel_experiment(summary.experiment_id)
            assert cancelled.status.value in ("Cancelled", "Running")
            for _ in range(30):
                detail = mgr.get_experiment(summary.experiment_id)
                if detail.status.value == "Cancelled":
                    break
                time.sleep(0.1)
            assert detail.status.value == "Cancelled"
            exps = mgr.list_experiments()
            assert len(exps) == 1


def test_failed_benchmark_execution():
    with tempfile.TemporaryDirectory() as tmp:
        mgr = ExperimentManager(dashboard_dir=Path(tmp))
        fake_env = type("FakeEnv", (), {
            "cuda_runtime_available": True,
            "allocator_dll_available": True,
            "os_name": "Windows",
            "os_release": "10",
            "python_version": "3.10.6",
            "pytorch_version": "2.6.0",
            "pytorch_cuda_version": "12.4",
            "gpu_model": "Mock GPU",
            "driver_version": "591.74",
            "allocator_dll_path": "mock.dll",
        })()
        fail_cmd = [sys.executable, "-c", "import sys; print('err line', file=sys.stderr); sys.exit(2)"]
        with patch("backend.services.experiment_manager.get_environment_detection", return_value=fake_env), \
             patch("backend.services.experiment_manager.validate_and_build_command", return_value=(fail_cmd, {})):
            summary = mgr.start_experiment(ExperimentRunRequest(
                experiment_type=ExperimentType.FRAGMENTATION,
                allocators=["pytorch_native"],
            ))
            for _ in range(30):
                detail = mgr.get_experiment(summary.experiment_id)
                if detail.status.value in ("Failed", "Completed") and detail.ended_at_utc is not None:
                    break
                time.sleep(0.1)
            time.sleep(0.15)
            detail = mgr.get_experiment(summary.experiment_id)
            assert detail.status.value == "Failed"
            assert detail.exit_code == 2
            assert "err line" in detail.stderr_tail


def test_analytics_baseline_endpoints(client):
    resp = client.get("/api/analytics/comparison")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["allocation"]) > 0
    assert len(data["training"]) > 0
    assert "findings" in data


def test_telemetry_and_ablation_endpoints(client):
    for ep in ("/api/telemetry/blocks", "/api/telemetry/workload", "/api/telemetry/policy", "/api/telemetry/decisions", "/api/analytics/ablation"):
        resp = client.get(ep)
        assert resp.status_code == 200, f"{ep} failed: {resp.text}"

