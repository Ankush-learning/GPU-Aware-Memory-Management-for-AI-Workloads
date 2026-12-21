"""Real C++ allocator block metadata, workload intelligence, adaptive policy, and decision explainer endpoints."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.core.config import PYTHON_DIR, REPO_ROOT, RESULTS_PROCESSED_DIR
from backend.services.gpu_monitor import get_environment_detection

router = APIRouter(prefix="/api/telemetry", tags=["Allocator Telemetry & Policy"])

LATEST_TELEMETRY_PATH = RESULTS_PROCESSED_DIR / "latest_allocator_telemetry.json"


class AdaptivePolicyUpdateRequest(BaseModel):
    enable_adaptive: bool = True
    enable_predictive_reclamation: bool = False
    enable_lifetime_awareness: bool = False
    enable_telemetry_logs: bool = True
    pressure_threshold: float = Field(default=0.75, gt=0.0, le=1.0)
    retention_threshold: float = Field(default=0.65, gt=0.0, le=1.0)
    workload_probe: Optional[str] = Field(
        default=None,
        description="Optional real GPU probe workload ('stable', 'bursty', 'variable_size', 'high_churn', 'multi_stream') to execute in an isolated subprocess and capture fresh telemetry.",
    )


def _load_latest_telemetry() -> dict[str, Any]:
    if not LATEST_TELEMETRY_PATH.is_file():
        return {
            "available": False,
            "source": None,
            "device_id": 0,
            "adaptive_config": {
                "enable_adaptive": False,
                "enable_predictive_reclamation": False,
                "enable_lifetime_awareness": False,
                "enable_telemetry_logs": False,
                "pressure_threshold": 0.75,
                "retention_threshold": 0.65,
            },
            "policy": {
                "min_split_bytes": 512,
                "small_slab_bytes": 2 * 1024 * 1024,
                "large_slab_bytes": 20 * 1024 * 1024,
                "retention_threshold": 0.65,
                "search_strategy": "BestFit",
            },
            "workload": None,
            "segments": [],
            "blocks": [],
            "timeline": [],
            "decisions": [],
            "policy_history": [],
            "reclamation_history": [],
        }
    data = json.loads(LATEST_TELEMETRY_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    data["source"] = str(LATEST_TELEMETRY_PATH.relative_to(REPO_ROOT))
    return data


@router.get("/blocks")
def get_allocator_blocks() -> dict[str, Any]:
    """Return real C++ allocator segments, blocks, and memory timeline events."""
    t = _load_latest_telemetry()
    return {
        "available": t.get("available", False),
        "source": t.get("source"),
        "device_id": t.get("device_id", 0),
        "segments": t.get("segments", []),
        "blocks": t.get("blocks", []),
        "timeline": t.get("timeline", []),
    }


@router.get("/workload")
def get_workload_intelligence() -> dict[str, Any]:
    """Return online workload profiler metrics and deterministic classification."""
    t = _load_latest_telemetry()
    return {
        "available": t.get("available", False),
        "source": t.get("source"),
        "workload": t.get("workload"),
        "reclamation_history": t.get("reclamation_history", []),
    }


@router.get("/policy")
def get_adaptive_policy() -> dict[str, Any]:
    """Return current adaptive policy configuration, active parameters, and change history."""
    t = _load_latest_telemetry()
    return {
        "available": t.get("available", False),
        "source": t.get("source"),
        "adaptive_config": t.get("adaptive_config"),
        "policy": t.get("policy"),
        "policy_history": t.get("policy_history", []),
        "reclamation_history": t.get("reclamation_history", []),
        "workload": t.get("workload"),
    }


@router.post("/policy")
def update_adaptive_policy_and_probe(req: AdaptivePolicyUpdateRequest) -> dict[str, Any]:
    """Apply policy settings and optionally run a real GPU workload probe in an isolated subprocess."""
    if not req.workload_probe:
        t = _load_latest_telemetry()
        t["adaptive_config"] = {
            "enable_adaptive": req.enable_adaptive,
            "enable_predictive_reclamation": req.enable_predictive_reclamation,
            "enable_lifetime_awareness": req.enable_lifetime_awareness,
            "enable_telemetry_logs": req.enable_telemetry_logs,
            "pressure_threshold": req.pressure_threshold,
            "retention_threshold": req.retention_threshold,
        }
        if LATEST_TELEMETRY_PATH.is_file():
            LATEST_TELEMETRY_PATH.write_text(json.dumps(t, indent=2), encoding="utf-8")
        return get_adaptive_policy()

    valid_probes = {"stable", "bursty", "variable_size", "high_churn", "multi_stream"}
    if req.workload_probe not in valid_probes:
        raise HTTPException(status_code=400, detail=f"workload_probe must be one of {sorted(valid_probes)}")

    env_info = get_environment_detection()
    if not (env_info.cuda_runtime_available and env_info.allocator_dll_available):
        raise HTTPException(status_code=400, detail="CUDA GPU and compiled gpu_aware_allocator library required for live probe.")

    probe_code = """
import json, random, sys
from pathlib import Path
import torch, gpu_aware

cfg = json.loads(sys.argv[1])
out_path = Path(sys.argv[2])
gpu_aware.use_gpu_aware_allocator()
gpu_aware.configure_adaptive(
    -1,
    cfg["enable_adaptive"],
    cfg["enable_predictive_reclamation"],
    cfg["enable_lifetime_awareness"],
    cfg["enable_telemetry_logs"],
    cfg["pressure_threshold"],
    cfg["retention_threshold"],
)
torch.cuda.init()
probe = cfg["workload_probe"]
rng = random.Random(2026)
live = []
if probe == "stable":
    for _ in range(30):
        t = torch.empty((262144,), dtype=torch.float32, device="cuda")
        live.append(t)
        if len(live) > 6:
            live.pop(0)
elif probe == "bursty":
    for i in range(36):
        sz = 262144 if 10 <= i < 24 else 8192
        live.append(torch.empty((sz,), dtype=torch.float32, device="cuda"))
        if i >= 24 and len(live) > 4:
            live.pop(0)
elif probe == "variable_size":
    for _ in range(40):
        sz = rng.randint(1024, 1500000)
        live.append(torch.empty((sz,), dtype=torch.float32, device="cuda"))
        if len(live) > 12:
            live.pop(rng.randrange(len(live)))
elif probe == "high_churn":
    for i in range(80):
        t = torch.empty((1024 + (i % 16) * 1024,), dtype=torch.float32, device="cuda")
        if i % 5 == 0:
            live.append(t)
elif probe == "multi_stream":
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for i in range(24):
        st = s1 if i % 2 == 0 else s2
        with torch.cuda.stream(st):
            x = torch.empty((65536,), dtype=torch.float32, device="cuda")
            y = x + 1.0
        other = s2 if i % 2 == 0 else s1
        other.wait_stream(st)
        gpu_aware.record_stream(y, other)
        if i % 4 == 0:
            live.append(y)
torch.cuda.synchronize()
telem = gpu_aware.get_telemetry(0)
out_path.write_text(json.dumps(telem, indent=2), encoding="utf-8")
"""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        import os

        proc_env = os.environ.copy()
        proc_env["PYTHONPATH"] = f"{PYTHON_DIR}{os.pathsep}{REPO_ROOT}"
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, req.model_dump_json(), str(tmp_out)],
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"Probe failed: {proc.stderr}")
        telem = json.loads(tmp_out.read_text(encoding="utf-8"))
        LATEST_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        LATEST_TELEMETRY_PATH.write_text(json.dumps(telem, indent=2), encoding="utf-8")
    finally:
        tmp_out.unlink(missing_ok=True)

    return get_adaptive_policy()


@router.get("/decisions")
def get_decision_logs(limit: int = Query(default=50, ge=1, le=128)) -> dict[str, Any]:
    """Return real C++ allocator decision records for the Allocator Decision Explainer."""
    t = _load_latest_telemetry()
    decisions = t.get("decisions", [])
    return {
        "available": t.get("available", False),
        "source": t.get("source"),
        "decisions": list(reversed(decisions[-limit:])),
    }
