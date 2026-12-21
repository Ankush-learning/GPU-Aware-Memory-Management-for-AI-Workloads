"""Real-time C++ allocator segment & block snapshot API."""

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.core.config import PYTHON_DIR, REPO_ROOT, RESULTS_PROCESSED_DIR
from backend.services.gpu_monitor import get_environment_detection

router = APIRouter(prefix="/api/telemetry", tags=["Allocator Telemetry"])

LIVE_BLOCKS_PATH = RESULTS_PROCESSED_DIR / "live_blocks_snapshot.json"
PREDICTOR_WEIGHTS_PATH = RESULTS_PROCESSED_DIR / "predictor_weights.json"


class BlockProbeRequest(BaseModel):
    pattern: str = "random_sizes"
    use_predictive: bool = True


def _run_live_probe(pattern: str, use_predictive: bool) -> dict[str, Any]:
    valid = {"repeated_small", "mixed_small_large", "random_sizes", "alternating_alloc_free", "bursty_predictive"}
    if pattern not in valid:
        raise HTTPException(status_code=400, detail=f"pattern must be one of {sorted(valid)}")

    env_info = get_environment_detection()
    if not (env_info.cuda_runtime_available and env_info.allocator_dll_available):
        raise HTTPException(status_code=400, detail="CUDA GPU and compiled gpu_aware_allocator library required.")

    probe_code = """
import gc, json, random, sys
from pathlib import Path
import torch, gpu_aware

pattern = sys.argv[1]
weights_path = sys.argv[2]
out_path = Path(sys.argv[3])

gpu_aware.use_gpu_aware_allocator()
torch.cuda.init()
if weights_path and Path(weights_path).is_file():
    w = json.loads(Path(weights_path).read_text(encoding="utf-8"))
    gpu_aware.set_predictor_weights(w)

rng = random.Random(2026)
live = []

def alloc(nbytes):
    t = torch.empty((max(1, (nbytes + 3) // 4),), dtype=torch.float32, device="cuda")
    live.append(t)

if pattern == "repeated_small":
    for i in range(60):
        alloc(1500 + (i * 491) % 58000)
    for i in range(len(live) - 1, -1, -2):
        live.pop(i)
elif pattern == "mixed_small_large":
    for i in range(28):
        alloc(32 * 1024 + (i % 5) * 16 * 1024 if i % 2 == 0 else 4 * 1024 * 1024)
    for i in range(len(live) - 1, -1, -2):
        live.pop(i)
    for _ in range(4):
        alloc(2 * 1024 * 1024)
elif pattern == "random_sizes":
    for _ in range(50):
        alloc(rng.randint(8 * 1024, 4 * 1024 * 1024))
    for _ in range(22):
        live.pop(rng.randrange(len(live)))
    for _ in range(10):
        alloc(rng.randint(128 * 1024, 2 * 1024 * 1024))
elif pattern == "alternating_alloc_free":
    for _ in range(32):
        alloc(2 * 1024 * 1024)
    for i in range(len(live) - 1, -1, -2):
        live.pop(i)
elif pattern == "bursty_predictive":
    for _ in range(14):
        alloc(8 * 1024 * 1024)
    live.clear()
    gc.collect()
    for _ in range(8):
        alloc(2 * 1024 * 1024)

torch.cuda.synchronize()
gc.collect()
snap = gpu_aware.get_blocks(0)
snap["pattern"] = pattern
out_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
"""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        proc_env = os.environ.copy()
        proc_env["PYTHONPATH"] = f"{PYTHON_DIR}{os.pathsep}{REPO_ROOT}"
        w_arg = str(PREDICTOR_WEIGHTS_PATH) if (use_predictive and PREDICTOR_WEIGHTS_PATH.is_file()) else ""
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, pattern, w_arg, str(tmp_out)],
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"GPU block probe failed: {proc.stderr}")
        data = json.loads(tmp_out.read_text(encoding="utf-8"))
        LIVE_BLOCKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIVE_BLOCKS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    finally:
        tmp_out.unlink(missing_ok=True)


@router.get("/blocks")
def get_live_blocks() -> dict[str, Any]:
    if LIVE_BLOCKS_PATH.is_file():
        data = json.loads(LIVE_BLOCKS_PATH.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    return {
        "available": False,
        "device_id": 0,
        "segments": [],
        "blocks": [],
        "predictor": None,
    }


@router.post("/blocks/probe")
def run_live_block_probe(req: BlockProbeRequest) -> dict[str, Any]:
    data = _run_live_probe(req.pattern, req.use_predictive)
    data["available"] = True
    return data
