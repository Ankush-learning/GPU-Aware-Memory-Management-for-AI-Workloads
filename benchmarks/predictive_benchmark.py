"""
Predictive GPU Memory Allocator: Multi-Run Trace Collection, Training & Evaluation.

1. Collects C++ allocation traces across multiple workload runs.
2. Trains a ridge-regression peak-demand forecaster (horizon=12 ops).
3. Loads the trained weights into the C++ allocator and compares:
   - pytorch_native
   - gpu_aware (static)
   - gpu_aware_predictive (trained)
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from benchmarks._common import (
    PROCESSED_DIR,
    RAW_DIR,
    activate_allocator,
    collect_memory_snapshot,
    empty_allocator_cache,
    reset_allocator_counters,
    run_allocator_subprocesses,
    write_csv,
    write_json,
)
import gpu_aware
from gpu_aware.predictive_trainer import save_weights, train_predictor_from_traces
from models.resnet import build_resnet, make_synthetic_vision_batch


def _run_bursty_plus_model_phase(seed: int) -> None:
    """Workload with alternating bursty tensor allocations and ResNet-18 training steps."""
    # Phase A: Burst allocation + partial release (leaves cached idle segments)
    burst = []
    for _ in range(14):
        burst.append(torch.empty((8 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda"))
    burst.clear()
    gc.collect()

    # Phase B: Real ResNet-18 training steps (triggers workload increase)
    model = build_resnet("resnet18", num_classes=100, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    x, y = make_synthetic_vision_batch(16, image_size=224, num_classes=100, seed=seed, device="cuda")
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
    del model, opt, crit, x, y, loss
    torch.cuda.synchronize()
    gc.collect()


def _collect_trace_worker(num_runs: int) -> dict:
    gpu_aware.use_gpu_aware_allocator()
    torch.cuda.init()
    gpu_aware.enable_trace(True)

    traces = []
    for r in range(num_runs):
        gpu_aware.empty_cache(0)
        gpu_aware.reset_stats(0)
        _run_bursty_plus_model_phase(seed=100 + r)
        tr = gpu_aware.get_trace(0)
        traces.append(tr["samples"])
    return {"traces": traces}


def _eval_worker(allocator_name: str, weights_path: str | None = None) -> dict:
    if allocator_name == "gpu_aware_predictive":
        gpu_aware.use_gpu_aware_allocator()
        torch.cuda.init()
        weights = json.loads(Path(weights_path).read_text(encoding="utf-8"))
        gpu_aware.set_predictor_weights(weights)
    else:
        activate_allocator(allocator_name)
        torch.cuda.init()

    empty_allocator_cache(allocator_name if allocator_name != "gpu_aware_predictive" else "gpu_aware")
    reset_allocator_counters(allocator_name if allocator_name != "gpu_aware_predictive" else "gpu_aware")

    _, phys_total_b = torch.cuda.mem_get_info(0)
    t0 = time.perf_counter()
    _run_bursty_plus_model_phase(seed=999)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    phys_free_b, _ = torch.cuda.mem_get_info(0)

    snap_key = "gpu_aware" if allocator_name == "gpu_aware_predictive" else allocator_name
    snap = collect_memory_snapshot(snap_key)
    pstats = gpu_aware.get_predictor_stats(0) if allocator_name.startswith("gpu_aware") else {
        "predictions_made": 0,
        "preemptive_reclaims": 0,
        "reclaimed_mb": 0.0,
        "last_predicted_mb": 0.0,
    }

    return {
        "allocator": allocator_name,
        "wall_ms": round(wall_ms, 2),
        "peak_allocated_mb": round(snap["peak_allocated_bytes"] / (1024 ** 2), 2),
        "peak_reserved_mb": round(snap["peak_reserved_bytes"] / (1024 ** 2), 2),
        "final_reserved_mb": round(snap["reserved_bytes"] / (1024 ** 2), 2),
        "phys_vram_used_mb": round((phys_total_b - phys_free_b) / (1024 ** 2), 2),
        "cuda_malloc_calls": snap["cuda_malloc_calls"],
        "predictions_made": pstats["predictions_made"],
        "preemptive_reclaims": pstats["preemptive_reclaims"],
        "reclaimed_mb": pstats["reclaimed_mb"],
        "last_predicted_mb": pstats["last_predicted_mb"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "collect", "eval"])
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--weights-path", type=str, default=None)
    parser.add_argument("--num-train-runs", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "collect":
        res = _collect_trace_worker(args.num_train_runs)
        write_json(Path(args.worker_out), res)
        return
    if args.mode == "eval" and args.allocator:
        res = _eval_worker(args.allocator, args.weights_path)
        write_json(Path(args.worker_out), res)
        return

    print("=== Phase 1: Collecting multi-run C++ allocation traces ===")
    import os, subprocess, tempfile
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}{os.pathsep}{REPO_ROOT}"
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        trace_tmp = Path(tf.name)
    try:
        subprocess.run(
            [sys.executable, str(Path(__file__)), "--mode", "collect", "--num-train-runs", str(args.num_train_runs), "--worker-out", str(trace_tmp)],
            env=env,
            check=True,
        )
        traces = json.loads(trace_tmp.read_text(encoding="utf-8"))["traces"]
    finally:
        trace_tmp.unlink(missing_ok=True)

    print(f"Collected {len(traces)} traces ({sum(len(t) for t in traces)} total op samples).")
    print("=== Phase 2: Training peak-demand predictor ===")
    weights = train_predictor_from_traces(traces, horizon_ops=12)
    weights_file = PROCESSED_DIR / "predictor_weights.json"
    save_weights(weights, weights_file)
    print(f"Trained weights saved -> {weights_file}")
    print(f"  Val MAE = {weights['training_meta']['val_mae_mb']} MiB | Val R^2 = {weights['training_meta']['val_r2']} | Reclaim threshold = {weights['reclaim_threshold_mb']} MiB")

    print("=== Phase 3: Evaluating pytorch_native vs gpu_aware (static) vs gpu_aware_predictive (trained) ===")
    eval_allocs = ["pytorch_native", "gpu_aware", "gpu_aware_predictive"]
    rows = []
    for alloc in eval_allocs:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            eval_tmp = Path(tf.name)
        try:
            cmd = [sys.executable, str(Path(__file__)), "--mode", "eval", "--allocator", alloc, "--worker-out", str(eval_tmp)]
            if alloc == "gpu_aware_predictive":
                cmd.extend(["--weights-path", str(weights_file)])
            subprocess.run(cmd, env=env, check=True)
            rows.append(json.loads(eval_tmp.read_text(encoding="utf-8")))
        finally:
            eval_tmp.unlink(missing_ok=True)

    write_csv(PROCESSED_DIR / "predictive_benchmark.csv", rows)
    for r in rows:
        print(
            f"  {r['allocator']:21s} | wall={r['wall_ms']:7.2f} ms | "
            f"peak_res={r['peak_reserved_mb']:6.1f} MiB | final_res={r['final_reserved_mb']:6.1f} MiB | "
            f"reclaims={r['preemptive_reclaims']} ({r['reclaimed_mb']} MiB) | preds={r['predictions_made']}"
        )


if __name__ == "__main__":
    main()
