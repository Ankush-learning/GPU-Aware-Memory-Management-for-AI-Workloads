"""
Adaptive Online-Learning GPU Memory Allocator Benchmark & Ablation Study.

Compares three allocator modes across a multi-phase dynamic AI workload:
  1. pytorch_native      - PyTorch native CUDACachingAllocator
  2. gpu_aware_static    - Custom GPU-Aware allocator with fixed offline Ridge weights
  3. gpu_aware_adaptive  - Custom GPU-Aware allocator with Online Ridge Regression updates

Outputs:
  - results/processed/adaptive_benchmark.csv
  - results/processed/adaptive_ablation.csv
  - results/processed/adaptive_checkpoint.json
  - results/raw/adaptive_benchmark_raw.json
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from benchmarks._common import (
    ALLOCATORS,
    PROCESSED_DIR,
    RAW_DIR,
    activate_allocator,
    collect_memory_snapshot,
    empty_allocator_cache,
    finalize_adaptive_monitor,
    reset_allocator_counters,
    run_allocator_subprocesses,
    write_csv,
    write_json,
)
import gpu_aware
from models.resnet import build_resnet, make_synthetic_vision_batch
from models.transformer import SmallTransformerLM, make_synthetic_sequence_batch


def _run_dynamic_multi_phase_workload(seed: int) -> None:
    """
    Phase-shifting workload designed to test adaptation when allocation patterns change:
      Phase 1: Bursty 8 MiB allocations + ResNet-18 training
      Phase 2: Shift to SmallTransformerLM training (different tensor sizes & lifetimes)
      Phase 3: Shift to irregular random-size tensor churn
    """
    # Phase 1: Burst + ResNet-18
    burst = [torch.empty((8 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda") for _ in range(12)]
    burst.clear()
    gc.collect()

    model_cv = build_resnet("resnet18", num_classes=100, device="cuda")
    opt_cv = torch.optim.AdamW(model_cv.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    x_cv, y_cv = make_synthetic_vision_batch(16, image_size=224, num_classes=100, seed=seed, device="cuda")
    for _ in range(4):
        opt_cv.zero_grad(set_to_none=True)
        loss = crit(model_cv(x_cv), y_cv)
        loss.backward()
        opt_cv.step()
    del model_cv, opt_cv, x_cv, y_cv, loss
    torch.cuda.synchronize()
    gc.collect()

    # Phase 2: Shift to Transformer workload
    model_lm = SmallTransformerLM(vocab_size=8192, d_model=256, nhead=4, num_layers=3, max_seq_len=128).to("cuda")
    opt_lm = torch.optim.AdamW(model_lm.parameters(), lr=1e-3)
    inp, tgt = make_synthetic_sequence_batch(16, seq_len=128, vocab_size=8192, seed=seed + 1, device="cuda")
    for _ in range(4):
        opt_lm.zero_grad(set_to_none=True)
        logits = model_lm(inp)
        loss_lm = crit(logits.view(-1, 8192), tgt.view(-1))
        loss_lm.backward()
        opt_lm.step()
    del model_lm, opt_lm, inp, tgt, logits, loss_lm, crit
    torch.cuda.synchronize()
    gc.collect()

    # Phase 3: Irregular random-size churn
    rng = np.random.default_rng(seed + 2)
    live: list[torch.Tensor] = []
    for step in range(60):
        n_bytes = int(rng.integers(64 * 1024, 6 * 1024 * 1024))
        live.append(torch.empty((max(1, n_bytes // 4),), dtype=torch.float32, device="cuda"))
        if len(live) > 10 or (step % 3 == 0 and live):
            live.pop(0)
    live.clear()
    torch.cuda.synchronize()
    gc.collect()


def _trial_worker(allocator_name: str, trials: int, save_checkpoint_path: str | None = None) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()

    # Warmup once before timed trials
    _run_dynamic_multi_phase_workload(seed=42)
    empty_allocator_cache(allocator_name)

    wall_times = []
    snaps = []
    pstats_list = []
    adaptive_summary = None

    for t in range(trials):
        empty_allocator_cache(allocator_name)
        reset_allocator_counters(allocator_name)
        _, phys_total_b = torch.cuda.mem_get_info(0)
        t0 = time.perf_counter()
        _run_dynamic_multi_phase_workload(seed=100 + t)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        phys_free_b, _ = torch.cuda.mem_get_info(0)

        snap = collect_memory_snapshot(allocator_name)
        snap["phys_vram_used_mb"] = round((phys_total_b - phys_free_b) / (1024 ** 2), 2)
        snaps.append(snap)
        wall_times.append(wall_ms)

        if allocator_name in ("gpu_aware_static", "gpu_aware_adaptive"):
            pstats_list.append(gpu_aware.get_predictor_stats(0))
        else:
            pstats_list.append({"predictions_made": 0, "preemptive_reclaims": 0, "reclaimed_mb": 0.0, "last_predicted_mb": 0.0})

    if allocator_name == "gpu_aware_adaptive":
        ckpt_path = Path(save_checkpoint_path) if save_checkpoint_path else None
        adaptive_summary = finalize_adaptive_monitor(save_path=ckpt_path)
    elif allocator_name == "gpu_aware_static":
        # Compute static MAE on the recorded trace if enabled
        pass

    mean_wall = float(np.mean(wall_times))
    std_wall = float(np.std(wall_times, ddof=1)) if len(wall_times) > 1 else 0.0
    ci95 = (1.96 * std_wall / math.sqrt(len(wall_times))) if len(wall_times) > 1 else 0.0

    last_snap = snaps[-1]
    last_p = pstats_list[-1]
    return {
        "allocator": allocator_name,
        "trials": trials,
        "wall_ms_mean": round(mean_wall, 2),
        "wall_ms_std": round(std_wall, 2),
        "wall_ms_ci95": round(ci95, 2),
        "peak_allocated_mb": round(float(np.mean([s["peak_allocated_bytes"] / (1024 ** 2) for s in snaps])), 2),
        "peak_reserved_mb": round(float(np.mean([s["peak_reserved_bytes"] / (1024 ** 2) for s in snaps])), 2),
        "final_reserved_mb": round(last_snap["reserved_bytes"] / (1024 ** 2), 2),
        "phys_vram_used_mb": round(float(np.mean([s["phys_vram_used_mb"] for s in snaps])), 2),
        "internal_frag_pct": round(last_snap["internal_fragmentation_ratio"] * 100.0, 3),
        "external_frag_pct": round(last_snap["external_fragmentation_ratio"] * 100.0, 3),
        "cuda_malloc_calls": round(float(np.mean([s["cuda_malloc_calls"] for s in snaps])), 1),
        "predictions_made": last_p["predictions_made"],
        "preemptive_reclaims": last_p["preemptive_reclaims"],
        "reclaimed_mb": last_p["reclaimed_mb"],
        "prediction_mae_mb": adaptive_summary["rolling_mae_mb"] if adaptive_summary else 0.0,
        "update_count": adaptive_summary["update_count"] if adaptive_summary else 0,
        "rollback_count": adaptive_summary["rollback_count"] if adaptive_summary else 0,
        "model_version": adaptive_summary["model_version"] if adaptive_summary else 1,
        "update_latency_ms": adaptive_summary["last_update_latency_ms"] if adaptive_summary else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive Online-Learning Allocator Benchmark")
    parser.add_argument("--allocators", type=str, default=",".join(ALLOCATORS))
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    ckpt_path = PROCESSED_DIR / "adaptive_checkpoint.json"

    if args.allocator is not None:
        res = _trial_worker(
            allocator_name=args.allocator,
            trials=args.trials,
            save_checkpoint_path=str(ckpt_path) if args.allocator == "gpu_aware_adaptive" else None,
        )
        if args.worker_out:
            Path(args.worker_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    allocators = [a.strip() for a in args.allocators.split(",") if a.strip()]
    out_dir = Path(args.out_dir)
    proc_dir = out_dir / "processed"
    raw_dir = out_dir / "raw"
    proc_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[adaptive_benchmark] Running {allocators} (trials={args.trials})...")

    raw_by_alloc = run_allocator_subprocesses(
        script_path=Path(__file__),
        allocators=allocators,
        extra_args=["--trials", str(args.trials)],
    )
    rows = [raw_by_alloc[a] for a in allocators if a in raw_by_alloc]

    for r in rows:
        print(
            f"  {r['allocator']:20s} | wall={r['wall_ms_mean']:7.2f} +/- {r['wall_ms_std']:5.2f} ms | "
            f"peak_res={r['peak_reserved_mb']:7.1f} MiB | reclaims={r['preemptive_reclaims']:3d} "
            f"({r['reclaimed_mb']:6.1f} MiB) | updates={r['update_count']} v{r['model_version']} | MAE={r['prediction_mae_mb']:.2f} MiB"
        )

    write_csv(proc_dir / "adaptive_benchmark.csv", rows)
    write_csv(proc_dir / "adaptive_ablation.csv", rows)
    write_json(raw_dir / "adaptive_benchmark_raw.json", {"trials": args.trials, "rows": rows})

    if out_dir.resolve() != (REPO_ROOT / "results").resolve():
        write_csv(PROCESSED_DIR / "adaptive_benchmark.csv", rows)
        write_csv(PROCESSED_DIR / "adaptive_ablation.csv", rows)


if __name__ == "__main__":
    main()
