"""
Phase 6: Comprehensive Ablation & Workload-Adaptive Research Benchmark.

Compares:
  - pytorch_native
  - cuda_malloc_async
  - gpu_aware (static)
  - gpu_aware_adaptive
  - gpu_aware_predictive
  - gpu_aware_lifetime
  - gpu_aware_full (adaptive + predictive + lifetime)

Across synthetic and real AI workloads:
  - stable, bursty, variable_size, high_churn, multi_stream, variable_batch_training
"""

import argparse
import gc
import random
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
    PROCESSED_DIR,
    RAW_DIR,
    activate_allocator,
    collect_memory_snapshot,
    empty_allocator_cache,
    reset_allocator_counters,
    run_allocator_subprocesses,
    summarize_latencies_us,
    write_csv,
    write_json,
)
import gpu_aware
from models.resnet import build_resnet, make_synthetic_vision_batch

ABLATION_ALLOCATORS = [
    "pytorch_native",
    "cuda_malloc_async",
    "gpu_aware",
    "gpu_aware_adaptive",
    "gpu_aware_predictive",
    "gpu_aware_lifetime",
    "gpu_aware_full",
]

WORKLOADS = [
    "stable",
    "bursty",
    "variable_size",
    "high_churn",
    "multi_stream",
    "variable_batch_training",
]


def _run_workload(workload: str, allocator_name: str, seed: int, trials: int = 2) -> dict:
    rng = random.Random(seed)
    alloc_latencies_us: list[float] = []
    peak_res_mbs: list[float] = []
    peak_alloc_mbs: list[float] = []
    int_frags: list[float] = []
    ext_frags: list[float] = []
    hit_rates: list[float] = []
    malloc_calls: list[int] = []
    oom_total = 0

    for trial in range(trials):
        empty_allocator_cache(allocator_name)
        reset_allocator_counters(allocator_name)
        snap_start = collect_memory_snapshot(allocator_name)

        if workload == "stable":
            # Warmup
            for _ in range(5):
                t = torch.empty((256 * 1024,), dtype=torch.float32, device="cuda")
                del t
            torch.cuda.synchronize()
            for _ in range(60):
                t0 = time.perf_counter_ns()
                t = torch.empty((256 * 1024,), dtype=torch.float32, device="cuda")  # 1 MiB
                t1 = time.perf_counter_ns()
                alloc_latencies_us.append((t1 - t0) / 1000.0)
                del t

        elif workload == "bursty":
            live: list[torch.Tensor] = []
            for step in range(40):
                sz = 512 * 1024 if (10 <= step < 26) else 32 * 1024
                t0 = time.perf_counter_ns()
                t = torch.empty((sz // 4,), dtype=torch.float32, device="cuda")
                t1 = time.perf_counter_ns()
                alloc_latencies_us.append((t1 - t0) / 1000.0)
                live.append(t)
                if step >= 26 and len(live) > 4:
                    del live[0]
            live.clear()

        elif workload == "variable_size":
            live = []
            for i in range(60):
                sz = rng.randint(4 * 1024, 6 * 1024 * 1024)
                t0 = time.perf_counter_ns()
                t = torch.empty((sz // 4,), dtype=torch.float32, device="cuda")
                t1 = time.perf_counter_ns()
                alloc_latencies_us.append((t1 - t0) / 1000.0)
                live.append(t)
                if len(live) > 16:
                    idx = rng.randrange(len(live))
                    live.pop(idx)
            live.clear()

        elif workload == "high_churn":
            for i in range(120):
                sz = (4 + (i % 16) * 4) * 1024
                t0 = time.perf_counter_ns()
                t = torch.empty((sz // 4,), dtype=torch.float32, device="cuda")
                t1 = time.perf_counter_ns()
                alloc_latencies_us.append((t1 - t0) / 1000.0)
                del t

        elif workload == "multi_stream":
            s1 = torch.cuda.Stream()
            s2 = torch.cuda.Stream()
            for step in range(32):
                st = s1 if step % 2 == 0 else s2
                n = 65536 if step % 3 == 0 else 262144
                with torch.cuda.stream(st):
                    t0 = time.perf_counter_ns()
                    x = torch.empty((n,), dtype=torch.float32, device="cuda")
                    t1 = time.perf_counter_ns()
                    alloc_latencies_us.append((t1 - t0) / 1000.0)
                    y = x + 1.0
                    del x
                other = s2 if step % 2 == 0 else s1
                other.wait_stream(st)
                if allocator_name.startswith("gpu_aware"):
                    gpu_aware.record_stream(y, other)
                elif allocator_name in ("pytorch_native", "cuda_malloc_async"):
                    y.record_stream(other)
                with torch.cuda.stream(other):
                    del y

        elif workload == "variable_batch_training":
            model = build_resnet("resnet18", num_classes=100, device="cuda")
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            crit = nn.CrossEntropyLoss()
            for bs in [8, 16, 32, 16, 8]:
                x, y = make_synthetic_vision_batch(bs, image_size=128, num_classes=100, seed=seed + bs, device="cuda")
                t0 = time.perf_counter_ns()
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                t1 = time.perf_counter_ns()
                alloc_latencies_us.append((t1 - t0) / 1000.0)
                del x, y, logits, loss
            del model, opt, crit

        torch.cuda.synchronize()
        gc.collect()
        snap_end = collect_memory_snapshot(allocator_name)

        peak_res_mbs.append(snap_end["peak_reserved_bytes"] / (1024 ** 2))
        peak_alloc_mbs.append(snap_end["peak_allocated_bytes"] / (1024 ** 2))
        int_frags.append(snap_end["internal_fragmentation_ratio"] * 100.0)
        ext_frags.append(snap_end["external_fragmentation_ratio"] * 100.0)
        hit_rates.append(snap_end["cache_hit_rate"] * 100.0)
        malloc_calls.append(max(0, snap_end["cuda_malloc_calls"] - snap_start["cuda_malloc_calls"]))
        oom_total += int(snap_end["oom_events"])

    lat = summarize_latencies_us(alloc_latencies_us)
    reclaim_count = 0
    reclaimed_mb = 0.0
    reclaim_lat_us = 0.0
    if allocator_name.startswith("gpu_aware"):
        telem = gpu_aware.get_telemetry(0)
        wk = telem.get("workload", {})
        reclaim_count = int(wk.get("reclamation_count", 0))
        reclaimed_mb = round(float(wk.get("reclaimed_bytes_total", 0)) / (1024 ** 2), 3)
        reclaim_lat_us = round(float(wk.get("last_reclamation_latency_us", 0.0)), 3)

    return {
        "allocator": allocator_name,
        "workload": workload,
        "trials": trials,
        "mean_us": round(lat["mean"], 3),
        "std_us": round(lat["std"], 3),
        "ci95_us": round(lat["ci95"], 3),
        "p50_us": round(lat["p50"], 3),
        "p95_us": round(lat["p95"], 3),
        "p99_us": round(lat["p99"], 3),
        "peak_reserved_mb": round(float(np.mean(peak_res_mbs)), 2),
        "peak_allocated_mb": round(float(np.mean(peak_alloc_mbs)), 2),
        "internal_frag_pct": round(float(np.mean(int_frags)), 3),
        "external_frag_pct": round(float(np.mean(ext_frags)), 2),
        "cache_hit_rate_pct": round(float(np.mean(hit_rates)), 2),
        "cuda_malloc_calls": round(float(np.mean(malloc_calls)), 1),
        "oom_events": oom_total,
        "reclamation_count": reclaim_count,
        "reclaimed_mb": reclaimed_mb,
        "reclamation_latency_us": reclaim_lat_us,
    }


def run_worker(allocator_name: str, seed: int = 2026, trials: int = 2, capture_telemetry: bool = False) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()

    if allocator_name == "gpu_aware_full" and capture_telemetry:
        gpu_aware.configure_adaptive(-1, True, True, True, True)

    rows = [_run_workload(w, allocator_name, seed=seed, trials=trials) for w in WORKLOADS]
    telemetry_snapshot = gpu_aware.get_telemetry(0) if (allocator_name.startswith("gpu_aware") and capture_telemetry) else None
    return {"allocator": allocator_name, "rows": rows, "telemetry": telemetry_snapshot}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    if args.allocator:
        res = run_worker(
            args.allocator,
            seed=args.seed,
            trials=args.trials,
            capture_telemetry=(args.allocator == "gpu_aware_full"),
        )
        write_json(Path(args.worker_out), res)
        return

    rng = random.Random(args.seed)
    order = list(ABLATION_ALLOCATORS)
    rng.shuffle(order)

    print("=== Running Phase 6 Ablation & Adaptive Benchmark ===")
    print(f"Randomized baseline execution order (seed={args.seed}): {order}")
    worker_results = run_allocator_subprocesses(
        Path(__file__),
        order,
        extra_args=["--seed", str(args.seed), "--trials", str(args.trials)],
    )

    all_rows = []
    for alloc in ABLATION_ALLOCATORS:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(RAW_DIR / "ablation_studies_raw.json", worker_results)
    write_csv(PROCESSED_DIR / "ablation_studies.csv", all_rows)

    telem = worker_results.get("gpu_aware_full", {}).get("telemetry")
    if telem:
        write_json(PROCESSED_DIR / "latest_allocator_telemetry.json", telem)

    for r in all_rows:
        print(
            f"  {r['allocator']:21s} | {r['workload']:23s} | "
            f"p50={r['p50_us']:7.2f} p99={r['p99_us']:8.2f} us | "
            f"peak_res={r['peak_reserved_mb']:6.1f} MiB | ext_frag={r['external_frag_pct']:5.1f}% | "
            f"hits={r['cache_hit_rate_pct']:5.1f}% | mallocs={r['cuda_malloc_calls']:5.1f}"
        )


if __name__ == "__main__":
    main()
