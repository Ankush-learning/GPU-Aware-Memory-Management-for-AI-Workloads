"""
Experiment 3: Memory Reuse & Cache Efficiency Benchmark.

Evaluates repeated allocate -> touch -> free reuse cycles over fixed sizes
(64 KiB, 1 MiB, 4 MiB, 16 MiB) and a rotating mixed-size AI layer cycle.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from benchmarks._common import (
    ALLOCATORS,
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

WORKLOADS = [
    ("64 KiB", [64 * 1024]),
    ("1 MiB", [1 * 1024 * 1024]),
    ("4 MiB", [4 * 1024 * 1024]),
    ("16 MiB", [16 * 1024 * 1024]),
    ("mixed_cycle", [64 * 1024, 1 * 1024 * 1024, 4 * 1024 * 1024, 256 * 1024]),
]


def run_worker(allocator_name: str, steps: int = 100, trials: int = 3) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()
    rows = []

    for label, pattern in WORKLOADS:
        alloc_latencies = []
        hit_rates = []
        cuda_mallocs = []
        total_reqs = []
        util_pcts = []
        peak_res_mbs = []
        peak_alloc_mbs = []

        for _ in range(trials):
            empty_allocator_cache(allocator_name)
            reset_allocator_counters(allocator_name)
            snap_before = collect_memory_snapshot(allocator_name)

            # Warm 1 cycle per distinct size inside the pattern
            for sz in pattern:
                tmp = torch.empty((sz // 4,), dtype=torch.float32, device="cuda")
                del tmp
            torch.cuda.synchronize()

            max_live_bytes = max(pattern)
            gc_was_enabled = gc.isenabled()
            gc.disable()
            try:
                for step in range(steps):
                    sz = pattern[step % len(pattern)]
                    t0 = time.perf_counter_ns()
                    t = torch.empty((sz // 4,), dtype=torch.float32, device="cuda")
                    t1 = time.perf_counter_ns()
                    t[0] = float(step)
                    del t
                    alloc_latencies.append((t1 - t0) / 1000.0)
            finally:
                if gc_was_enabled:
                    gc.enable()

            torch.cuda.synchronize()
            # Keep one representative tensor alive briefly to capture active pool utilization
            probe = torch.empty((pattern[-1] // 4,), dtype=torch.float32, device="cuda")
            snap_after = collect_memory_snapshot(
                allocator_name,
                naive_live_requested_bytes=pattern[-1],
                naive_peak_allocated_bytes=max_live_bytes,
            )
            del probe

            d_malloc = max(0, snap_after["cuda_malloc_calls"] - snap_before["cuda_malloc_calls"])
            d_reqs = max(0, snap_after["total_alloc_requests"] - snap_before["total_alloc_requests"])
            d_hits = max(0, snap_after["cache_hits"] - snap_before["cache_hits"])
            hr = (d_hits / d_reqs) if d_reqs > 0 else 0.0

            cuda_mallocs.append(d_malloc)
            total_reqs.append(d_reqs)
            hit_rates.append(hr * 100.0)
            util_pcts.append(snap_after["pool_utilization_ratio"] * 100.0)
            peak_res_mbs.append(snap_after["peak_reserved_bytes"] / (1024 ** 2))
            peak_alloc_mbs.append(snap_after["peak_allocated_bytes"] / (1024 ** 2))

        lat = summarize_latencies_us(alloc_latencies)
        rows.append({
            "allocator": allocator_name,
            "workload": label,
            "steps_per_trial": steps,
            "trials": trials,
            "cache_hit_rate_pct": round(sum(hit_rates) / len(hit_rates), 2),
            "cuda_malloc_calls_mean": round(sum(cuda_mallocs) / len(cuda_mallocs), 2),
            "total_alloc_requests_mean": round(sum(total_reqs) / len(total_reqs), 2),
            "pool_utilization_pct": round(sum(util_pcts) / len(util_pcts), 2),
            "mean_alloc_us": round(lat["mean"], 3),
            "p50_alloc_us": round(lat["p50"], 3),
            "peak_reserved_mb": round(sum(peak_res_mbs) / len(peak_res_mbs), 2),
            "peak_allocated_mb": round(sum(peak_alloc_mbs) / len(peak_alloc_mbs), 2),
        })

    return {"allocator": allocator_name, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    args = parser.parse_args()

    if args.allocator:
        res = run_worker(args.allocator)
        write_json(Path(args.worker_out), res)
        return

    print("=== Running Experiment 3: Memory Reuse Benchmark ===")
    worker_results = run_allocator_subprocesses(Path(__file__), ALLOCATORS)
    all_rows = []
    for alloc in ALLOCATORS:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(RAW_DIR / "exp3_reuse_raw.json", worker_results)
    write_csv(PROCESSED_DIR / "exp3_memory_reuse.csv", all_rows)

    for r in all_rows:
        print(
            f"  {r['allocator']:14s} | {r['workload']:11s} | hit_rate={r['cache_hit_rate_pct']:6.2f}% | "
            f"cudaMallocs={r['cuda_malloc_calls_mean']:6.1f} | alloc={r['mean_alloc_us']:7.2f} us | "
            f"peak_res={r['peak_reserved_mb']:5.1f} MiB vs alloc={r['peak_allocated_mb']:5.1f} MiB"
        )


if __name__ == "__main__":
    main()
