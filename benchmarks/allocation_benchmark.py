"""
Experiment 1: Allocation & Deallocation Overhead Benchmark.

Compares Naive CUDA (cudaMalloc/cudaFree), PyTorch Native CUDACachingAllocator,
and GPU-Aware Allocator across tensor sizes 4 KiB to 32 MiB.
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

SIZES = [
    ("4 KiB", 4 * 1024),
    ("64 KiB", 64 * 1024),
    ("1 MiB", 1 * 1024 * 1024),
    ("8 MiB", 8 * 1024 * 1024),
    ("32 MiB", 32 * 1024 * 1024),
]


def run_worker(
    allocator_name: str,
    warmup: int = 10,
    iters: int = 80,
    trials: int = 3,
    selected_sizes: list[str] | None = None,
) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()
    rows = []

    sizes = SIZES
    if selected_sizes:
        wanted = {s.strip() for s in selected_sizes if s.strip()}
        sizes = [item for item in SIZES if item[0] in wanted]
        if not sizes:
            raise ValueError(f"No valid sizes matched: {selected_sizes}")

    for label, nbytes in sizes:
        n_floats = nbytes // 4
        all_alloc_us = []
        all_free_us = []
        malloc_calls_per_trial = []

        for _ in range(trials):
            empty_allocator_cache(allocator_name)
            reset_allocator_counters(allocator_name)

            for _ in range(warmup):
                t = torch.empty((n_floats,), dtype=torch.float32, device="cuda")
                del t
            torch.cuda.synchronize()

            snap_before = collect_memory_snapshot(allocator_name)
            gc_was_enabled = gc.isenabled()
            gc.disable()
            try:
                for _ in range(iters):
                    t0 = time.perf_counter_ns()
                    t = torch.empty((n_floats,), dtype=torch.float32, device="cuda")
                    t1 = time.perf_counter_ns()
                    del t
                    t2 = time.perf_counter_ns()
                    all_alloc_us.append((t1 - t0) / 1000.0)
                    all_free_us.append((t2 - t1) / 1000.0)
            finally:
                if gc_was_enabled:
                    gc.enable()
            torch.cuda.synchronize()
            snap_after = collect_memory_snapshot(allocator_name)
            malloc_calls_per_trial.append(max(0, snap_after["cuda_malloc_calls"] - snap_before["cuda_malloc_calls"]))

        a_stat = summarize_latencies_us(all_alloc_us)
        f_stat = summarize_latencies_us(all_free_us)
        rows.append({
            "allocator": allocator_name,
            "size_label": label,
            "size_bytes": nbytes,
            "iters_total": iters * trials,
            "mean_alloc_us": round(a_stat["mean"], 3),
            "std_alloc_us": round(a_stat["std"], 3),
            "p50_alloc_us": round(a_stat["p50"], 3),
            "p95_alloc_us": round(a_stat["p95"], 3),
            "mean_free_us": round(f_stat["mean"], 3),
            "p50_free_us": round(f_stat["p50"], 3),
            "p95_free_us": round(f_stat["p95"], 3),
            "cuda_malloc_calls": int(sum(malloc_calls_per_trial)),
        })

    return {"allocator": allocator_name, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--allocators", type=str, default=None, help="Comma-separated allocators")
    parser.add_argument("--sizes", type=str, default=None, help="Comma-separated size labels")
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    selected_sizes = [s.strip() for s in args.sizes.split(",")] if args.sizes else None

    if args.allocator:
        res = run_worker(
            args.allocator,
            warmup=args.warmup,
            iters=args.iters,
            trials=args.trials,
            selected_sizes=selected_sizes,
        )
        write_json(Path(args.worker_out), res)
        return

    allocs = [a.strip() for a in args.allocators.split(",") if a.strip()] if args.allocators else ALLOCATORS
    extra_args = ["--iters", str(args.iters), "--trials", str(args.trials), "--warmup", str(args.warmup)]
    if args.sizes:
        extra_args.extend(["--sizes", args.sizes])

    raw_dir = Path(args.out_dir) / "raw" if args.out_dir else RAW_DIR
    proc_dir = Path(args.out_dir) / "processed" if args.out_dir else PROCESSED_DIR

    print("=== Running Experiment 1: Allocation Overhead Benchmark ===")
    worker_results = run_allocator_subprocesses(Path(__file__), allocs, extra_args=extra_args)
    all_rows = []
    for alloc in allocs:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(raw_dir / "exp1_allocation_raw.json", worker_results)
    write_csv(proc_dir / "exp1_allocation_overhead.csv", all_rows)

    for r in all_rows:
        print(
            f"  {r['allocator']:14s} | {r['size_label']:6s} | "
            f"alloc mean={r['mean_alloc_us']:8.2f} us (P50={r['p50_alloc_us']:7.2f}, P95={r['p95_alloc_us']:8.2f}) | "
            f"free mean={r['mean_free_us']:8.2f} us | cudaMallocs={r['cuda_malloc_calls']}"
        )


if __name__ == "__main__":
    main()
