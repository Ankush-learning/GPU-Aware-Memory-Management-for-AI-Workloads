"""
Experiment 4: Concurrent Multi-Stream Workload Benchmark.

Evaluates 1, 2, and 4 concurrent CUDA streams executing variable-sized tensor
compute, plus cross-stream tensor handoff safety, throughput, and OOM tracking.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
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
    write_csv,
    write_json,
)
import gpu_aware

STREAM_COUNTS = [1, 2, 4]
CHUNK_SIZES_FLOATS = [16384, 65536, 262144, 1048576]  # 64 KiB, 256 KiB, 1 MiB, 4 MiB


def run_worker(
    allocator_name: str,
    ops_per_stream: int = 32,
    trials: int = 3,
    stream_counts: list[int] | None = None,
) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()
    rows = []

    counts = stream_counts if stream_counts else STREAM_COUNTS
    for num_streams in counts:
        wall_ms_trials = []
        ops_per_sec_trials = []
        mb_per_sec_trials = []
        max_abs_err = 0.0
        mallocs_trials = []
        deferred_trials = []
        syncs_trials = []
        oom_total = 0
        all_passed = True

        streams = [torch.cuda.Stream() for _ in range(num_streams)]

        # Warm-up pass
        for s in streams:
            with torch.cuda.stream(s):
                w = torch.ones((65536,), dtype=torch.float32, device="cuda")
                del w
        torch.cuda.synchronize()

        for trial in range(trials):
            empty_allocator_cache(allocator_name)
            reset_allocator_counters(allocator_name)
            snap_before = collect_memory_snapshot(allocator_name)

            total_ops = num_streams * ops_per_stream
            total_bytes_moved = 0
            results_gpu = []

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            # Concurrent variable-size stream ops + cross-stream handoff every 8th op
            for step in range(ops_per_stream):
                for s_idx, st in enumerate(streams):
                    n = CHUNK_SIZES_FLOATS[(step + s_idx) % len(CHUNK_SIZES_FLOATS)]
                    total_bytes_moved += n * 4 * 2  # input + output buffer churn
                    expected_val = float((s_idx + 1) * 1.5 + 0.25)

                    with torch.cuda.stream(st):
                        x = torch.full((n,), float(s_idx + 1), dtype=torch.float32, device="cuda")
                        y = torch.relu(x * 1.5 + 0.25)
                        del x

                    if num_streams > 1 and (step % 8 == 0):
                        next_st = streams[(s_idx + 1) % num_streams]
                        next_st.wait_stream(st)
                        if allocator_name in ("gpu_aware", "gpu_aware_predictive"):
                            gpu_aware.record_stream(y, next_st)
                        elif allocator_name == "pytorch_native":
                            y.record_stream(next_st)
                        with torch.cuda.stream(next_st):
                            z = y * 2.0
                            del y
                            results_gpu.append((z[0], expected_val * 2.0))
                            del z
                    else:
                        with torch.cuda.stream(st):
                            results_gpu.append((y[0], expected_val))
                            del y

            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Verify numerical correctness across all captured scalar checks
            for actual_t, exp_v in results_gpu:
                diff = abs(float(actual_t.cpu().item()) - exp_v)
                max_abs_err = max(max_abs_err, diff)
                if diff > 1e-4:
                    all_passed = False

            results_gpu.clear()
            gc.collect()

            snap_after = collect_memory_snapshot(allocator_name)
            wall_ms_trials.append(elapsed_ms)
            ops_per_sec_trials.append(total_ops / (elapsed_ms / 1000.0))
            mb_per_sec_trials.append((total_bytes_moved / (1024 ** 2)) / (elapsed_ms / 1000.0))
            mallocs_trials.append(max(0, snap_after["cuda_malloc_calls"] - snap_before["cuda_malloc_calls"]))
            deferred_trials.append(max(0, snap_after["deferred_free_events"] - snap_before["deferred_free_events"]))
            syncs_trials.append(max(0, snap_after["cross_stream_syncs"] - snap_before["cross_stream_syncs"]))
            oom_total += snap_after["oom_events"]

        if allocator_name in ("gpu_aware", "gpu_aware_predictive") and not gpu_aware.validate_invariants(0):
            all_passed = False

        mean_ms = float(np.mean(wall_ms_trials))
        std_ms = float(np.std(wall_ms_trials, ddof=1)) if len(wall_ms_trials) > 1 else 0.0
        rows.append({
            "allocator": allocator_name,
            "num_streams": num_streams,
            "total_ops": num_streams * ops_per_stream,
            "trials": trials,
            "mean_wall_ms": round(mean_ms, 3),
            "std_wall_ms": round(std_ms, 3),
            "throughput_ops_s": round(float(np.mean(ops_per_sec_trials)), 1),
            "throughput_mb_s": round(float(np.mean(mb_per_sec_trials)), 1),
            "cuda_malloc_calls_mean": round(float(np.mean(mallocs_trials)), 2),
            "deferred_free_events_mean": round(float(np.mean(deferred_trials)), 2),
            "cross_stream_syncs_mean": round(float(np.mean(syncs_trials)), 2),
            "oom_count": oom_total,
            "max_abs_err": max_abs_err,
            "correctness_and_stream_safe": all_passed,
        })

    return {"allocator": allocator_name, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--allocators", type=str, default=None)
    parser.add_argument("--streams", type=str, default=None, help="Comma-separated stream counts, e.g. 1,2,4")
    parser.add_argument("--ops-per-stream", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    stream_counts = [int(s.strip()) for s in args.streams.split(",") if s.strip()] if args.streams else None

    if args.allocator:
        res = run_worker(
            args.allocator,
            ops_per_stream=args.ops_per_stream,
            trials=args.trials,
            stream_counts=stream_counts,
        )
        write_json(Path(args.worker_out), res)
        return

    allocs = [a.strip() for a in args.allocators.split(",") if a.strip()] if args.allocators else ALLOCATORS
    extra_args = ["--ops-per-stream", str(args.ops_per_stream), "--trials", str(args.trials)]
    if args.streams:
        extra_args.extend(["--streams", args.streams])

    raw_dir = Path(args.out_dir) / "raw" if args.out_dir else RAW_DIR
    proc_dir = Path(args.out_dir) / "processed" if args.out_dir else PROCESSED_DIR

    print("=== Running Experiment 4: Concurrent Multi-Stream Workloads ===")
    worker_results = run_allocator_subprocesses(Path(__file__), allocs, extra_args=extra_args)
    all_rows = []
    for alloc in allocs:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(raw_dir / "exp4_concurrent_raw.json", worker_results)
    write_csv(proc_dir / "exp4_concurrent_workloads.csv", all_rows)

    for r in all_rows:
        print(
            f"  {r['allocator']:14s} | streams={r['num_streams']} | "
            f"time={r['mean_wall_ms']:6.2f} +/- {r['std_wall_ms']:4.2f} ms | "
            f"ops/s={r['throughput_ops_s']:7.1f} | cudaMallocs={r['cuda_malloc_calls_mean']:5.1f} | "
            f"deferred={r['deferred_free_events_mean']:4.1f} | safe={r['correctness_and_stream_safe']}"
        )


if __name__ == "__main__":
    main()
