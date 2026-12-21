"""
Experiment 2: Memory Fragmentation Benchmark.

Evaluates 5 allocation patterns:
  1. repeated_small        (non-512B-aligned small sizes)
  2. mixed_small_large     (alternating small & large tensors with alternating frees)
  3. random_sizes          (random sizes + random frees + medium re-allocations)
  4. alternating_alloc_free (checkerboard equal-size frees)
  5. long_running_sequence (400-step sustained sliding-window workload)
"""

import argparse
import gc
import random
import sys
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
    write_csv,
    write_json,
)


def _alloc_bytes(nbytes: int) -> torch.Tensor:
    n_floats = max(1, (nbytes + 3) // 4)
    return torch.empty((n_floats,), dtype=torch.float32, device="cuda")


def _run_pattern(pattern: str, allocator_name: str) -> dict:
    empty_allocator_cache(allocator_name)
    reset_allocator_counters(allocator_name)
    rng = random.Random(2026)

    live: list[tuple[torch.Tensor, int]] = []
    peak_live_bytes = 0
    cur_live_bytes = 0

    def push(nbytes: int):
        nonlocal cur_live_bytes, peak_live_bytes
        t = _alloc_bytes(nbytes)
        sz = t.numel() * 4
        live.append((t, sz))
        cur_live_bytes += sz
        peak_live_bytes = max(peak_live_bytes, cur_live_bytes)

    def pop_idx(idx: int):
        nonlocal cur_live_bytes
        t, sz = live.pop(idx)
        del t
        cur_live_bytes -= sz

    if pattern == "repeated_small":
        for i in range(120):
            sz = 1500 + (i * 491) % 58000  # Deliberately unaligned sizes
            push(sz)
        for i in range(len(live) - 1, -1, -2):
            pop_idx(i)

    elif pattern == "mixed_small_large":
        for i in range(48):
            if i % 2 == 0:
                push(32 * 1024 + (i % 5) * 16 * 1024)
            else:
                push(4 * 1024 * 1024 + (i % 3) * 2 * 1024 * 1024)
        # Free every second pair, then request medium 2 MiB tensors
        for i in range(len(live) - 1, -1, -2):
            pop_idx(i)
        for _ in range(10):
            push(2 * 1024 * 1024)

    elif pattern == "random_sizes":
        for _ in range(90):
            push(rng.randint(2 * 1024, 6 * 1024 * 1024))
        for _ in range(45):
            pop_idx(rng.randrange(len(live)))
        for _ in range(25):
            push(rng.randint(256 * 1024, 3 * 1024 * 1024))

    elif pattern == "alternating_alloc_free":
        for _ in range(64):
            push(2 * 1024 * 1024)
        for i in range(len(live) - 1, -1, -2):
            pop_idx(i)

    elif pattern == "long_running_sequence":
        for step in range(360):
            if len(live) < 36 or (len(live) < 48 and rng.random() < 0.55):
                if step % 5 == 0:
                    push(rng.randint(1 * 1024 * 1024, 8 * 1024 * 1024))
                else:
                    push(rng.randint(4 * 1024, 512 * 1024))
            else:
                pop_idx(rng.randrange(len(live)))

    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    gc.collect()
    torch.cuda.synchronize()
    snap = collect_memory_snapshot(
        allocator_name,
        naive_live_requested_bytes=cur_live_bytes,
        naive_peak_allocated_bytes=peak_live_bytes,
    )

    live.clear()
    gc.collect()
    empty_allocator_cache(allocator_name)

    return {
        "allocator": allocator_name,
        "pattern": pattern,
        "reserved_mb": round(snap["reserved_bytes"] / (1024 ** 2), 3),
        "allocated_mb": round(snap["allocated_bytes"] / (1024 ** 2), 3),
        "free_mb": round(snap["free_bytes"] / (1024 ** 2), 3),
        "largest_free_mb": round(snap["largest_free_block_bytes"] / (1024 ** 2), 3),
        "free_blocks": snap["free_block_count"],
        "allocated_blocks": snap["allocated_block_count"],
        "internal_frag_bytes": snap["internal_fragmentation_bytes"],
        "internal_frag_pct": round(snap["internal_fragmentation_ratio"] * 100.0, 4),
        "external_frag_pct": round(snap["external_fragmentation_ratio"] * 100.0, 2),
        "pool_utilization_pct": round(snap["pool_utilization_ratio"] * 100.0, 2),
        "cuda_malloc_calls": snap["cuda_malloc_calls"],
    }


DEFAULT_PATTERNS = [
    "repeated_small",
    "mixed_small_large",
    "random_sizes",
    "alternating_alloc_free",
    "long_running_sequence",
]


def run_worker(allocator_name: str, selected_patterns: list[str] | None = None) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()
    patterns = selected_patterns if selected_patterns else DEFAULT_PATTERNS
    rows = [_run_pattern(p, allocator_name) for p in patterns]
    return {"allocator": allocator_name, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--allocators", type=str, default=None)
    parser.add_argument("--patterns", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    selected_patterns = [p.strip() for p in args.patterns.split(",") if p.strip()] if args.patterns else None

    if args.allocator:
        res = run_worker(args.allocator, selected_patterns=selected_patterns)
        write_json(Path(args.worker_out), res)
        return

    allocs = [a.strip() for a in args.allocators.split(",") if a.strip()] if args.allocators else ALLOCATORS
    extra_args = ["--patterns", args.patterns] if args.patterns else []
    raw_dir = Path(args.out_dir) / "raw" if args.out_dir else RAW_DIR
    proc_dir = Path(args.out_dir) / "processed" if args.out_dir else PROCESSED_DIR

    print("=== Running Experiment 2: Memory Fragmentation Benchmark ===")
    worker_results = run_allocator_subprocesses(Path(__file__), allocs, extra_args=extra_args)
    all_rows = []
    for alloc in allocs:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(raw_dir / "exp2_fragmentation_raw.json", worker_results)
    write_csv(proc_dir / "exp2_fragmentation.csv", all_rows)

    for r in all_rows:
        print(
            f"  {r['allocator']:14s} | {r['pattern']:22s} | res={r['reserved_mb']:6.2f} MiB | "
            f"alloc={r['allocated_mb']:6.2f} MiB | free={r['free_mb']:6.2f} MiB | "
            f"int_frag={r['internal_frag_pct']:6.3f}% | ext_frag={r['external_frag_pct']:5.1f}% | "
            f"util={r['pool_utilization_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
