"""Shared harness for isolated multi-allocator CUDA benchmarks."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
RAW_DIR = REPO_ROOT / "results" / "raw"
PROCESSED_DIR = REPO_ROOT / "results" / "processed"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import torch
import gpu_aware

ALLOCATORS = ["naive_cuda", "pytorch_native", "gpu_aware"]


def activate_allocator(name: str) -> None:
    """Activate one of ['naive_cuda', 'pytorch_native', 'cuda_malloc_async', 'gpu_aware', 'gpu_aware_adaptive', 'gpu_aware_predictive', 'gpu_aware_lifetime', 'gpu_aware_full'] before first CUDA op."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for benchmarking.")
    if name == "naive_cuda":
        gpu_aware.use_naive_cuda_allocator()
    elif name == "pytorch_native":
        pass
    elif name == "cuda_malloc_async":
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    elif name == "gpu_aware":
        gpu_aware.use_gpu_aware_allocator()
        gpu_aware.configure_adaptive(-1, False, False, False, False)
    elif name == "gpu_aware_adaptive":
        gpu_aware.use_gpu_aware_allocator()
        gpu_aware.configure_adaptive(-1, True, False, False, False)
    elif name == "gpu_aware_predictive":
        gpu_aware.use_gpu_aware_allocator()
        gpu_aware.configure_adaptive(-1, True, True, False, False)
    elif name == "gpu_aware_lifetime":
        gpu_aware.use_gpu_aware_allocator()
        gpu_aware.configure_adaptive(-1, True, False, True, False)
    elif name == "gpu_aware_full":
        gpu_aware.use_gpu_aware_allocator()
        gpu_aware.configure_adaptive(-1, True, True, True, False)
    else:
        raise ValueError(f"Unknown allocator: {name!r}")


def _is_gpu_aware_variant(name: str) -> bool:
    return name.startswith("gpu_aware")


def empty_allocator_cache(name: str, device: int = 0) -> None:
    if _is_gpu_aware_variant(name):
        gpu_aware.empty_cache(device)
    elif name in ("pytorch_native", "cuda_malloc_async"):
        torch.cuda.empty_cache()
    elif name == "naive_cuda":
        torch.cuda.synchronize(device)


def reset_allocator_counters(name: str, device: int = 0) -> None:
    if _is_gpu_aware_variant(name):
        gpu_aware.reset_stats(device)
    elif name in ("pytorch_native", "cuda_malloc_async"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.reset_accumulated_memory_stats(device)
    elif name == "naive_cuda":
        gpu_aware.reset_naive_stats()


def collect_memory_snapshot(
    name: str,
    device: int = 0,
    naive_live_requested_bytes: Optional[int] = None,
    naive_peak_allocated_bytes: Optional[int] = None,
) -> dict:
    """Collect a standardized memory & fragmentation metrics dictionary for any allocator."""
    phys_free, phys_total = torch.cuda.mem_get_info(device)

    if _is_gpu_aware_variant(name):
        st = gpu_aware.get_stats(device)
        return {
            "allocator": name,
            "reserved_bytes": st.reserved_bytes,
            "allocated_bytes": st.allocated_bytes,
            "requested_bytes": st.requested_bytes,
            "free_bytes": st.free_bytes,
            "largest_free_block_bytes": st.largest_free_block_bytes,
            "free_block_count": st.free_block_count,
            "allocated_block_count": st.allocated_block_count,
            "internal_fragmentation_bytes": st.internal_fragmentation_bytes,
            "internal_fragmentation_ratio": st.internal_fragmentation_ratio,
            "external_fragmentation_ratio": st.external_fragmentation_ratio,
            "pool_utilization_ratio": st.pool_utilization_ratio,
            "peak_allocated_bytes": st.peak_allocated_bytes,
            "peak_reserved_bytes": st.peak_reserved_bytes,
            "cuda_malloc_calls": st.cuda_malloc_calls,
            "cache_hits": st.cache_hits,
            "total_alloc_requests": st.total_alloc_requests,
            "cache_hit_rate": st.cache_hit_rate,
            "deferred_free_events": st.deferred_free_events,
            "cross_stream_syncs": st.cross_stream_syncs,
            "oom_events": st.oom_events,
            "physical_vram_free_bytes": phys_free,
            "physical_vram_total_bytes": phys_total,
        }

    if name == "cuda_malloc_async":
        mstats = torch.cuda.memory_stats(device)
        allocated = int(torch.cuda.memory_allocated(device))
        reserved = int(torch.cuda.memory_reserved(device))
        return {
            "allocator": name,
            "reserved_bytes": reserved,
            "allocated_bytes": allocated,
            "requested_bytes": allocated,
            "free_bytes": max(0, reserved - allocated),
            "largest_free_block_bytes": 0,
            "free_block_count": 0,
            "allocated_block_count": int(mstats.get("allocation.all.current", 0)),
            "internal_fragmentation_bytes": 0,
            "internal_fragmentation_ratio": 0.0,
            "external_fragmentation_ratio": 0.0,
            "pool_utilization_ratio": (allocated / reserved) if reserved > 0 else 0.0,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "cuda_malloc_calls": int(mstats.get("segment.all.allocated", 0)),
            "cache_hits": 0,
            "total_alloc_requests": int(mstats.get("allocation.all.allocated", 0)),
            "cache_hit_rate": 0.0,
            "deferred_free_events": 0,
            "cross_stream_syncs": 0,
            "oom_events": int(mstats.get("num_ooms", 0)),
            "physical_vram_free_bytes": phys_free,
            "physical_vram_total_bytes": phys_total,
        }

    if name == "pytorch_native":
        snap = torch.cuda.memory_snapshot()
        mstats = torch.cuda.memory_stats(device)
        reserved = 0
        allocated = 0
        requested = 0
        free_bytes = 0
        largest_free = 0
        free_blocks = 0
        alloc_blocks = 0

        for seg in snap:
            if seg.get("device", 0) != device:
                continue
            reserved += int(seg.get("total_size", 0))
            for blk in seg.get("blocks", []):
                b_size = int(blk.get("size", 0))
                b_req = int(blk.get("requested_size", b_size))
                state = blk.get("state", "")
                if state in ("active_allocated", "active_pending_free"):
                    allocated += b_size
                    requested += b_req
                    alloc_blocks += 1
                elif state == "inactive":
                    free_bytes += b_size
                    largest_free = max(largest_free, b_size)
                    free_blocks += 1

        int_frag_bytes = max(0, allocated - requested)
        int_frag_ratio = (int_frag_bytes / allocated) if allocated > 0 else 0.0
        ext_frag_ratio = (1.0 - (largest_free / free_bytes)) if free_bytes > 0 else 0.0
        ext_frag_ratio = max(0.0, min(1.0, ext_frag_ratio))
        util_ratio = (allocated / reserved) if reserved > 0 else 0.0

        seg_allocs = int(mstats.get("segment.all.allocated", 0))
        alloc_reqs = int(mstats.get("allocation.all.allocated", 0))
        cache_hits = max(0, alloc_reqs - seg_allocs)
        hit_rate = (cache_hits / alloc_reqs) if alloc_reqs > 0 else 0.0

        return {
            "allocator": name,
            "reserved_bytes": reserved,
            "allocated_bytes": allocated,
            "requested_bytes": requested,
            "free_bytes": free_bytes,
            "largest_free_block_bytes": largest_free,
            "free_block_count": free_blocks,
            "allocated_block_count": alloc_blocks,
            "internal_fragmentation_bytes": int_frag_bytes,
            "internal_fragmentation_ratio": int_frag_ratio,
            "external_fragmentation_ratio": ext_frag_ratio,
            "pool_utilization_ratio": util_ratio,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "cuda_malloc_calls": seg_allocs,
            "cache_hits": cache_hits,
            "total_alloc_requests": alloc_reqs,
            "cache_hit_rate": hit_rate,
            "deferred_free_events": 0,
            "cross_stream_syncs": 0,
            "oom_events": int(mstats.get("num_ooms", 0)),
            "physical_vram_free_bytes": phys_free,
            "physical_vram_total_bytes": phys_total,
        }

    # naive_cuda
    ns = gpu_aware.get_naive_stats()
    alloc_b = ns.live_bytes if naive_live_requested_bytes is None else int(naive_live_requested_bytes)
    peak_b = ns.peak_bytes
    if naive_peak_allocated_bytes is not None:
        peak_b = max(peak_b, int(naive_peak_allocated_bytes))
    return {
        "allocator": name,
        "reserved_bytes": alloc_b,
        "allocated_bytes": alloc_b,
        "requested_bytes": alloc_b,
        "free_bytes": 0,
        "largest_free_block_bytes": 0,
        "free_block_count": 0,
        "allocated_block_count": max(0, ns.allocs - ns.frees),
        "internal_fragmentation_bytes": 0,
        "internal_fragmentation_ratio": 0.0,
        "external_fragmentation_ratio": 0.0,
        "pool_utilization_ratio": 1.0 if alloc_b > 0 else 0.0,
        "peak_allocated_bytes": peak_b,
        "peak_reserved_bytes": peak_b,
        "cuda_malloc_calls": ns.allocs,
        "cache_hits": 0,
        "total_alloc_requests": ns.allocs,
        "cache_hit_rate": 0.0,
        "deferred_free_events": 0,
        "cross_stream_syncs": 0,
        "oom_events": ns.oom_errors,
        "physical_vram_free_bytes": phys_free,
        "physical_vram_total_bytes": phys_total,
    }


def summarize_latencies_us(samples_us: Iterable[float]) -> dict:
    arr = np.asarray(list(samples_us), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "ci95": 0.0, "min": 0.0, "max": 0.0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "std": std,
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "ci95": ci95,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_allocator_subprocesses(
    script_path: Path,
    allocators: Optional[list[str]] = None,
    extra_args: Optional[list[str]] = None,
) -> dict[str, dict]:
    """Run a benchmark script once per allocator in isolated subprocesses."""
    target_allocators = allocators or ALLOCATORS
    extra = extra_args or []
    results: dict[str, dict] = {}

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    extra_pp = f"{PYTHON_DIR}{os.pathsep}{REPO_ROOT}"
    env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}{existing_pp}" if existing_pp else extra_pp

    for alloc in target_allocators:
        proc_env = env.copy()
        if alloc == "cuda_malloc_async":
            proc_env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            cmd = [
                sys.executable,
                str(script_path),
                "--allocator",
                alloc,
                "--worker-out",
                str(tmp_path),
                *extra,
            ]
            proc = subprocess.run(cmd, env=proc_env, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Benchmark worker failed for allocator={alloc} ({script_path.name}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            results[alloc] = json.loads(tmp_path.read_text(encoding="utf-8"))
        finally:
            tmp_path.unlink(missing_ok=True)

    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
