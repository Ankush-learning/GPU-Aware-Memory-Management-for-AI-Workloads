"""Benchmark catalog, parameter validation, and safe subprocess command builder."""

import subprocess
import sys
from pathlib import Path
from typing import Any

from backend.core.config import ALLOWED_ALLOCATORS, BENCHMARKS_DIR, REPO_ROOT
from backend.schemas.experiment import ExperimentType

EXPERIMENT_CATALOG: dict[str, dict[str, Any]] = {
    ExperimentType.ALLOCATION.value: {
        "experiment_type": "allocation",
        "name": "Allocation & Deallocation Overhead",
        "description": "Measures microsecond-level allocation and deallocation latency (mean, P50, P95) across tensor sizes from 4 KiB to 32 MiB.",
        "script": "benchmarks/allocation_benchmark.py",
        "parameters": [
            {
                "name": "sizes",
                "label": "Tensor Sizes",
                "type": "multi_select",
                "options": ["4 KiB", "64 KiB", "1 MiB", "8 MiB", "32 MiB"],
                "default": ["4 KiB", "64 KiB", "1 MiB", "8 MiB", "32 MiB"],
            },
            {"name": "iters", "label": "Iterations per Trial", "type": "int", "min": 10, "max": 500, "default": 80},
            {"name": "trials", "label": "Repetition Trials", "type": "int", "min": 1, "max": 10, "default": 3},
            {"name": "warmup", "label": "Warmup Iterations", "type": "int", "min": 1, "max": 50, "default": 10},
        ],
    },
    ExperimentType.FRAGMENTATION.value: {
        "experiment_type": "fragmentation",
        "name": "Memory Fragmentation",
        "description": "Evaluates internal and external fragmentation, reserved/allocated/free VRAM, and block counts across 5 allocation patterns.",
        "script": "benchmarks/fragmentation_benchmark.py",
        "parameters": [
            {
                "name": "patterns",
                "label": "Workload Patterns",
                "type": "multi_select",
                "options": [
                    "repeated_small",
                    "mixed_small_large",
                    "random_sizes",
                    "alternating_alloc_free",
                    "long_running_sequence",
                ],
                "default": [
                    "repeated_small",
                    "mixed_small_large",
                    "random_sizes",
                    "alternating_alloc_free",
                    "long_running_sequence",
                ],
            },
        ],
    },
    ExperimentType.REUSE.value: {
        "experiment_type": "reuse",
        "name": "Memory Reuse & Cache Efficiency",
        "description": "Measures cache hit rate, driver cudaMalloc reduction, and pool utilization across repeated allocate-touch-free cycles.",
        "script": "benchmarks/reuse_benchmark.py",
        "parameters": [
            {
                "name": "workloads",
                "label": "Reuse Workloads",
                "type": "multi_select",
                "options": ["64 KiB", "1 MiB", "4 MiB", "16 MiB", "mixed_cycle"],
                "default": ["64 KiB", "1 MiB", "4 MiB", "16 MiB", "mixed_cycle"],
            },
            {"name": "steps", "label": "Steps per Trial", "type": "int", "min": 10, "max": 500, "default": 100},
            {"name": "trials", "label": "Trials", "type": "int", "min": 1, "max": 10, "default": 3},
        ],
    },
    ExperimentType.CONCURRENT.value: {
        "experiment_type": "concurrent",
        "name": "Concurrent Multi-Stream Workloads",
        "description": "Tests 1, 2, and 4 concurrent CUDA streams with cross-stream handoffs, deferred event retirement, and numerical parity.",
        "script": "benchmarks/concurrent_benchmark.py",
        "parameters": [
            {
                "name": "streams",
                "label": "CUDA Stream Counts",
                "type": "multi_select_int",
                "options": [1, 2, 4],
                "default": [1, 2, 4],
            },
            {"name": "ops_per_stream", "label": "Ops per Stream", "type": "int", "min": 8, "max": 128, "default": 32},
            {"name": "trials", "label": "Trials", "type": "int", "min": 1, "max": 10, "default": 3},
        ],
    },
    ExperimentType.TRAINING.value: {
        "experiment_type": "training",
        "name": "AI Model Training (ResNet-18 & Transformer)",
        "description": "Benchmarks real FP32 AdamW training steps with CUDA Event timing, physical VRAM peaks, and driver allocation counts.",
        "script": "benchmarks/training_benchmark.py",
        "parameters": [
            {
                "name": "models",
                "label": "Models",
                "type": "multi_select",
                "options": ["resnet18", "transformer", "resnet50", "transformer_large", "vit_b_16"],
                "default": ["resnet18", "transformer"],
            },
            {"name": "timed_steps", "label": "Timed Steps per Trial", "type": "int", "min": 3, "max": 50, "default": 10},
            {"name": "warmup_steps", "label": "Warmup Steps", "type": "int", "min": 1, "max": 20, "default": 3},
            {"name": "trials", "label": "Trials", "type": "int", "min": 1, "max": 5, "default": 3},
        ],
    },
    ExperimentType.ADAPTIVE.value: {
        "experiment_type": "adaptive",
        "name": "Adaptive Online-Learning Predictor & Ablation",
        "description": "Compares PyTorch Native, GPU-Aware Static Predictor, and GPU-Aware Adaptive Predictor (Online Ridge Regression) across phase-shifting workloads.",
        "script": "benchmarks/adaptive_benchmark.py",
        "parameters": [
            {"name": "trials", "label": "Independent Trials", "type": "int", "min": 1, "max": 5, "default": 2},
        ],
    },
}


def get_experiment_catalog() -> list[dict[str, Any]]:
    return list(EXPERIMENT_CATALOG.values())


def get_git_commit_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def validate_and_build_command(
    experiment_type: ExperimentType,
    allocators: list[str],
    parameters: dict[str, Any],
    out_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Validate parameters against allowed schema and return safe argv + normalized params."""
    for a in allocators:
        if a not in ALLOWED_ALLOCATORS:
            raise ValueError(f"Unsupported allocator: {a}")

    script_map = {
        ExperimentType.ALLOCATION: BENCHMARKS_DIR / "allocation_benchmark.py",
        ExperimentType.FRAGMENTATION: BENCHMARKS_DIR / "fragmentation_benchmark.py",
        ExperimentType.REUSE: BENCHMARKS_DIR / "reuse_benchmark.py",
        ExperimentType.CONCURRENT: BENCHMARKS_DIR / "concurrent_benchmark.py",
        ExperimentType.TRAINING: BENCHMARKS_DIR / "training_benchmark.py",
        ExperimentType.ADAPTIVE: BENCHMARKS_DIR / "adaptive_benchmark.py",
    }
    script_path = script_map[experiment_type]
    if not script_path.is_file():
        raise FileNotFoundError(f"Benchmark script missing: {script_path}")

    cmd = [
        sys.executable,
        str(script_path),
        "--allocators",
        ",".join(allocators),
        "--out-dir",
        str(out_dir),
    ]
    normalized: dict[str, Any] = {}

    if experiment_type == ExperimentType.ALLOCATION:
        valid_sizes = ["4 KiB", "64 KiB", "1 MiB", "8 MiB", "32 MiB"]
        sizes = parameters.get("sizes", valid_sizes)
        if not isinstance(sizes, list) or not sizes or any(s not in valid_sizes for s in sizes):
            raise ValueError(f"sizes must be a non-empty subset of {valid_sizes}")
        iters = int(parameters.get("iters", 80))
        trials = int(parameters.get("trials", 3))
        warmup = int(parameters.get("warmup", 10))
        if not (10 <= iters <= 500) or not (1 <= trials <= 10) or not (1 <= warmup <= 50):
            raise ValueError("iters (10..500), trials (1..10), warmup (1..50) out of range")
        cmd.extend(["--sizes", ",".join(sizes), "--iters", str(iters), "--trials", str(trials), "--warmup", str(warmup)])
        normalized = {"sizes": sizes, "iters": iters, "trials": trials, "warmup": warmup}

    elif experiment_type == ExperimentType.FRAGMENTATION:
        valid_patterns = [
            "repeated_small",
            "mixed_small_large",
            "random_sizes",
            "alternating_alloc_free",
            "long_running_sequence",
        ]
        patterns = parameters.get("patterns", valid_patterns)
        if not isinstance(patterns, list) or not patterns or any(p not in valid_patterns for p in patterns):
            raise ValueError(f"patterns must be a non-empty subset of {valid_patterns}")
        cmd.extend(["--patterns", ",".join(patterns)])
        normalized = {"patterns": patterns}

    elif experiment_type == ExperimentType.REUSE:
        valid_workloads = ["64 KiB", "1 MiB", "4 MiB", "16 MiB", "mixed_cycle"]
        workloads = parameters.get("workloads", valid_workloads)
        if not isinstance(workloads, list) or not workloads or any(w not in valid_workloads for w in workloads):
            raise ValueError(f"workloads must be a non-empty subset of {valid_workloads}")
        steps = int(parameters.get("steps", 100))
        trials = int(parameters.get("trials", 3))
        if not (10 <= steps <= 500) or not (1 <= trials <= 10):
            raise ValueError("steps (10..500), trials (1..10) out of range")
        cmd.extend(["--workloads", ",".join(workloads), "--steps", str(steps), "--trials", str(trials)])
        normalized = {"workloads": workloads, "steps": steps, "trials": trials}

    elif experiment_type == ExperimentType.CONCURRENT:
        valid_streams = [1, 2, 4]
        streams = [int(s) for s in parameters.get("streams", valid_streams)]
        if not streams or any(s not in valid_streams for s in streams):
            raise ValueError(f"streams must be a non-empty subset of {valid_streams}")
        ops_per_stream = int(parameters.get("ops_per_stream", 32))
        trials = int(parameters.get("trials", 3))
        if not (8 <= ops_per_stream <= 128) or not (1 <= trials <= 10):
            raise ValueError("ops_per_stream (8..128), trials (1..10) out of range")
        cmd.extend([
            "--streams",
            ",".join(str(s) for s in streams),
            "--ops-per-stream",
            str(ops_per_stream),
            "--trials",
            str(trials),
        ])
        normalized = {"streams": streams, "ops_per_stream": ops_per_stream, "trials": trials}

    elif experiment_type == ExperimentType.TRAINING:
        valid_models = ["resnet18", "transformer", "resnet50", "transformer_large", "vit_b_16"]
        models = parameters.get("models", valid_models)
        if not isinstance(models, list) or not models or any(m not in valid_models for m in models):
            raise ValueError(f"models must be a non-empty subset of {valid_models}")
        timed_steps = int(parameters.get("timed_steps", 10))
        warmup_steps = int(parameters.get("warmup_steps", 3))
        trials = int(parameters.get("trials", 3))
        if not (3 <= timed_steps <= 50) or not (1 <= warmup_steps <= 20) or not (1 <= trials <= 5):
            raise ValueError("timed_steps (3..50), warmup_steps (1..20), trials (1..5) out of range")
        cmd.extend([
            "--models",
            ",".join(models),
            "--timed-steps",
            str(timed_steps),
            "--warmup-steps",
            str(warmup_steps),
            "--trials",
            str(trials),
        ])
        normalized = {
            "models": models,
            "timed_steps": timed_steps,
            "warmup_steps": warmup_steps,
            "trials": trials,
        }

    elif experiment_type == ExperimentType.ADAPTIVE:
        trials = int(parameters.get("trials", 2))
        if not (1 <= trials <= 5):
            raise ValueError("trials (1..5) out of range")
        cmd.extend(["--trials", str(trials)])
        normalized = {"trials": trials}

    return cmd, normalized
