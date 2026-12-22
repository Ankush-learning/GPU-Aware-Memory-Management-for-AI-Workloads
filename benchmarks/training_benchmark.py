"""
Experiment 5: Real AI Model Training Benchmark (ResNet-18 & SmallTransformerLM).

Compares Naive CUDA, PyTorch Native CUDACachingAllocator, and GPU-Aware Allocator
under identical seeds, model configurations, batch sizes, FP32 precision, and AdamW.
Times every step with CUDA Events and captures peak allocated/reserved/physical VRAM.
"""

import argparse
import gc
import math
import sys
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
    reset_allocator_counters,
    run_allocator_subprocesses,
    write_csv,
    write_json,
)
import gpu_aware
from models.resnet import build_resnet, make_synthetic_vision_batch
from models.transformer import build_transformer, make_synthetic_sequence_batch

WORKLOAD_CONFIGS = [
    {
        "model_name": "resnet18",
        "batch_size": 32,
        "input_spec": "3x224x224",
        "precision": "fp32",
        "optimizer": "AdamW",
        "warmup_steps": 3,
        "timed_steps": 10,
        "trials": 3,
    },
    {
        "model_name": "transformer",
        "batch_size": 16,
        "input_spec": "seq_len=128,vocab=8192",
        "precision": "fp32",
        "optimizer": "AdamW",
        "warmup_steps": 3,
        "timed_steps": 10,
        "trials": 3,
    },
    {
        "model_name": "resnet50",
        "batch_size": 32,
        "input_spec": "3x224x224",
        "precision": "fp32",
        "optimizer": "AdamW",
        "warmup_steps": 2,
        "timed_steps": 6,
        "trials": 2,
    },
    {
        "model_name": "transformer_large",
        "batch_size": 16,
        "input_spec": "seq_len=256,vocab=16384,L=8,d=512",
        "precision": "fp32",
        "optimizer": "AdamW",
        "warmup_steps": 2,
        "timed_steps": 6,
        "trials": 2,
    },
    {
        "model_name": "vit_b_16",
        "batch_size": 24,
        "input_spec": "3x224x224,86.6M_params",
        "precision": "fp32",
        "optimizer": "AdamW",
        "warmup_steps": 2,
        "timed_steps": 6,
        "trials": 2,
    },
]

DEFAULT_MODELS = ["resnet18", "transformer"]


def _build_workload(cfg: dict, seed: int):
    name = cfg["model_name"]
    bs = cfg["batch_size"]
    torch.manual_seed(seed)
    if name in ("resnet18", "resnet50", "vit_b_16"):
        model = build_resnet(name, num_classes=1000, device="cuda")
        x, y = make_synthetic_vision_batch(bs, image_size=224, num_classes=1000, seed=seed, device="cuda")
    elif name == "transformer":
        model = build_transformer(
            vocab_size=8192,
            d_model=256,
            nhead=8,
            num_layers=4,
            dim_feedforward=1024,
            max_seq_len=256,
            device="cuda",
        )
        x, y = make_synthetic_sequence_batch(bs, seq_len=128, vocab_size=8192, seed=seed, device="cuda")
    elif name == "transformer_large":
        model = build_transformer(
            vocab_size=16384,
            d_model=512,
            nhead=8,
            num_layers=8,
            dim_feedforward=2048,
            max_seq_len=512,
            device="cuda",
        )
        x, y = make_synthetic_sequence_batch(bs, seq_len=256, vocab_size=16384, seed=seed, device="cuda")
    else:
        raise ValueError(f"Unknown model: {name}")

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    return model, opt, crit, x, y


def _step_fn(model_name: str, model: nn.Module, opt: torch.optim.Optimizer, crit: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = crit(logits.view(-1, logits.size(-1)), y.view(-1)) if model_name.startswith("transformer") else crit(logits, y)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu().item())


def run_worker(
    allocator_name: str,
    selected_models: list[str] | None = None,
    batch_size_override: int | None = None,
    timed_steps_override: int | None = None,
    warmup_steps_override: int | None = None,
    trials_override: int | None = None,
) -> dict:
    activate_allocator(allocator_name)
    torch.cuda.init()
    rows = []

    wanted = {m.strip() for m in (selected_models or DEFAULT_MODELS) if m.strip()}
    configs = [c for c in WORKLOAD_CONFIGS if c["model_name"] in wanted]
    if not configs:
        raise ValueError(f"No valid models matched: {selected_models}")

    for base_cfg in configs:
        cfg = dict(base_cfg)
        if batch_size_override is not None:
            cfg["batch_size"] = batch_size_override
        if timed_steps_override is not None:
            cfg["timed_steps"] = timed_steps_override
        if warmup_steps_override is not None:
            cfg["warmup_steps"] = warmup_steps_override
        if trials_override is not None:
            cfg["trials"] = trials_override
        m_name = cfg["model_name"]
        bs = cfg["batch_size"]
        warmup = cfg["warmup_steps"]
        timed = cfg["timed_steps"]
        trials = cfg["trials"]

        all_step_ms = []
        epoch_times_s = []
        trial_throughputs = []
        peak_alloc_mbs = []
        peak_res_mbs = []
        phys_peak_used_mbs = []
        malloc_calls_list = []
        hit_rates_list = []
        final_losses = []
        oom_total = 0

        for trial in range(trials):
            empty_allocator_cache(allocator_name)
            reset_allocator_counters(allocator_name)
            snap_start = collect_memory_snapshot(allocator_name)

            model, opt, crit, x, y = _build_workload(cfg, seed=500 + trial)
            _, phys_total_b = torch.cuda.mem_get_info(0)
            phys_min_free_b = phys_total_b

            # Warmup steps
            for _ in range(warmup):
                _step_fn(m_name, model, opt, crit, x, y)
            torch.cuda.synchronize()

            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)

            step_ms_this_trial = []
            last_loss = 0.0
            for _ in range(timed):
                ev_s.record()
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                if m_name.startswith("transformer"):
                    loss = crit(logits.view(-1, logits.size(-1)), y.view(-1))
                else:
                    loss = crit(logits, y)
                loss.backward()
                free_now, _ = torch.cuda.mem_get_info(0)
                phys_min_free_b = min(phys_min_free_b, free_now)
                opt.step()
                ev_e.record()
                torch.cuda.synchronize()
                step_ms_this_trial.append(float(ev_s.elapsed_time(ev_e)))
                last_loss = float(loss.detach().cpu().item())

            if not math.isfinite(last_loss):
                raise RuntimeError(f"Non-finite loss in {m_name} with {allocator_name}: {last_loss}")

            snap_end = collect_memory_snapshot(allocator_name)
            all_step_ms.extend(step_ms_this_trial)
            mean_trial_step_ms = float(np.mean(step_ms_this_trial))
            epoch_times_s.append((mean_trial_step_ms * 100.0) / 1000.0)
            trial_throughputs.append(bs / (mean_trial_step_ms / 1000.0))
            peak_alloc_mbs.append(snap_end["peak_allocated_bytes"] / (1024 ** 2))
            peak_res_mbs.append(snap_end["peak_reserved_bytes"] / (1024 ** 2))
            phys_peak_used_mbs.append((phys_total_b - phys_min_free_b) / (1024 ** 2))
            malloc_calls_list.append(max(0, snap_end["cuda_malloc_calls"] - snap_start["cuda_malloc_calls"]))
            hit_rates_list.append(snap_end["cache_hit_rate"] * 100.0)
            final_losses.append(last_loss)
            oom_total += snap_end["oom_events"]

            del model, opt, crit, x, y, logits, loss, ev_s, ev_e
            gc.collect()
            empty_allocator_cache(allocator_name)

        if allocator_name in ("gpu_aware", "gpu_aware_predictive") and not gpu_aware.validate_invariants(0):
            raise RuntimeError(f"Invariant check failed after training {m_name}")

        step_arr = np.asarray(all_step_ms, dtype=np.float64)
        rows.append({
            "allocator": allocator_name,
            "model": m_name,
            "batch_size": bs,
            "input_spec": cfg["input_spec"],
            "precision": cfg["precision"],
            "optimizer": cfg["optimizer"],
            "timed_steps_total": timed * trials,
            "mean_step_ms": round(float(np.mean(step_arr)), 3),
            "std_step_ms": round(float(np.std(step_arr, ddof=1)), 3),
            "p50_step_ms": round(float(np.percentile(step_arr, 50)), 3),
            "p95_step_ms": round(float(np.percentile(step_arr, 95)), 3),
            "est_epoch_100steps_s_mean": round(float(np.mean(epoch_times_s)), 3),
            "est_epoch_100steps_s_std": round(float(np.std(epoch_times_s, ddof=1)), 3),
            "samples_per_sec_mean": round(float(np.mean(trial_throughputs)), 2),
            "samples_per_sec_std": round(float(np.std(trial_throughputs, ddof=1)), 2),
            "peak_allocated_mb": round(float(np.mean(peak_alloc_mbs)), 2),
            "peak_reserved_mb": round(float(np.mean(peak_res_mbs)), 2),
            "physical_vram_peak_used_mb": round(float(np.mean(phys_peak_used_mbs)), 2),
            "cuda_malloc_calls_mean": round(float(np.mean(malloc_calls_list)), 1),
            "cache_hit_rate_pct": round(float(np.mean(hit_rates_list)), 2),
            "oom_count": oom_total,
            "final_loss_mean": round(float(np.mean(final_losses)), 4),
        })

    return {"allocator": allocator_name, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocator", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--allocators", type=str, default=None)
    parser.add_argument("--models", type=str, default=None, help="Comma-separated models: resnet18,transformer")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--timed-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    selected_models = [m.strip() for m in args.models.split(",")] if args.models else None

    if args.allocator:
        res = run_worker(
            args.allocator,
            selected_models=selected_models,
            batch_size_override=args.batch_size,
            timed_steps_override=args.timed_steps,
            warmup_steps_override=args.warmup_steps,
            trials_override=args.trials,
        )
        write_json(Path(args.worker_out), res)
        return

    allocs = [a.strip() for a in args.allocators.split(",") if a.strip()] if args.allocators else ALLOCATORS
    extra_args: list[str] = []
    if args.models:
        extra_args.extend(["--models", args.models])
    if args.batch_size is not None:
        extra_args.extend(["--batch-size", str(args.batch_size)])
    if args.timed_steps is not None:
        extra_args.extend(["--timed-steps", str(args.timed_steps)])
    if args.warmup_steps is not None:
        extra_args.extend(["--warmup-steps", str(args.warmup_steps)])
    if args.trials is not None:
        extra_args.extend(["--trials", str(args.trials)])

    raw_dir = Path(args.out_dir) / "raw" if args.out_dir else RAW_DIR
    proc_dir = Path(args.out_dir) / "processed" if args.out_dir else PROCESSED_DIR

    print("=== Running Experiment 5: Real AI Model Training Benchmark ===")
    worker_results = run_allocator_subprocesses(Path(__file__), allocs, extra_args=extra_args)
    all_rows = []
    for alloc in allocs:
        all_rows.extend(worker_results[alloc]["rows"])

    write_json(raw_dir / "exp5_training_raw.json", worker_results)
    write_csv(proc_dir / "exp5_training_benchmark.csv", all_rows)

    for r in all_rows:
        print(
            f"  {r['allocator']:14s} | {r['model']:11s} (BS={r['batch_size']}) | "
            f"step={r['mean_step_ms']:6.2f} +/- {r['std_step_ms']:4.2f} ms | "
            f"samples/s={r['samples_per_sec_mean']:6.1f} | "
            f"peak_res={r['peak_reserved_mb']:6.1f} MiB | cudaMallocs={r['cuda_malloc_calls_mean']:6.1f}"
        )


if __name__ == "__main__":
    main()
