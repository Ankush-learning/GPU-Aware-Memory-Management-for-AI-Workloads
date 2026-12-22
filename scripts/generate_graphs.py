"""Generate all 7 comparison graphs (300 DPI) from results/processed/*.csv into results/graphs/."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "results" / "processed"
GRAPHS_DIR = REPO_ROOT / "results" / "graphs"

plt.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ALLOC_ORDER = ["naive_cuda", "pytorch_native", "gpu_aware", "gpu_aware_predictive"]
ALLOC_LABELS = {
    "naive_cuda": "Baseline A: Naive CUDA",
    "pytorch_native": "Baseline B: PyTorch Native",
    "gpu_aware": "Proposed C: GPU-Aware",
    "gpu_aware_predictive": "Proposed D: GPU-Aware Predictive",
}
ALLOC_COLORS = {
    "naive_cuda": "#EF4444",
    "pytorch_native": "#2563EB",
    "gpu_aware": "#10B981",
    "gpu_aware_predictive": "#0D9488",
}

MODEL_LABELS = {
    "resnet18": "ResNet-18 (BS=32)",
    "transformer": "SmallTransformerLM (BS=16)",
    "resnet50": "ResNet-50 (BS=32)",
    "transformer_large": "Transformer-Large (BS=16)",
    "vit_b_16": "ViT-B/16 (BS=24)",
}


def _bar_offset(idx: int, count: int, width: float) -> float:
    return (idx - (count - 1) / 2.0) * width


def load_csv(filename: str) -> list[dict]:
    with open(PROCESSED_DIR / filename, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_01_allocation_latency(rows: list[dict]) -> None:
    sizes = []
    for r in rows:
        if r["size_label"] not in sizes:
            sizes.append(r["size_label"])
    x = np.arange(len(sizes))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
    for idx, alloc in enumerate(ALLOC_ORDER):
        alloc_means = [
            float(next(r["mean_alloc_us"] for r in rows if r["allocator"] == alloc and r["size_label"] == s))
            for s in sizes
        ]
        free_means = [
            float(next(r["mean_free_us"] for r in rows if r["allocator"] == alloc and r["size_label"] == s))
            for s in sizes
        ]
        offset = _bar_offset(idx, len(ALLOC_ORDER), w)
        b1 = ax1.bar(x + offset, alloc_means, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        b2 = ax2.bar(x + offset, free_means, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(b1, alloc_means):
            ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}" if v < 10 else f"{v:.0f}",
                     ha="center", va="bottom", fontsize=7.0)
        for b, v in zip(b2, free_means):
            ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}" if v < 10 else f"{v:.0f}",
                     ha="center", va="bottom", fontsize=7.0)

    for ax, title in [(ax1, "Allocation Latency (torch.empty)"), (ax2, "Deallocation Latency (del tensor)")]:
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_xlabel("Tensor Size")
        ax.set_title(title)
        ax.set_ylim(0.2, 4500)
        ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")

    ax1.set_ylabel("Mean Latency (us, log scale)")
    fig.suptitle("Exp 1: Allocation & Deallocation Latency (RTX 4050 Laptop GPU)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "01_allocation_latency.png", bbox_inches="tight")
    plt.close(fig)


def _ordered_models(rows: list[dict]) -> list[str]:
    models: list[str] = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    return models


def plot_02_training_step_time(rows: list[dict]) -> None:
    models = _ordered_models(rows)
    x = np.arange(len(models))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    max_h = 0.0
    for idx, alloc in enumerate(ALLOC_ORDER):
        means = [float(next(r["mean_step_ms"] for r in rows if r["allocator"] == alloc and r["model"] == m)) for m in models]
        stds = [float(next(r["std_step_ms"] for r in rows if r["allocator"] == alloc and r["model"] == m)) for m in models]
        max_h = max(max_h, max(m + s for m, s in zip(means, stds)))
        bars = ax.bar(
            x + _bar_offset(idx, len(ALLOC_ORDER), w), means, yerr=stds, capsize=3, width=w,
            label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc],
        )
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 8.0, f"{m:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax.set_ylabel("Mean Training Step Time (ms, CUDA Events)")
    ax.set_title("Exp 5: End-to-End PyTorch Training Step Time (AdamW)")
    ax.set_ylim(0, max_h * 1.18)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "02_training_step_time.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_peak_memory(rows: list[dict]) -> None:
    models = _ordered_models(rows)
    x = np.arange(len(ALLOC_ORDER))
    w = 0.25

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 5.0), sharey=True)
    if len(models) == 1:
        axes = [axes]
    max_v = 0.0
    short_alloc_labels = ["Naive\nCUDA", "PyTorch\nNative", "GPU-\nAware", "GPU-Aware\nPredictive"]
    for ax, model in zip(axes, models):
        sub = [next(r for r in rows if r["allocator"] == a and r["model"] == model) for a in ALLOC_ORDER]
        alloc_mb = [float(r["peak_allocated_mb"]) for r in sub]
        res_mb = [float(r["peak_reserved_mb"]) for r in sub]
        phys_mb = [float(r["physical_vram_peak_used_mb"]) for r in sub]
        max_v = max(max_v, max(phys_mb + res_mb))

        b1 = ax.bar(x - w, alloc_mb, width=w, label="Peak Allocated (MiB)", color="#3B82F6")
        b2 = ax.bar(x, res_mb, width=w, label="Peak Reserved (MiB)", color="#10B981")
        b3 = ax.bar(x + w, phys_mb, width=w, label="Physical VRAM Peak Used (MiB)", color="#8B5CF6")
        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)

        ax.set_xticks(x)
        ax.set_xticklabels(short_alloc_labels, fontsize=8.2)
        ax.set_title(MODEL_LABELS.get(model, model))
        ax.legend(frameon=True, facecolor="white", fontsize=7.8, loc="upper left")

    axes[0].set_ylabel("GPU Memory (MiB)")
    for ax in axes:
        ax.set_ylim(0, max_v * 1.22)
    fig.suptitle("Exp 5: Peak Allocated, Reserved & Physical VRAM During Training", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "03_peak_memory_consumption.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_internal_fragmentation(rows: list[dict]) -> None:
    patterns = []
    for r in rows:
        if r["pattern"] not in patterns:
            patterns.append(r["pattern"])
    nice_pat = {
        "repeated_small": "Repeated\nSmall",
        "mixed_small_large": "Mixed\nSmall/Large",
        "random_sizes": "Random\nSizes",
        "alternating_alloc_free": "Alternating\nFree",
        "long_running_sequence": "Long-Running\nSequence",
    }
    x = np.arange(len(patterns))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    max_v = 0.0
    for idx, alloc in enumerate(ALLOC_ORDER):
        vals = [float(next(r["internal_frag_pct"] for r in rows if r["allocator"] == alloc and r["pattern"] == p)) for p in patterns]
        max_v = max(max_v, max(vals))
        bars = ax.bar(x + _bar_offset(idx, len(ALLOC_ORDER), w), vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([nice_pat[p] for p in patterns])
    ax.set_ylabel("Internal Fragmentation (%)")
    ax.set_title("Exp 2: Internal Fragmentation Across Allocation Patterns (512 B Alignment vs. PyTorch Bins)")
    ax.set_ylim(0, max(1.0, max_v * 1.22))
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "04_internal_fragmentation.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_external_fragmentation(rows: list[dict]) -> None:
    patterns = []
    for r in rows:
        if r["pattern"] not in patterns:
            patterns.append(r["pattern"])
    nice_pat = {
        "repeated_small": "Repeated\nSmall",
        "mixed_small_large": "Mixed\nSmall/Large",
        "random_sizes": "Random\nSizes",
        "alternating_alloc_free": "Alternating\nFree",
        "long_running_sequence": "Long-Running\nSequence",
    }
    pooled = ["pytorch_native", "gpu_aware", "gpu_aware_predictive"]
    x = np.arange(len(patterns))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for idx, alloc in enumerate(pooled):
        ext_vals = [float(next(r["external_frag_pct"] for r in rows if r["allocator"] == alloc and r["pattern"] == p)) for p in patterns]
        res_vals = [float(next(r["reserved_mb"] for r in rows if r["allocator"] == alloc and r["pattern"] == p)) for p in patterns]
        offset = _bar_offset(idx, len(pooled), w)
        b1 = ax1.bar(x + offset, ext_vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        b2 = ax2.bar(x + offset, res_vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(b1, ext_vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
        for b, v in zip(b2, res_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 4.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([nice_pat[p] for p in patterns])
    ax1.set_ylabel("External Fragmentation (%)  [1 - LargestFree / TotalFree]")
    ax1.set_title("External Fragmentation (Pooled Allocators)")
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([nice_pat[p] for p in patterns])
    ax2.set_ylabel("Allocator Reserved Pool Memory (MiB)")
    ax2.set_title("Pool Reserved Footprint Under Fragmentation")
    ax2.set_ylim(0, 380)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle("Exp 2: External Fragmentation & Reserved Pool Footprint", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "05_external_fragmentation.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_cuda_allocation_frequency(reuse_rows: list[dict], train_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

    workloads = ["64 KiB", "1 MiB", "4 MiB", "16 MiB", "mixed_cycle"]
    x1 = np.arange(len(workloads))
    w = 0.20
    for idx, alloc in enumerate(ALLOC_ORDER):
        vals = [float(next(r["cuda_malloc_calls_mean"] for r in reuse_rows if r["allocator"] == alloc and r["workload"] == wl)) for wl in workloads]
        bars = ax1.bar(x1 + _bar_offset(idx, len(ALLOC_ORDER), w), vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_yscale("log")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["64 KiB", "1 MiB", "4 MiB", "16 MiB", "Mixed\nCycle"])
    ax1.set_ylabel("Underlying cudaMalloc Calls (log scale)")
    ax1.set_title("Exp 3: Reuse Benchmark (100 Steps)")
    ax1.set_ylim(0.5, 600)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper right")

    models = _ordered_models(train_rows)
    x2 = np.arange(len(models))
    for idx, alloc in enumerate(ALLOC_ORDER):
        vals = [float(next(r["cuda_malloc_calls_mean"] for r in train_rows if r["allocator"] == alloc and r["model"] == m)) for m in models]
        bars = ax2.bar(x2 + _bar_offset(idx, len(ALLOC_ORDER), w), vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}" if v < 100 else f"{v:.0f}",
                     ha="center", va="bottom", fontsize=7.2)
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([MODEL_LABELS.get(m, m) for m in models], fontsize=8.8)
    ax2.set_ylabel("Underlying cudaMalloc Calls (log scale)")
    ax2.set_title("Exp 5: Training Benchmark")
    ax2.set_ylim(5, 18000)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle("CUDA Driver Allocation Frequency: Naive vs. PyTorch Native vs. GPU-Aware vs. Predictive", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "06_cuda_allocation_frequency.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_throughput(conc_rows: list[dict], train_rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

    streams = [1, 2, 4]
    x1 = np.arange(len(streams))
    w = 0.20
    max_ops = 0.0
    for idx, alloc in enumerate(ALLOC_ORDER):
        vals = [float(next(r["throughput_ops_s"] for r in conc_rows if r["allocator"] == alloc and int(r["num_streams"]) == s)) for s in streams]
        max_ops = max(max_ops, max(vals))
        bars = ax1.bar(x1 + _bar_offset(idx, len(ALLOC_ORDER), w), vals, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 130, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{s} Stream{'s' if s > 1 else ''}" for s in streams])
    ax1.set_ylabel("Throughput (Tensor Ops / sec)")
    ax1.set_title("Exp 4: Concurrent Multi-Stream Throughput")
    ax1.set_ylim(0, max_ops * 1.18)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.0)

    models = _ordered_models(train_rows)
    x2 = np.arange(len(models))
    max_sps = 0.0
    for idx, alloc in enumerate(ALLOC_ORDER):
        vals = [float(next(r["samples_per_sec_mean"] for r in train_rows if r["allocator"] == alloc and r["model"] == m)) for m in models]
        stds = [float(next(r["samples_per_sec_std"] for r in train_rows if r["allocator"] == alloc and r["model"] == m)) for m in models]
        max_sps = max(max_sps, max(vals))
        bars = ax2.bar(x2 + _bar_offset(idx, len(ALLOC_ORDER), w), vals, yerr=stds, capsize=3, width=w, label=ALLOC_LABELS[alloc], color=ALLOC_COLORS[alloc])
        for b, v, s in zip(bars, vals, stds):
            ax2.text(b.get_x() + b.get_width() / 2, v + s + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([MODEL_LABELS.get(m, m) for m in models], fontsize=8.8)
    ax2.set_ylabel("Training Throughput (Samples / sec)")
    ax2.set_title("Exp 5: Real AI Training Throughput")
    ax2.set_ylim(0, max_sps * 1.18)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle("Throughput Comparison: Concurrent Streams & AI Training", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "07_throughput_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = load_csv("exp1_allocation_overhead.csv")
    exp2 = load_csv("exp2_fragmentation.csv")
    exp3 = load_csv("exp3_memory_reuse.csv")
    exp4 = load_csv("exp4_concurrent_workloads.csv")
    exp5 = load_csv("exp5_training_benchmark.csv")

    plot_01_allocation_latency(exp1)
    plot_02_training_step_time(exp5)
    plot_03_peak_memory(exp5)
    plot_04_internal_fragmentation(exp2)
    plot_05_external_fragmentation(exp2)
    plot_06_cuda_allocation_frequency(exp3, exp5)
    plot_07_throughput(exp4, exp5)

    print("Generated all 7 graphs in:", GRAPHS_DIR)


if __name__ == "__main__":
    main()
