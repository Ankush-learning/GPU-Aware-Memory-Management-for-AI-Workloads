"""Basic standalone usage example for the gpu_aware PyTorch memory allocator."""

import argparse
import gc
import torch
import torch.nn as nn

from gpu_aware import (
    AllocatorConfig,
    empty_cache,
    get_stats,
    record_stream,
    use_gpu_aware_allocator,
    validate_invariants,
)


def main():
    parser = argparse.ArgumentParser(description="Basic PyTorch usage with gpu_aware allocator.")
    parser.add_argument("--custom-config", action="store_true", help="Use explicit custom AllocatorConfig.")
    args = parser.parse_args()

    # Must be called before PyTorch initializes its CUDA allocator
    if args.custom_config:
        cfg = AllocatorConfig(
            alignment=512,
            min_split_bytes=1024,
            small_slab_bytes=4 * 1024 * 1024,
            large_slab_bytes=16 * 1024 * 1024,
            memory_fraction=0.85,
            enable_stream_safety=True,
        )
        use_gpu_aware_allocator(config=cfg)
        print("Activated gpu_aware with custom AllocatorConfig.")
    else:
        use_gpu_aware_allocator()
        print("Activated gpu_aware with default AllocatorConfig.")

    device = torch.device("cuda:0")
    model = nn.Sequential(
        nn.Linear(1024, 2048),
        nn.GELU(),
        nn.Linear(2048, 512),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(5):
        x = torch.randn((32, 1024), device=device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = (out ** 2).mean()
        loss.backward()
        optimizer.step()
        print(f"Step {step + 1}/5 | loss={float(loss.detach().cpu()):.5f}")

    # Demonstrate cross-stream tensor safety using gpu_aware.record_stream
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    with torch.cuda.stream(s1):
        buf = torch.ones((512, 512), device=device) * 3.0
    s2.wait_stream(s1)
    record_stream(buf, s2)
    with torch.cuda.stream(s2):
        scaled = buf * 2.0
        del buf
        total = float(scaled.sum().cpu().item())
        del scaled
    torch.cuda.synchronize()
    print(f"Cross-stream sum check: {total:.1f} (expected {6.0 * 512 * 512:.1f})")

    stats = get_stats(0)
    print("\nAllocator Statistics:")
    print(" ", stats.summary())
    print(
        f"  peak_allocated={stats.peak_allocated_mb:.2f} MiB | "
        f"peak_reserved={stats.peak_reserved_mb:.2f} MiB | "
        f"deferred_frees={stats.deferred_free_events} | "
        f"invariants_ok={validate_invariants(0)}"
    )

    del model, optimizer, out, loss, x
    gc.collect()
    empty_cache(0)
    print(f"After empty_cache(): reserved={get_stats(0).reserved_mb:.2f} MiB")


if __name__ == "__main__":
    main()
