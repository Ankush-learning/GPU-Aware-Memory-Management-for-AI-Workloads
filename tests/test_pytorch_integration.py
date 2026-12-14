"""
Milestone 4: End-to-End PyTorch Integration Tests for gpu_aware.

Tests:
  1. Tensor allocation, GPU compute parity vs CPU, and pool cache-hit stats.
  2. Mixed-size fragmentation metrics & empty_cache() reclamation.
  3. Multi-stream PyTorch execution with gpu_aware.record_stream().
  4. Real ResNet-18 training steps (forward, CrossEntropyLoss, backward, AdamW step).
  5. Real SmallTransformerLM training steps (forward, causal mask, backward, AdamW step).
  6. Error guard when calling use_gpu_aware_allocator() after CUDA initialization.
  7. Selective GpuAwareMemPool usage AFTER PyTorch default CUDA allocator initialization.
  8. Baseline A (use_naive_cuda_allocator()) correctness & allocation counting.
"""

import gc
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import torch
import torch.nn as nn

import gpu_aware
from models.resnet import build_resnet, make_synthetic_vision_batch
from models.transformer import build_transformer, make_synthetic_sequence_batch


def run_isolated_python(code: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    extra = f"{PYTHON_DIR}{os.pathsep}{REPO_ROOT}"
    env["PYTHONPATH"] = f"{extra}{os.pathsep}{existing_pp}" if existing_pp else extra
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


class TestPyTorchIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")
        if not torch.cuda.is_initialized():
            cls.allocator = gpu_aware.use_gpu_aware_allocator(
                gpu_aware.AllocatorConfig(alignment=512, min_split_bytes=512, enable_stream_safety=True)
            )
        else:
            raise RuntimeError("CUDA initialized unexpectedly before TestPyTorchIntegration.setUpClass")

    def test_01_tensor_alloc_compute_and_cpu_parity(self):
        gpu_aware.reset_stats(0)
        torch.manual_seed(77)

        for dim in [128, 512, 1024]:
            a_cpu = torch.randn((dim, dim), dtype=torch.float32)
            b_cpu = torch.randn((dim, dim), dtype=torch.float32)
            expected = torch.relu(a_cpu @ b_cpu)

            a_gpu = a_cpu.to("cuda")
            b_gpu = b_cpu.to("cuda")
            c_gpu = torch.relu(a_gpu @ b_gpu)
            actual = c_gpu.cpu()

            max_diff = float((actual - expected).abs().max().item())
            self.assertLess(max_diff, 5e-3, f"CPU/GPU mismatch at dim={dim}: {max_diff}")
            del a_gpu, b_gpu, c_gpu

        torch.cuda.synchronize()
        gc.collect()
        stats = gpu_aware.get_stats(0)
        self.assertEqual(gpu_aware.active_allocator_mode(), "gpu_aware")
        self.assertGreater(stats.total_alloc_requests, 0)
        self.assertGreater(stats.cache_hits, 0)
        self.assertLess(stats.cuda_malloc_calls, stats.total_alloc_requests)
        self.assertEqual(stats.cuda_errors, 0)
        self.assertEqual(stats.double_free_errors, 0)
        self.assertEqual(stats.invalid_free_errors, 0)
        self.assertGreater(stats.physical_vram_total_bytes, 0)
        self.assertTrue(gpu_aware.validate_invariants(0))
        print(f"\n[Integration Tensor Parity] {stats.summary()}")

    def test_02_fragmentation_tracking_and_empty_cache(self):
        # Allocate several mixed-size tensors and free alternating ones to induce fragmentation
        tensors = []
        for kb in [64, 512, 128, 1024, 64, 512]:
            tensors.append(torch.empty((kb * 256,), dtype=torch.float32, device="cuda"))

        # Drop indices 0, 2, 4 (non-adjacent)
        for idx in [4, 2, 0]:
            del tensors[idx]
        gc.collect()
        torch.cuda.synchronize()

        mid_stats = gpu_aware.get_stats(0)
        self.assertGreater(mid_stats.free_bytes, 0)
        self.assertGreaterEqual(mid_stats.external_fragmentation_ratio, 0.0)
        self.assertLessEqual(mid_stats.external_fragmentation_ratio, 1.0)
        self.assertTrue(gpu_aware.validate_invariants(0))

        tensors.clear()
        gc.collect()
        gpu_aware.empty_cache(0)
        end_stats = gpu_aware.get_stats(0)
        self.assertLessEqual(end_stats.reserved_bytes, mid_stats.reserved_bytes)
        if end_stats.allocated_block_count == 0:
            self.assertEqual(end_stats.free_bytes, 0)
            self.assertEqual(end_stats.reserved_bytes, 0)
        else:
            # PyTorch's cuBLAS handle can retain persistent workspace allocations inside a slab;
            # verify no completely-idle segments remain unreclaimed.
            self.assertLessEqual(end_stats.segment_count, end_stats.allocated_block_count)
        self.assertTrue(gpu_aware.validate_invariants(0))

    def test_03_multistream_pytorch_record_stream(self):
        gpu_aware.reset_stats(0)
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()

        with torch.cuda.stream(s1):
            x = torch.ones((1024, 1024), dtype=torch.float32, device="cuda") * 2.0
            y = x + 3.0

        s2.wait_stream(s1)
        gpu_aware.record_stream(y, s2)
        del x

        with torch.cuda.stream(s2):
            z = y * 4.0
            # Delete producer tensor while consumer stream s2 is still reading it
            del y
            res = z.sum()

        torch.cuda.synchronize()
        val = float(res.cpu().item())
        self.assertAlmostEqual(val, 20.0 * 1024 * 1024, places=0)
        del z, res
        gc.collect()

        stats = gpu_aware.get_stats(0)
        self.assertGreaterEqual(stats.deferred_free_events, 1)
        self.assertEqual(stats.cuda_errors, 0)
        self.assertTrue(gpu_aware.validate_invariants(0))
        print(
            f"\n[Integration MultiStream] deferred={stats.deferred_free_events} "
            f"completed={stats.completed_free_events} cross_syncs={stats.cross_stream_syncs}"
        )

    def test_04_resnet18_real_training(self):
        gpu_aware.reset_stats(0)
        model = build_resnet("resnet18", num_classes=10, device="cuda")
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        initial_weight = model.conv1.weight.detach().clone()
        losses = []
        for step in range(5):
            images, targets = make_synthetic_vision_batch(
                batch_size=8, image_size=128, num_classes=10, seed=100 + step, device="cuda"
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        torch.cuda.synchronize()
        weight_delta = float((model.conv1.weight.detach() - initial_weight).abs().max().item())
        self.assertGreater(weight_delta, 0.0, "ResNet-18 weights did not update")
        self.assertTrue(all(math.isfinite(l) for l in losses), f"Non-finite ResNet losses: {losses}")

        stats = gpu_aware.get_stats(0)
        self.assertGreater(stats.cache_hits, 0)
        self.assertEqual(stats.double_free_errors, 0)
        self.assertEqual(stats.invalid_free_errors, 0)
        self.assertEqual(stats.oom_events, 0)
        self.assertEqual(stats.cuda_errors, 0)
        self.assertTrue(gpu_aware.validate_invariants(0))
        print(f"\n[Integration ResNet-18] losses={[round(l, 4) for l in losses]} | {stats.summary()}")

        del model, optimizer, criterion, initial_weight
        gc.collect()
        gpu_aware.empty_cache(0)

    def test_05_transformer_real_training(self):
        gpu_aware.reset_stats(0)
        model = build_transformer(
            vocab_size=2048, d_model=128, nhead=4, num_layers=2, dim_feedforward=512, max_seq_len=128, device="cuda"
        )
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        initial_emb = model.token_emb.weight.detach().clone()
        losses = []
        for step in range(5):
            tokens, targets = make_synthetic_sequence_batch(
                batch_size=8, seq_len=64, vocab_size=2048, seed=200 + step, device="cuda"
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        torch.cuda.synchronize()
        emb_delta = float((model.token_emb.weight.detach() - initial_emb).abs().max().item())
        self.assertGreater(emb_delta, 0.0, "Transformer weights did not update")
        self.assertTrue(all(math.isfinite(l) for l in losses), f"Non-finite Transformer losses: {losses}")

        stats = gpu_aware.get_stats(0)
        self.assertGreater(stats.cache_hits, 0)
        self.assertEqual(stats.double_free_errors, 0)
        self.assertEqual(stats.invalid_free_errors, 0)
        self.assertEqual(stats.oom_events, 0)
        self.assertEqual(stats.cuda_errors, 0)
        self.assertTrue(gpu_aware.validate_invariants(0))
        print(f"\n[Integration Transformer] losses={[round(l, 4) for l in losses]} | {stats.summary()}")

        del model, optimizer, criterion, initial_emb
        gc.collect()
        gpu_aware.empty_cache(0)

    def test_06_error_when_called_after_cuda_init(self):
        proc = run_isolated_python(
            """
import torch, gpu_aware
_ = torch.zeros(16, device='cuda')
try:
    gpu_aware.use_gpu_aware_allocator()
except RuntimeError as e:
    assert 'GpuAwareMemPool' in str(e), str(e)
    print('CAUGHT_EXPECTED:', e)
else:
    raise AssertionError('Expected RuntimeError after CUDA initialization')
"""
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("CAUGHT_EXPECTED:", proc.stdout)

    def test_07_selective_mempool_after_cuda_init(self):
        proc = run_isolated_python(
            """
import gc, torch, gpu_aware
# 1. Initialize default PyTorch allocator first
base_t = torch.ones((128, 128), device='cuda')

# 2. Route selective allocations to GpuAwareMemPool AFTER CUDA init
pool = gpu_aware.GpuAwareMemPool(gpu_aware.AllocatorConfig(small_slab_bytes=2*1024*1024))
with pool:
    a = torch.randn((256, 256), device='cuda', requires_grad=True)
    b = (a * a).sum()
    b.backward()
    grad_norm = float(a.grad.norm().cpu().item())
    assert grad_norm > 0.0

st = gpu_aware.get_stats(0)
assert st.cuda_malloc_calls > 0, st
assert st.cuda_errors == 0, st
assert gpu_aware.validate_invariants(0)
del a, b, base_t
gc.collect()
pool.close()
print('MEMPOOL_OK:', st.summary())
"""
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("MEMPOOL_OK:", proc.stdout)

    def test_08_baseline_a_naive_cuda_allocator(self):
        proc = run_isolated_python(
            """
import torch, gpu_aware
gpu_aware.use_naive_cuda_allocator()
a = torch.ones((256, 256), device='cuda')
b = a * 2.5
val = float(b.sum().cpu().item())
assert abs(val - 2.5 * 256 * 256) < 1e-2, val
del a, b
torch.cuda.synchronize()
ns = gpu_aware.get_naive_stats()
assert ns.allocs > 0 and ns.frees > 0 and ns.oom_errors == 0, ns
print('NAIVE_OK:', ns.to_dict())
"""
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("NAIVE_OK:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
