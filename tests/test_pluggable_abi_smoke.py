"""
Milestone 1 PyTorch CUDAPluggableAllocator C-ABI Smoke Test.

Verifies that our compiled 64-bit C++ shared library (build/gpu_aware_abi_smoke.dll)
can be loaded by PyTorch, registered via torch.cuda.memory.CUDAPluggableAllocator,
and execute real GPU tensor allocations, matmul/ReLU compute, and deallocations
against the bundled CUDA Runtime (cudart64_12.dll).
"""

import ctypes
import os
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DLL_NAME = "gpu_aware_abi_smoke.dll" if sys.platform == "win32" else "libgpu_aware_abi_smoke.so"
DLL_PATH = BUILD_DIR / DLL_NAME


class TestPluggableAbiSmoke(unittest.TestCase):
    def test_pytorch_pluggable_allocator_c_abi(self):
        self.assertTrue(torch.cuda.is_available(), "CUDA must be available for ABI smoke test")
        self.assertTrue(DLL_PATH.exists(), f"Built smoke library not found at {DLL_PATH}")

        # Locate PyTorch's bundled cudart so C++ binds directly to the same CUDA runtime
        torch_lib_dir = Path(torch.__file__).resolve().parent / "lib"
        cudart_candidates = list(torch_lib_dir.glob("cudart64_*.dll")) if sys.platform == "win32" else list(torch_lib_dir.glob("libcudart.so*"))
        cudart_path = str(cudart_candidates[0]) if cudart_candidates else ""

        lib = ctypes.CDLL(str(DLL_PATH))
        lib.gpu_aware_smoke_init.argtypes = [ctypes.c_char_p]
        lib.gpu_aware_smoke_init.restype = ctypes.c_int
        lib.gpu_aware_smoke_loaded_lib.argtypes = []
        lib.gpu_aware_smoke_loaded_lib.restype = ctypes.c_char_p
        lib.gpu_aware_smoke_last_error.argtypes = []
        lib.gpu_aware_smoke_last_error.restype = ctypes.c_char_p
        lib.gpu_aware_smoke_get_counts.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.gpu_aware_smoke_get_counts.restype = None

        rc = lib.gpu_aware_smoke_init(cudart_path.encode("utf-8") if cudart_path else None)
        err_msg = lib.gpu_aware_smoke_last_error().decode("utf-8", errors="replace")
        self.assertEqual(rc, 0, f"gpu_aware_smoke_init failed: {err_msg}")
        loaded_cudart = lib.gpu_aware_smoke_loaded_lib().decode("utf-8", errors="replace")
        self.assertTrue(len(loaded_cudart) > 0, "Expected bound cudart library path")

        # Register via PyTorch's official CUDAPluggableAllocator BEFORE first CUDA allocation
        pluggable = torch.cuda.memory.CUDAPluggableAllocator(
            str(DLL_PATH),
            "gpu_aware_smoke_alloc",
            "gpu_aware_smoke_free",
        )
        torch.cuda.memory.change_current_allocator(pluggable)

        torch.manual_seed(1234)
        a_cpu = torch.randn((256, 256), dtype=torch.float32)
        b_cpu = torch.randn((256, 256), dtype=torch.float32)
        expected = torch.relu(a_cpu @ b_cpu)

        a_gpu = a_cpu.to("cuda")
        b_gpu = b_cpu.to("cuda")
        c_gpu = torch.relu(a_gpu @ b_gpu)
        actual = c_gpu.cpu()

        max_diff = float((actual - expected).abs().max().item())
        self.assertLess(max_diff, 1e-3, f"GPU matmul+ReLU mismatch vs CPU: {max_diff}")

        del a_gpu, b_gpu, c_gpu
        torch.cuda.synchronize()

        allocs = ctypes.c_uint64()
        frees = ctypes.c_uint64()
        bytes_allocd = ctypes.c_uint64()
        cuda_errors = ctypes.c_uint64()
        lib.gpu_aware_smoke_get_counts(
            ctypes.byref(allocs),
            ctypes.byref(frees),
            ctypes.byref(bytes_allocd),
            ctypes.byref(cuda_errors),
        )

        print(
            f"\n[ABI Smoke] cudart={loaded_cudart} | allocs={allocs.value} | "
            f"frees={frees.value} | bytes={bytes_allocd.value} | errors={cuda_errors.value} | "
            f"max_diff={max_diff:.2e}"
        )

        self.assertGreater(allocs.value, 0, "Expected >= 1 allocation routed through custom DLL")
        self.assertGreater(frees.value, 0, "Expected >= 1 deallocation routed through custom DLL")
        self.assertGreater(bytes_allocd.value, 0, "Expected > 0 bytes allocated")
        self.assertEqual(cuda_errors.value, 0, "Expected zero CUDA runtime errors")


if __name__ == "__main__":
    unittest.main()
