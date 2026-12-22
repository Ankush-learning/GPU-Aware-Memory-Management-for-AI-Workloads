"""PyTorch CUDAPluggableAllocator and MemPool integration for gpu_aware."""

import ctypes
import gc
import json
import os
import sys
from pathlib import Path
from typing import Optional

import torch

from .config import AllocatorConfig, GpuAwareConfigC
from .stats import AllocatorStats, GpuAwareStatsC, NaiveAllocatorStats

_LIB_HANDLE: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_ACTIVE_ALLOCATOR = None
_ACTIVE_MODE: str = "pytorch_native"


class GpuAwarePredictorWeightsC(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int32),
        ("bias", ctypes.c_double),
        ("w_alloc_mb", ctypes.c_double),
        ("w_delta_alloc_mb", ctypes.c_double),
        ("w_alloc_rate_kops", ctypes.c_double),
        ("w_mean_req_mb", ctypes.c_double),
        ("w_free_ratio", ctypes.c_double),
        ("reclaim_threshold_mb", ctypes.c_double),
        ("min_free_ratio_to_reclaim", ctypes.c_double),
        ("sample_interval_ops", ctypes.c_uint32),
        ("model_version", ctypes.c_uint32),
    ]


def _shared_lib_filename() -> str:
    if sys.platform == "win32":
        return "gpu_aware_allocator.dll"
    if sys.platform == "darwin":
        return "libgpu_aware_allocator.dylib"
    return "libgpu_aware_allocator.so"


def find_allocator_library(explicit_path: Optional[str] = None) -> Path:
    """Locate compiled gpu_aware_allocator shared library."""
    lib_name = _shared_lib_filename()
    candidates = []

    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("GPU_AWARE_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))

    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "_lib" / lib_name)
    candidates.append(pkg_dir / lib_name)

    # Repo layout fallback: <repo>/python/gpu_aware/integration.py -> <repo>/build/
    repo_root = pkg_dir.parent.parent
    candidates.append(repo_root / "build" / lib_name)
    candidates.append(repo_root / "build" / "Release" / lib_name)
    candidates.append(Path.cwd() / "build" / lib_name)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find {lib_name}. Searched:\n  - {searched}\n"
        "Build the C++ allocator first with CMake (see README.md)."
    )


def find_pytorch_cudart() -> Optional[str]:
    """Locate PyTorch's bundled CUDA Runtime shared library."""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if sys.platform == "win32":
        hits = sorted(torch_lib.glob("cudart64_*.dll"))
    else:
        hits = sorted(torch_lib.glob("libcudart.so*"))
    return str(hits[0]) if hits else None


def _load_library(explicit_path: Optional[str] = None) -> tuple[ctypes.CDLL, Path]:
    global _LIB_HANDLE, _LIB_PATH
    if _LIB_HANDLE is not None and _LIB_PATH is not None:
        return _LIB_HANDLE, _LIB_PATH

    lib_path = find_allocator_library(explicit_path)
    lib = ctypes.CDLL(str(lib_path))

    lib.gpu_aware_init.argtypes = [ctypes.c_char_p]
    lib.gpu_aware_init.restype = ctypes.c_int

    lib.gpu_aware_configure.argtypes = [ctypes.POINTER(GpuAwareConfigC)]
    lib.gpu_aware_configure.restype = ctypes.c_int

    lib.gpu_aware_record_stream.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.gpu_aware_record_stream.restype = None

    lib.gpu_aware_empty_cache.argtypes = [ctypes.c_int]
    lib.gpu_aware_empty_cache.restype = None

    lib.gpu_aware_get_stats.argtypes = [ctypes.c_int, ctypes.POINTER(GpuAwareStatsC)]
    lib.gpu_aware_get_stats.restype = ctypes.c_int

    lib.gpu_aware_reset_stats.argtypes = [ctypes.c_int]
    lib.gpu_aware_reset_stats.restype = None

    lib.gpu_aware_validate_invariants.argtypes = [ctypes.c_int]
    lib.gpu_aware_validate_invariants.restype = ctypes.c_int

    lib.gpu_aware_shutdown.argtypes = []
    lib.gpu_aware_shutdown.restype = None

    lib.gpu_aware_last_error.argtypes = []
    lib.gpu_aware_last_error.restype = ctypes.c_char_p

    lib.gpu_aware_naive_get_counts.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpu_aware_naive_get_counts.restype = None

    lib.gpu_aware_naive_get_mem_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpu_aware_naive_get_mem_stats.restype = None

    lib.gpu_aware_naive_reset_counts.argtypes = []
    lib.gpu_aware_naive_reset_counts.restype = None

    lib.gpu_aware_set_predictor_weights.argtypes = [ctypes.POINTER(GpuAwarePredictorWeightsC)]
    lib.gpu_aware_set_predictor_weights.restype = ctypes.c_int

    lib.gpu_aware_enable_trace.argtypes = [ctypes.c_int]
    lib.gpu_aware_enable_trace.restype = None

    lib.gpu_aware_get_trace_json.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.gpu_aware_get_trace_json.restype = ctypes.c_int

    lib.gpu_aware_get_blocks_json.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.gpu_aware_get_blocks_json.restype = ctypes.c_int

    lib.gpu_aware_get_predictor_stats.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gpu_aware_get_predictor_stats.restype = None

    _LIB_HANDLE = lib
    _LIB_PATH = lib_path
    return lib, lib_path


def _ensure_cuda_and_init(
    config: Optional[AllocatorConfig] = None,
    lib_path: Optional[str] = None,
) -> tuple[ctypes.CDLL, Path]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this PyTorch environment "
            "(torch.cuda.is_available() == False)."
        )

    lib, resolved_path = _load_library(lib_path)
    cudart = find_pytorch_cudart()
    rc = lib.gpu_aware_init(cudart.encode("utf-8") if cudart else None)
    if rc != 0:
        err = lib.gpu_aware_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to initialize gpu_aware CUDA runtime: {err}")

    if config is not None:
        c_cfg = config.to_ctypes()
        if lib.gpu_aware_configure(ctypes.byref(c_cfg)) != 0:
            err = lib.gpu_aware_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to configure gpu_aware allocator: {err}")

    return lib, resolved_path


def use_gpu_aware_allocator(
    config: Optional[AllocatorConfig] = None,
    lib_path: Optional[str] = None,
) -> torch.cuda.memory.CUDAPluggableAllocator:
    """
    Register the custom GPU-Aware memory allocator globally as PyTorch's active CUDA allocator.

    Must be called before PyTorch initializes its CUDA allocator (before the first CUDA tensor
    allocation). For selective post-initialization pooling, use GpuAwareMemPool instead.
    """
    global _ACTIVE_ALLOCATOR, _ACTIVE_MODE

    if torch.cuda.is_initialized():
        raise RuntimeError(
            "Cannot call use_gpu_aware_allocator() after PyTorch CUDA has already been initialized. "
            "Call use_gpu_aware_allocator() before creating any CUDA tensors, or use GpuAwareMemPool "
            "for selective post-initialization pooling."
        )

    _, resolved_path = _ensure_cuda_and_init(config=config, lib_path=lib_path)
    pluggable = torch.cuda.memory.CUDAPluggableAllocator(
        str(resolved_path),
        "gpu_aware_alloc",
        "gpu_aware_free",
    )
    torch.cuda.memory.change_current_allocator(pluggable)
    _ACTIVE_ALLOCATOR = pluggable
    _ACTIVE_MODE = "gpu_aware"
    return pluggable


def use_naive_cuda_allocator(
    lib_path: Optional[str] = None,
) -> torch.cuda.memory.CUDAPluggableAllocator:
    """Register Baseline A (direct cudaMalloc/cudaFree, no pooling) as PyTorch's CUDA allocator."""
    global _ACTIVE_ALLOCATOR, _ACTIVE_MODE

    if torch.cuda.is_initialized():
        raise RuntimeError(
            "Cannot call use_naive_cuda_allocator() after PyTorch CUDA has already been initialized."
        )

    lib, resolved_path = _ensure_cuda_and_init(config=None, lib_path=lib_path)
    lib.gpu_aware_naive_reset_counts()
    pluggable = torch.cuda.memory.CUDAPluggableAllocator(
        str(resolved_path),
        "gpu_aware_naive_alloc",
        "gpu_aware_naive_free",
    )
    torch.cuda.memory.change_current_allocator(pluggable)
    _ACTIVE_ALLOCATOR = pluggable
    _ACTIVE_MODE = "naive_cuda"
    return pluggable


class GpuAwareMemPool:
    """
    Selective GPU-Aware memory pool integration via torch.cuda.memory.MemPool.

    Unlike change_current_allocator(), MemPool can be created and activated inside
    a `with GpuAwareMemPool():` block even after PyTorch's default CUDA allocator is
    already initialized.

    PyTorch 2.6.0 Limitation:
        Because torch.cuda.MemPool layers PyTorch's CUDACachingAllocator block caching
        above raw_alloc/raw_delete (and in PyTorch 2.6.0+cu124 CUDAPluggableAllocator::raw_delete
        aborts inside ~MemPool when releasing multi-segment private pools), use
        use_gpu_aware_allocator() for full multi-layer training workloads and reserve
        GpuAwareMemPool for lightweight single-segment selective scopes.
    """

    def __init__(
        self,
        config: Optional[AllocatorConfig] = None,
        device: Optional[int] = None,
        lib_path: Optional[str] = None,
    ):
        if not hasattr(torch.cuda.memory, "MemPool") or not hasattr(torch.cuda.memory, "use_mem_pool"):
            raise RuntimeError("This PyTorch version does not support torch.cuda.memory.MemPool.")

        self.device = torch.cuda.current_device() if device is None else int(device)
        _, resolved_path = _ensure_cuda_and_init(config=config, lib_path=lib_path)
        self._pluggable = torch.cuda.memory.CUDAPluggableAllocator(
            str(resolved_path),
            "gpu_aware_alloc",
            "gpu_aware_free",
        )
        self.pool = torch.cuda.memory.MemPool(allocator=self._pluggable.allocator())
        self._ctx = None

    def __enter__(self) -> "GpuAwareMemPool":
        if self.pool is None:
            raise RuntimeError("GpuAwareMemPool has already been closed.")
        self._ctx = torch.cuda.memory.use_mem_pool(self.pool, device=self.device)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(exc_type, exc_val, exc_tb)
            self._ctx = None

    def close(self) -> None:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        if _LIB_HANDLE is not None:
            _LIB_HANDLE.gpu_aware_empty_cache(self.device)
        self.pool = None
        self._pluggable = None
        gc.collect()


def active_allocator_mode() -> str:
    return _ACTIVE_MODE


def get_stats(device: int = 0) -> AllocatorStats:
    lib, _ = _load_library()
    c_stats = GpuAwareStatsC()
    rc = lib.gpu_aware_get_stats(int(device), ctypes.byref(c_stats))
    if rc != 0:
        raise RuntimeError(f"gpu_aware_get_stats failed for device {device}")
    return AllocatorStats.from_ctypes(c_stats)


def reset_stats(device: int = 0) -> None:
    lib, _ = _load_library()
    lib.gpu_aware_reset_stats(int(device))


def empty_cache(device: int = 0) -> None:
    lib, _ = _load_library()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize(int(device) if device >= 0 else None)
    lib.gpu_aware_empty_cache(int(device))


def record_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """
    Explicitly record that a CUDA tensor is used by `stream` so premature reuse
    is prevented until `stream` completes.

    Note: PyTorch's Python CUDAPluggableAllocator constructor does not expose
    set_record_stream_fn, so callers sharing tensors across streams without
    synchronization should call gpu_aware.record_stream(tensor, stream).
    """
    if not tensor.is_cuda:
        raise ValueError("record_stream requires a CUDA tensor")
    lib, _ = _load_library()
    ptr = tensor.untyped_storage().data_ptr()
    if ptr == 0:
        return
    stream_ptr = int(stream.cuda_stream) if hasattr(stream, "cuda_stream") else int(stream)
    lib.gpu_aware_record_stream(ctypes.c_void_p(ptr), int(tensor.device.index), ctypes.c_void_p(stream_ptr))


def validate_invariants(device: int = 0) -> bool:
    lib, _ = _load_library()
    ok = lib.gpu_aware_validate_invariants(int(device))
    return ok == 1


def get_naive_stats() -> NaiveAllocatorStats:
    lib, _ = _load_library()
    allocs = ctypes.c_uint64()
    frees = ctypes.c_uint64()
    bytes_allocd = ctypes.c_uint64()
    ooms = ctypes.c_uint64()
    live_b = ctypes.c_uint64()
    peak_b = ctypes.c_uint64()
    lib.gpu_aware_naive_get_counts(
        ctypes.byref(allocs),
        ctypes.byref(frees),
        ctypes.byref(bytes_allocd),
        ctypes.byref(ooms),
    )
    lib.gpu_aware_naive_get_mem_stats(
        ctypes.byref(live_b),
        ctypes.byref(peak_b),
    )
    return NaiveAllocatorStats(
        allocs=int(allocs.value),
        frees=int(frees.value),
        bytes_allocated=int(bytes_allocd.value),
        oom_errors=int(ooms.value),
        live_bytes=int(live_b.value),
        peak_bytes=int(peak_b.value),
    )


def reset_naive_stats() -> None:
    lib, _ = _load_library()
    lib.gpu_aware_naive_reset_counts()


def enable_trace(enabled: bool = True) -> None:
    """Enable or disable lightweight C++ allocation trace recording."""
    lib, _ = _load_library()
    lib.gpu_aware_enable_trace(1 if enabled else 0)


def get_trace(device: int = 0) -> dict:
    """Return recorded C++ allocation trace and predictor counters."""
    lib, _ = _load_library()
    needed = lib.gpu_aware_get_trace_json(int(device), None, 0)
    if needed <= 1:
        return {"device_id": device, "samples": []}
    buf = ctypes.create_string_buffer(needed + 64)
    lib.gpu_aware_get_trace_json(int(device), buf, len(buf))
    raw = buf.value.decode("utf-8", errors="replace")
    return json.loads(raw) if raw else {"device_id": device, "samples": []}


def set_predictor_weights(weights: dict) -> None:
    """Load trained predictive-reclamation weights into the C++ allocator."""
    lib, _ = _load_library()
    c_w = GpuAwarePredictorWeightsC(
        enabled=1 if weights.get("enabled", True) else 0,
        bias=float(weights.get("bias", 0.0)),
        w_alloc_mb=float(weights.get("w_alloc_mb", 1.0)),
        w_delta_alloc_mb=float(weights.get("w_delta_alloc_mb", 0.5)),
        w_alloc_rate_kops=float(weights.get("w_alloc_rate_kops", 0.0)),
        w_mean_req_mb=float(weights.get("w_mean_req_mb", 0.0)),
        w_free_ratio=float(weights.get("w_free_ratio", 0.0)),
        reclaim_threshold_mb=float(weights.get("reclaim_threshold_mb", 256.0)),
        min_free_ratio_to_reclaim=float(weights.get("min_free_ratio_to_reclaim", 0.25)),
        sample_interval_ops=int(weights.get("sample_interval_ops", 1)),
        model_version=int(weights.get("model_version", 1)),
    )
    if lib.gpu_aware_set_predictor_weights(ctypes.byref(c_w)) != 0:
        raise RuntimeError("Failed to set predictor weights")


def get_predictor_stats(device: int = 0) -> dict:
    """Return online prediction and preemptive reclamation counters."""
    lib, _ = _load_library()
    preds = ctypes.c_uint64()
    reclaims = ctypes.c_uint64()
    reclaimed_b = ctypes.c_uint64()
    last_mb = ctypes.c_double()
    lib.gpu_aware_get_predictor_stats(
        int(device),
        ctypes.byref(preds),
        ctypes.byref(reclaims),
        ctypes.byref(reclaimed_b),
        ctypes.byref(last_mb),
    )
    return {
        "predictions_made": int(preds.value),
        "preemptive_reclaims": int(reclaims.value),
        "bytes_reclaimed": int(reclaimed_b.value),
        "reclaimed_mb": round(int(reclaimed_b.value) / (1024 ** 2), 3),
        "last_predicted_mb": round(float(last_mb.value), 3),
    }


def get_blocks(device: int = 0) -> dict:
    """Return real-time C++ segments, physical memory blocks, fragmentation, and predictor stats."""
    lib, _ = _load_library()
    needed = lib.gpu_aware_get_blocks_json(int(device), None, 0)
    if needed <= 1:
        return {"device_id": device, "segments": [], "blocks": []}
    buf = ctypes.create_string_buffer(needed + 64)
    lib.gpu_aware_get_blocks_json(int(device), buf, len(buf))
    raw = buf.value.decode("utf-8", errors="replace")
    return json.loads(raw) if raw else {"device_id": device, "segments": [], "blocks": []}
