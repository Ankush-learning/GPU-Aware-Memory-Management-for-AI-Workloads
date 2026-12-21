"""GPU-Aware Custom PyTorch CUDA Memory Management Framework."""

from .config import AllocatorConfig
from .integration import (
    GpuAwareMemPool,
    active_allocator_mode,
    configure_adaptive,
    empty_cache,
    find_allocator_library,
    get_naive_stats,
    get_stats,
    get_telemetry,
    record_stream,
    reset_naive_stats,
    reset_stats,
    use_gpu_aware_allocator,
    use_naive_cuda_allocator,
    validate_invariants,
)
from .stats import AllocatorStats, NaiveAllocatorStats

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AllocatorConfig",
    "AllocatorStats",
    "NaiveAllocatorStats",
    "GpuAwareMemPool",
    "use_gpu_aware_allocator",
    "use_naive_cuda_allocator",
    "active_allocator_mode",
    "configure_adaptive",
    "find_allocator_library",
    "get_stats",
    "get_telemetry",
    "reset_stats",
    "empty_cache",
    "record_stream",
    "validate_invariants",
    "get_naive_stats",
    "reset_naive_stats",
]
