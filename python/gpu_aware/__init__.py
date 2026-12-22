"""GPU-Aware Custom PyTorch CUDA Memory Management Framework."""

from .adaptive_predictor import AdaptivePredictorMonitor, OnlineRidgePredictor
from .config import AllocatorConfig
from .integration import (
    GpuAwareMemPool,
    active_allocator_mode,
    empty_cache,
    enable_trace,
    find_allocator_library,
    get_blocks,
    get_naive_stats,
    get_predictor_stats,
    get_stats,
    get_trace,
    record_stream,
    reset_naive_stats,
    reset_stats,
    set_predictor_weights,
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
    "OnlineRidgePredictor",
    "AdaptivePredictorMonitor",
    "use_gpu_aware_allocator",
    "use_naive_cuda_allocator",
    "active_allocator_mode",
    "find_allocator_library",
    "enable_trace",
    "get_trace",
    "set_predictor_weights",
    "get_predictor_stats",
    "get_blocks",
    "get_stats",
    "reset_stats",
    "empty_cache",
    "record_stream",
    "validate_invariants",
    "get_naive_stats",
    "reset_naive_stats",
]
