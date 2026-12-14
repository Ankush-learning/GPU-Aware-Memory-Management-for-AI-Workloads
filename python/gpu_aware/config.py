"""Configuration definitions and ctypes ABI structures for gpu_aware."""

import ctypes
from dataclasses import dataclass


class GpuAwareConfigC(ctypes.Structure):
    _fields_ = [
        ("alignment", ctypes.c_uint64),
        ("min_split_bytes", ctypes.c_uint64),
        ("max_split_size", ctypes.c_uint64),
        ("small_alloc_threshold", ctypes.c_uint64),
        ("small_slab_bytes", ctypes.c_uint64),
        ("large_slab_bytes", ctypes.c_uint64),
        ("large_alloc_granularity", ctypes.c_uint64),
        ("memory_fraction", ctypes.c_double),
        ("enable_stream_safety", ctypes.c_int32),
    ]


@dataclass
class AllocatorConfig:
    """Configuration options for the GPU-Aware caching memory allocator."""

    alignment: int = 512
    min_split_bytes: int = 512
    max_split_size: int = 0
    small_alloc_threshold: int = 1 * 1024 * 1024
    small_slab_bytes: int = 2 * 1024 * 1024
    large_slab_bytes: int = 20 * 1024 * 1024
    large_alloc_granularity: int = 2 * 1024 * 1024
    memory_fraction: float = 1.0
    enable_stream_safety: bool = True

    def validate(self) -> None:
        if self.alignment < 16 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError(f"alignment must be a power of two >= 16, got {self.alignment}")
        if self.min_split_bytes <= 0:
            raise ValueError(f"min_split_bytes must be > 0, got {self.min_split_bytes}")
        if self.max_split_size < 0:
            raise ValueError(f"max_split_size must be >= 0, got {self.max_split_size}")
        if self.small_alloc_threshold <= 0:
            raise ValueError("small_alloc_threshold must be > 0")
        if self.small_slab_bytes <= 0 or self.large_slab_bytes <= 0 or self.large_alloc_granularity <= 0:
            raise ValueError("slab sizes and allocation granularity must be > 0")
        if not (0.0 < self.memory_fraction <= 1.0):
            raise ValueError(f"memory_fraction must be in (0.0, 1.0], got {self.memory_fraction}")

    def to_ctypes(self) -> GpuAwareConfigC:
        self.validate()
        return GpuAwareConfigC(
            alignment=int(self.alignment),
            min_split_bytes=int(self.min_split_bytes),
            max_split_size=int(self.max_split_size),
            small_alloc_threshold=int(self.small_alloc_threshold),
            small_slab_bytes=int(self.small_slab_bytes),
            large_slab_bytes=int(self.large_slab_bytes),
            large_alloc_granularity=int(self.large_alloc_granularity),
            memory_fraction=float(self.memory_fraction),
            enable_stream_safety=1 if self.enable_stream_safety else 0,
        )
