"""Allocator statistics and fragmentation metric structures."""

import ctypes
from dataclasses import asdict, dataclass


class GpuAwareStatsC(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("reserved_bytes", ctypes.c_uint64),
        ("allocated_bytes", ctypes.c_uint64),
        ("requested_bytes", ctypes.c_uint64),
        ("free_bytes", ctypes.c_uint64),
        ("pending_free_bytes", ctypes.c_uint64),
        ("largest_free_block_bytes", ctypes.c_uint64),
        ("free_block_count", ctypes.c_uint64),
        ("allocated_block_count", ctypes.c_uint64),
        ("pending_free_block_count", ctypes.c_uint64),
        ("internal_fragmentation_bytes", ctypes.c_uint64),
        ("internal_fragmentation_ratio", ctypes.c_double),
        ("external_fragmentation_ratio", ctypes.c_double),
        ("pool_utilization_ratio", ctypes.c_double),
        ("peak_allocated_bytes", ctypes.c_uint64),
        ("peak_reserved_bytes", ctypes.c_uint64),
        ("total_alloc_requests", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("total_frees", ctypes.c_uint64),
        ("double_free_errors", ctypes.c_uint64),
        ("invalid_free_errors", ctypes.c_uint64),
        ("split_count", ctypes.c_uint64),
        ("coalesce_count", ctypes.c_uint64),
        ("segment_count", ctypes.c_uint64),
        ("cuda_malloc_calls", ctypes.c_uint64),
        ("cuda_free_calls", ctypes.c_uint64),
        ("cuda_malloc_bytes", ctypes.c_uint64),
        ("oom_events", ctypes.c_uint64),
        ("oom_recoveries", ctypes.c_uint64),
        ("deferred_free_events", ctypes.c_uint64),
        ("completed_free_events", ctypes.c_uint64),
        ("cross_stream_syncs", ctypes.c_uint64),
        ("cuda_errors", ctypes.c_uint64),
        ("physical_vram_free_bytes", ctypes.c_uint64),
        ("physical_vram_total_bytes", ctypes.c_uint64),
    ]


@dataclass
class AllocatorStats:
    device_id: int
    reserved_bytes: int
    allocated_bytes: int
    requested_bytes: int
    free_bytes: int
    pending_free_bytes: int
    largest_free_block_bytes: int
    free_block_count: int
    allocated_block_count: int
    pending_free_block_count: int
    internal_fragmentation_bytes: int
    internal_fragmentation_ratio: float
    external_fragmentation_ratio: float
    pool_utilization_ratio: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    total_alloc_requests: int
    cache_hits: int
    cache_misses: int
    total_frees: int
    double_free_errors: int
    invalid_free_errors: int
    split_count: int
    coalesce_count: int
    segment_count: int
    cuda_malloc_calls: int
    cuda_free_calls: int
    cuda_malloc_bytes: int
    oom_events: int
    oom_recoveries: int
    deferred_free_events: int
    completed_free_events: int
    cross_stream_syncs: int
    cuda_errors: int
    physical_vram_free_bytes: int
    physical_vram_total_bytes: int

    @classmethod
    def from_ctypes(cls, c_stats: GpuAwareStatsC) -> "AllocatorStats":
        return cls(**{name: getattr(c_stats, name) for name, _ in c_stats._fields_})

    @property
    def cache_hit_rate(self) -> float:
        if self.total_alloc_requests == 0:
            return 0.0
        return self.cache_hits / self.total_alloc_requests

    @property
    def reserved_mb(self) -> float:
        return self.reserved_bytes / (1024 ** 2)

    @property
    def allocated_mb(self) -> float:
        return self.allocated_bytes / (1024 ** 2)

    @property
    def free_mb(self) -> float:
        return self.free_bytes / (1024 ** 2)

    @property
    def peak_allocated_mb(self) -> float:
        return self.peak_allocated_bytes / (1024 ** 2)

    @property
    def peak_reserved_mb(self) -> float:
        return self.peak_reserved_bytes / (1024 ** 2)

    @property
    def physical_vram_free_mb(self) -> float:
        return self.physical_vram_free_bytes / (1024 ** 2)

    @property
    def physical_vram_total_mb(self) -> float:
        return self.physical_vram_total_bytes / (1024 ** 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cache_hit_rate"] = self.cache_hit_rate
        d["reserved_mb"] = self.reserved_mb
        d["allocated_mb"] = self.allocated_mb
        d["free_mb"] = self.free_mb
        d["peak_allocated_mb"] = self.peak_allocated_mb
        d["peak_reserved_mb"] = self.peak_reserved_mb
        return d

    def summary(self) -> str:
        return (
            f"Device {self.device_id} | reserved={self.reserved_mb:.2f} MiB | "
            f"allocated={self.allocated_mb:.2f} MiB | free={self.free_mb:.2f} MiB | "
            f"hits={self.cache_hits}/{self.total_alloc_requests} ({self.cache_hit_rate*100:.1f}%) | "
            f"cudaMallocs={self.cuda_malloc_calls} | "
            f"int_frag={self.internal_fragmentation_ratio*100:.2f}% | "
            f"ext_frag={self.external_fragmentation_ratio*100:.2f}%"
        )


@dataclass
class NaiveAllocatorStats:
    allocs: int
    frees: int
    bytes_allocated: int
    oom_errors: int
    live_bytes: int = 0
    peak_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
