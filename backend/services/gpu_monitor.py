"""Hardware GPU monitoring, environment detection, and allocator status service."""

import importlib
import platform
import re
import shutil
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.core.config import PYTHON_DIR, REPO_ROOT, RESULTS_PROCESSED_DIR
from backend.schemas.gpu import (
    AllocatorStatisticsResponse,
    AllocatorStatusResponse,
    EnvironmentDetectionResponse,
    GpuInfoResponse,
    GpuMemorySnapshotResponse,
    GpuMetricsResponse,
)

if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_optional_float(val: str) -> Optional[float]:
    v = val.strip()
    if not v or v.lower() in {"n/a", "[n/a]", "not supported", "[not supported]", "unknown", "null", "none"}:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _run_cmd(cmd: list[str], timeout: int = 8) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def query_nvidia_smi_metrics() -> dict[str, Any]:
    """Query live GPU hardware metrics via nvidia-smi. Returns None for unavailable fields."""
    fields = [
        "name",
        "driver_version",
        "memory.total",
        "memory.used",
        "memory.free",
        "utilization.gpu",
        "utilization.memory",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "pci.bus_id",
        "compute_cap",
    ]
    rc, out, err = _run_cmd([
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0 or not out:
        return {"available": False, "error": err or "nvidia-smi unavailable"}

    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < len(fields):
        return {"available": False, "error": "Unexpected nvidia-smi output format"}

    data = dict(zip(fields, parts))
    vram_total = _parse_optional_float(data["memory.total"])
    vram_used = _parse_optional_float(data["memory.used"])
    vram_free = _parse_optional_float(data["memory.free"])
    gpu_util = _parse_optional_float(data["utilization.gpu"])
    mem_util = _parse_optional_float(data["utilization.memory"])
    if mem_util is None and vram_total and vram_used is not None and vram_total > 0:
        mem_util = round((vram_used / vram_total) * 100.0, 2)

    return {
        "available": True,
        "name": data["name"] or None,
        "driver_version": data["driver_version"] or None,
        "vram_total_mib": vram_total,
        "vram_used_mib": vram_used,
        "vram_free_mib": vram_free,
        "gpu_utilization_pct": gpu_util,
        "memory_utilization_pct": mem_util,
        "temperature_c": _parse_optional_float(data["temperature.gpu"]),
        "power_draw_w": _parse_optional_float(data["power.draw"]),
        "power_limit_w": _parse_optional_float(data["power.limit"]),
        "pci_bus_id": data["pci.bus_id"] or None,
        "compute_capability": data["compute_cap"] or None,
    }


def _check_torch_cuda() -> dict[str, Any]:
    try:
        import torch

        cuda_avail = bool(torch.cuda.is_available())
        props = torch.cuda.get_device_properties(0) if cuda_avail else None
        return {
            "torch_installed": True,
            "pytorch_version": getattr(torch, "__version__", None),
            "pytorch_cuda_version": getattr(torch.version, "cuda", None),
            "cuda_available": cuda_avail,
            "device_name": props.name if props else None,
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 2) if props else None,
            "multi_processor_count": int(props.multi_processor_count) if props else None,
            "compute_capability": f"{props.major}.{props.minor}" if props else None,
        }
    except Exception as exc:
        return {
            "torch_installed": False,
            "pytorch_version": None,
            "pytorch_cuda_version": None,
            "cuda_available": False,
            "error": str(exc),
        }


def _check_allocator_dll() -> tuple[bool, Optional[str]]:
    try:
        import gpu_aware

        lib_path = gpu_aware.find_allocator_library()
        return True, str(lib_path)
    except Exception:
        return False, None


def _check_gpu_aware_package() -> tuple[bool, Optional[str]]:
    try:
        import gpu_aware

        return True, getattr(gpu_aware, "__version__", "installed")
    except Exception:
        return False, None


def _check_cmake() -> tuple[bool, Optional[str]]:
    cmake_candidates = [
        shutil.which("cmake"),
        r"C:\Program Files\CMake\bin\cmake.exe",
    ]
    cmake_path = next((p for p in cmake_candidates if p and Path(p).exists()), None)
    if not cmake_path:
        return False, None
    rc, out, _ = _run_cmd([cmake_path, "--version"])
    ver = out.splitlines()[0] if rc == 0 and out else "installed"
    return True, ver


def get_gpu_info() -> GpuInfoResponse:
    smi = query_nvidia_smi_metrics()
    torch_info = _check_torch_cuda()
    gpu_avail = bool(smi.get("available") or torch_info.get("cuda_available"))

    driver_max_cuda = None
    driver_model = None
    if smi.get("available"):
        _, full_smi, _ = _run_cmd(["nvidia-smi"])
        m = re.search(r"CUDA Version:\s*([0-9.]+)", full_smi)
        if m:
            driver_max_cuda = m.group(1)
        if "WDDM" in full_smi:
            driver_model = "WDDM"
        elif "TCC" in full_smi:
            driver_model = "TCC"

    model = smi.get("name") or torch_info.get("device_name")
    manufacturer = "NVIDIA" if (model and "nvidia" in model.lower()) or smi.get("available") else None

    return GpuInfoResponse(
        gpu_available=gpu_avail,
        manufacturer=manufacturer,
        model=model,
        vram_total_mib=smi.get("vram_total_mib") or torch_info.get("total_memory_mib"),
        driver_version=smi.get("driver_version"),
        driver_max_cuda_version=driver_max_cuda,
        driver_model=driver_model,
        compute_capability=smi.get("compute_capability") or torch_info.get("compute_capability"),
        pci_bus_id=smi.get("pci_bus_id"),
        multi_processor_count=torch_info.get("multi_processor_count"),
        cuda_runtime_available=bool(torch_info.get("cuda_available")),
        pytorch_version=torch_info.get("pytorch_version"),
        pytorch_cuda_version=torch_info.get("pytorch_cuda_version"),
        unavailable_reason=None if gpu_avail else (smi.get("error") or "No NVIDIA GPU or CUDA runtime detected"),
    )


def get_gpu_metrics() -> GpuMetricsResponse:
    smi = query_nvidia_smi_metrics()
    if not smi.get("available"):
        return GpuMetricsResponse(
            timestamp_utc=_utc_now(),
            gpu_available=False,
            metric_source="unavailable",
            unavailable_fields=[
                "gpu_utilization_pct",
                "memory_utilization_pct",
                "vram_total_mib",
                "vram_used_mib",
                "vram_free_mib",
                "temperature_c",
                "power_draw_w",
                "power_limit_w",
            ],
        )

    unavailable = []
    for key in (
        "gpu_utilization_pct",
        "memory_utilization_pct",
        "vram_total_mib",
        "vram_used_mib",
        "vram_free_mib",
        "temperature_c",
        "power_draw_w",
        "power_limit_w",
    ):
        if smi.get(key) is None:
            unavailable.append(key)

    return GpuMetricsResponse(
        timestamp_utc=_utc_now(),
        gpu_available=True,
        gpu_utilization_pct=smi.get("gpu_utilization_pct"),
        memory_utilization_pct=smi.get("memory_utilization_pct"),
        vram_total_mib=smi.get("vram_total_mib"),
        vram_used_mib=smi.get("vram_used_mib"),
        vram_free_mib=smi.get("vram_free_mib"),
        temperature_c=smi.get("temperature_c"),
        power_draw_w=smi.get("power_draw_w"),
        power_limit_w=smi.get("power_limit_w"),
        metric_source="nvidia-smi",
        unavailable_fields=unavailable,
    )


def get_gpu_memory_snapshot() -> GpuMemorySnapshotResponse:
    smi = query_nvidia_smi_metrics()
    torch_info = _check_torch_cuda()

    hw_vram: dict[str, Optional[float]] = {
        "vram_total_mib": smi.get("vram_total_mib"),
        "vram_used_mib": smi.get("vram_used_mib"),
        "vram_free_mib": smi.get("vram_free_mib"),
    }
    torch_mem: dict[str, Optional[float]] = {
        "allocated_mib": None,
        "reserved_mib": None,
        "max_allocated_mib": None,
        "max_reserved_mib": None,
    }

    if torch_info.get("cuda_available"):
        import torch

        torch_mem = {
            "allocated_mib": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 3),
            "reserved_mib": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 3),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 3),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved(0) / (1024 ** 2), 3),
        }

    return GpuMemorySnapshotResponse(
        timestamp_utc=_utc_now(),
        gpu_available=bool(smi.get("available") or torch_info.get("cuda_available")),
        hardware_vram=hw_vram,
        torch_cuda_memory=torch_mem,
        note=(
            "Hardware VRAM reflects system-wide GPU memory from nvidia-smi. "
            "Backend process PyTorch CUDA memory is separate from isolated benchmark subprocesses."
        ),
    )


def get_environment_detection() -> EnvironmentDetectionResponse:
    smi = query_nvidia_smi_metrics()
    torch_info = _check_torch_cuda()
    cmake_avail, cmake_ver = _check_cmake()
    dll_avail, dll_path = _check_allocator_dll()
    pkg_installed, pkg_ver = _check_gpu_aware_package()

    gpu_model = smi.get("name") or torch_info.get("device_name")
    manufacturer = "NVIDIA" if (gpu_model and "nvidia" in gpu_model.lower()) or smi.get("available") else None
    cuda_avail = bool(torch_info.get("cuda_available"))

    missing_for_pytorch_native = []
    if not cuda_avail:
        missing_for_pytorch_native.append("CUDA-enabled PyTorch / NVIDIA GPU")

    missing_for_custom_allocators = list(missing_for_pytorch_native)
    if not pkg_installed:
        missing_for_custom_allocators.append("gpu_aware Python package")
    if not dll_avail:
        missing_for_custom_allocators.append("Compiled gpu_aware_allocator shared library")

    readiness = {
        "ready_for_pytorch_native": len(missing_for_pytorch_native) == 0,
        "ready_for_all_allocators": len(missing_for_custom_allocators) == 0,
        "missing_requirements": missing_for_custom_allocators,
        "status_label": (
            "Ready (All 3 Allocators)"
            if len(missing_for_custom_allocators) == 0
            else ("Partial (PyTorch Native Only)" if len(missing_for_pytorch_native) == 0 else "Not Ready (No CUDA GPU)")
        ),
    }

    return EnvironmentDetectionResponse(
        timestamp_utc=_utc_now(),
        os_name=platform.system(),
        os_release=platform.release(),
        python_version=platform.python_version(),
        python_bits=struct.calcsize("P") * 8,
        gpu_manufacturer=manufacturer,
        gpu_model=gpu_model,
        vram_total_mib=smi.get("vram_total_mib") or torch_info.get("total_memory_mib"),
        vram_used_mib=smi.get("vram_used_mib"),
        vram_free_mib=smi.get("vram_free_mib"),
        gpu_utilization_pct=smi.get("gpu_utilization_pct"),
        memory_utilization_pct=smi.get("memory_utilization_pct"),
        temperature_c=smi.get("temperature_c"),
        driver_version=smi.get("driver_version"),
        cuda_runtime_available=cuda_avail,
        pytorch_version=torch_info.get("pytorch_version"),
        pytorch_cuda_version=torch_info.get("pytorch_cuda_version"),
        cmake_available=cmake_avail,
        cmake_version=cmake_ver,
        allocator_dll_available=dll_avail,
        allocator_dll_path=dll_path,
        package_installed=pkg_installed,
        package_version=pkg_ver,
        readiness=readiness,
    )


def run_environment_validation() -> dict[str, Any]:
    """Run non-destructive environment validation using scripts/validate_environment.py."""
    script_path = REPO_ROOT / "scripts" / "validate_environment.py"
    if not script_path.is_file():
        return {"error": "scripts/validate_environment.py not found"}
    rc, out, err = _run_cmd([sys.executable, str(script_path)], timeout=30)
    report_path = RESULTS_PROCESSED_DIR / "environment_report.json"
    report_data = None
    if report_path.is_file():
        import json

        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report_data = None
    return {
        "exit_code": rc,
        "stdout": out,
        "stderr": err,
        "report": report_data,
    }


def list_allocators_status() -> list[AllocatorStatusResponse]:
    dll_avail, dll_path = _check_allocator_dll()
    torch_info = _check_torch_cuda()
    cuda_avail = bool(torch_info.get("cuda_available"))

    return [
        AllocatorStatusResponse(
            name="naive_cuda",
            display_name="Naive CUDA (cudaMalloc / cudaFree)",
            available=cuda_avail and dll_avail,
            library_path=dll_path,
            description="Baseline A: Direct cudaMalloc and cudaFree via CUDAPluggableAllocator with zero pooling or caching.",
            requires_compiled_dll=True,
            limitations=["High OS/driver allocation overhead on every tensor op", "Zero block reuse"],
        ),
        AllocatorStatusResponse(
            name="pytorch_native",
            display_name="PyTorch Native CUDACachingAllocator",
            available=cuda_avail,
            library_path=None,
            description="Baseline B: PyTorch built-in CUDACachingAllocator with small/large slabs and stream-ordered caching.",
            requires_compiled_dll=False,
            limitations=["Coarser roundup_power2_divisions bin rounding can increase internal fragmentation on irregular sizes"],
        ),
        AllocatorStatusResponse(
            name="gpu_aware",
            display_name="GPU-Aware Custom Allocator",
            available=cuda_avail and dll_avail,
            library_path=dll_path,
            description="Proposed C: Custom C++17/CUDA allocator with 512 B alignment, 21 size classes, best-fit splitting, segment-bounded coalescing, and stream-safe event retirement.",
            requires_compiled_dll=True,
            limitations=[
                "CUDAPluggableAllocator wrapper adds minor mutex/map indirection on single-threaded frees",
                "PyTorch 2.6.0 CUDAPluggableAllocator requires explicit gpu_aware.record_stream(tensor, stream) for cross-stream handoff",
            ],
        ),
        AllocatorStatusResponse(
            name="gpu_aware_predictive",
            display_name="GPU-Aware Predictive Allocator",
            available=cuda_avail and dll_avail,
            library_path=dll_path,
            description="Proposed D: Trace-trained peak-demand predictive allocator on top of gpu_aware that proactively reclaims idle segments before predicted memory spikes.",
            requires_compiled_dll=True,
            limitations=[
                "Requires multi-run trace calibration (predictor_weights.json) for target workload thresholds",
            ],
        ),
    ]


def get_allocator_status(name: str) -> AllocatorStatusResponse:
    for item in list_allocators_status():
        if item.name == name:
            return item
    raise ValueError(f"Unknown allocator: {name}")


def get_allocator_statistics(name: str) -> AllocatorStatisticsResponse:
    """Return allocator statistics. Note: benchmarks run in isolated subprocesses."""
    status = get_allocator_status(name)
    if not status.available:
        return AllocatorStatisticsResponse(
            name=name,
            available=False,
            source="unavailable",
            is_active_in_backend_process=False,
            note="Allocator or CUDA runtime is unavailable on this host.",
            stats=None,
        )

    if name == "pytorch_native":
        import torch

        if torch.cuda.is_available():
            mstats = torch.cuda.memory_stats(0)
            return AllocatorStatisticsResponse(
                name=name,
                available=True,
                source="torch.cuda.memory_stats(0)",
                is_active_in_backend_process=True,
                note="Live stats from backend process PyTorch allocator. Benchmark runs execute in isolated subprocesses.",
                stats={
                    "allocated_bytes_current": mstats.get("allocated_bytes.all.current", 0),
                    "reserved_bytes_current": mstats.get("reserved_bytes.all.current", 0),
                    "allocated_bytes_peak": mstats.get("allocated_bytes.all.peak", 0),
                    "reserved_bytes_peak": mstats.get("reserved_bytes.all.peak", 0),
                    "active_allocations": mstats.get("allocation.all.current", 0),
                    "segment_allocations": mstats.get("segment.all.allocated", 0),
                },
            )

    return AllocatorStatisticsResponse(
        name=name,
        available=status.available,
        source="isolated_subprocess_only",
        is_active_in_backend_process=False,
        note=(
            f"'{name}' is registered per isolated benchmark subprocess (because PyTorch CUDAPluggableAllocator "
            "must be set before CUDA initialization). Query /api/analytics/fragmentation or experiment results "
            "for measured allocator statistics."
        ),
        stats=None,
    )
