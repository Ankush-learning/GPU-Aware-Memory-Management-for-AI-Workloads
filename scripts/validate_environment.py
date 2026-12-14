"""
Milestone 1 Environment Validation Script.

Inspects OS, GPU hardware, NVIDIA driver, standalone CUDA Toolkit availability,
PyTorch-bundled CUDA Runtime DLL exports, C++ compilers (distinguishing 32-bit vs
64-bit toolchains), CMake, Python packages, and PyTorch's CUDAPluggableAllocator /
MemPool C-ABI definitions from installed headers.

Outputs structured results to results/processed/environment_report.json.
"""

import ctypes
import importlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_JSON = REPO_ROOT / "results" / "processed" / "environment_report.json"


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def inspect_os() -> dict:
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "python_bits": struct.calcsize("P") * 8,
    }
    if platform.system() == "Windows":
        rc, out, _ = run_cmd([
            "powershell", "-NoProfile", "-Command",
            "(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture | ConvertTo-Json -Compress)"
        ])
        if rc == 0 and out:
            try:
                info["windows_wmi"] = json.loads(out)
            except json.JSONDecodeError:
                info["windows_wmi_raw"] = out
    return info


def inspect_gpu() -> dict:
    rc, out, err = run_cmd([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,pci.bus_id,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    smi_info = {"available": rc == 0, "raw_error": err if rc != 0 else ""}
    if rc == 0 and out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 7:
            smi_info.update({
                "name": parts[0],
                "driver_version": parts[1],
                "vram_total_mib": float(parts[2]),
                "vram_free_mib": float(parts[3]),
                "vram_used_mib": float(parts[4]),
                "pci_bus_id": parts[5],
                "compute_capability": parts[6],
            })
    _, full_smi, _ = run_cmd(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([0-9.]+)", full_smi)
    if m:
        smi_info["driver_max_cuda_version"] = m.group(1)
    if "WDDM" in full_smi:
        smi_info["driver_model"] = "WDDM"
    elif "TCC" in full_smi:
        smi_info["driver_model"] = "TCC"
    return smi_info


def inspect_cuda_toolkit_and_runtime() -> dict:
    nvcc_path = shutil.which("nvcc")
    cuda_path_env = os.environ.get("CUDA_PATH", "")
    toolkit_present = nvcc_path is not None

    info = {
        "standalone_nvcc_path": nvcc_path,
        "standalone_cuda_toolkit_installed": toolkit_present,
        "cuda_path_env": cuda_path_env or None,
        "nvcuda_driver_dll": shutil.which("nvcuda.dll"),
    }

    try:
        import torch
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        cudart_files = sorted(str(p) for p in torch_lib.glob("cudart*"))
        info["pytorch_bundled_cudart_files"] = cudart_files

        cudart_dll_path = next((p for p in cudart_files if p.endswith(".dll") or ".so" in p), None)
        if cudart_dll_path:
            lib = ctypes.CDLL(cudart_dll_path)
            required_apis = [
                "cudaMalloc", "cudaFree", "cudaMemGetInfo", "cudaGetDevice", "cudaSetDevice",
                "cudaGetDeviceCount", "cudaGetErrorString", "cudaGetErrorName",
                "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaEventRecord",
                "cudaEventQuery", "cudaEventSynchronize", "cudaStreamSynchronize",
                "cudaStreamWaitEvent", "cudaDeviceSynchronize", "cudaMemsetAsync",
            ]
            exports = {fn: hasattr(lib, fn) for fn in required_apis}
            info["bundled_cudart_path"] = cudart_dll_path
            info["bundled_cudart_exports"] = exports
            info["all_required_cudart_symbols_present"] = all(exports.values())
    except Exception as exc:
        info["pytorch_cudart_check_error"] = str(exc)

    return info


def inspect_compilers_and_cmake() -> dict:
    cmake_candidates = [
        shutil.which("cmake"),
        r"C:\Program Files\CMake\bin\cmake.exe",
    ]
    cmake_path = next((p for p in cmake_candidates if p and Path(p).exists()), None)
    cmake_ver = None
    if cmake_path:
        rc, out, _ = run_cmd([cmake_path, "--version"])
        if rc == 0 and out:
            cmake_ver = out.splitlines()[0]

    compilers = {}
    path_gpp = shutil.which("g++")
    if path_gpp:
        _, ver_out, _ = run_cmd([path_gpp, "--version"])
        _, mach_out, _ = run_cmd([path_gpp, "-dumpmachine"])
        compilers["default_path_gpp"] = {
            "path": path_gpp,
            "target_machine": mach_out,
            "version_line": ver_out.splitlines()[0] if ver_out else "",
            "is_64bit": ("x86_64" in mach_out or "amd64" in mach_out),
        }

    x64_gpp_candidates = [
        shutil.which("x86_64-w64-mingw32-g++"),
        r"C:\Program Files\CodeBlocks\MinGW\bin\x86_64-w64-mingw32-g++.exe",
    ]
    x64_gpp = next((p for p in x64_gpp_candidates if p and Path(p).exists()), None)
    if x64_gpp:
        _, ver_out, _ = run_cmd([x64_gpp, "--version"])
        _, mach_out, _ = run_cmd([x64_gpp, "-dumpmachine"])
        bin_dir = Path(x64_gpp).parent
        make_exe = bin_dir / "mingw32-make.exe"
        gcc_exe = bin_dir / "x86_64-w64-mingw32-gcc.exe"
        compilers["x86_64_mingw_w64"] = {
            "gpp_path": x64_gpp,
            "gcc_path": str(gcc_exe) if gcc_exe.exists() else None,
            "make_path": str(make_exe) if make_exe.exists() else None,
            "target_machine": mach_out,
            "version_line": ver_out.splitlines()[0] if ver_out else "",
            "is_64bit": ("x86_64" in mach_out or "amd64" in mach_out),
            "static_winpthread_available": (bin_dir.parent / "x86_64-w64-mingw32" / "lib" / "libwinpthread.a").exists(),
        }

    cl_path = shutil.which("cl")
    compilers["msvc_cl_on_path"] = cl_path

    return {
        "cmake_path": cmake_path,
        "cmake_version": cmake_ver,
        "compilers": compilers,
    }


def inspect_python_and_pytorch() -> dict:
    packages = {}
    for pkg in ["torch", "torchvision", "numpy", "matplotlib", "pandas", "scipy", "pytest", "setuptools", "wheel", "pybind11"]:
        try:
            mod = importlib.import_module(pkg)
            packages[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            packages[pkg] = None

    import torch
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    header_path = Path(torch.__file__).resolve().parent / "include" / "torch" / "csrc" / "cuda" / "CUDAPluggableAllocator.h"

    abi_info = {
        "header_exists": header_path.exists(),
        "header_path": str(header_path),
        "has_cuda_custom_allocator": hasattr(torch._C, "_cuda_customAllocator"),
        "has_cuda_change_current_allocator": hasattr(torch._C, "_cuda_changeCurrentAllocator"),
        "has_mem_pool": hasattr(torch.cuda.memory, "MemPool"),
        "has_use_mem_pool": hasattr(torch.cuda.memory, "use_mem_pool"),
    }
    if header_path.exists():
        txt = header_path.read_text(encoding="utf-8", errors="replace")
        m_alloc = re.search(r"using\s+MallocFuncType\s*=\s*([^;]+);", txt)
        m_free = re.search(r"using\s+FreeFuncType\s*=\s*([^;]+);", txt)
        abi_info["header_MallocFuncType"] = m_alloc.group(1).strip() if m_alloc else None
        abi_info["header_FreeFuncType"] = m_free.group(1).strip() if m_free else None

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "packages": packages,
        "pytorch_cuda_available": torch.cuda.is_available(),
        "pytorch_compiled_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "pytorch_device_props": {
            "name": props.name,
            "major": props.major,
            "minor": props.minor,
            "total_memory_bytes": props.total_memory,
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 2),
            "multi_processor_count": props.multi_processor_count,
            "l2_cache_size_bytes": props.L2_cache_size,
        } if props else None,
        "pluggable_allocator_abi": abi_info,
    }


def main():
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": inspect_os(),
        "gpu": inspect_gpu(),
        "cuda_toolkit_and_runtime": inspect_cuda_toolkit_and_runtime(),
        "build_toolchain": inspect_compilers_and_cmake(),
        "python_and_pytorch": inspect_python_and_pytorch(),
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Milestone 1 Environment Validation Summary ===")
    print(f"OS:                {report['os']['system']} {report['os']['release']} ({report['os']['python_bits']}-bit Python)")
    gpu = report["gpu"]
    print(f"GPU:               {gpu.get('name')} ({gpu.get('vram_total_mib')} MiB, CC {gpu.get('compute_capability')}, {gpu.get('driver_model')})")
    print(f"NVIDIA Driver:     {gpu.get('driver_version')} (Max CUDA {gpu.get('driver_max_cuda_version')})")
    cuda = report["cuda_toolkit_and_runtime"]
    print(f"Standalone nvcc:   {cuda.get('standalone_cuda_toolkit_installed')}")
    print(f"Bundled cudart:    {cuda.get('bundled_cudart_path')} (all 17 symbols: {cuda.get('all_required_cudart_symbols_present')})")
    bt = report["build_toolchain"]
    print(f"CMake:             {bt.get('cmake_version')} ({bt.get('cmake_path')})")
    x64 = bt["compilers"].get("x86_64_mingw_w64", {})
    print(f"64-bit C++:        {x64.get('version_line')} [{x64.get('target_machine')}]")
    pt = report["python_and_pytorch"]
    print(f"PyTorch:           {pt['packages'].get('torch')} (CUDA {pt.get('pytorch_compiled_cuda_version')}, cuDNN {pt.get('cudnn_version')})")
    abi = pt["pluggable_allocator_abi"]
    print(f"Header Malloc ABI: {abi.get('header_MallocFuncType')}")
    print(f"Header Free ABI:   {abi.get('header_FreeFuncType')}")
    print(f"Saved report to:   {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
