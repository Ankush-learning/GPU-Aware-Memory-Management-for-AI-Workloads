"""Cross-platform CMake native build helper for gpu_aware."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOCATOR_DIR = REPO_ROOT / "allocator"
BUILD_DIR = REPO_ROOT / "build"
PKG_LIB_DIR = REPO_ROOT / "python" / "gpu_aware" / "_lib"


def shared_lib_name() -> str:
    if sys.platform == "win32":
        return "gpu_aware_allocator.dll"
    if sys.platform == "darwin":
        return "libgpu_aware_allocator.dylib"
    return "libgpu_aware_allocator.so"


def find_cmake() -> str:
    candidates = [
        shutil.which("cmake"),
        r"C:\Program Files\CMake\bin\cmake.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("CMake executable not found. Install CMake >= 3.18 and add it to PATH.")


def find_windows_mingw64() -> tuple[str, str, str, str]:
    """Locate 64-bit MinGW-w64 toolchain (ignoring 32-bit C:\\MinGW)."""
    gpp_candidates = [
        shutil.which("x86_64-w64-mingw32-g++"),
        r"C:\Program Files\CodeBlocks\MinGW\bin\x86_64-w64-mingw32-g++.exe",
    ]
    for gpp in gpp_candidates:
        if gpp and Path(gpp).is_file():
            bin_dir = Path(gpp).parent
            gcc = bin_dir / "x86_64-w64-mingw32-gcc.exe"
            make_exe = bin_dir / "mingw32-make.exe"
            if gcc.is_file() and make_exe.is_file():
                return str(bin_dir), str(gcc), str(gpp), str(make_exe)
    raise FileNotFoundError(
        "No MSVC cl.exe or 64-bit x86_64-w64-mingw32-g++.exe found. "
        "Install Visual Studio Build Tools or 64-bit MinGW-w64."
    )


def build_native(all_targets: bool = False) -> Path:
    cmake = find_cmake()
    env = os.environ.copy()

    cfg_cmd = [cmake, "-S", str(ALLOCATOR_DIR), "-B", str(BUILD_DIR), "-DCMAKE_BUILD_TYPE=Release"]
    if sys.platform == "win32" and shutil.which("cl") is None:
        mingw_bin, gcc, gpp, make_exe = find_windows_mingw64()
        env["PATH"] = mingw_bin + os.pathsep + env.get("PATH", "")
        cfg_cmd.extend([
            "-G", "MinGW Makefiles",
            f"-DCMAKE_C_COMPILER={Path(gcc).as_posix()}",
            f"-DCMAKE_CXX_COMPILER={Path(gpp).as_posix()}",
            f"-DCMAKE_MAKE_PROGRAM={Path(make_exe).as_posix()}",
        ])

    print(f"[build_native] Configuring CMake: {' '.join(cfg_cmd)}")
    subprocess.run(cfg_cmd, env=env, check=True)

    build_cmd = [cmake, "--build", str(BUILD_DIR)]
    if not all_targets:
        build_cmd.extend(["--target", "gpu_aware_allocator"])
    print(f"[build_native] Building: {' '.join(build_cmd)}")
    subprocess.run(build_cmd, env=env, check=True)

    lib_name = shared_lib_name()
    built_candidates = [
        BUILD_DIR / lib_name,
        BUILD_DIR / "Release" / lib_name,
    ]
    built_lib = next((p for p in built_candidates if p.is_file()), None)
    if built_lib is None:
        raise FileNotFoundError(f"Expected built library {lib_name} not found in {BUILD_DIR}")

    PKG_LIB_DIR.mkdir(parents=True, exist_ok=True)
    dest = PKG_LIB_DIR / lib_name
    shutil.copy2(built_lib, dest)
    print(f"[build_native] Copied {built_lib} -> {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description="Build gpu_aware native CUDA allocator library.")
    parser.add_argument("--all-targets", action="store_true", help="Build tests and smoke libs as well.")
    args = parser.parse_args()
    build_native(all_targets=args.all_targets)


if __name__ == "__main__":
    main()
