"""Setup script for gpu-aware with automatic CMake native library bundling."""

import os
import subprocess
import sys
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop

REPO_ROOT = Path(__file__).resolve().parent
PKG_LIB_DIR = REPO_ROOT / "python" / "gpu_aware" / "_lib"


def _expected_lib_name() -> str:
    if sys.platform == "win32":
        return "gpu_aware_allocator.dll"
    if sys.platform == "darwin":
        return "libgpu_aware_allocator.dylib"
    return "libgpu_aware_allocator.so"


def _ensure_native_built() -> None:
    target = PKG_LIB_DIR / _expected_lib_name()
    force = os.environ.get("GPU_AWARE_FORCE_REBUILD", "0") == "1"
    if target.is_file() and not force:
        return
    build_script = REPO_ROOT / "scripts" / "build_native.py"
    subprocess.run([sys.executable, str(build_script)], check=True)


class BuildPyWithNative(build_py):
    def run(self):
        _ensure_native_built()
        super().run()


class DevelopWithNative(develop):
    def run(self):
        _ensure_native_built()
        super().run()


setup(
    name="gpu-aware",
    version="0.1.0",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    include_package_data=True,
    package_data={"gpu_aware": ["_lib/*.dll", "_lib/*.so", "_lib/*.dylib"]},
    cmdclass={
        "build_py": BuildPyWithNative,
        "develop": DevelopWithNative,
    },
)
