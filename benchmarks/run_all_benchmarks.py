"""Run all 5 benchmark suites sequentially and record raw/processed results."""

import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "allocation_benchmark.py",
    "fragmentation_benchmark.py",
    "reuse_benchmark.py",
    "concurrent_benchmark.py",
    "training_benchmark.py",
]


def main():
    for name in SCRIPTS:
        script = BENCH_DIR / name
        print(f"\n>>> Executing {name} ...")
        proc = subprocess.run([sys.executable, str(script)], check=False)
        if proc.returncode != 0:
            raise SystemExit(f"Benchmark {name} failed with exit code {proc.returncode}")
    print("\nAll 5 benchmark suites completed cleanly.")


if __name__ == "__main__":
    main()
