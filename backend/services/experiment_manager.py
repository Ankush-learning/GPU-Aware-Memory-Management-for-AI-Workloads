"""Background experiment execution manager with isolated subprocesses and WebSocket log streaming."""

import asyncio
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from backend.core.config import (
    BENCHMARK_TIMEOUT_SECONDS,
    PYTHON_DIR,
    REPO_ROOT,
    RESULTS_DASHBOARD_DIR,
)
from backend.schemas.experiment import (
    ExperimentDetail,
    ExperimentLogsResponse,
    ExperimentRunRequest,
    ExperimentStatus,
    ExperimentSummary,
)
from backend.services.benchmark_runner import get_git_commit_sha, validate_and_build_command
from backend.services.gpu_monitor import get_environment_detection
from backend.services.results_parser import CATEGORY_FILES, sha256_file


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentManager:
    """Manages isolated benchmark subprocesses, metadata persistence, and log streaming."""

    def __init__(self, dashboard_dir: Path = RESULTS_DASHBOARD_DIR):
        self.dashboard_dir = dashboard_dir
        self.dashboard_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active_experiment_id: Optional[str] = None
        self._active_process: Optional[subprocess.Popen] = None
        self._cancel_requested: bool = False
        self._subscribers: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def subscribe(self, experiment_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subscribers.setdefault(experiment_id, set()).add((loop, q))
        return q

    def unsubscribe(self, experiment_id: str, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(experiment_id)
            if subs:
                subs.discard((loop, q))
                if not subs:
                    self._subscribers.pop(experiment_id, None)

    def _broadcast(self, experiment_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(experiment_id, set()))
        for loop, q in subs:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
            except Exception:
                pass

    def _meta_path(self, experiment_id: str) -> Path:
        return self.dashboard_dir / experiment_id / "metadata.json"

    def _read_meta(self, experiment_id: str) -> dict[str, Any]:
        p = self._meta_path(experiment_id)
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        return json.loads(p.read_text(encoding="utf-8"))

    def _write_meta(self, experiment_id: str, meta: dict[str, Any]) -> None:
        p = self._meta_path(experiment_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def list_experiments(self) -> list[ExperimentSummary]:
        if not self.dashboard_dir.is_dir():
            return []
        items: list[ExperimentSummary] = []
        for d in self.dashboard_dir.iterdir():
            if not d.is_dir():
                continue
            mp = d / "metadata.json"
            if not mp.is_file():
                continue
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                items.append(self._to_summary(meta, d))
            except Exception:
                continue
        items.sort(key=lambda x: x.created_at_utc, reverse=True)
        return items

    def _to_summary(self, meta: dict[str, Any], exp_dir: Path) -> ExperimentSummary:
        exp_type = meta["experiment_type"]
        csv_name = CATEGORY_FILES.get(exp_type, ("", ""))[0]
        has_results = bool(csv_name and (exp_dir / "processed" / csv_name).is_file())
        try:
            rel_dir = str(exp_dir.relative_to(REPO_ROOT))
        except ValueError:
            rel_dir = str(exp_dir)
        return ExperimentSummary(
            experiment_id=meta["experiment_id"],
            experiment_type=exp_type,
            allocators=meta.get("allocators", []),
            parameters=meta.get("parameters", {}),
            status=ExperimentStatus(meta.get("status", ExperimentStatus.FAILED.value)),
            created_at_utc=meta["created_at_utc"],
            started_at_utc=meta.get("started_at_utc"),
            ended_at_utc=meta.get("ended_at_utc"),
            duration_seconds=meta.get("duration_seconds"),
            exit_code=meta.get("exit_code"),
            error_message=meta.get("error_message"),
            label=meta.get("label"),
            result_dir=rel_dir,
            has_results=has_results,
        )

    def get_experiment(self, experiment_id: str) -> ExperimentDetail:
        meta = self._read_meta(experiment_id)
        exp_dir = self.dashboard_dir / experiment_id
        summary = self._to_summary(meta, exp_dir)
        stdout_path = exp_dir / "stdout.log"
        stderr_path = exp_dir / "stderr.log"
        stdout_tail = stdout_path.read_text(encoding="utf-8", errors="replace")[-8000:] if stdout_path.is_file() else ""
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-8000:] if stderr_path.is_file() else ""
        result_files: list[str] = []
        for sub in ("raw", "processed", "graphs"):
            sub_dir = exp_dir / sub
            if sub_dir.is_dir():
                for f in sorted(sub_dir.iterdir()):
                    if f.is_file():
                        result_files.append(f"{sub}/{f.name}")
        return ExperimentDetail(
            **summary.model_dump(),
            metadata=meta,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            result_files=result_files,
        )

    def get_logs(self, experiment_id: str) -> ExperimentLogsResponse:
        meta = self._read_meta(experiment_id)
        exp_dir = self.dashboard_dir / experiment_id
        stdout_path = exp_dir / "stdout.log"
        stderr_path = exp_dir / "stderr.log"
        return ExperimentLogsResponse(
            experiment_id=experiment_id,
            status=ExperimentStatus(meta.get("status", ExperimentStatus.FAILED.value)),
            stdout=stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else "",
            stderr=stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else "",
        )

    def start_experiment(self, req: ExperimentRunRequest) -> ExperimentSummary:
        env_info = get_environment_detection()
        if not env_info.cuda_runtime_available:
            raise HTTPException(
                status_code=400,
                detail="CUDA runtime is not available on this host. Cannot execute GPU benchmarks.",
            )
        needs_dll = any(a in ("naive_cuda", "gpu_aware", "gpu_aware_predictive") for a in req.allocators)
        if needs_dll and not env_info.allocator_dll_available:
            raise HTTPException(
                status_code=400,
                detail="Compiled gpu_aware_allocator shared library is missing. Build it with scripts/build_native.py before running naive_cuda or gpu_aware.",
            )

        with self._lock:
            if self._active_experiment_id is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Another GPU experiment ('{self._active_experiment_id}') is currently running. Wait for it to finish or cancel it first.",
                )

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            short_uid = uuid.uuid4().hex[:6]
            experiment_id = f"{req.experiment_type.value}_{stamp}_{short_uid}"
            exp_dir = self.dashboard_dir / experiment_id
            for sub in ("raw", "processed", "graphs"):
                (exp_dir / sub).mkdir(parents=True, exist_ok=True)

            try:
                cmd, normalized_params = validate_and_build_command(
                    req.experiment_type,
                    list(req.allocators),
                    req.parameters,
                    exp_dir,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            meta: dict[str, Any] = {
                "experiment_id": experiment_id,
                "experiment_type": req.experiment_type.value,
                "allocators": list(req.allocators),
                "parameters": normalized_params,
                "label": req.label,
                "status": ExperimentStatus.QUEUED.value,
                "created_at_utc": _utc_now(),
                "started_at_utc": None,
                "ended_at_utc": None,
                "duration_seconds": None,
                "exit_code": None,
                "error_message": None,
                "command": cmd,
                "environment": {
                    "git_commit": get_git_commit_sha(),
                    "os": f"{env_info.os_name} {env_info.os_release}",
                    "python_version": env_info.python_version,
                    "pytorch_version": env_info.pytorch_version,
                    "cuda_version": env_info.pytorch_cuda_version,
                    "gpu_model": env_info.gpu_model,
                    "driver_version": env_info.driver_version,
                    "allocator_dll_path": env_info.allocator_dll_path,
                    "seed": 2026 if req.experiment_type.value == "fragmentation" else 500,
                },
                "checksums": {},
            }
            self._write_meta(experiment_id, meta)
            self._active_experiment_id = experiment_id
            self._cancel_requested = False

        worker = threading.Thread(
            target=self._run_subprocess_worker,
            args=(experiment_id, cmd, exp_dir),
            daemon=True,
        )
        worker.start()
        return self._to_summary(meta, exp_dir)

    def _run_subprocess_worker(self, experiment_id: str, cmd: list[str], exp_dir: Path) -> None:
        start_wall = time.monotonic()
        meta = self._read_meta(experiment_id)
        meta["status"] = ExperimentStatus.RUNNING.value
        meta["started_at_utc"] = _utc_now()
        self._write_meta(experiment_id, meta)
        self._broadcast(experiment_id, {"type": "status", "status": ExperimentStatus.RUNNING.value})

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        extra_pp = f"{PYTHON_DIR}{os.pathsep}{REPO_ROOT}"
        env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}{existing_pp}" if existing_pp else extra_pp
        env["PYTHONUNBUFFERED"] = "1"

        stdout_path = exp_dir / "stdout.log"
        stderr_path = exp_dir / "stderr.log"

        proc: Optional[subprocess.Popen] = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._active_process = proc

            def _pump(stream, log_file: Path, stream_name: str) -> None:
                with open(log_file, "a", encoding="utf-8") as fh:
                    for line in iter(stream.readline, ""):
                        fh.write(line)
                        fh.flush()
                        self._broadcast(
                            experiment_id,
                            {"type": "log", "stream": stream_name, "line": line.rstrip("\r\n")},
                        )
                stream.close()

            t_out = threading.Thread(target=_pump, args=(proc.stdout, stdout_path, "stdout"), daemon=True)
            t_err = threading.Thread(target=_pump, args=(proc.stderr, stderr_path, "stderr"), daemon=True)
            t_out.start()
            t_err.start()

            try:
                exit_code = proc.wait(timeout=BENCHMARK_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                exit_code = -1
                meta["error_message"] = f"Benchmark timed out after {BENCHMARK_TIMEOUT_SECONDS}s."

            t_out.join(timeout=5)
            t_err.join(timeout=5)

            meta["exit_code"] = exit_code
            meta["ended_at_utc"] = _utc_now()
            meta["duration_seconds"] = round(time.monotonic() - start_wall, 3)

            with self._lock:
                was_cancelled = self._cancel_requested

            if was_cancelled:
                meta["status"] = ExperimentStatus.CANCELLED.value
                meta["error_message"] = "Cancelled by user."
            elif exit_code == 0:
                meta["status"] = ExperimentStatus.COMPLETED.value
                checksums = {}
                for sub in ("raw", "processed"):
                    sub_dir = exp_dir / sub
                    if sub_dir.is_dir():
                        for f in sub_dir.iterdir():
                            if f.is_file():
                                checksums[f"{sub}/{f.name}"] = sha256_file(f)
                meta["checksums"] = checksums
            else:
                meta["status"] = ExperimentStatus.FAILED.value
                if not meta.get("error_message"):
                    err_txt = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
                    meta["error_message"] = err_txt.splitlines()[-1] if err_txt else f"Process exited with code {exit_code}."

            self._write_meta(experiment_id, meta)
            self._broadcast(
                experiment_id,
                {
                    "type": "status",
                    "status": meta["status"],
                    "exit_code": exit_code,
                    "duration_seconds": meta["duration_seconds"],
                    "error_message": meta.get("error_message"),
                },
            )
        except Exception as exc:
            meta["status"] = ExperimentStatus.FAILED.value
            meta["ended_at_utc"] = _utc_now()
            meta["duration_seconds"] = round(time.monotonic() - start_wall, 3)
            meta["error_message"] = str(exc)
            self._write_meta(experiment_id, meta)
            self._broadcast(
                experiment_id,
                {"type": "status", "status": ExperimentStatus.FAILED.value, "error_message": str(exc)},
            )
        finally:
            with self._lock:
                self._active_process = None
                self._active_experiment_id = None
                self._cancel_requested = False

    def cancel_experiment(self, experiment_id: str) -> ExperimentSummary:
        with self._lock:
            if self._active_experiment_id != experiment_id or self._active_process is None:
                meta = self._read_meta(experiment_id)
                raise HTTPException(
                    status_code=400,
                    detail=f"Experiment '{experiment_id}' is not currently running (status={meta.get('status')}).",
                )
            self._cancel_requested = True
            proc = self._active_process

        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

        meta = self._read_meta(experiment_id)
        return self._to_summary(meta, self.dashboard_dir / experiment_id)


experiment_manager = ExperimentManager()
