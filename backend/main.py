"""FastAPI application entrypoint and WebSocket handlers."""

import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.api import adaptive, allocators, analytics, experiments, gpu, reports, system, telemetry
from backend.core.config import CORS_ORIGINS
from backend.core.security import validate_experiment_id
from backend.services.experiment_manager import experiment_manager
from backend.services.gpu_monitor import get_gpu_metrics

app = FastAPI(
    title="GPU-Aware Memory Management Research Platform",
    version="1.0.0",
    description="Research experiment lab, live GPU telemetry, fragmentation visualizer, and allocator analytics API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system.router)
app.include_router(gpu.router)
app.include_router(allocators.router)
app.include_router(experiments.router)
app.include_router(analytics.router)
app.include_router(reports.router)
app.include_router(telemetry.router)
app.include_router(adaptive.router)


@app.websocket("/ws/gpu")
async def ws_gpu_metrics(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            metrics = await asyncio.to_thread(get_gpu_metrics)
            await websocket.send_json(metrics.model_dump())
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


@app.websocket("/ws/experiments/{experiment_id}")
async def ws_experiment_logs(websocket: WebSocket, experiment_id: str) -> None:
    try:
        validate_experiment_id(experiment_id)
    except Exception:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue = experiment_manager.subscribe(experiment_id, loop)
    try:
        # Send current snapshot on connect
        try:
            logs = experiment_manager.get_logs(experiment_id)
            await websocket.send_json({
                "type": "snapshot",
                "status": logs.status.value,
                "stdout": logs.stdout,
                "stderr": logs.stderr,
            })
        except Exception:
            pass

        while True:
            msg = await queue.get()
            await websocket.send_json(msg)
    except WebSocketDisconnect:
        pass
    finally:
        experiment_manager.unsubscribe(experiment_id, loop, queue)
