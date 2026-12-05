"""FastAPI REST + WebSocket backend for UAV AERO-TWIN V3."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config_loader import (
    CONFIG_DIR,
    DASHBOARD_DIR,
    DATA_DIR,
    load_advisories,
    load_cusum_config,
    load_hotspots,
    load_limits,
    load_metrics_config,
)
from .model_adapter import EngineTwinService
from .monitors import simulate_mission
from .schemas import (
    HealthResponse,
    MissionRequest,
    MissionResponse,
    RunsListResponse,
)

app = FastAPI(
    title="UAV AERO-TWIN V3 API",
    description="Digital Twin Framework for an Aero-Piston Engine in MALE UAV Applications (SARF V3)",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: EngineTwinService | None = None


def get_service() -> EngineTwinService:
    global _service
    if _service is None:
        _service = EngineTwinService()
    return _service


@app.get("/api/health", response_model=HealthResponse)
def api_health() -> HealthResponse:
    svc = get_service()
    limits = load_limits(svc.config_dir)
    variant = "MOCK" if svc.mock_mode else svc._shared_artifact["variant"]
    return HealthResponse(
        status="ok",
        model_variant=variant,
        model_loaded=True,
        mock_mode=svc.mock_mode,
        data_notice="All data is SYNTHETIC and output is ADVISORY ONLY.",
        model_notice="Model scores are UNCALIBRATED. Misfire-related vibration anomaly is not a real misfire diagnosis.",
        probabilities_calibrated=False,
        limits_configured=any(v is not None for v in limits.values()),
    )


@app.get("/api/runs", response_model=RunsListResponse)
def api_runs() -> RunsListResponse:
    svc = get_service()
    m = svc.repo.manifest
    return RunsListResponse(
        data_notice=m["data_notice"],
        featured_test=m["featured_test"],
        featured_robustness=m["featured_robustness"],
        training_ranges=m["training_ranges"],
        runs=m["runs"],
    )


@app.get("/api/metrics")
def api_metrics() -> dict[str, Any]:
    return load_metrics_config(CONFIG_DIR)


@app.get("/api/comparison")
def api_comparison() -> dict[str, Any]:
    path = DATA_DIR / "monitor_comparison.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="monitor_comparison.json not found. Run scripts/compare_monitors.py first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/config")
def api_config() -> dict[str, Any]:
    svc = get_service()
    limits = load_limits(svc.config_dir)
    return {
        "limits": limits,
        "limits_configured": any(v is not None for v in limits.values()),
        "advisories": load_advisories(svc.config_dir),
        "hotspots": load_hotspots(svc.config_dir),
        "cusum": load_cusum_config(svc.config_dir),
        "training_ranges": svc.repo.manifest["training_ranges"],
    }


@app.post("/api/mission", response_model=MissionResponse)
def api_mission(req: MissionRequest) -> MissionResponse:
    svc = get_service()
    if svc.mock_mode:
        raise HTTPException(status_code=503, detail="Mission simulator unavailable in mock mode")
    limits = load_limits(svc.config_dir)
    result = simulate_mission(
        segments=[s.model_dump() for s in req.segments],
        reference=svc._shared_artifact["reference"],
        training_ranges=svc.repo.manifest["training_ranges"],
        limits=limits,
        initial_temp_c=req.initial_temp_c,
    )
    return MissionResponse(**result)


@app.websocket("/ws/replay")
async def ws_replay(websocket: WebSocket) -> None:
    await websocket.accept()
    svc = get_service()
    session = svc.create_session()
    playing = False
    speed = 1  # 1 | 5 | 20 samples per simulated-second pace

    async def send_sample(payload: dict[str, Any]) -> None:
        await websocket.send_json({"type": "sample", "data": payload})

    async def send_state() -> None:
        await websocket.send_json({
            "type": "state",
            "run_id": session.run_id,
            "t": session.t,
            "duration_s": session.duration_s,
            "playing": playing,
            "speed": speed,
            "meta": session._meta,
        })

    # Send initial state and first sample (t=0) on connect
    first = session.step()
    await send_state()
    if first is not None:
        await send_sample(first)

    try:
        while True:
            timeout = (1.0 / speed) if playing else None
            try:
                raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=timeout)
            except asyncio.TimeoutError:
                if playing:
                    sample = session.step()
                    if sample is None:
                        playing = False
                        await send_state()
                    else:
                        await send_sample(sample)
                continue

            try:
                cmd = json.loads(raw_msg)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON command"})
                continue

            action = cmd.get("action")
            if action == "load":
                run_id = cmd.get("run_id")
                try:
                    session.load_run(str(run_id))
                    playing = False
                    first_sample = session.step()
                    await send_state()
                    if first_sample is not None:
                        await send_sample(first_sample)
                except KeyError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
            elif action == "play":
                if not session.has_next():
                    session.reset()
                playing = True
                await send_state()
            elif action == "pause":
                playing = False
                await send_state()
            elif action == "step":
                playing = False
                sample = session.step()
                await send_state()
                if sample is not None:
                    await send_sample(sample)
            elif action == "speed":
                req_speed = int(cmd.get("speed", 1))
                if req_speed not in (1, 5, 20):
                    await websocket.send_json({"type": "error", "message": "Speed must be 1, 5, or 20"})
                else:
                    speed = req_speed
                    await send_state()
            elif action == "seek":
                playing = False
                target_t = int(cmd.get("t", 0))
                sample = session.seek(target_t)
                await send_state()
                await send_sample(sample)
            elif action == "reset":
                playing = False
                session.reset()
                first_sample = session.step()
                await send_state()
                if first_sample is not None:
                    await send_sample(first_sample)
            else:
                await websocket.send_json({"type": "error", "message": f"Unknown action: {action}"})
    except WebSocketDisconnect:
        return


# Serve built frontend bundle when available (no CDN/internet at runtime)
FRONTEND_DIST = DASHBOARD_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
