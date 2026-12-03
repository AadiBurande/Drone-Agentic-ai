from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.db import (
    get_connection,
    get_db_counts,
    get_db_path,
    get_entity,
    get_frames_for_entity,
    init_db,
    list_alerts,
    list_entities,
    query_frames,
    update_alert_status,
)
from app.schemas import AlertActionRequest

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
KEYFRAMES_DIR = ROOT_DIR / "data" / "keyframes"
KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Drone Security Analyst Agent",
    version="0.3.0",
    description="Structured drone security logs, coverage-aware entity memory, rules engine, and cited Q&A.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/keyframes", StaticFiles(directory=str(KEYFRAMES_DIR)), name="keyframes")


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Drone Security Analyst Agent",
        "status": "running",
        "endpoints": ["/health", "/frames", "/entities", "/alerts", "/stats", "/docs"],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    with get_connection() as conn:
        counts = get_db_counts(conn)
    return {
        "status": "ok",
        "db_path": str(get_db_path()),
        "timezone": os.getenv("TIMEZONE", "Asia/Kolkata"),
        "counts": counts,
    }


@app.get("/frames")
def list_frames(
    source: Optional[str] = Query(default=None),
    ts_from: Optional[str] = Query(default=None, alias="from"),
    ts_to: Optional[str] = Query(default=None, alias="to"),
    obj: Optional[str] = Query(default=None, alias="object"),
    zone: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    try:
        with get_connection() as conn:
            frames = query_frames(
                conn,
                source=source,
                ts_from=ts_from,
                ts_to=ts_to,
                obj=obj,
                zone=zone,
                q=q,
                limit=limit,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid query parameter: {exc}") from exc

    return {
        "count": len(frames),
        "frames": [f.model_dump(mode="json") for f in frames],
    }


@app.get("/entities")
def get_entities(source: Optional[str] = Query(default=None)) -> dict[str, Any]:
    with get_connection() as conn:
        entities = list_entities(conn, source=source)
    return {
        "count": len(entities),
        "entities": [e.model_dump(mode="json") for e in entities],
    }


@app.get("/entities/{entity_id}")
def get_entity_detail(entity_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        entity = get_entity(conn, entity_id)
        if entity is None:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found")
        frames = get_frames_for_entity(conn, entity_id)
        alerts = list_alerts(conn, entity_id=entity_id)
    return {
        "entity": entity.model_dump(mode="json"),
        "frames": [f.model_dump(mode="json") for f in frames],
        "alerts": [a.model_dump(mode="json") for a in alerts],
    }


@app.get("/alerts")
def get_alerts(
    source: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    with get_connection() as conn:
        alerts = list_alerts(conn, source=source, status=status, severity=severity)
    return {
        "count": len(alerts),
        "alerts": [a.model_dump(mode="json") for a in alerts],
    }


@app.post("/alerts/{alert_id}/action")
def act_on_alert(alert_id: str, body: AlertActionRequest) -> dict[str, Any]:
    with get_connection() as conn:
        updated = update_alert_status(conn, alert_id, body.status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found")
    return {"alert": updated.model_dump(mode="json")}


@app.get("/stats")
def get_stats() -> dict[str, Any]:
    with get_connection() as conn:
        counts = get_db_counts(conn)
    stats_file = ROOT_DIR / "data" / "real_clip_stats.json"
    vlm_stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else None
    return {
        "db_counts": counts,
        "vlm_pipeline": vlm_stats,
    }