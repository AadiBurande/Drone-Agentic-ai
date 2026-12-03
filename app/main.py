from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import ask_agent, generate_summary
from app.db import (
    get_connection,
    get_db_counts,
    get_db_path,
    get_entity,
    get_frames_for_entity,
    get_summaries,
    init_db,
    list_alerts,
    list_entities,
    list_telemetry,
    list_traces,
    query_frames,
    update_alert_status,
    upsert_summary,
)
from app.schemas import AlertActionRequest, AskRequest

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "app" / "static"
KEYFRAMES_DIR = ROOT_DIR / "data" / "keyframes"
ZONES_PATH = ROOT_DIR / "config" / "zones.yaml"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)

ASK_RATE_LIMIT_PER_MIN = int(os.getenv("ASK_RATE_LIMIT_PER_MIN", "10"))
_ASK_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(
    title="Drone Security Analyst Agent",
    version="0.5.0",
    description="Structured drone security logs, coverage-aware entity memory, rules engine, and cited Q&A.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/keyframes", StaticFiles(directory=str(KEYFRAMES_DIR)), name="keyframes")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _check_rate_limit(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    bucket = _ASK_RATE_BUCKETS[client_ip]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= ASK_RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({ASK_RATE_LIMIT_PER_MIN} requests/minute on /ask). Please retry shortly.",
        )
    bucket.append(now)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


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


@app.get("/zones")
def get_zones() -> dict[str, Any]:
    if not ZONES_PATH.exists():
        return {"zones": {}}
    raw = yaml.safe_load(ZONES_PATH.read_text(encoding="utf-8")) or {}
    return {"zones": raw.get("zones", {})}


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


@app.get("/summary")
def get_summary(source: Optional[str] = Query(default=None)) -> dict[str, Any]:
    with get_connection() as conn:
        summaries = get_summaries(conn, source=source)
        all_sources = get_db_counts(conn)["sources"]

    missing = (
        [source]
        if (source and source in all_sources and source not in summaries)
        else [s for s in all_sources if not source and s not in summaries]
    )
    for src in missing:
        text = generate_summary(src, db_path=get_db_path(), use_llm=False)
        with get_connection(conn) if False else get_connection() as conn:
            upsert_summary(conn, src, text)
        summaries[src] = text

    if source:
        return {
            "source": source,
            "summary": summaries.get(source, "Not found in the log."),
        }
    return {"summaries": summaries}


@app.post("/ask")
def post_ask(body: AskRequest, request: Request) -> dict[str, Any]:
    _check_rate_limit(request)
    response = ask_agent(
        body.question,
        source=body.source,
        db_path=get_db_path(),
        use_llm=True,
    )
    return response.model_dump(mode="json")


@app.get("/traces")
def get_traces(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    with get_connection() as conn:
        traces = list_traces(conn, limit=limit)
    return {
        "count": len(traces),
        "traces": [t.model_dump(mode="json") for t in traces],
    }


@app.get("/telemetry")
def get_telemetry(source: Optional[str] = Query(default=None)) -> dict[str, Any]:
    with get_connection() as conn:
        rows = list_telemetry(conn, source=source)
    return {
        "count": len(rows),
        "telemetry": [r.model_dump(mode="json") for r in rows],
    }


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