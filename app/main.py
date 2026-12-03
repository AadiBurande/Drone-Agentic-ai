from __future__ import annotations

import os
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.db import get_connection, get_db_counts, get_db_path, init_db, query_frames

load_dotenv()

app = FastAPI(
    title="Drone Security Analyst Agent",
    version="0.1.0",
    description="Structured drone security logs, coverage-aware entity memory, rules engine, and cited Q&A.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Drone Security Analyst Agent",
        "status": "running",
        "endpoints": ["/health", "/frames", "/docs"],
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