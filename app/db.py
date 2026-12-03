from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.schemas import Alert, AlertStatus, Detection, Entity, Frame, Severity, Telemetry, Trace

DEFAULT_DB_PATH = "data/seed.db"


def get_db_path() -> Path:
    return Path(os.getenv("DB_PATH", DEFAULT_DB_PATH))


def parse_iso_utc(value: str | datetime) -> datetime:
    """Parse ISO-8601 strings (including trailing 'Z' on Python 3.10) into UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    else:
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_iso_utc(value: str | datetime) -> str:
    return parse_iso_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: Optional[str | Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = DELETE;")
    return conn


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    zone TEXT NOT NULL,
    description TEXT NOT NULL,
    image_path TEXT,
    is_keyframe INTEGER NOT NULL DEFAULT 1,
    telemetry_stale INTEGER NOT NULL DEFAULT 0,
    unparsed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS telemetry (
    telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    altitude_m REAL NOT NULL,
    battery_pct REAL NOT NULL,
    signal REAL NOT NULL,
    zone TEXT NOT NULL,
    is_simulated INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    entity_id TEXT,
    type TEXT NOT NULL,
    colour TEXT,
    make TEXT,
    make_conf REAL NOT NULL DEFAULT 0.0,
    action TEXT,
    position TEXT,
    confidence REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    type TEXT NOT NULL,
    colour TEXT,
    label TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    last_zone TEXT,
    visit_count INTEGER NOT NULL DEFAULT 1,
    dwell_s REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    entity_id TEXT,
    frame_id TEXT,
    zone TEXT,
    ts_utc TEXT NOT NULL,
    message TEXT NOT NULL,
    recommendation TEXT,
    status TEXT NOT NULL DEFAULT 'open'
);

CREATE TABLE IF NOT EXISTS traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    node TEXT NOT NULL,
    input TEXT NOT NULL,
    tool_calls TEXT NOT NULL,
    output TEXT NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS summaries (
    source TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    frame_id UNINDEXED,
    source UNINDEXED,
    zone,
    description,
    objects_text
);

CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts_utc);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_frames_source_ts ON frames(source, ts_utc);
CREATE INDEX IF NOT EXISTS idx_telemetry_source_ts ON telemetry(source, ts_utc);
CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_detections_type ON detections(type);
CREATE INDEX IF NOT EXISTS idx_detections_entity ON detections(entity_id);
CREATE INDEX IF NOT EXISTS idx_entities_source ON entities(source);
CREATE INDEX IF NOT EXISTS idx_alerts_source_ts ON alerts(source, ts_utc);
"""


def init_db(db_path: Optional[str | Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def reset_db(db_path: Optional[str | Path] = None) -> None:
    path = Path(db_path) if db_path else get_db_path()
    if path.exists():
        path.unlink()
    init_db(path)


def insert_telemetry(conn: sqlite3.Connection, item: Telemetry) -> int:
    cur = conn.execute(
        """
        INSERT INTO telemetry (
            source, ts_utc, lat, lon, altitude_m, battery_pct, signal, zone, is_simulated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            item.source,
            to_iso_utc(item.ts_utc),
            item.lat,
            item.lon,
            item.altitude_m,
            item.battery_pct,
            item.signal,
            item.zone,
            int(item.is_simulated),
        ),
    )
    return int(cur.lastrowid)


def _format_objects_text(detections: list[Detection]) -> str:
    parts: list[str] = []
    for d in detections:
        tokens = [d.colour, d.display_make, d.type, d.action, d.position]
        parts.append(" ".join(t for t in tokens if t))
    return " | ".join(parts)


def insert_frame(conn: sqlite3.Connection, frame: Frame) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO frames (
            frame_id, source, ts_utc, zone, description, image_path,
            is_keyframe, telemetry_stale, unparsed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            frame.frame_id,
            frame.source,
            to_iso_utc(frame.ts_utc),
            frame.zone,
            frame.description,
            frame.image_path,
            int(frame.is_keyframe),
            int(frame.telemetry_stale),
            int(frame.unparsed),
        ),
    )
    conn.execute("DELETE FROM detections WHERE frame_id = ?", (frame.frame_id,))
    for det in frame.detections:
        conn.execute(
            """
            INSERT INTO detections (
                frame_id, entity_id, type, colour, make, make_conf, action, position, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                frame.frame_id,
                det.entity_id,
                det.type,
                det.colour,
                det.make,
                det.make_conf,
                det.action,
                det.position,
                det.confidence,
            ),
        )
    conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame.frame_id,))
    conn.execute(
        """
        INSERT INTO frames_fts (frame_id, source, zone, description, objects_text)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            frame.frame_id,
            frame.source,
            frame.zone,
            frame.description,
            _format_objects_text(frame.detections),
        ),
    )


def upsert_entity(conn: sqlite3.Connection, entity: Entity) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO entities (
            entity_id, source, type, colour, label, first_seen, last_seen,
            last_zone, visit_count, dwell_s
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            entity.entity_id,
            entity.source,
            entity.type,
            entity.colour,
            entity.label,
            to_iso_utc(entity.first_seen),
            to_iso_utc(entity.last_seen),
            entity.last_zone,
            entity.visit_count,
            entity.dwell_s,
        ),
    )


def insert_alert(conn: sqlite3.Connection, alert: Alert) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO alerts (
            alert_id, source, rule, severity, entity_id, frame_id, zone,
            ts_utc, message, recommendation, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            alert.alert_id,
            alert.source,
            alert.rule,
            alert.severity.value if isinstance(alert.severity, Severity) else str(alert.severity),
            alert.entity_id,
            alert.frame_id,
            alert.zone,
            to_iso_utc(alert.ts_utc),
            alert.message,
            alert.recommendation,
            alert.status.value if isinstance(alert.status, AlertStatus) else str(alert.status),
        ),
    )


def update_alert_recommendation(
    conn: sqlite3.Connection, alert_id: str, recommendation: str
) -> None:
    conn.execute(
        "UPDATE alerts SET recommendation = ? WHERE alert_id = ?",
        (recommendation, alert_id),
    )


def insert_trace(conn: sqlite3.Connection, trace: Trace) -> int:
    cur = conn.execute(
        """
        INSERT INTO traces (ts, node, input, tool_calls, output, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            to_iso_utc(trace.ts),
            trace.node,
            trace.input,
            json.dumps(trace.tool_calls),
            trace.output,
            trace.latency_ms,
        ),
    )
    return int(cur.lastrowid)


def list_traces(conn: sqlite3.Connection, *, limit: int = 50) -> list[Trace]:
    rows = conn.execute(
        "SELECT * FROM traces ORDER BY trace_id DESC LIMIT ?", (limit,)
    ).fetchall()
    result: list[Trace] = []
    for r in rows:
        try:
            tools = json.loads(r["tool_calls"]) if r["tool_calls"] else []
        except json.JSONDecodeError:
            tools = []
        result.append(
            Trace(
                trace_id=r["trace_id"],
                ts=parse_iso_utc(r["ts"]),
                node=r["node"],
                input=r["input"],
                tool_calls=tools,
                output=r["output"],
                latency_ms=float(r["latency_ms"]),
            )
        )
    return result


def upsert_summary(conn: sqlite3.Connection, source: str, summary: str) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO summaries (source, summary, updated_at)
        VALUES (?, ?, ?)
        """,
        (source, summary, to_iso_utc(datetime.now(timezone.utc))),
    )


def get_summaries(
    conn: sqlite3.Connection, *, source: Optional[str] = None
) -> dict[str, str]:
    if source:
        rows = conn.execute(
            "SELECT source, summary FROM summaries WHERE source = ?", (source,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT source, summary FROM summaries ORDER BY source ASC"
        ).fetchall()
    return {r["source"]: r["summary"] for r in rows}


def list_telemetry(
    conn: sqlite3.Connection, *, source: Optional[str] = None
) -> list[Telemetry]:
    if source:
        rows = conn.execute(
            "SELECT * FROM telemetry WHERE source = ? ORDER BY ts_utc ASC", (source,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM telemetry ORDER BY source ASC, ts_utc ASC"
        ).fetchall()
    return [
        Telemetry(
            telemetry_id=r["telemetry_id"],
            source=r["source"],
            ts_utc=parse_iso_utc(r["ts_utc"]),
            lat=r["lat"],
            lon=r["lon"],
            altitude_m=r["altitude_m"],
            battery_pct=r["battery_pct"],
            signal=r["signal"],
            zone=r["zone"],
            is_simulated=bool(r["is_simulated"]),
        )
        for r in rows
    ]


def _build_fts_query(raw_query: str) -> str:
    """Quote tokens so hyphens/punctuation (e.g. 'F-150') do not break FTS5 MATCH."""
    tokens = re.findall(r"[A-Za-z0-9_.-]+", raw_query)
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens)


def query_frames(
    conn: sqlite3.Connection,
    *,
    source: Optional[str] = None,
    ts_from: Optional[str] = None,
    ts_to: Optional[str] = None,
    obj: Optional[str] = None,
    zone: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = 200,
) -> list[Frame]:
    sql = ["SELECT f.* FROM frames f"]
    where: list[str] = []
    params: list[Any] = []

    if q and q.strip():
        fts_expr = _build_fts_query(q)
        if fts_expr:
            sql.append("JOIN frames_fts fts ON fts.frame_id = f.frame_id")
            where.append("frames_fts MATCH ?")
            params.append(fts_expr)

    if source:
        where.append("f.source = ?")
        params.append(source)

    if ts_from:
        where.append("f.ts_utc >= ?")
        params.append(to_iso_utc(ts_from))

    if ts_to:
        where.append("f.ts_utc <= ?")
        params.append(to_iso_utc(ts_to))

    if zone:
        where.append("LOWER(f.zone) = LOWER(?)")
        params.append(zone)

    if obj and obj.strip():
        pattern = f"%{obj.strip().lower()}%"
        where.append(
            """
            EXISTS (
                SELECT 1 FROM detections d
                WHERE d.frame_id = f.frame_id
                  AND (
                      LOWER(d.type) LIKE ?
                      OR LOWER(COALESCE(d.colour, '')) LIKE ?
                      OR LOWER(COALESCE(d.make, '')) LIKE ?
                  )
            )
            """
        )
        params.extend([pattern, pattern, pattern])

    if where:
        sql.append("WHERE " + " AND ".join(where))

    sql.append("ORDER BY f.ts_utc ASC, f.frame_id ASC LIMIT ?")
    params.append(limit)

    rows = conn.execute(" ".join(sql), params).fetchall()
    if not rows:
        return []

    frame_ids = [r["frame_id"] for r in rows]
    placeholders = ",".join("?" for _ in frame_ids)
    det_rows = conn.execute(
        f"SELECT * FROM detections WHERE frame_id IN ({placeholders}) ORDER BY detection_id ASC",
        frame_ids,
    ).fetchall()

    dets_by_frame: dict[str, list[Detection]] = {fid: [] for fid in frame_ids}
    for d in det_rows:
        dets_by_frame[d["frame_id"]].append(
            Detection(
                detection_id=d["detection_id"],
                frame_id=d["frame_id"],
                entity_id=d["entity_id"],
                type=d["type"],
                colour=d["colour"],
                make=d["make"],
                make_conf=d["make_conf"],
                action=d["action"],
                position=d["position"],
                confidence=d["confidence"],
            )
        )

    return [
        Frame(
            frame_id=r["frame_id"],
            source=r["source"],
            ts_utc=parse_iso_utc(r["ts_utc"]),
            zone=r["zone"],
            description=r["description"],
            image_path=r["image_path"],
            is_keyframe=bool(r["is_keyframe"]),
            telemetry_stale=bool(r["telemetry_stale"]),
            unparsed=bool(r["unparsed"]),
            detections=dets_by_frame.get(r["frame_id"], []),
        )
        for r in rows
    ]


def get_db_counts(conn: sqlite3.Connection) -> dict[str, Any]:
    tables = ["frames", "telemetry", "detections", "entities", "alerts", "traces"]
    counts: dict[str, Any] = {
        t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables
    }
    sources = [
        r[0]
        for r in conn.execute("SELECT DISTINCT source FROM frames ORDER BY source ASC").fetchall()
    ]
    counts["sources"] = sources
    return counts


def list_entities(conn: sqlite3.Connection, *, source: Optional[str] = None) -> list[Entity]:
    if source:
        rows = conn.execute(
            "SELECT * FROM entities WHERE source = ? ORDER BY first_seen ASC", (source,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM entities ORDER BY first_seen ASC").fetchall()
    return [
        Entity(
            entity_id=r["entity_id"],
            source=r["source"],
            type=r["type"],
            colour=r["colour"],
            label=r["label"],
            first_seen=parse_iso_utc(r["first_seen"]),
            last_seen=parse_iso_utc(r["last_seen"]),
            last_zone=r["last_zone"],
            visit_count=r["visit_count"],
            dwell_s=r["dwell_s"],
        )
        for r in rows
    ]


def get_entity(conn: sqlite3.Connection, entity_id: str) -> Optional[Entity]:
    r = conn.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
    if not r:
        return None
    return Entity(
        entity_id=r["entity_id"],
        source=r["source"],
        type=r["type"],
        colour=r["colour"],
        label=r["label"],
        first_seen=parse_iso_utc(r["first_seen"]),
        last_seen=parse_iso_utc(r["last_seen"]),
        last_zone=r["last_zone"],
        visit_count=r["visit_count"],
        dwell_s=r["dwell_s"],
    )


def list_alerts(
    conn: sqlite3.Connection,
    *,
    source: Optional[str] = None,
    status: Optional[str] = None,
    severity: Optional[str] = None,
    entity_id: Optional[str] = None,
) -> list[Alert]:
    sql = ["SELECT * FROM alerts"]
    where: list[str] = []
    params: list[Any] = []
    if source:
        where.append("source = ?")
        params.append(source)
    if status:
        where.append("LOWER(status) = LOWER(?)")
        params.append(status)
    if severity:
        where.append("LOWER(severity) = LOWER(?)")
        params.append(severity)
    if entity_id:
        where.append("entity_id = ?")
        params.append(entity_id)
    if where:
        sql.append("WHERE " + " AND ".join(where))
    sql.append("ORDER BY ts_utc ASC, alert_id ASC")

    rows = conn.execute(" ".join(sql), params).fetchall()
    return [
        Alert(
            alert_id=r["alert_id"],
            source=r["source"],
            rule=r["rule"],
            severity=Severity(r["severity"]),
            entity_id=r["entity_id"],
            frame_id=r["frame_id"],
            zone=r["zone"],
            ts_utc=parse_iso_utc(r["ts_utc"]),
            message=r["message"],
            recommendation=r["recommendation"],
            status=AlertStatus(r["status"]),
        )
        for r in rows
    ]


def update_alert_status(conn: sqlite3.Connection, alert_id: str, status: AlertStatus) -> Optional[Alert]:
    cur = conn.execute(
        "UPDATE alerts SET status = ? WHERE alert_id = ?",
        (status.value, alert_id),
    )
    if cur.rowcount == 0:
        return None
    r = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
    return Alert(
        alert_id=r["alert_id"],
        source=r["source"],
        rule=r["rule"],
        severity=Severity(r["severity"]),
        entity_id=r["entity_id"],
        frame_id=r["frame_id"],
        zone=r["zone"],
        ts_utc=parse_iso_utc(r["ts_utc"]),
        message=r["message"],
        recommendation=r["recommendation"],
        status=AlertStatus(r["status"]),
    )


def get_frames_for_entity(conn: sqlite3.Connection, entity_id: str) -> list[Frame]:
    rows = conn.execute(
        """
        SELECT DISTINCT f.frame_id FROM frames f
        JOIN detections d ON d.frame_id = f.frame_id
        WHERE d.entity_id = ?
        ORDER BY f.ts_utc ASC
        """,
        (entity_id,),
    ).fetchall()
    if not rows:
        return []
    frame_ids = {r["frame_id"] for r in rows}
    all_frames = query_frames(conn, limit=1000)
    return [f for f in all_frames if f.frame_id in frame_ids]