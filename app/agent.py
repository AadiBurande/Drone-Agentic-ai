from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict
from zoneinfo import ZoneInfo

from google import genai
from langgraph.graph import END, START, StateGraph

from app.db import (
    get_connection,
    get_frames_for_entity,
    insert_trace,
    list_alerts,
    list_entities,
    query_frames,
)
from app.rules import format_local_hhmm
from app.schemas import Alert, AskResponse, Frame, Trace

DEFAULT_TZ = os.getenv("TIMEZONE", "Asia/Kolkata")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

KNOWN_ZONES = {
    "main_gate": ["main gate", "main_gate", "gate", "entrance"],
    "driveway": ["driveway"],
    "garage": ["garage", "parking bay"],
    "backyard": ["backyard", "rear lawn", "fence"],
    "server_shed": ["server shed", "server_shed", "shed"],
    "rooftop_vault": ["rooftop vault", "rooftop_vault", "rooftop", "vault"],
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "did", "do", "does",
    "in", "on", "at", "to", "of", "for", "from", "by", "with", "about", "during",
    "what", "which", "who", "where", "when", "how", "why", "any", "all", "every",
    "show", "me", "tell", "list", "find", "get", "give", "see", "seen", "spotted",
    "detected", "appeared", "appear", "there", "this", "that", "these", "those",
    "video", "clip", "footage", "log", "logs", "frame", "frames", "event", "events",
    "drone", "camera", "today", "property", "happened", "happen", "activity",
    "many", "times", "time", "visit", "visits", "visited", "enter", "entered",
    "come", "came", "alert", "alerts", "warning", "warnings", "security", "safety",
    "summary", "summarize", "summarise", "object", "objects", "thing", "things",
    "around", "between", "and", "or", "near", "near", "ever", "anyone", "anything",
}


# ---------------------------------------------------------------------------
# 5 SQLite-backed Agent Tools
# ---------------------------------------------------------------------------

def _frame_to_dict(f: Frame, tz_name: str = DEFAULT_TZ) -> dict[str, Any]:
    return {
        "frame_id": f.frame_id,
        "source": f.source,
        "ts_utc": f.ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_ist": format_local_hhmm(f.ts_utc, tz_name),
        "zone": f.zone,
        "description": f.description,
        "unparsed": f.unparsed,
        "detections": [
            {
                "entity_id": d.entity_id,
                "type": d.type,
                "colour": d.colour,
                "make": d.display_make,
                "action": d.action,
                "confidence": d.confidence,
            }
            for d in f.detections
        ],
    }


def tool_list_objects(
    conn: sqlite3.Connection, *, source: Optional[str] = None
) -> dict[str, Any]:
    """List distinct detected objects, counts, zones, and supporting frame IDs."""
    frames = query_frames(conn, source=source, limit=500)
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for f in frames:
        for d in f.detections:
            key = (
                d.type.lower(),
                (d.colour or "").lower(),
                (d.display_make or "").lower(),
            )
            if key not in buckets:
                label_parts = [p for p in [d.colour, d.display_make, d.type] if p]
                buckets[key] = {
                    "type": d.type.lower(),
                    "colour": d.colour,
                    "make": d.display_make,
                    "label": " ".join(label_parts).strip(),
                    "detections_count": 0,
                    "zones": set(),
                    "frame_ids": [],
                    "sources": set(),
                }
            b = buckets[key]
            b["detections_count"] += 1
            b["zones"].add(f.zone)
            b["sources"].add(f.source)
            if f.frame_id not in b["frame_ids"]:
                b["frame_ids"].append(f.frame_id)

    objects_list = []
    all_frame_ids: list[str] = []
    for b in sorted(buckets.values(), key=lambda x: -x["detections_count"]):
        for fid in b["frame_ids"]:
            if fid not in all_frame_ids:
                all_frame_ids.append(fid)
        objects_list.append(
            {
                "type": b["type"],
                "colour": b["colour"],
                "make": b["make"],
                "label": b["label"],
                "detections_count": b["detections_count"],
                "zones": sorted(b["zones"]),
                "sources": sorted(b["sources"]),
                "frame_ids": b["frame_ids"],
            }
        )

    return {
        "tool": "list_objects",
        "source": source,
        "count": len(objects_list),
        "objects": objects_list,
        "frame_ids": all_frame_ids,
    }


def _hhmm_to_min(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def _in_hhmm_window(target_min: int, start_min: int, end_min: int) -> bool:
    if start_min <= end_min:
        return start_min <= target_min <= end_min
    # Wraparound window across midnight (e.g. 22:00 - 06:00)
    return target_min >= start_min or target_min <= end_min


def tool_query_by_time(
    conn: sqlite3.Connection,
    *,
    source: Optional[str] = None,
    ts_from: Optional[str] = None,
    ts_to: Optional[str] = None,
    hhmm_start: Optional[str] = None,
    hhmm_end: Optional[str] = None,
    zone: Optional[str] = None,
    tz_name: str = DEFAULT_TZ,
) -> dict[str, Any]:
    """Query frames by ISO UTC range or IST HH:MM window (supports midnight wraparound)."""
    frames = query_frames(conn, source=source, ts_from=ts_from, ts_to=ts_to, zone=zone, limit=500)
    if hhmm_start and hhmm_end:
        start_m = _hhmm_to_min(hhmm_start)
        end_m = _hhmm_to_min(hhmm_end)
        tz = ZoneInfo(tz_name)
        filtered: list[Frame] = []
        for f in frames:
            lt = f.ts_utc.astimezone(tz)
            t_min = lt.hour * 60 + lt.minute
            if _in_hhmm_window(t_min, start_m, end_m):
                filtered.append(f)
        frames = filtered

    return {
        "tool": "query_by_time",
        "source": source,
        "hhmm_start": hhmm_start,
        "hhmm_end": hhmm_end,
        "zone": zone,
        "count": len(frames),
        "frames": [_frame_to_dict(f, tz_name) for f in frames],
        "frame_ids": [f.frame_id for f in frames],
    }


def _normalize_token(tok: str) -> str:
    t = tok.lower().strip()
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    return t


def tool_query_by_object(
    conn: sqlite3.Connection,
    *,
    query: str,
    source: Optional[str] = None,
    zone: Optional[str] = None,
    tz_name: str = DEFAULT_TZ,
) -> dict[str, Any]:
    """Query frames where detections/descriptions match ALL significant tokens in query."""
    raw_tokens = re.findall(r"[A-Za-z0-9-]+", query.lower())
    tokens = [_normalize_token(t) for t in raw_tokens if t and t not in STOPWORDS]
    if not tokens:
        tokens = [_normalize_token(query.strip())] if query.strip() else []

    frames = query_frames(conn, source=source, zone=zone, limit=500)
    matched: list[Frame] = []

    for f in frames:
        if not tokens:
            matched.append(f)
            continue

        # Build searchable text from structured detections + frame description
        det_blobs = []
        for d in f.detections:
            blob = " ".join(
                p.lower()
                for p in [d.type, d.colour or "", d.make or "", d.action or "", d.position or ""]
                if p
            )
            det_blobs.append(blob)
        full_blob = " ".join(det_blobs + [f.description.lower(), f.zone.lower().replace("_", " ")])

        # Every token must match either a single detection (for multi-word like "blue truck")
        # or the combined detection/frame text.
        if det_blobs and any(all(tok in blob for tok in tokens) for blob in det_blobs):
            matched.append(f)
        elif all(tok in full_blob for tok in tokens):
            matched.append(f)

    return {
        "tool": "query_by_object",
        "query": query,
        "tokens": tokens,
        "source": source,
        "zone": zone,
        "count": len(matched),
        "frames": [_frame_to_dict(f, tz_name) for f in matched],
        "frame_ids": [f.frame_id for f in matched],
    }


def tool_entity_history(
    conn: sqlite3.Connection,
    *,
    query: Optional[str] = None,
    entity_id: Optional[str] = None,
    source: Optional[str] = None,
    tz_name: str = DEFAULT_TZ,
) -> dict[str, Any]:
    """Return tracked entities, visit counts, dwell time, and all supporting frame IDs."""
    entities = list_entities(conn, source=source)
    if entity_id:
        entities = [e for e in entities if e.entity_id == entity_id]
    elif query:
        tokens = [
            _normalize_token(t)
            for t in re.findall(r"[A-Za-z0-9-]+", query.lower())
            if t and t not in STOPWORDS
        ]
        if tokens:
            filtered = []
            for e in entities:
                blob = " ".join(
                    p.lower() for p in [e.entity_id, e.type, e.colour or "", e.label, e.last_zone or ""] if p
                )
                if all(tok in blob for tok in tokens):
                    filtered.append(e)
            entities = filtered

    records: list[dict[str, Any]] = []
    all_frame_ids: list[str] = []
    for e in entities:
        e_frames = get_frames_for_entity(conn, e.entity_id)
        fids = [f.frame_id for f in e_frames]
        for fid in fids:
            if fid not in all_frame_ids:
                all_frame_ids.append(fid)
        records.append(
            {
                "entity_id": e.entity_id,
                "source": e.source,
                "label": e.label,
                "type": e.type,
                "colour": e.colour,
                "visit_count": e.visit_count,
                "dwell_s": e.dwell_s,
                "last_zone": e.last_zone,
                "first_seen_ist": format_local_hhmm(e.first_seen, tz_name),
                "last_seen_ist": format_local_hhmm(e.last_seen, tz_name),
                "frame_ids": fids,
            }
        )

    return {
        "tool": "entity_history",
        "query": query,
        "source": source,
        "count": len(records),
        "entities": records,
        "frame_ids": all_frame_ids,
    }


def tool_get_alerts(
    conn: sqlite3.Connection,
    *,
    source: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    tz_name: str = DEFAULT_TZ,
) -> dict[str, Any]:
    """Retrieve security and safety alerts with recommendations and frame citations."""
    alerts = list_alerts(conn, source=source, severity=severity, status=status)
    items = [
        {
            "alert_id": a.alert_id,
            "source": a.source,
            "rule": a.rule,
            "severity": a.severity.value,
            "entity_id": a.entity_id,
            "frame_id": a.frame_id,
            "zone": a.zone,
            "time_ist": format_local_hhmm(a.ts_utc, tz_name),
            "message": a.message,
            "recommendation": a.recommendation,
            "status": a.status.value,
        }
        for a in alerts
    ]
    fids = [a.frame_id for a in alerts if a.frame_id]
    return {
        "tool": "get_alerts",
        "source": source,
        "count": len(items),
        "alerts": items,
        "frame_ids": fids,
    }


# ---------------------------------------------------------------------------
# LangGraph Multi-Agent State & Nodes (Triage, Q&A, Summary)
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    task: Literal["qa", "triage", "summary"]
    question: str
    source: Optional[str]
    db_path: Optional[str]
    use_llm: bool
    alert_payload: dict[str, Any]
    planned_tools: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    candidate_frames: list[str]
    answer: str
    cited_frames: list[str]
    used_fallback: bool
    triage_output: str
    summary_output: str


def _call_gemini_text(prompt: str, *, model: Optional[str] = None) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")
    resolved_model = model or os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=resolved_model,
        contents=prompt,
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Empty LLM response")
    return text


def _detect_zone_in_text(text_lower: str) -> Optional[str]:
    for zone_key, aliases in KNOWN_ZONES.items():
        if any(alias in text_lower for alias in aliases):
            return zone_key
    return None


def _extract_time_window(text_lower: str) -> tuple[Optional[str], Optional[str]]:
    # Explicit HH:MM times (e.g. "12:00", "23:59", "between 11:50 and 12:05")
    hhmm_matches = re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text_lower)
    if len(hhmm_matches) >= 2:
        h1, m1 = hhmm_matches[0]
        h2, m2 = hhmm_matches[1]
        return f"{int(h1):02d}:{int(m1):02d}", f"{int(h2):02d}:{int(m2):02d}"
    if len(hhmm_matches) == 1:
        h, m = int(hhmm_matches[0][0]), int(hhmm_matches[0][1])
        total = h * 60 + m
        start_m = (total - 2) % 1440
        end_m = (total + 2) % 1440
        return f"{start_m // 60:02d}:{start_m % 60:02d}", f"{end_m // 60:02d}:{end_m % 60:02d}"

    if any(w in text_lower for w in ["midnight", "after hours", "after-hours", "night"]):
        return "22:00", "06:00"
    if "morning" in text_lower:
        return "06:00", "11:59"
    if "afternoon" in text_lower:
        return "12:00", "17:59"
    return None, None


def _extract_object_query(text_lower: str, detected_zone: Optional[str]) -> str:
    cleaned = text_lower
    # Remove explicit HH:MM strings and zone aliases before extracting object keywords
    cleaned = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", " ", cleaned)
    for phrase in [
        "midnight", "after hours", "after-hours", "night", "morning", "afternoon",
        "loitering", "loiterer", "loiter", "battery", "signal", "altitude", "gps",
        "repeated", "unknown", "restricted", "critical", "high", "medium", "low",
    ]:
        cleaned = cleaned.replace(phrase, " ")
    if detected_zone:
        for alias in KNOWN_ZONES.get(detected_zone, []):
            cleaned = cleaned.replace(alias, " ")

    tokens = [
        t for t in re.findall(r"[a-z0-9-]+", cleaned)
        if t not in STOPWORDS and len(t) > 1
    ]
    return " ".join(tokens)


def node_qa_plan(state: AgentState) -> dict[str, Any]:
    """Decide which SQLite tools to invoke for the user's question."""
    question = state.get("question", "").strip()
    source = state.get("source")
    q_lower = question.lower()

    planned: list[dict[str, Any]] = []
    zone = _detect_zone_in_text(q_lower)
    hhmm_start, hhmm_end = _extract_time_window(q_lower)
    obj_query = _extract_object_query(q_lower, zone)

    asks_list_objects = any(
        phrase in q_lower
        for phrase in [
            "what objects",
            "which objects",
            "list objects",
            "all objects",
            "what was in the video",
            "what is in the video",
            "what did the drone see",
            "what was detected",
        ]
    )
    asks_alerts = any(
        w in q_lower
        for w in ["alert", "warning", "loiter", "intruder", "threat", "breach", "battery", "signal", "violation", "suspicious"]
    )
    asks_history = any(
        w in q_lower
        for w in ["how many times", "visit", "dwell", "how long", "history", "return", "twice", "entit"]
    )

    if asks_list_objects and not obj_query:
        planned.append({"tool": "list_objects", "args": {"source": source}})
        return {"planned_tools": planned}

    if asks_alerts:
        planned.append({"tool": "get_alerts", "args": {"source": source}})

    if hhmm_start and hhmm_end:
        planned.append(
            {
                "tool": "query_by_time",
                "args": {
                    "source": source,
                    "hhmm_start": hhmm_start,
                    "hhmm_end": hhmm_end,
                    "zone": zone,
                },
            }
        )

    if obj_query:
        planned.append(
            {
                "tool": "query_by_object",
                "args": {"query": obj_query, "source": source, "zone": zone},
            }
        )
        if asks_history or len(obj_query.split()) <= 3:
            planned.append(
                {
                    "tool": "entity_history",
                    "args": {"query": obj_query, "source": source},
                }
            )
    elif asks_history:
        planned.append({"tool": "entity_history", "args": {"source": source}})
    elif zone and not hhmm_start:
        planned.append({"tool": "query_by_time", "args": {"source": source, "zone": zone}})

    if not planned:
        planned.append({"tool": "list_objects", "args": {"source": source}})
        planned.append({"tool": "get_alerts", "args": {"source": source}})

    return {"planned_tools": planned}


def node_qa_tools(state: AgentState) -> dict[str, Any]:
    """Execute planned SQLite tools and gather grounded evidence and frame IDs."""
    db_path = state.get("db_path")
    planned = state.get("planned_tools", [])
    results: list[dict[str, Any]] = []
    candidate_frames: list[str] = []

    with get_connection(db_path) as conn:
        for call in planned:
            name = call["tool"]
            args = call.get("args", {})
            if name == "list_objects":
                res = tool_list_objects(conn, **args)
            elif name == "query_by_time":
                res = tool_query_by_time(conn, **args)
            elif name == "query_by_object":
                res = tool_query_by_object(conn, **args)
            elif name == "entity_history":
                res = tool_entity_history(conn, **args)
            elif name == "get_alerts":
                res = tool_get_alerts(conn, **args)
            else:
                continue
            results.append(res)
            for fid in res.get("frame_ids", []):
                if fid and fid not in candidate_frames:
                    candidate_frames.append(fid)

    return {"tool_results": results, "candidate_frames": candidate_frames}


def _has_evidence(tool_results: list[dict[str, Any]]) -> bool:
    return any(int(r.get("count", 0)) > 0 for r in tool_results)


def _format_fallback_answer(question: str, tool_results: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Deterministic tool-only answer used when LLM quota is exhausted or disabled."""
    lines: list[str] = []
    cited: list[str] = []

    def add_cite(fid: Optional[str]) -> None:
        if fid and fid not in cited:
            cited.append(fid)

    for res in tool_results:
        tool = res.get("tool")
        count = int(res.get("count", 0))
        if count == 0:
            continue

        if tool == "list_objects":
            parts = []
            for obj in res["objects"][:10]:
                sample_fids = obj["frame_ids"][:3]
                for fid in sample_fids:
                    add_cite(fid)
                cite_str = ", ".join(f"[{fid}]" for fid in sample_fids)
                parts.append(f"{obj['label']} ({obj['detections_count']} sightings, {cite_str})")
            lines.append("Detected objects in the log: " + "; ".join(parts) + ".")

        elif tool == "entity_history":
            for ent in res["entities"][:5]:
                sample_fids = ent["frame_ids"][:4]
                for fid in sample_fids:
                    add_cite(fid)
                cite_str = ", ".join(f"[{fid}]" for fid in sample_fids)
                lines.append(
                    f"Entity {ent['label']} ({ent['entity_id']}): {ent['visit_count']} visit(s), "
                    f"dwell {int(ent['dwell_s'])}s, last zone {ent['last_zone']} "
                    f"({ent['first_seen_ist']}–{ent['last_seen_ist']} IST) {cite_str}."
                )

        elif tool == "get_alerts":
            for al in res["alerts"][:6]:
                add_cite(al.get("frame_id"))
                cite_str = f" [{al['frame_id']}]" if al.get("frame_id") else ""
                lines.append(
                    f"Alert ({al['severity'].upper()} / {al['rule']}): {al['message']}{cite_str} "
                    f"Action: {al['recommendation']}"
                )

        elif tool in ("query_by_object", "query_by_time"):
            frames = res["frames"][:8]
            frame_lines = []
            for fr in frames:
                add_cite(fr["frame_id"])
                frame_lines.append(
                    f"[{fr['frame_id']}] {fr['time_ist']} IST ({fr['zone']}): {fr['description']}"
                )
            lines.append(f"Found {count} matching frame(s): " + " | ".join(frame_lines))

    if not lines:
        return "Not found in the log.", []

    return " ".join(lines), cited


def node_qa_synthesize(state: AgentState) -> dict[str, Any]:
    """Synthesize a strictly grounded answer citing frame IDs, with tool-only fallback."""
    question = state.get("question", "")
    tool_results = state.get("tool_results", [])
    candidate_frames = state.get("candidate_frames", [])
    use_llm = state.get("use_llm", True)

    if not _has_evidence(tool_results):
        return {
            "answer": "Not found in the log.",
            "cited_frames": [],
            "used_fallback": False,
        }

    if not use_llm:
        answer, cited = _format_fallback_answer(question, tool_results)
        return {
            "answer": answer,
            "cited_frames": cited,
            "used_fallback": True,
        }

    prompt = (
        "You are a drone security analyst answering a property owner's question.\n"
        "STRICT RULES:\n"
        "1. Answer ONLY from the JSON tool results below. Do not assume or invent anything.\n"
        "2. Cite exact frame IDs in square brackets like [tt_001] or [ml_005] for every claim.\n"
        "3. If the tool results do not contain the answer, reply exactly: 'Not found in the log.'\n"
        "4. Be concise (2-4 sentences max) and use IST times from the tool results.\n\n"
        f"Question: {question}\n\n"
        f"Tool Results:\n{json.dumps(tool_results, indent=2)[:8000]}\n"
    )

    try:
        answer = _call_gemini_text(prompt)
        if "not found in the log" in answer.lower():
            return {
                "answer": "Not found in the log.",
                "cited_frames": [],
                "used_fallback": False,
            }
        # Only keep citations that actually exist in our SQLite tool results
        cited = [fid for fid in candidate_frames if fid in answer]
        if not cited and candidate_frames:
            cited = candidate_frames[:5]
            answer = f"{answer} ({', '.join(f'[{fid}]' for fid in cited)})"
        return {
            "answer": answer,
            "cited_frames": cited,
            "used_fallback": False,
        }
    except Exception:
        answer, cited = _format_fallback_answer(question, tool_results)
        return {
            "answer": answer,
            "cited_frames": cited,
            "used_fallback": True,
        }


def node_triage(state: AgentState) -> dict[str, Any]:
    """Generate a concise human-readable explanation and recommended action for a rule alert."""
    al = state.get("alert_payload", {})
    rule = al.get("rule", "security_alert")
    severity = str(al.get("severity", "medium")).upper()
    zone = al.get("zone") or "unknown zone"
    msg = al.get("message", "")
    base_rec = al.get("recommendation") or "Review footage and verify site status."
    frame_id = al.get("frame_id")
    use_llm = state.get("use_llm", False)

    cite = f" [{frame_id}]" if frame_id else ""
    deterministic = (
        f"Why it matters: {severity} {rule.replace('_', ' ')} triggered at {zone}{cite}. "
        f"Recommended action: {base_rec}"
    )

    if not use_llm:
        return {"triage_output": deterministic, "used_fallback": True}

    prompt = (
        "You are a security triage assistant. A deterministic rule already raised this alert.\n"
        "Write 2 concise sentences: (1) plain-English explanation of risk, (2) specific next action.\n"
        "Cite the frame_id if present. Do not change the severity or contradict the rule.\n\n"
        f"Alert: {json.dumps(al)}\n"
    )
    try:
        return {"triage_output": _call_gemini_text(prompt), "used_fallback": False}
    except Exception:
        return {"triage_output": deterministic, "used_fallback": True}


def node_summary(state: AgentState) -> dict[str, Any]:
    """Generate a single-sentence operational summary for a video/scenario source."""
    source = state.get("source")
    db_path = state.get("db_path")
    use_llm = state.get("use_llm", False)

    with get_connection(db_path) as conn:
        frames = query_frames(conn, source=source, limit=500)
        entities = list_entities(conn, source=source)
        alerts = list_alerts(conn, source=source)

    if not frames:
        return {"summary_output": f"No logged frames found for {source or 'all sources'}.", "used_fallback": True}

    start_ist = format_local_hhmm(frames[0].ts_utc)
    end_ist = format_local_hhmm(frames[-1].ts_utc)
    zones = sorted({f.zone for f in frames})

    if entities:
        ent_desc = ", ".join(
            f"{e.label} ({e.visit_count} visit{'s' if e.visit_count != 1 else ''})"
            for e in entities[:4]
        )
    else:
        ent_desc = "no tracked objects"

    if alerts:
        top_sev = max(
            alerts,
            key=lambda a: {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(a.severity.value, 0),
        ).severity.value.upper()
        alert_desc = (
            f"raising {len(alerts)} alert(s) (highest: {top_sev} — "
            f"{', '.join(sorted({a.rule for a in alerts}))})"
        )
    else:
        alert_desc = "with 0 security alerts raised"

    deterministic = (
        f"Patrol '{source}' covered {len(frames)} frame(s) across {', '.join(zones)} "
        f"({start_ist}–{end_ist} IST), tracking {ent_desc} and {alert_desc}."
    )

    if not use_llm:
        return {"summary_output": deterministic, "used_fallback": True}

    prompt = (
        "Summarize this drone patrol log in exactly ONE concise sentence for a property owner. "
        "Mention the key objects/entities, time window (IST), and whether any alerts occurred.\n\n"
        f"Facts: {deterministic}\n"
    )
    try:
        return {"summary_output": _call_gemini_text(prompt), "used_fallback": False}
    except Exception:
        return {"summary_output": deterministic, "used_fallback": True}


def _route_task(state: AgentState) -> str:
    task = state.get("task", "qa")
    if task == "triage":
        return "triage_node"
    if task == "summary":
        return "summary_node"
    return "qa_plan"


def build_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("qa_plan", node_qa_plan)
    builder.add_node("qa_tools", node_qa_tools)
    builder.add_node("qa_synthesize", node_qa_synthesize)
    builder.add_node("triage_node", node_triage)
    builder.add_node("summary_node", node_summary)

    builder.add_conditional_edges(
        START,
        _route_task,
        {
            "qa_plan": "qa_plan",
            "triage_node": "triage_node",
            "summary_node": "summary_node",
        },
    )
    builder.add_edge("qa_plan", "qa_tools")
    builder.add_edge("qa_tools", "qa_synthesize")
    builder.add_edge("qa_synthesize", END)
    builder.add_edge("triage_node", END)
    builder.add_edge("summary_node", END)
    return builder.compile()


AGENT_GRAPH = build_agent_graph()


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------

def ask_agent(
    question: str,
    *,
    source: Optional[str] = None,
    db_path: Optional[str | Path] = None,
    use_llm: bool = True,
) -> AskResponse:
    t0 = time.perf_counter()
    final_state = AGENT_GRAPH.invoke(
        {
            "task": "qa",
            "question": question,
            "source": source,
            "db_path": str(db_path) if db_path else None,
            "use_llm": use_llm,
        }
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    answer = final_state.get("answer", "Not found in the log.")
    cited_frames = final_state.get("cited_frames", [])
    used_fallback = bool(final_state.get("used_fallback", False))
    tool_calls_trace = [
        {
            "tool": r.get("tool"),
            "count": r.get("count", 0),
            "frame_ids": r.get("frame_ids", [])[:10],
        }
        for r in final_state.get("tool_results", [])
    ]

    with get_connection(db_path) as conn:
        insert_trace(
            conn,
            Trace(
                ts=datetime.now(timezone.utc),
                node="qa_graph" + (" (fallback)" if used_fallback else ""),
                input=f"[source={source or 'all'}] {question}",
                tool_calls=tool_calls_trace,
                output=answer[:500],
                latency_ms=latency_ms,
            ),
        )

    return AskResponse(
        answer=answer,
        cited_frames=cited_frames,
        used_fallback=used_fallback,
        latency_ms=latency_ms,
    )


def generate_triage(
    alert: Alert,
    *,
    db_path: Optional[str | Path] = None,
    use_llm: bool = False,
) -> str:
    t0 = time.perf_counter()
    final_state = AGENT_GRAPH.invoke(
        {
            "task": "triage",
            "alert_payload": alert.model_dump(mode="json"),
            "use_llm": use_llm,
        }
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    output = final_state.get("triage_output", alert.recommendation or "")

    if db_path is not None:
        with get_connection(db_path) as conn:
            insert_trace(
                conn,
                Trace(
                    ts=datetime.now(timezone.utc),
                    node="triage_node",
                    input=f"{alert.alert_id} ({alert.rule})",
                    tool_calls=[],
                    output=output[:500],
                    latency_ms=latency_ms,
                ),
            )
    return output


def generate_summary(
    source: str,
    *,
    db_path: Optional[str | Path] = None,
    use_llm: bool = False,
) -> str:
    t0 = time.perf_counter()
    final_state = AGENT_GRAPH.invoke(
        {
            "task": "summary",
            "source": source,
            "db_path": str(db_path) if db_path else None,
            "use_llm": use_llm,
        }
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    output = final_state.get("summary_output", "")

    if db_path is not None:
        with get_connection(db_path) as conn:
            insert_trace(
                conn,
                Trace(
                    ts=datetime.now(timezone.utc),
                    node="summary_node",
                    input=f"source={source}",
                    tool_calls=[],
                    output=output[:500],
                    latency_ms=latency_ms,
                ),
            )
    return output