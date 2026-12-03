from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import generate_summary, generate_triage
from app.db import (
    get_connection,
    get_db_counts,
    get_db_path,
    insert_alert,
    insert_frame,
    insert_telemetry,
    list_alerts,
    parse_iso_utc,
    reset_db,
    update_alert_recommendation,
    upsert_entity,
    upsert_summary,
)
from app.memory import EntityMemory
from app.rules import RuleEngine
from app.schemas import Detection, Frame, Telemetry

MAX_TELEMETRY_GAP_S = 2.0


def match_nearest_telemetry(
    frame_ts: str, telemetry_rows: list[Telemetry]
) -> tuple[Optional[Telemetry], bool, Optional[float]]:
    """Return (nearest_telemetry_within_2s, is_stale, nearest_gap_seconds)."""
    if not telemetry_rows:
        return None, True, None

    target = parse_iso_utc(frame_ts)
    best: Optional[Telemetry] = None
    best_delta = float("inf")
    for sample in telemetry_rows:
        delta = abs((sample.ts_utc - target).total_seconds())
        if delta < best_delta:
            best_delta = delta
            best = sample

    if best is None or best_delta > MAX_TELEMETRY_GAP_S:
        return None, True, best_delta
    return best, False, best_delta


def ingest_scenario(path: Path, db_path: Optional[Path] = None) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload["source"]

    telemetry_models = sorted(
        [Telemetry(source=source, **row) for row in payload.get("telemetry", [])],
        key=lambda t: t.ts_utc,
    )

    memory = EntityMemory(source=source)
    engine = RuleEngine()

    with get_connection(db_path) as conn:
        for t in telemetry_models:
            insert_telemetry(conn, t)
            for alert in engine.evaluate_telemetry(t):
                insert_alert(conn, alert)

        raw_frames = sorted(payload.get("frames", []), key=lambda f: parse_iso_utc(f["ts_utc"]))
        for raw_frame in raw_frames:
            matched_tel, is_stale, gap_s = match_nearest_telemetry(raw_frame["ts_utc"], telemetry_models)
            zone = raw_frame.get("zone") or (matched_tel.zone if matched_tel else "unknown")

            detections = [
                Detection(frame_id=raw_frame["frame_id"], **d)
                for d in raw_frame.get("detections", [])
            ]
            frame = Frame(
                frame_id=raw_frame["frame_id"],
                source=source,
                ts_utc=parse_iso_utc(raw_frame["ts_utc"]),
                zone=zone,
                description=raw_frame["description"],
                image_path=raw_frame.get("image_path"),
                is_keyframe=raw_frame.get("is_keyframe", True),
                telemetry_stale=is_stale,
                unparsed=raw_frame.get("unparsed", False),
                detections=detections,
            )

            seen_states = memory.process_frame(frame)
            insert_frame(conn, frame)

            alerts = engine.evaluate_frame(frame, seen_states, telemetry_gap_s=gap_s)
            for alert in alerts:
                insert_alert(conn, alert)

        for entity in memory.all_entities():
            upsert_entity(conn, entity)

    return source


def precompute_triage_and_summaries(db_path: Path, *, use_llm: bool = False) -> None:
    with get_connection(db_path) as conn:
        sources = get_db_counts(conn)["sources"]
        alerts = list_alerts(conn)

    # Precompute triage explanations for seeded alerts
    for alert in alerts:
        triage_text = generate_triage(alert, db_path=db_path, use_llm=use_llm)
        with get_connection(db_path) as conn:
            update_alert_recommendation(conn, alert.alert_id, triage_text)

    # Precompute one-sentence summary per source
    for src in sources:
        summary_text = generate_summary(src, db_path=db_path, use_llm=use_llm)
        with get_connection(db_path) as conn:
            upsert_summary(conn, src, summary_text)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build seeded SQLite DB with memory, rules, triage, and summaries.")
    parser.add_argument("--use-llm", action="store_true", help="Use Gemini to phrase precomputed triage/summaries")
    args = parser.parse_args()

    db_path = get_db_path()
    reset_db(db_path)

    scenario_dir = ROOT / "data" / "scenarios"
    input_files = sorted(scenario_dir.glob("*.json"))
    real_clip_file = ROOT / "data" / "real_clip.json"
    if real_clip_file.exists():
        input_files.append(real_clip_file)

    if not input_files:
        print(f"No scenario files found in {scenario_dir}")
        sys.exit(1)

    for sf in input_files:
        ingest_scenario(sf, db_path=db_path)
        print(f"Ingested source file: {sf.name}")

    precompute_triage_and_summaries(db_path, use_llm=args.use_llm)

    with get_connection(db_path) as conn:
        counts = get_db_counts(conn)
    print(f"Database ready at {db_path}: {counts}")


if __name__ == "__main__":
    main()