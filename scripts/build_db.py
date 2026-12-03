from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db import get_connection, get_db_counts, get_db_path, insert_frame, insert_telemetry, parse_iso_utc, reset_db
from app.schemas import Detection, Frame, Telemetry

MAX_TELEMETRY_GAP_S = 2.0


def match_nearest_telemetry(
    frame_ts: str, telemetry_rows: list[Telemetry]
) -> tuple[Optional[Telemetry], bool]:
    """Return nearest telemetry within 2s; otherwise (None, True) for telemetry_stale."""
    if not telemetry_rows:
        return None, True

    target = parse_iso_utc(frame_ts)
    best: Optional[Telemetry] = None
    best_delta = float("inf")
    for sample in telemetry_rows:
        delta = abs((sample.ts_utc - target).total_seconds())
        if delta < best_delta:
            best_delta = delta
            best = sample

    if best is None or best_delta > MAX_TELEMETRY_GAP_S:
        return None, True
    return best, False


def ingest_scenario(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload["source"]

    telemetry_models = [
        Telemetry(source=source, **row) for row in payload.get("telemetry", [])
    ]

    with get_connection() as conn:
        for t in telemetry_models:
            insert_telemetry(conn, t)

        for raw_frame in payload.get("frames", []):
            matched_tel, is_stale = match_nearest_telemetry(raw_frame["ts_utc"], telemetry_models)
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
            insert_frame(conn, frame)


def main() -> None:
    load_dotenv()
    db_path = get_db_path()
    reset_db(db_path)

    scenario_dir = ROOT / "data" / "scenarios"
    scenario_files = sorted(scenario_dir.glob("*.json"))
    if not scenario_files:
        print(f"No scenario files found in {scenario_dir}")
        sys.exit(1)

    for sf in scenario_files:
        ingest_scenario(sf)
        print(f"Ingested scenario: {sf.name}")

    with get_connection(db_path) as conn:
        counts = get_db_counts(conn)
    print(f"Database ready at {db_path}: {counts}")


if __name__ == "__main__":
    main()