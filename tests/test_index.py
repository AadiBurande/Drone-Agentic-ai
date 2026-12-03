from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.db import get_connection, list_alerts, list_entities, query_frames, reset_db
from app.perception import analyze_with_fallback
from scripts.build_db import ROOT, ingest_scenario


def test_truck_logged_and_query_returns_only_truck_events(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    reset_db(db_file)
    for sf in sorted((ROOT / "data" / "scenarios").glob("*.json")):
        ingest_scenario(sf, db_path=db_file)

    with get_connection(db_file) as conn:
        truck_frames = query_frames(conn, obj="truck")
        assert len(truck_frames) == 4
        assert all(any(d.type == "truck" for d in f.detections) for f in truck_frames)
        assert any(f.description == "Blue Ford F150 spotted at garage, 12:00." for f in truck_frames)

        # Verify seeded scenarios produced expected entities and alerts
        tt_entities = list_entities(conn, source="truck_twice")
        assert len(tt_entities) == 1
        assert tt_entities[0].visit_count == 2

        nd_alerts = list_alerts(conn, source="normal_day")
        assert len(nd_alerts) == 0

        ml_alerts = list_alerts(conn, source="midnight_loiterer")
        assert {a.rule for a in ml_alerts} == {"after_hours_person", "loitering"}


def test_invalid_vlm_json_retries_and_flags_unparsed_without_crashing() -> None:
    calls = {"count": 0}

    def broken_vlm() -> str:
        calls["count"] += 1
        return "Sorry, I cannot output JSON right now, looks like a dark driveway."

    frame = analyze_with_fallback(
        broken_vlm,
        frame_id="clip_001",
        source="real_clip",
        ts_utc=datetime(2026, 12, 3, 6, 30, 0, tzinfo=timezone.utc),
        zone="main_gate",
        retries=1,
    )
    assert calls["count"] == 2  # initial call + 1 retry
    assert frame.unparsed is True
    assert frame.detections == []
    assert "[unparsed]" in frame.description