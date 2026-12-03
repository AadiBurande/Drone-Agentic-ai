from __future__ import annotations

from pathlib import Path

import pytest

from app.agent import (
    ask_agent,
    generate_summary,
    generate_triage,
    tool_entity_history,
    tool_get_alerts,
    tool_list_objects,
    tool_query_by_object,
    tool_query_by_time,
)
from app.db import get_connection, list_alerts, list_traces, reset_db
from scripts.build_db import ROOT, ingest_scenario


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "agent_test.db"
    reset_db(db_file)
    for sf in sorted((ROOT / "data" / "scenarios").glob("*.json")):
        ingest_scenario(sf, db_path=db_file)
    return db_file


def test_tool_list_objects_and_query_by_object(seeded_db: Path) -> None:
    with get_connection(seeded_db) as conn:
        objs = tool_list_objects(conn, source="truck_twice")
        assert objs["count"] == 1
        assert objs["objects"][0]["type"] == "truck"
        assert "tt_007" in objs["frame_ids"]

        trucks = tool_query_by_object(conn, query="blue truck")
        assert trucks["count"] == 4
        assert set(trucks["frame_ids"]) == {"tt_001", "tt_002", "tt_004", "tt_007"}

        missing = tool_query_by_object(conn, query="red truck")
        assert missing["count"] == 0


def test_tool_query_by_time_and_entity_history(seeded_db: Path) -> None:
    with get_connection(seeded_db) as conn:
        night = tool_query_by_time(conn, source="midnight_loiterer", hhmm_start="22:00", hhmm_end="06:00")
        assert night["count"] == 6
        assert "ml_005" in night["frame_ids"]

        noon = tool_query_by_time(conn, source="truck_twice", hhmm_start="11:58", hhmm_end="12:02")
        assert noon["count"] == 1
        assert noon["frame_ids"] == ["tt_007"]

        hist = tool_entity_history(conn, query="truck", source="truck_twice")
        assert hist["count"] == 1
        assert hist["entities"][0]["visit_count"] == 2


def test_qa_cites_frames_and_records_trace_in_fallback_mode(seeded_db: Path) -> None:
    resp = ask_agent("Show all truck events", db_path=seeded_db, use_llm=False)
    assert resp.used_fallback is True
    assert "tt_001" in resp.cited_frames
    assert "tt_007" in resp.cited_frames
    assert "Ford F150" in resp.answer

    with get_connection(seeded_db) as conn:
        traces = list_traces(conn, limit=5)
        assert len(traces) == 1
        assert "qa_graph" in traces[0].node


def test_qa_returns_not_found_for_absent_object(seeded_db: Path) -> None:
    resp = ask_agent("Was there a red bicycle in the video?", db_path=seeded_db, use_llm=False)
    assert resp.answer == "Not found in the log."
    assert resp.cited_frames == []


def test_summary_and_triage_nodes(seeded_db: Path) -> None:
    summary = generate_summary("truck_twice", db_path=seeded_db, use_llm=False)
    assert "truck_twice" in summary
    assert "Blue Ford F150" in summary

    with get_connection(seeded_db) as conn:
        alerts = list_alerts(conn, source="midnight_loiterer")
    assert len(alerts) >= 1
    triage = generate_triage(alerts[0], db_path=seeded_db, use_llm=False)
    assert "Recommended action:" in triage