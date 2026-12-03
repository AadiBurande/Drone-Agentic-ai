from __future__ import annotations

from datetime import datetime, timezone

from app.memory import EntityMemory
from app.schemas import Detection, Frame


def _frame(fid: str, minute: int, second: int, zone: str, dets: list[Detection]) -> Frame:
    return Frame(
        frame_id=fid,
        source="test",
        ts_utc=datetime(2026, 12, 3, 6, minute, second, tzinfo=timezone.utc),
        zone=zone,
        description=f"Frame {fid} at {zone}",
        detections=dets,
    )


def _blue_truck(fid: str, make_conf: float = 0.92) -> Detection:
    return Detection(
        frame_id=fid,
        type="truck",
        colour="blue",
        make="Ford F150",
        make_conf=make_conf,
        action="parked",
        confidence=0.95,
    )


def test_truck_enters_twice_counts_two_visits() -> None:
    mem = EntityMemory(source="truck_twice", departure_missed_looks=2, coverage_aware=True)
    mem.process_frame(_frame("f1", 20, 0, "garage", [_blue_truck("f1")]))
    # Two consecutive empty checks of garage -> confirmed departed
    mem.process_frame(_frame("f2", 21, 0, "garage", []))
    mem.process_frame(_frame("f3", 22, 0, "garage", []))
    # Returns at 12:00 IST (06:30 UTC)
    mem.process_frame(_frame("f4", 30, 0, "garage", [_blue_truck("f4")]))

    entities = mem.all_entities()
    assert len(entities) == 1
    assert entities[0].visit_count == 2
    assert entities[0].label == "Blue Ford F150"


def test_drone_looks_away_and_back_keeps_single_visit() -> None:
    # Coverage-aware memory: looking at backyard does NOT mark garage truck departed
    aware = EntityMemory(source="aware", departure_missed_looks=2, coverage_aware=True)
    aware.process_frame(_frame("f1", 20, 0, "garage", [_blue_truck("f1")]))
    aware.process_frame(_frame("f2", 20, 30, "backyard", []))
    aware.process_frame(_frame("f3", 21, 0, "main_gate", []))
    aware.process_frame(_frame("f4", 21, 30, "garage", [_blue_truck("f4")]))
    assert aware.all_entities()[0].visit_count == 1

    # Naive baseline without coverage-awareness falsely increments to 2 visits
    naive = EntityMemory(source="naive", coverage_aware=False)
    naive.process_frame(_frame("f1", 20, 0, "garage", [_blue_truck("f1")]))
    naive.process_frame(_frame("f2", 20, 30, "backyard", []))
    naive.process_frame(_frame("f3", 21, 30, "garage", [_blue_truck("f3")]))
    assert naive.all_entities()[0].visit_count == 2


def test_low_make_confidence_uses_likely_label() -> None:
    mem = EntityMemory(source="low_conf")
    mem.process_frame(_frame("f1", 20, 0, "garage", [_blue_truck("f1", make_conf=0.62)]))
    assert "likely Ford F150" in mem.all_entities()[0].label