from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.memory import EntityMemory
from app.rules import RuleEngine, is_night_time
from app.schemas import Detection, Frame, Severity, Telemetry


def test_night_window_wraparound_in_ist() -> None:
    # 23:59 IST = 18:29 UTC; 00:01 IST = 18:31 UTC; 12:00 IST = 06:30 UTC
    assert is_night_time(datetime(2026, 12, 3, 18, 29, 0, tzinfo=timezone.utc)) is True
    assert is_night_time(datetime(2026, 12, 3, 18, 31, 0, tzinfo=timezone.utc)) is True
    assert is_night_time(datetime(2026, 12, 3, 6, 30, 0, tzinfo=timezone.utc)) is False


def test_midnight_loiterer_raises_critical_loitering_at_0001() -> None:
    mem = EntityMemory(source="midnight")
    engine = RuleEngine()
    alerts = []

    start_utc = datetime(2026, 12, 3, 18, 29, 0, tzinfo=timezone.utc)  # 23:59 IST
    for idx in range(5):  # 23:59:00, 23:59:30, 00:00:00, 00:00:30, 00:01:00 IST
        ts = start_utc + timedelta(seconds=30 * idx)
        fid = f"ml_{idx + 1:03d}"
        frame = Frame(
            frame_id=fid,
            source="midnight",
            ts_utc=ts,
            zone="main_gate",
            description="Person standing at main gate",
            detections=[Detection(frame_id=fid, type="person", colour="black", action="standing", confidence=0.95)],
        )
        seen = mem.process_frame(frame)
        alerts.extend(engine.evaluate_frame(frame, seen, telemetry_gap_s=0.0))

    loiter_alerts = [a for a in alerts if a.rule == "loitering"]
    assert len(loiter_alerts) == 1
    assert loiter_alerts[0].severity == Severity.CRITICAL
    assert loiter_alerts[0].zone == "main_gate"
    assert "00:01" in loiter_alerts[0].message


def test_person_walking_through_raises_no_loitering_alert() -> None:
    mem = EntityMemory(source="day_walk")
    engine = RuleEngine()
    alerts = []

    start_utc = datetime(2026, 12, 3, 4, 30, 0, tzinfo=timezone.utc)  # 10:00 IST
    for idx, zone in enumerate(["main_gate", "driveway", "garage"]):
        fid = f"w_{idx}"
        frame = Frame(
            frame_id=fid,
            source="day_walk",
            ts_utc=start_utc + timedelta(seconds=20 * idx),
            zone=zone,
            description="Person walking through",
            detections=[Detection(frame_id=fid, type="person", colour="grey", action="walking", confidence=0.9)],
        )
        seen = mem.process_frame(frame)
        alerts.extend(engine.evaluate_frame(frame, seen, telemetry_gap_s=0.0))

    assert len(alerts) == 0


def test_40_frames_of_one_person_deduplicates_to_one_alert_per_rule() -> None:
    mem = EntityMemory(source="dedup")
    engine = RuleEngine()
    alerts = []

    start_utc = datetime(2026, 12, 3, 18, 29, 0, tzinfo=timezone.utc)  # 23:59 IST
    for idx in range(40):  # 40 frames spaced 5s apart = 195s total
        fid = f"d_{idx:02d}"
        frame = Frame(
            frame_id=fid,
            source="dedup",
            ts_utc=start_utc + timedelta(seconds=5 * idx),
            zone="main_gate",
            description="Person standing at main gate",
            detections=[Detection(frame_id=fid, type="person", colour="black", action="standing", confidence=0.94)],
        )
        seen = mem.process_frame(frame)
        alerts.extend(engine.evaluate_frame(frame, seen, telemetry_gap_s=0.0))

    rules_fired = [a.rule for a in alerts]
    assert rules_fired.count("after_hours_person") == 1
    assert rules_fired.count("loitering") == 1


def test_low_battery_and_signal_loss_raise_safety_alerts() -> None:
    engine = RuleEngine()
    ts = datetime(2026, 12, 3, 6, 0, 0, tzinfo=timezone.utc)

    low_bat_tel = Telemetry(
        source="safety",
        ts_utc=ts,
        lat=18.5204,
        lon=73.8567,
        altitude_m=15.0,
        battery_pct=14.5,
        signal=90.0,
        zone="garage",
    )
    tel_alerts = engine.evaluate_telemetry(low_bat_tel)
    assert any(a.rule == "low_battery" and a.severity == Severity.HIGH for a in tel_alerts)

    frame = Frame(
        frame_id="sf_001",
        source="safety",
        ts_utc=ts + timedelta(seconds=15),
        zone="garage",
        description="Telemetry gap frame",
        telemetry_stale=True,
        detections=[],
    )
    gap_alerts = engine.evaluate_frame(frame, [], telemetry_gap_s=15.0)
    assert any(a.rule == "signal_loss" and a.severity == Severity.CRITICAL for a in gap_alerts)