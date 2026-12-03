from __future__ import annotations

import math
from datetime import datetime, time
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import yaml

from app.memory import TrackedEntityState
from app.schemas import Alert, AlertStatus, Detection, Frame, Severity, Telemetry

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = ROOT / "config" / "rules.yaml"
DEFAULT_ZONES_PATH = ROOT / "config" / "zones.yaml"


def _parse_hhmm(value: str) -> time:
    hour_s, minute_s = value.strip().split(":")
    return time(int(hour_s), int(minute_s))


def is_night_time(
    ts_utc: datetime,
    *,
    tz_name: str = "Asia/Kolkata",
    night_start: str = "22:00",
    night_end: str = "06:00",
) -> bool:
    """Evaluate wraparound night window (t >= 22:00 or t < 06:00) in local timezone."""
    local_t = ts_utc.astimezone(ZoneInfo(tz_name)).time()
    start_t = _parse_hhmm(night_start)
    end_t = _parse_hhmm(night_end)
    if start_t > end_t:
        return local_t >= start_t or local_t < end_t
    return start_t <= local_t < end_t


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in meters between two WGS84 coordinates."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def format_local_hhmm(ts_utc: datetime, tz_name: str = "Asia/Kolkata") -> str:
    return ts_utc.astimezone(ZoneInfo(tz_name)).strftime("%H:%M")


class RuleEngine:
    """Deterministic YAML-driven security and safety rule engine."""

    def __init__(
        self,
        rules_path: Path = DEFAULT_RULES_PATH,
        zones_path: Path = DEFAULT_ZONES_PATH,
    ) -> None:
        self.rules_cfg: dict[str, Any] = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
        zones_raw: dict[str, Any] = yaml.safe_load(zones_path.read_text(encoding="utf-8"))
        self.zones_cfg: dict[str, Any] = zones_raw.get("zones", {})

        self.tz_name: str = self.rules_cfg.get("timezone", "Asia/Kolkata")
        self.dedup_cooldown_s: float = float(self.rules_cfg.get("dedup_cooldown_s", 600))
        self.vehicle_types: set[str] = {t.lower() for t in self.rules_cfg.get("vehicle_types", [])}
        self.allow_list: list[dict[str, str]] = self.rules_cfg.get("allow_list", [])
        self.rules: dict[str, dict[str, Any]] = self.rules_cfg.get("rules", {})

        self._last_fired: dict[tuple[str, str, str], datetime] = {}
        self._alert_seq = 0
        self._prev_telemetry: Optional[Telemetry] = None

    def _is_vehicle(self, obj_type: str) -> bool:
        return obj_type.strip().lower() in self.vehicle_types

    def _is_allow_listed(self, det: Detection) -> bool:
        det_type = det.type.strip().lower()
        det_colour = (det.colour or "").strip().lower()
        det_make = (det.make or "").strip().lower()
        for allowed in self.allow_list:
            if allowed.get("type", "").strip().lower() != det_type:
                continue
            if allowed.get("colour") and allowed["colour"].strip().lower() != det_colour:
                continue
            if allowed.get("make") and allowed["make"].strip().lower() != det_make:
                continue
            return True
        return False

    def _is_restricted_zone(self, zone: str) -> bool:
        cfg = self.zones_cfg.get(zone.strip().lower(), {})
        return bool(cfg.get("restricted", False))

    def _emit_if_allowed(
        self,
        *,
        source: str,
        rule: str,
        severity: Severity,
        entity_id: Optional[str],
        frame_id: Optional[str],
        zone: Optional[str],
        ts_utc: datetime,
        message: str,
        recommendation: str,
    ) -> Optional[Alert]:
        dedup_key = (rule, entity_id or "drone", (zone or "unknown").lower())
        last_ts = self._last_fired.get(dedup_key)
        if last_ts is not None:
            elapsed = (ts_utc - last_ts).total_seconds()
            if elapsed < self.dedup_cooldown_s:
                return None

        self._last_fired[dedup_key] = ts_utc
        self._alert_seq += 1
        return Alert(
            alert_id=f"{source}_al_{self._alert_seq:03d}",
            source=source,
            rule=rule,
            severity=severity,
            entity_id=entity_id,
            frame_id=frame_id,
            zone=zone,
            ts_utc=ts_utc,
            message=message,
            recommendation=recommendation,
            status=AlertStatus.OPEN,
        )

    def evaluate_telemetry(
        self,
        telemetry: Telemetry,
        *,
        frame_id: Optional[str] = None,
    ) -> list[Alert]:
        """Evaluate drone health/safety rules on a telemetry sample."""
        alerts: list[Alert] = []
        ts = telemetry.ts_utc
        local_hhmm = format_local_hhmm(ts, self.tz_name)

        # 1. Low battery
        lb = self.rules.get("low_battery", {})
        if lb.get("enabled", True) and telemetry.battery_pct < float(lb.get("threshold_pct", 20.0)):
            alert = self._emit_if_allowed(
                source=telemetry.source,
                rule="low_battery",
                severity=Severity(lb.get("severity", "high")),
                entity_id=None,
                frame_id=frame_id,
                zone=telemetry.zone,
                ts_utc=ts,
                message=f"Drone battery critically low ({telemetry.battery_pct:.1f}%) at {telemetry.zone}, {local_hhmm}.",
                recommendation="Initiate Return-to-Home (RTH) immediately and swap battery pack.",
            )
            if alert:
                alerts.append(alert)

        # 2. Signal loss (telemetry signal dropped below threshold)
        sl = self.rules.get("signal_loss", {})
        if sl.get("enabled", True) and telemetry.signal < float(sl.get("min_signal_pct", 5.0)):
            alert = self._emit_if_allowed(
                source=telemetry.source,
                rule="signal_loss",
                severity=Severity(sl.get("severity", "critical")),
                entity_id=None,
                frame_id=frame_id,
                zone=telemetry.zone,
                ts_utc=ts,
                message=f"Drone telemetry link lost (signal {telemetry.signal:.1f}%) at {telemetry.zone}, {local_hhmm}.",
                recommendation="Verify ground station link and activate failsafe hover/RTH.",
            )
            if alert:
                alerts.append(alert)

        # 3. Altitude breach
        ab = self.rules.get("altitude_breach", {})
        if ab.get("enabled", True):
            min_alt = float(ab.get("min_altitude_m", 3.0))
            max_alt = float(ab.get("max_altitude_m", 50.0))
            if telemetry.altitude_m < min_alt or telemetry.altitude_m > max_alt:
                alert = self._emit_if_allowed(
                    source=telemetry.source,
                    rule="altitude_breach",
                    severity=Severity(ab.get("severity", "high")),
                    entity_id=None,
                    frame_id=frame_id,
                    zone=telemetry.zone,
                    ts_utc=ts,
                    message=f"Drone altitude {telemetry.altitude_m:.1f}m outside safe band ({min_alt:.0f}-{max_alt:.0f}m) at {telemetry.zone}, {local_hhmm}.",
                    recommendation="Stabilize flight altitude within geofenced corridor.",
                )
                if alert:
                    alerts.append(alert)

        # 4. GPS jump
        gj = self.rules.get("gps_jump", {})
        if gj.get("enabled", True) and self._prev_telemetry is not None:
            dt = (ts - self._prev_telemetry.ts_utc).total_seconds()
            if dt > 0:
                dist_m = haversine_m(
                    self._prev_telemetry.lat,
                    self._prev_telemetry.lon,
                    telemetry.lat,
                    telemetry.lon,
                )
                speed_mps = dist_m / dt
                max_speed = float(gj.get("max_speed_mps", 25.0))
                if speed_mps > max_speed:
                    alert = self._emit_if_allowed(
                        source=telemetry.source,
                        rule="gps_jump",
                        severity=Severity(gj.get("severity", "medium")),
                        entity_id=None,
                        frame_id=frame_id,
                        zone=telemetry.zone,
                        ts_utc=ts,
                        message=f"Anomalous GPS jump detected ({speed_mps:.1f} m/s implied speed) at {telemetry.zone}, {local_hhmm}.",
                        recommendation="Check GPS lock for spoofing or multipath interference; switch to visual hold.",
                    )
                    if alert:
                        alerts.append(alert)

        self._prev_telemetry = telemetry
        return alerts

    def evaluate_frame(
        self,
        frame: Frame,
        seen_states: list[TrackedEntityState],
        *,
        telemetry_gap_s: Optional[float] = None,
    ) -> list[Alert]:
        """Evaluate security rules on frame detections and entity memory states."""
        alerts: list[Alert] = []
        ts = frame.ts_utc
        local_hhmm = format_local_hhmm(ts, self.tz_name)

        # Signal loss based on missing telemetry gap > 10s
        sl = self.rules.get("signal_loss", {})
        max_gap = float(sl.get("max_gap_s", 10.0))
        if sl.get("enabled", True) and telemetry_gap_s is not None and telemetry_gap_s > max_gap:
            alert = self._emit_if_allowed(
                source=frame.source,
                rule="signal_loss",
                severity=Severity(sl.get("severity", "critical")),
                entity_id=None,
                frame_id=frame.frame_id,
                zone=frame.zone,
                ts_utc=ts,
                message=f"No telemetry received for {telemetry_gap_s:.1f}s (limit {max_gap:.0f}s) near {frame.zone}, {local_hhmm}.",
                recommendation="Check drone telemetry link and verify last known coordinates.",
            )
            if alert:
                alerts.append(alert)

        ah = self.rules.get("after_hours_person", {})
        night = is_night_time(
            ts,
            tz_name=self.tz_name,
            night_start=ah.get("night_start", "22:00"),
            night_end=ah.get("night_end", "06:00"),
        )

        state_by_id = {s.entity.entity_id: s for s in seen_states}

        for det in frame.detections:
            if not det.entity_id or det.entity_id not in state_by_id:
                continue
            state = state_by_id[det.entity_id]
            entity = state.entity
            obj_type = det.type.strip().lower()

            # 1. After-hours person
            if ah.get("enabled", True) and obj_type == "person" and night:
                alert = self._emit_if_allowed(
                    source=frame.source,
                    rule="after_hours_person",
                    severity=Severity(ah.get("severity", "high")),
                    entity_id=entity.entity_id,
                    frame_id=frame.frame_id,
                    zone=frame.zone,
                    ts_utc=ts,
                    message=f"After-hours {entity.label} detected at {frame.zone}, {local_hhmm}.",
                    recommendation="Verify identity on live feed and dispatch perimeter check if unauthorized.",
                )
                if alert:
                    alerts.append(alert)

            # 2. Loitering
            lt = self.rules.get("loitering", {})
            min_dwell = float(lt.get("min_dwell_s", 120.0))
            if lt.get("enabled", True) and obj_type == "person" and state.zone_dwell_s >= min_dwell:
                sev = Severity(lt.get("night_severity", "critical")) if night else Severity(lt.get("day_severity", "medium"))
                alert = self._emit_if_allowed(
                    source=frame.source,
                    rule="loitering",
                    severity=sev,
                    entity_id=entity.entity_id,
                    frame_id=frame.frame_id,
                    zone=frame.zone,
                    ts_utc=ts,
                    message=f"Loitering alert: {entity.label} remained at {frame.zone} for {int(state.zone_dwell_s)}s at {local_hhmm}.",
                    recommendation="Keep drone locked on subject and notify on-duty security immediately."
                    if night
                    else "Monitor subject for another 60s and confirm visitor purpose.",
                )
                if alert:
                    alerts.append(alert)

            # 3. Restricted zone
            rz = self.rules.get("restricted_zone", {})
            if (
                rz.get("enabled", True)
                and self._is_restricted_zone(frame.zone)
                and (obj_type == "person" or self._is_vehicle(obj_type))
            ):
                alert = self._emit_if_allowed(
                    source=frame.source,
                    rule="restricted_zone",
                    severity=Severity(rz.get("severity", "high")),
                    entity_id=entity.entity_id,
                    frame_id=frame.frame_id,
                    zone=frame.zone,
                    ts_utc=ts,
                    message=f"Restricted zone breach: {entity.label} entered {frame.zone} at {local_hhmm}.",
                    recommendation="Trigger site siren/intercom warning and dispatch security to restricted zone.",
                )
                if alert:
                    alerts.append(alert)

            # 4. Repeated entry (vehicles)
            re_cfg = self.rules.get("repeated_entry", {})
            min_visits = int(re_cfg.get("min_visits", 2))
            if re_cfg.get("enabled", True) and self._is_vehicle(obj_type) and entity.visit_count >= min_visits:
                alert = self._emit_if_allowed(
                    source=frame.source,
                    rule="repeated_entry",
                    severity=Severity(re_cfg.get("severity", "low")),
                    entity_id=entity.entity_id,
                    frame_id=frame.frame_id,
                    zone=frame.zone,
                    ts_utc=ts,
                    message=f"Repeated entry: {entity.label} recorded visit #{entity.visit_count} at {frame.zone}, {local_hhmm}.",
                    recommendation="Cross-check delivery or visitor schedule for recurring vehicle access.",
                )
                if alert:
                    alerts.append(alert)

            # 5. Unknown vehicle
            uv = self.rules.get("unknown_vehicle", {})
            if uv.get("enabled", True) and self._is_vehicle(obj_type) and not self._is_allow_listed(det):
                alert = self._emit_if_allowed(
                    source=frame.source,
                    rule="unknown_vehicle",
                    severity=Severity(uv.get("severity", "medium")),
                    entity_id=entity.entity_id,
                    frame_id=frame.frame_id,
                    zone=frame.zone,
                    ts_utc=ts,
                    message=f"Unknown vehicle: {entity.label} (not on allow-list) spotted at {frame.zone}, {local_hhmm}.",
                    recommendation="Capture license plate angle and confirm vehicle authorization.",
                )
                if alert:
                    alerts.append(alert)

        return alerts