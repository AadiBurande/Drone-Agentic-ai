from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from app.schemas import Detection, Entity, Frame


@dataclass
class TrackedEntityState:
    entity: Entity
    is_present: bool = True
    missed_in_last_zone: int = 0
    zone_enter_ts: Optional[datetime] = None
    zone_dwell_s: float = 0.0
    best_make: Optional[str] = None
    best_make_conf: float = 0.0
    seen_frames: list[str] = field(default_factory=list)


def _norm(value: Optional[str]) -> str:
    return (value or "unknown").strip().lower()


def build_entity_label(
    obj_type: str,
    colour: Optional[str],
    make: Optional[str],
    make_conf: float,
    make_threshold: float = 0.8,
) -> str:
    colour_str = colour.strip().title() if colour else ""
    type_str = obj_type.strip().lower()

    if make:
        clean_make = make.strip()
        if make_conf >= make_threshold:
            parts = [p for p in [colour_str, clean_make] if p]
            return " ".join(parts)
        parts = [p for p in [colour_str, type_str, f"(likely {clean_make})"] if p]
        return " ".join(parts)

    if type_str == "person" and colour_str:
        # The colour is the clothing colour; never print it as if it described the person.
        return f"Person in {colour_str.lower()} clothing"

    parts = [p for p in [colour_str, type_str] if p]
    return " ".join(parts)


class EntityMemory:
    """Tracks entities across frames with coverage-aware departure logic."""

    def __init__(
        self,
        source: str,
        *,
        departure_missed_looks: int = 2,
        make_confidence_threshold: float = 0.8,
        coverage_aware: bool = True,
    ) -> None:
        self.source = source
        self.departure_missed_looks = departure_missed_looks
        self.make_confidence_threshold = make_confidence_threshold
        self.coverage_aware = coverage_aware
        self._by_key: dict[tuple[str, str], TrackedEntityState] = {}
        self._counter = 0

    def _next_id(self, obj_type: str) -> str:
        self._counter += 1
        prefix = _norm(obj_type)[:3] or "ent"
        return f"{self.source}_{prefix}_{self._counter:03d}"

    def process_frame(self, frame: Frame) -> list[TrackedEntityState]:
        """Update entity memory for a single chronological frame and return seen states."""
        seen_keys: set[tuple[str, str]] = set()
        seen_states: list[TrackedEntityState] = []

        for det in frame.detections:
            key = (_norm(det.type), _norm(det.colour))
            seen_keys.add(key)

            state = self._by_key.get(key)
            if state is None:
                entity_id = self._next_id(det.type)
                label = build_entity_label(
                    det.type,
                    det.colour,
                    det.make,
                    det.make_conf,
                    self.make_confidence_threshold,
                )
                entity = Entity(
                    entity_id=entity_id,
                    source=self.source,
                    type=_norm(det.type),
                    colour=_norm(det.colour) if det.colour else None,
                    label=label,
                    first_seen=frame.ts_utc,
                    last_seen=frame.ts_utc,
                    last_zone=frame.zone,
                    visit_count=1,
                    dwell_s=0.0,
                )
                state = TrackedEntityState(
                    entity=entity,
                    is_present=True,
                    missed_in_last_zone=0,
                    zone_enter_ts=frame.ts_utc,
                    zone_dwell_s=0.0,
                    best_make=det.make,
                    best_make_conf=det.make_conf if det.make else 0.0,
                    seen_frames=[frame.frame_id],
                )
                self._by_key[key] = state
            else:
                # Update make if we get a higher-confidence identification
                if det.make and (det.make_conf >= state.best_make_conf or not state.best_make):
                    state.best_make = det.make
                    state.best_make_conf = det.make_conf
                    state.entity.label = build_entity_label(
                        det.type,
                        det.colour or state.entity.colour,
                        state.best_make,
                        state.best_make_conf,
                        self.make_confidence_threshold,
                    )

                if not state.is_present:
                    # Entity returned after confirmed departure -> new visit
                    state.entity.visit_count += 1
                    state.is_present = True
                    state.zone_enter_ts = frame.ts_utc
                    state.zone_dwell_s = 0.0
                else:
                    delta_s = max(0.0, (frame.ts_utc - state.entity.last_seen).total_seconds())
                    state.entity.dwell_s += delta_s
                    if _norm(frame.zone) == _norm(state.entity.last_zone):
                        if state.zone_enter_ts is None:
                            state.zone_enter_ts = state.entity.last_seen
                        state.zone_dwell_s = max(
                            0.0, (frame.ts_utc - state.zone_enter_ts).total_seconds()
                        )
                    else:
                        state.zone_enter_ts = frame.ts_utc
                        state.zone_dwell_s = 0.0

                state.entity.last_seen = frame.ts_utc
                state.entity.last_zone = frame.zone
                state.missed_in_last_zone = 0
                if frame.frame_id not in state.seen_frames:
                    state.seen_frames.append(frame.frame_id)

            det.entity_id = state.entity.entity_id
            if state not in seen_states:
                seen_states.append(state)

        # Coverage-aware departure check for entities not seen in this frame
        for key, state in self._by_key.items():
            if key in seen_keys or not state.is_present:
                continue

            if self.coverage_aware:
                # Only count a miss when the drone actually inspected the entity's last zone
                if _norm(frame.zone) == _norm(state.entity.last_zone):
                    state.missed_in_last_zone += 1
                    if state.missed_in_last_zone >= self.departure_missed_looks:
                        state.is_present = False
                        state.missed_in_last_zone = 0
                        state.zone_enter_ts = None
                        state.zone_dwell_s = 0.0
            else:
                # Naive baseline: any frame without the entity immediately marks departure
                state.is_present = False
                state.missed_in_last_zone = 0
                state.zone_enter_ts = None
                state.zone_dwell_s = 0.0

        return seen_states

    def all_entities(self) -> list[Entity]:
        return [s.entity for s in self._by_key.values()]

    def get_state(self, entity_id: str) -> Optional[TrackedEntityState]:
        for state in self._by_key.values():
            if state.entity.entity_id == entity_id:
                return state
        return None