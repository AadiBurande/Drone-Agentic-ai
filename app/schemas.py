from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


def _ensure_utc(value: datetime) -> datetime:
    """Normalize naive datetimes to UTC and convert aware datetimes to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertStatus(str, Enum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    DISMISSED = "dismissed"
    ESCALATED = "escalated"


class Telemetry(BaseModel):
    telemetry_id: Optional[int] = None
    source: str
    ts_utc: datetime
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float = Field(..., ge=0.0, le=100.0)
    signal: float = Field(..., ge=0.0, le=100.0, description="Signal strength percentage")
    zone: str
    is_simulated: bool = True

    @field_validator("ts_utc")
    @classmethod
    def normalize_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class VLMObject(BaseModel):
    """Single detected object returned by the VLM."""
    type: str
    colour: Optional[str] = None
    make: Optional[str] = None
    make_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    action: Optional[str] = None
    position: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("position", mode="before")
    @classmethod
    def coerce_position(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, list):
            return ", ".join(str(x) for x in v)
        return str(v)

    @field_validator("make_confidence", "confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, v: Any) -> float:
        if v is None:
            return 0.0
        return float(v)


class VLMFrameOutput(BaseModel):
    """Strict JSON contract expected from the Vision-Language Model."""
    description: str
    objects: list[VLMObject] = Field(default_factory=list)


class Detection(BaseModel):
    detection_id: Optional[int] = None
    frame_id: str
    entity_id: Optional[str] = None
    type: str
    colour: Optional[str] = None
    make: Optional[str] = None
    make_conf: float = Field(default=0.0, ge=0.0, le=1.0)
    action: Optional[str] = None
    position: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def display_make(self) -> Optional[str]:
        """Use exact make only at confidence >= 0.8; otherwise prefix with 'likely'."""
        if not self.make:
            return None
        return self.make if self.make_conf >= 0.8 else f"likely {self.make}"


class Frame(BaseModel):
    frame_id: str
    source: str
    ts_utc: datetime
    zone: str
    description: str
    image_path: Optional[str] = None
    is_keyframe: bool = True
    telemetry_stale: bool = False
    unparsed: bool = False
    detections: list[Detection] = Field(default_factory=list)

    @field_validator("ts_utc")
    @classmethod
    def normalize_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class Entity(BaseModel):
    entity_id: str
    source: str
    type: str
    colour: Optional[str] = None
    label: str
    first_seen: datetime
    last_seen: datetime
    last_zone: Optional[str] = None
    visit_count: int = Field(default=1, ge=1)
    dwell_s: float = Field(default=0.0, ge=0.0)

    @field_validator("first_seen", "last_seen")
    @classmethod
    def normalize_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class Alert(BaseModel):
    alert_id: str
    source: str
    rule: str
    severity: Severity
    entity_id: Optional[str] = None
    frame_id: Optional[str] = None
    zone: Optional[str] = None
    ts_utc: datetime
    message: str
    recommendation: Optional[str] = None
    status: AlertStatus = AlertStatus.OPEN

    @field_validator("ts_utc")
    @classmethod
    def normalize_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class Trace(BaseModel):
    trace_id: Optional[int] = None
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    node: str
    input: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    output: str
    latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("ts")
    @classmethod
    def normalize_ts(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


# --- API Request / Response Contracts ---

class AlertActionRequest(BaseModel):
    status: AlertStatus


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    source: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    cited_frames: list[str] = Field(default_factory=list)
    used_fallback: bool = False
    latency_ms: float = 0.0