from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Callable, Optional

from pydantic import ValidationError

from app.schemas import Detection, Frame, VLMFrameOutput

VLM_SYSTEM_PROMPT = (
    "You are analysing one drone security frame. Return only JSON matching this schema: "
    "description (one sentence), objects [type, colour, make or null, make_confidence 0-1, "
    "action, position, confidence 0-1]. Report only what is visible. Use null when unsure."
)


def _strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def parse_vlm_json(raw_text: str) -> VLMFrameOutput:
    cleaned = _strip_markdown_fences(raw_text)
    payload = json.loads(cleaned)
    return VLMFrameOutput.model_validate(payload)


def analyze_with_fallback(
    call_vlm_fn: Callable[[], str],
    *,
    frame_id: str,
    source: str,
    ts_utc: datetime,
    zone: str,
    image_path: Optional[str] = None,
    retries: int = 1,
) -> Frame:
    """Validate VLM JSON with Pydantic, retry once, then fall back to an unparsed caption."""
    last_raw = ""
    attempts = 1 + max(0, retries)

    for _ in range(attempts):
        last_raw = call_vlm_fn()
        try:
            parsed = parse_vlm_json(last_raw)
            detections = [
                Detection(
                    frame_id=frame_id,
                    type=obj.type,
                    colour=obj.colour,
                    make=obj.make,
                    make_conf=obj.make_confidence,
                    action=obj.action,
                    position=obj.position,
                    confidence=obj.confidence,
                )
                for obj in parsed.objects
            ]
            return Frame(
                frame_id=frame_id,
                source=source,
                ts_utc=ts_utc,
                zone=zone,
                description=parsed.description,
                image_path=image_path,
                is_keyframe=True,
                unparsed=False,
                detections=detections,
            )
        except (json.JSONDecodeError, ValidationError, TypeError):
            continue

    fallback_caption = (last_raw or "Unparsed VLM response").strip().replace("\n", " ")[:240]
    return Frame(
        frame_id=frame_id,
        source=source,
        ts_utc=ts_utc,
        zone=zone,
        description=f"[unparsed] {fallback_caption}",
        image_path=image_path,
        is_keyframe=True,
        unparsed=True,
        detections=[],
    )