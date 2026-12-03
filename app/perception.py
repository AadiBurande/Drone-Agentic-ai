from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from google import genai
from google.genai import types
from pydantic import ValidationError

from app.schemas import Detection, Frame, VLMFrameOutput

VLM_SYSTEM_PROMPT = (
    "You are analysing one drone security frame. Return only JSON matching this schema: "
    "description (one sentence), objects [type, colour, make or null, make_confidence 0-1, "
    "action, position, confidence 0-1]. Report only what is visible. Use null when unsure."
)


@dataclass
class VLMCallResult:
    raw_text: str
    latency_ms: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model: str = ""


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


def call_gemini_vlm(
    image_bytes: bytes,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    mime_type: str = "image/jpeg",
    prompt: str = VLM_SYSTEM_PROMPT,
) -> VLMCallResult:
    """Call hosted Gemini Vision API and return raw JSON text plus latency and token metrics."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")

    resolved_model = model or os.getenv("VLM_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=resolved_key)

    t0 = time.perf_counter()
    response = client.models.generate_content(
        model=resolved_model,
        contents=[
            prompt,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
        ),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(usage, "total_token_count", 0) or (prompt_tokens + output_tokens))

    return VLMCallResult(
        raw_text=response.text or "",
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        model=resolved_model,
    )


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