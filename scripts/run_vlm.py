from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db import parse_iso_utc, to_iso_utc
from app.perception import VLMCallResult, analyze_with_fallback, call_gemini_vlm

CACHE_DIR = ROOT / "data" / "clip_cache"
KEYFRAMES_DIR = ROOT / "data" / "keyframes"
OUTPUT_CLIP_JSON = ROOT / "data" / "real_clip.json"
OUTPUT_STATS_JSON = ROOT / "data" / "real_clip_stats.json"

PATROL_ZONES = [
    ("main_gate", 18.5204, 73.8567),
    ("driveway", 18.5206, 73.8569),
    ("garage", 18.5208, 73.8570),
    ("main_gate", 18.5204, 73.8567),
]


def resize_frame(bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= max_width:
        return bgr
    scale = max_width / float(w)
    return cv2.resize(bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def frame_signature(bgr: np.ndarray) -> np.ndarray:
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)


def mean_abs_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(np.abs(sig_a - sig_b)))


def simulate_telemetry_for_clip(
    *,
    source: str,
    start_utc: datetime,
    duration_s: int,
) -> list[dict[str, Any]]:
    """Generate 1 Hz simulated patrol telemetry aligned to clip timestamps."""
    rows: list[dict[str, Any]] = []
    segment_len = max(1, duration_s // len(PATROL_ZONES) + 1)
    for sec in range(duration_s + 1):
        zone_idx = min(sec // segment_len, len(PATROL_ZONES) - 1)
        zone, base_lat, base_lon = PATROL_ZONES[zone_idx]
        ts = start_utc + timedelta(seconds=sec)
        rows.append(
            {
                "ts_utc": to_iso_utc(ts),
                "lat": round(base_lat + (sec * 0.000002), 6),
                "lon": round(base_lon + (sec * 0.000001), 6),
                "altitude_m": round(18.0 + 0.5 * np.sin(sec / 6.0), 2),
                "battery_pct": round(max(40.0, 88.0 - sec * 0.08), 2),
                "signal": 95.0,
                "zone": zone,
                "is_simulated": True,
            }
        )
    return rows


def extract_keyframes(
    video_path: Path,
    *,
    diff_threshold: float,
    force_interval_s: int,
    max_keyframes: int,
    max_width: int = 640,
) -> tuple[list[dict[str, Any]], int, int]:
    """Sample 1 fps, filter near-duplicates, and force a keyframe every force_interval_s."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = max(1, int(total_frames / fps))

    keyframes: list[dict[str, Any]] = []
    frames_sampled = 0
    last_sig: Optional[np.ndarray] = None
    last_kf_sec = -999

    for sec in range(duration_s + 1):
        frame_idx = int(round(sec * fps))
        if total_frames and frame_idx >= total_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break

        frames_sampled += 1
        sig = frame_signature(bgr)
        diff = mean_abs_diff(sig, last_sig) if last_sig is not None else 999.0
        forced = (sec - last_kf_sec) >= force_interval_s

        if last_sig is None or diff >= diff_threshold or forced:
            resized = resize_frame(bgr, max_width=max_width)
            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok_enc:
                continue
            jpg_bytes = buf.tobytes()
            sha256 = hashlib.sha256(jpg_bytes).hexdigest()
            keyframes.append(
                {
                    "sec": sec,
                    "diff": round(diff, 2) if last_sig is not None else None,
                    "forced": forced and last_sig is not None and diff < diff_threshold,
                    "sha256": sha256,
                    "jpg_bytes": jpg_bytes,
                }
            )
            last_sig = sig
            last_kf_sec = sec
            if len(keyframes) >= max_keyframes:
                break

    cap.release()
    return keyframes, frames_sampled, duration_s


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Extract keyframes and run cached Gemini VLM perception.")
    parser.add_argument("--video", required=True, help="Path to local MP4/MOV video clip")
    parser.add_argument("--source", default="real_clip", help="Source name stored in DB (default: real_clip)")
    parser.add_argument("--diff-threshold", type=float, default=8.0, help="Mean pixel diff threshold (0-255)")
    parser.add_argument("--force-interval", type=int, default=10, help="Force a keyframe every N seconds")
    parser.add_argument("--max-keyframes", type=int, default=30, help="Maximum keyframes to analyze")
    parser.add_argument("--rpm", type=float, default=10.0, help="Max live VLM requests per minute")
    parser.add_argument(
        "--start-utc",
        default="2026-12-03T08:30:00Z",
        help="Simulated clip start UTC timestamp (default: 2026-12-03T08:30:00Z = 14:00 IST)",
    )
    parser.add_argument("--model", default=os.getenv("VLM_MODEL", "gemini-3.5-flash-lite"))
    parser.add_argument("--dry-run", action="store_true", help="Count keyframes only without calling Gemini")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        sys.exit(1)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    KEYFRAMES_DIR.mkdir(parents=True, exist_ok=True)

    keyframes, frames_sampled, duration_s = extract_keyframes(
        video_path,
        diff_threshold=args.diff_threshold,
        force_interval_s=args.force_interval,
        max_keyframes=args.max_keyframes,
    )

    dropped = max(0, frames_sampled - len(keyframes))
    reduction_pct = round((dropped / frames_sampled) * 100.0, 1) if frames_sampled else 0.0
    print(
        f"Clip: {video_path.name} ({duration_s}s) | Sampled 1fps: {frames_sampled} | "
        f"Keyframes kept: {len(keyframes)} | Dropped near-dups: {dropped} ({reduction_pct}% saved)"
    )

    if args.dry_run:
        print("Dry run complete. Re-run without --dry-run to analyze keyframes with Gemini.")
        return

    # Clear old keyframes for this source so stale images do not linger
    for old_img in KEYFRAMES_DIR.glob(f"{args.source}_*.jpg"):
        old_img.unlink()

    start_utc = parse_iso_utc(args.start_utc)
    telemetry_rows = simulate_telemetry_for_clip(
        source=args.source,
        start_utc=start_utc,
        duration_s=duration_s,
    )
    zone_by_sec = {idx: row["zone"] for idx, row in enumerate(telemetry_rows)}

    min_interval_s = 60.0 / max(1.0, args.rpm)
    last_live_call_t = 0.0

    vlm_calls = 0
    cache_hits = 0
    unparsed_frames = 0
    latencies_ms: list[float] = []
    total_prompt_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    output_frames: list[dict[str, Any]] = []

    for idx, kf in enumerate(keyframes, start=1):
        frame_id = f"rc_{idx:03d}"
        sec = kf["sec"]
        ts_utc = start_utc + timedelta(seconds=sec)
        zone = zone_by_sec.get(sec, "main_gate")
        img_filename = f"{args.source}_{idx:03d}.jpg"
        (KEYFRAMES_DIR / img_filename).write_bytes(kf["jpg_bytes"])
        public_img_path = f"/keyframes/{img_filename}"

        cache_file = CACHE_DIR / f"{kf['sha256']}.json"

        def invoke_or_read_cache(
            *,
            _cache_file: Path = cache_file,
            _jpg_bytes: bytes = kf["jpg_bytes"],
            _frame_id: str = frame_id,
        ) -> str:
            nonlocal last_live_call_t, vlm_calls, cache_hits
            nonlocal total_prompt_tokens, total_output_tokens, total_tokens

            if _cache_file.exists():
                cached = json.loads(_cache_file.read_text(encoding="utf-8"))
                cache_hits += 1
                total_prompt_tokens += int(cached.get("prompt_tokens", 0))
                total_output_tokens += int(cached.get("output_tokens", 0))
                total_tokens += int(cached.get("total_tokens", 0))
                if cached.get("latency_ms"):
                    latencies_ms.append(float(cached["latency_ms"]))
                print(f"  [{_frame_id}] t={sec:>3}s CACHE HIT ({_cache_file.name[:10]})")
                return str(cached["raw_text"])

            # Respect rate limit
            wait = min_interval_s - (time.monotonic() - last_live_call_t)
            if last_live_call_t > 0 and wait > 0:
                time.sleep(wait)

            result: Optional[VLMCallResult] = None
            for attempt in range(3):
                try:
                    last_live_call_t = time.monotonic()
                    result = call_gemini_vlm(_jpg_bytes, model=args.model)
                    break
                except Exception as exc:
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        backoff = 15 * (attempt + 1)
                        print(f"  [{_frame_id}] Rate limited (429); sleeping {backoff}s...")
                        time.sleep(backoff)
                    else:
                        raise

            if result is None:
                raise RuntimeError(f"VLM call failed after retries on {_frame_id}")

            vlm_calls += 1
            latencies_ms.append(result.latency_ms)
            total_prompt_tokens += result.prompt_tokens
            total_output_tokens += result.output_tokens
            total_tokens += result.total_tokens

            cache_payload = {
                "sha256": kf["sha256"],
                "model": result.model,
                "raw_text": result.raw_text,
                "latency_ms": result.latency_ms,
                "prompt_tokens": result.prompt_tokens,
                "output_tokens": result.output_tokens,
                "total_tokens": result.total_tokens,
                "cached_at_utc": to_iso_utc(datetime.now(timezone.utc)),
            }
            _cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
            print(
                f"  [{_frame_id}] t={sec:>3}s VLM OK | {result.latency_ms:.0f} ms | "
                f"{result.total_tokens} tok"
            )
            return result.raw_text

        # If cached JSON fails validation, avoid infinite cache retry loop by retrying only on live calls
        retries = 0 if cache_file.exists() else 1
        frame_obj = analyze_with_fallback(
            invoke_or_read_cache,
            frame_id=frame_id,
            source=args.source,
            ts_utc=ts_utc,
            zone=zone,
            image_path=public_img_path,
            retries=retries,
        )
        if frame_obj.unparsed:
            unparsed_frames += 1

        output_frames.append(
            {
                "frame_id": frame_obj.frame_id,
                "ts_utc": to_iso_utc(frame_obj.ts_utc),
                "zone": frame_obj.zone,
                "description": frame_obj.description,
                "image_path": frame_obj.image_path,
                "is_keyframe": True,
                "unparsed": frame_obj.unparsed,
                "detections": [
                    {
                        "type": d.type,
                        "colour": d.colour,
                        "make": d.make,
                        "make_conf": d.make_conf,
                        "action": d.action,
                        "position": d.position,
                        "confidence": d.confidence,
                    }
                    for d in frame_obj.detections
                ],
            }
        )

    clip_payload = {
        "source": args.source,
        "telemetry_note": "Simulated patrol telemetry aligned to clip timeline",
        "telemetry": telemetry_rows,
        "frames": output_frames,
    }
    OUTPUT_CLIP_JSON.write_text(json.dumps(clip_payload, indent=2), encoding="utf-8")

    avg_latency = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
    stats = {
        "source": args.source,
        "clip_filename": video_path.name,
        "model": args.model,
        "duration_s": duration_s,
        "diff_threshold": args.diff_threshold,
        "force_interval_s": args.force_interval,
        "frames_sampled": frames_sampled,
        "keyframes_selected": len(keyframes),
        "frames_dropped_dedup": dropped,
        "frame_reduction_pct": reduction_pct,
        "vlm_calls_live": vlm_calls,
        "cache_hits": cache_hits,
        "unparsed_frames": unparsed_frames,
        "avg_latency_ms": avg_latency,
        "total_latency_ms": round(sum(latencies_ms), 2),
        "prompt_tokens": total_prompt_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "telemetry_simulated": True,
    }
    OUTPUT_STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n--- Block 3 Perception Summary ---")
    print(json.dumps(stats, indent=2))
    print(f"Saved processed clip to {OUTPUT_CLIP_JSON}")
    print(f"Saved stats to {OUTPUT_STATS_JSON}")


if __name__ == "__main__":
    main()