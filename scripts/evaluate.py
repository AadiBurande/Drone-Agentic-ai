from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import ask_agent
from app.db import get_connection, get_db_path, list_alerts, parse_iso_utc, reset_db
from app.memory import EntityMemory
from app.rules import RuleEngine
from app.schemas import Detection, Frame, Telemetry
from scripts.build_db import ingest_scenario

REAL_CLIP_JSON = ROOT / "data" / "real_clip.json"
REAL_CLIP_STATS_JSON = ROOT / "data" / "real_clip_stats.json"
VLM_GT_JSON = ROOT / "data" / "vlm_ground_truth.json"
EVAL_RESULTS_JSON = ROOT / "data" / "eval_results.json"
EVAL_SUMMARY_MD = ROOT / "docs" / "eval_summary.md"


# ---------------------------------------------------------------------------
# 1. Rule Engine Precision & Recall (Scripted + Negative Scenarios)
# ---------------------------------------------------------------------------

def _run_in_memory_scenario(
    source: str,
    telemetry_rows: list[Telemetry],
    frames: list[tuple[Frame, float]],
) -> set[str]:
    memory = EntityMemory(source=source)
    engine = RuleEngine()
    fired: set[str] = set()

    for t in telemetry_rows:
        for al in engine.evaluate_telemetry(t):
            fired.add(al.rule)

    for fr, gap_s in frames:
        seen = memory.process_frame(fr)
        for al in engine.evaluate_frame(fr, seen, telemetry_gap_s=gap_s):
            fired.add(al.rule)

    return fired


def evaluate_rules() -> dict[str, Any]:
    """Measure rule precision & recall over labelled positive and negative scenarios."""
    cases: list[dict[str, Any]] = []

    scenario_expectations: dict[str, set[str]] = {
        "normal_day.json": set(),
        "midnight_loiterer.json": {"after_hours_person", "loitering"},
        "truck_twice.json": {"unknown_vehicle", "repeated_entry"},
    }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_db = Path(tmpdir) / "rules_eval.db"
        reset_db(tmp_db)
        for filename, expected_rules in scenario_expectations.items():
            path = ROOT / "data" / "scenarios" / filename
            source = ingest_scenario(path, db_path=tmp_db) or path.stem
            with closing(get_connection(tmp_db)) as conn:
                alerts = list_alerts(conn, source=source)
            actual_rules = {a.rule for a in alerts}
            cases.append(
                {
                    "scenario": source,
                    "type": "negative" if not expected_rules else "positive",
                    "expected_rules": sorted(expected_rules),
                    "actual_rules": sorted(actual_rules),
                    "total_alerts": len(alerts),
                }
            )
        # Release SQLite handles before temp directory cleanup on Windows
        gc.collect()

    # Synthetic labelled safety-fault scenario
    t0 = datetime(2026, 12, 3, 5, 30, 0, tzinfo=timezone.utc)  # 11:00 IST
    safety_tel = [
        Telemetry(
            source="syn_safety",
            ts_utc=t0,
            lat=18.5204,
            lon=73.8567,
            altitude_m=15.0,
            battery_pct=50.0,
            signal=95.0,
            zone="main_gate",
        ),
        Telemetry(
            source="syn_safety",
            ts_utc=t0 + timedelta(seconds=2),
            lat=18.5250,
            lon=73.8567,
            altitude_m=62.0,
            battery_pct=14.0,
            signal=90.0,
            zone="main_gate",
        ),
    ]
    safety_frames = [
        (
            Frame(
                frame_id="syn_s1",
                source="syn_safety",
                ts_utc=t0 + timedelta(seconds=20),
                zone="main_gate",
                description="Telemetry link dropped for 18s.",
                telemetry_stale=True,
                detections=[],
            ),
            18.0,
        )
    ]
    cases.append(
        {
            "scenario": "synthetic_safety_faults",
            "type": "positive",
            "expected_rules": sorted({"low_battery", "signal_loss", "altitude_breach", "gps_jump"}),
            "actual_rules": sorted(_run_in_memory_scenario("syn_safety", safety_tel, safety_frames)),
        }
    )

    # Synthetic labelled restricted-zone scenario
    rz_tel = [
        Telemetry(
            source="syn_rz",
            ts_utc=t0,
            lat=18.5210,
            lon=73.8575,
            altitude_m=15.0,
            battery_pct=88.0,
            signal=96.0,
            zone="server_shed",
        ),
    ]
    rz_frames = [
        (
            Frame(
                frame_id="syn_r1",
                source="syn_rz",
                ts_utc=t0,
                zone="server_shed",
                description="Person entered restricted server shed during daytime.",
                detections=[
                    Detection(
                        frame_id="syn_r1",
                        type="person",
                        colour="blue",
                        action="walking",
                        confidence=0.93,
                    )
                ],
            ),
            0.0,
        )
    ]
    cases.append(
        {
            "scenario": "synthetic_restricted_zone",
            "type": "positive",
            "expected_rules": ["restricted_zone"],
            "actual_rules": sorted(_run_in_memory_scenario("syn_rz", rz_tel, rz_frames)),
        }
    )

    # Synthetic negative scenario (allow-listed car + brief daytime pedestrian -> 0 alerts)
    neg_tel = [
        Telemetry(
            source="syn_neg",
            ts_utc=t0,
            lat=18.5208,
            lon=73.8570,
            altitude_m=16.0,
            battery_pct=85.0,
            signal=95.0,
            zone="garage",
        ),
        Telemetry(
            source="syn_neg",
            ts_utc=t0 + timedelta(seconds=20),
            lat=18.5206,
            lon=73.8569,
            altitude_m=16.0,
            battery_pct=84.5,
            signal=95.0,
            zone="driveway",
        ),
    ]
    neg_frames = [
        (
            Frame(
                frame_id="syn_n1",
                source="syn_neg",
                ts_utc=t0,
                zone="garage",
                description="Allow-listed white Toyota Corolla parked at garage.",
                detections=[
                    Detection(
                        frame_id="syn_n1",
                        type="car",
                        colour="white",
                        make="Toyota Corolla",
                        make_conf=0.95,
                        action="parked",
                        confidence=0.96,
                    )
                ],
            ),
            0.0,
        ),
        (
            Frame(
                frame_id="syn_n2",
                source="syn_neg",
                ts_utc=t0 + timedelta(seconds=20),
                zone="driveway",
                description="Resident walking along driveway.",
                detections=[
                    Detection(
                        frame_id="syn_n2",
                        type="person",
                        colour="white",
                        action="walking",
                        confidence=0.92,
                    )
                ],
            ),
            0.0,
        ),
    ]
    cases.append(
        {
            "scenario": "synthetic_negative_clean_patrol",
            "type": "negative",
            "expected_rules": [],
            "actual_rules": sorted(_run_in_memory_scenario("syn_neg", neg_tel, neg_frames)),
        }
    )

    tp = 0
    fp = 0
    fn = 0
    neg_total = 0
    neg_clean = 0
    for c in cases:
        exp = set(c["expected_rules"])
        act = set(c["actual_rules"])
        tp += len(exp & act)
        fp += len(act - exp)
        fn += len(exp - act)
        c["pass"] = exp == act
        if c["type"] == "negative":
            neg_total += 1
            if len(act) == 0:
                neg_clean += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0

    return {
        "note": "Rule results on labelled scripted scenarios verify correctness against the specification, not real-world field accuracy.",
        "scenarios_tested": len(cases),
        "negative_scenarios_passed": f"{neg_clean}/{neg_total}",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# 2. Coverage-Aware Entity Memory A/B Comparison (Innovation #1)
# ---------------------------------------------------------------------------

def evaluate_coverage_memory() -> dict[str, Any]:
    path = ROOT / "data" / "scenarios" / "truck_twice.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    telemetry = {row["ts_utc"]: row["zone"] for row in payload.get("telemetry", [])}

    def run(coverage_aware: bool) -> int:
        mem = EntityMemory(
            source="truck_twice",
            departure_missed_looks=2,
            coverage_aware=coverage_aware,
        )
        for rf in payload["frames"]:
            zone = rf.get("zone") or telemetry.get(rf["ts_utc"], "unknown")
            dets = [Detection(frame_id=rf["frame_id"], **d) for d in rf.get("detections", [])]
            frame = Frame(
                frame_id=rf["frame_id"],
                source="truck_twice",
                ts_utc=parse_iso_utc(rf["ts_utc"]),
                zone=zone,
                description=rf["description"],
                detections=dets,
            )
            mem.process_frame(frame)
        return mem.all_entities()[0].visit_count

    aware_visits = run(coverage_aware=True)
    naive_visits = run(coverage_aware=False)
    return {
        "scenario": "truck_twice",
        "true_visits": 2,
        "coverage_aware_visits": aware_visits,
        "naive_baseline_visits": naive_visits,
        "naive_false_visit_error": naive_visits - 2,
    }


# ---------------------------------------------------------------------------
# 3. VLM Perception Evaluation (Hand-Labelled Keyframes)
# ---------------------------------------------------------------------------

def init_vlm_ground_truth(max_frames: int = 20) -> None:
    if not REAL_CLIP_JSON.exists():
        print(f"Cannot initialize labels: {REAL_CLIP_JSON} does not exist yet.")
        return
    if VLM_GT_JSON.exists():
        print(f"Ground-truth file already exists at {VLM_GT_JSON}. Edit it directly or delete it to regenerate.")
        return

    clip = json.loads(REAL_CLIP_JSON.read_text(encoding="utf-8"))
    frames = clip.get("frames", [])[:max_frames]

    entries: list[dict[str, Any]] = []
    for f in frames:
        predicted = [
            {
                "type": (d.get("type") or "").lower(),
                "colour": (d.get("colour") or "").lower() or None,
                "make": d.get("make"),
                "make_conf": d.get("make_conf", 0.0),
            }
            for d in f.get("detections", [])
        ]
        img_path = f.get("image_path")
        local_img = f"data/keyframes/{Path(img_path).name}" if img_path else None
        entries.append(
            {
                "frame_id": f["frame_id"],
                "local_image": local_img,
                "vlm_description": f["description"],
                "vlm_predicted": predicted,
                "reviewed": False,
                "ground_truth": {
                    "has_object": len(predicted) > 0,
                    "objects": [{"type": p["type"], "colour": p["colour"]} for p in predicted],
                    "failure_note": "",
                },
            }
        )

    payload = {
        "instructions": (
            "Inspect each local_image thumbnail in VS Code. Correct ground_truth.has_object and "
            "ground_truth.objects to match what is truly visible, add a short failure_note whenever "
            "the VLM missed/hallucinated/miscolored an object, and set reviewed to true."
        ),
        "frames": entries,
    }
    VLM_GT_JSON.parent.mkdir(parents=True, exist_ok=True)
    VLM_GT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Created VLM labeling template with {len(entries)} frames at {VLM_GT_JSON}")
    print("Next: inspect thumbnails in data/keyframes/, correct ground_truth, set reviewed=true, then re-run evaluate.py.")


def _norm_str(v: Any) -> str:
    return str(v or "").strip().lower()


def evaluate_vlm() -> dict[str, Any]:
    if not VLM_GT_JSON.exists():
        return {
            "status": "not_labelled",
            "message": f"Run 'python scripts/evaluate.py --init-vlm-labels' to create {VLM_GT_JSON.name} and hand-label ~20 keyframes.",
        }

    data = json.loads(VLM_GT_JSON.read_text(encoding="utf-8"))
    reviewed_frames = [f for f in data.get("frames", []) if f.get("reviewed") is True]
    if not reviewed_frames:
        return {
            "status": "pending_review",
            "total_in_template": len(data.get("frames", [])),
            "reviewed_count": 0,
            "message": f"Open {VLM_GT_JSON.name}, verify thumbnails, set 'reviewed': true on ~20 frames, and re-run evaluate.py.",
        }

    presence_correct = 0
    type_tp = 0
    type_fp = 0
    type_fn = 0
    colour_total = 0
    colour_correct = 0
    failures: list[dict[str, Any]] = []

    for item in reviewed_frames:
        preds = item.get("vlm_predicted", [])
        gt = item.get("ground_truth", {})
        gt_objs = gt.get("objects", [])
        gt_has = bool(gt.get("has_object", len(gt_objs) > 0))
        pred_has = len(preds) > 0

        frame_failed = False
        if pred_has == gt_has:
            presence_correct += 1
        else:
            frame_failed = True

        unmatched_preds = list(preds)
        for g in gt_objs:
            g_type = _norm_str(g.get("type"))
            g_col = _norm_str(g.get("colour"))
            match_idx = next(
                (i for i, p in enumerate(unmatched_preds) if _norm_str(p.get("type")) == g_type),
                None,
            )
            if match_idx is not None:
                type_tp += 1
                matched_p = unmatched_preds.pop(match_idx)
                if g_col:
                    colour_total += 1
                    if _norm_str(matched_p.get("colour")) == g_col:
                        colour_correct += 1
                    else:
                        frame_failed = True
            else:
                type_fn += 1
                frame_failed = True

        if unmatched_preds:
            type_fp += len(unmatched_preds)
            frame_failed = True

        note_text = str(gt.get("failure_note") or "").strip()
        if frame_failed or note_text:
            failures.append(
                {
                    "frame_id": item["frame_id"],
                    "local_image": item.get("local_image"),
                    "vlm_predicted": preds,
                    "ground_truth": gt_objs,
                    "note": note_text or "Prediction differed from ground truth",
                }
            )

    n = len(reviewed_frames)
    type_prec = round(type_tp / (type_tp + type_fp), 4) if (type_tp + type_fp) else 1.0
    type_rec = round(type_tp / (type_tp + type_fn), 4) if (type_tp + type_fn) else 1.0

    return {
        "status": "scored",
        "keyframes_labelled": n,
        "presence_accuracy": round(presence_correct / n, 4),
        "type_precision": type_prec,
        "type_recall": type_rec,
        "colour_accuracy": round(colour_correct / colour_total, 4) if colour_total else None,
        "colour_samples": colour_total,
        "total_failure_frames": len(failures),
        "sample_failures": failures[:3],
    }


# ---------------------------------------------------------------------------
# 4. Q&A Evaluation (10 Questions: 7 Positive + 3 Negative)
# ---------------------------------------------------------------------------

QA_BENCHMARK: list[dict[str, Any]] = [
    {
        "id": "Q1",
        "question": "Show all truck events",
        "source": None,
        "expect_found": True,
        "expected_any_frame": ["tt_001", "tt_002", "tt_004", "tt_007"],
        "expected_any_keyword": ["f150", "truck"],
    },
    {
        "id": "Q2",
        "question": "How many times did the blue truck enter?",
        "source": "truck_twice",
        "expect_found": True,
        "expected_any_frame": ["tt_001", "tt_007"],
        "expected_any_keyword": ["2", "twice"],
    },
    {
        "id": "Q3",
        "question": "Any loitering alerts at midnight?",
        "source": "midnight_loiterer",
        "expect_found": True,
        "expected_any_frame": ["ml_005"],
        "expected_any_keyword": ["loiter", "00:01"],
    },
    {
        "id": "Q4",
        "question": "What was spotted at the garage at 12:00?",
        "source": "truck_twice",
        "expect_found": True,
        "expected_any_frame": ["tt_007"],
        "expected_any_keyword": ["f150", "truck"],
    },
    {
        "id": "Q5",
        "question": "What objects were in the video?",
        "source": "normal_day",
        "expect_found": True,
        "expected_any_frame": ["nd_002", "nd_004"],
        "expected_any_keyword": ["corolla", "car", "person"],
    },
    {
        "id": "Q6",
        "question": "Was a white car detected?",
        "source": "normal_day",
        "expect_found": True,
        "expected_any_frame": ["nd_004"],
        "expected_any_keyword": ["white", "corolla", "car"],
    },
    {
        "id": "Q7",
        "question": "What happened at main gate after hours?",
        "source": "midnight_loiterer",
        "expect_found": True,
        "expected_any_frame": ["ml_001", "ml_005"],
        "expected_any_keyword": ["person", "gate", "loiter"],
    },
    {
        "id": "Q8",
        "question": "Was there a red bicycle in the video?",
        "source": None,
        "expect_found": False,
        "expected_any_frame": [],
        "expected_any_keyword": [],
    },
    {
        "id": "Q9",
        "question": "Show all yellow school bus events",
        "source": None,
        "expect_found": False,
        "expected_any_frame": [],
        "expected_any_keyword": [],
    },
    {
        "id": "Q10",
        "question": "Was a dog spotted in the backyard?",
        "source": None,
        "expect_found": False,
        "expected_any_frame": [],
        "expected_any_keyword": [],
    },
]


def evaluate_qa(*, use_llm: bool = True, delay_s: float = 1.2) -> dict[str, Any]:
    db_path = get_db_path()
    results: list[dict[str, Any]] = []
    pos_total = 0
    pos_pass = 0
    neg_total = 0
    neg_pass = 0
    citation_pass = 0
    fallback_count = 0
    latencies: list[float] = []

    for item in QA_BENCHMARK:
        question = str(item["question"])
        source = item["source"]
        expect_found = bool(item["expect_found"])
        expected_frames: list[str] = list(item["expected_any_frame"])
        expected_keywords: list[str] = list(item["expected_any_keyword"])

        resp = ask_agent(
            question,
            source=source,
            db_path=db_path,
            use_llm=use_llm,
        )
        ans_lower = resp.answer.lower()
        latencies.append(resp.latency_ms)
        if resp.used_fallback:
            fallback_count += 1

        if expect_found:
            pos_total += 1
            kw_ok = any(kw in ans_lower for kw in expected_keywords)
            cite_ok = any(fid in resp.cited_frames for fid in expected_frames)
            passed = kw_ok and cite_ok and ("not found in the log" not in ans_lower)
            if passed:
                pos_pass += 1
            if cite_ok:
                citation_pass += 1
        else:
            neg_total += 1
            passed = ("not found in the log" in ans_lower) and (len(resp.cited_frames) == 0)
            if passed:
                neg_pass += 1

        results.append(
            {
                "id": item["id"],
                "type": "positive" if expect_found else "negative",
                "question": question,
                "source": source or "all",
                "passed": passed,
                "cited_frames": resp.cited_frames,
                "used_fallback": resp.used_fallback,
                "latency_ms": resp.latency_ms,
                "answer_preview": resp.answer[:160],
            }
        )

        if use_llm and expect_found and delay_s > 0:
            time.sleep(delay_s)

    total = pos_total + neg_total
    passed_all = pos_pass + neg_pass
    return {
        "mode": "live_llm" if use_llm else "tool_fallback",
        "questions_total": total,
        "overall_accuracy": round(passed_all / total, 4) if total else 0.0,
        "positive_passed": f"{pos_pass}/{pos_total}",
        "negative_rejection": f"{neg_pass}/{neg_total}",
        "citation_accuracy": round(citation_pass / pos_total, 4) if pos_total else 0.0,
        "fallback_used_count": fallback_count,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "details": results,
    }


# ---------------------------------------------------------------------------
# 5. Cost Cascade Metrics
# ---------------------------------------------------------------------------

def evaluate_cost() -> dict[str, Any]:
    if not REAL_CLIP_STATS_JSON.exists():
        return {"status": "missing", "message": f"{REAL_CLIP_STATS_JSON.name} not found."}
    stats = json.loads(REAL_CLIP_STATS_JSON.read_text(encoding="utf-8"))
    return {
        "status": "measured",
        "clip_filename": stats.get("clip_filename"),
        "model": stats.get("model"),
        "duration_s": stats.get("duration_s"),
        "frames_sampled_1fps": stats.get("frames_sampled"),
        "keyframes_selected": stats.get("keyframes_selected"),
        "frames_dropped_dedup": stats.get("frames_dropped_dedup"),
        "frame_reduction_pct": stats.get("frame_reduction_pct"),
        "vlm_calls_live": stats.get("vlm_calls_live"),
        "cache_hits": stats.get("cache_hits"),
        "unparsed_frames": stats.get("unparsed_frames"),
        "avg_latency_ms": stats.get("avg_latency_ms"),
        "total_tokens": stats.get("total_tokens"),
    }


# ---------------------------------------------------------------------------
# Markdown Report Export
# ---------------------------------------------------------------------------

def write_markdown_summary(report: dict[str, Any]) -> None:
    r = report["rules"]
    m = report["coverage_memory_ab"]
    v = report["vlm"]
    q = report["qa"]
    c = report["cost"]

    lines: list[str] = [
        "# Evaluation Results (Measured)",
        "",
        f"**Generated (UTC):** {report['generated_utc']}",
        "",
        "## 1. Deterministic Rules (Specification Validation)",
        f"> {r['note']}",
        "",
        "| Metric | Measured Value |",
        "|---|---|",
        f"| Scenarios tested | {r['scenarios_tested']} (Negative clean: {r['negative_scenarios_passed']}) |",
        f"| TP / FP / FN | {r['tp']} / {r['fp']} / {r['fn']} |",
        f"| Precision | {r['precision'] * 100:.1f}% |",
        f"| Recall | {r['recall'] * 100:.1f}% |",
        f"| F1 Score | {r['f1'] * 100:.1f}% |",
        "",
        "## 2. Coverage-Aware Entity Memory A/B (`truck_twice`)",
        "| Variant | Expected Visits | Measured Visits | Error |",
        "|---|---|---|---|",
        f"| Coverage-aware memory | {m['true_visits']} | {m['coverage_aware_visits']} | {m['coverage_aware_visits'] - m['true_visits']} |",
        f"| Naive baseline (no zone check) | {m['true_visits']} | {m['naive_baseline_visits']} | +{m['naive_false_visit_error']} false visit |",
        "",
        "## 3. VLM Perception (Hand-Labelled Keyframes)",
    ]

    if v.get("status") == "scored":
        colour_acc = v.get("colour_accuracy")
        colour_pct = f"{colour_acc * 100:.1f}%" if colour_acc is not None else "N/A"
        lines.extend(
            [
                "| Metric | Measured Value |",
                "|---|---|",
                f"| Keyframes hand-labelled | {v['keyframes_labelled']} |",
                f"| Object presence accuracy | {v['presence_accuracy'] * 100:.1f}% |",
                f"| Object type precision / recall | {v['type_precision'] * 100:.1f}% / {v['type_recall'] * 100:.1f}% |",
                f"| Colour accuracy (matched objects) | {colour_pct} ({v['colour_samples']} samples) |",
                f"| Failure examples recorded | {len(v['sample_failures'])} |",
                "",
            ]
        )
        if v["sample_failures"]:
            lines.append("**Sample VLM Failure Cases:**")
            for fail in v["sample_failures"]:
                lines.append(f"- `{fail['frame_id']}` ({fail['local_image']}): {fail['note']}")
            lines.append("")
    else:
        lines.append(f"- Status: `{v.get('status')}` - {v.get('message')}")
        lines.append("")

    lines.extend(
        [
            f"## 4. Q&A Grounding Benchmark (`{q['mode']}`)",
            "| Metric | Measured Value |",
            "|---|---|",
            f"| Overall accuracy (10 questions) | {q['overall_accuracy'] * 100:.1f}% |",
            f"| Positive questions passed | {q['positive_passed']} |",
            f"| Negative rejection (\"Not found in the log.\") | {q['negative_rejection']} |",
            f"| Frame citation validity (positives) | {q['citation_accuracy'] * 100:.1f}% |",
            f"| Average latency | {q['avg_latency_ms']} ms |",
            "",
            "## 5. Perception Cost Cascade",
        ]
    )

    if c.get("status") == "measured":
        lines.extend(
            [
                "| Metric | Measured Value |",
                "|---|---|",
                f"| Clip / Model | `{c['clip_filename']}` ({c['duration_s']}s) / `{c['model']}` |",
                f"| Frames sampled (1 fps) | {c['frames_sampled_1fps']} |",
                f"| Keyframes sent to VLM | {c['keyframes_selected']} ({c['frames_dropped_dedup']} dropped = **{c['frame_reduction_pct']}% saved**) |",
                f"| Average VLM latency | {c['avg_latency_ms']} ms |",
                f"| Total VLM tokens | {c['total_tokens']} |",
                f"| Unparsed fallback frames | {c['unparsed_frames']} |",
                "",
            ]
        )
    else:
        lines.append(f"- {c.get('message')}")

    EVAL_SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    EVAL_SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Run Block 6 evaluations for Rules, Memory A/B, VLM, Q&A, and Cost."
    )
    parser.add_argument(
        "--init-vlm-labels",
        action="store_true",
        help="Create data/vlm_ground_truth.json template for ~20 keyframes",
    )
    parser.add_argument(
        "--qa-fallback",
        action="store_true",
        help="Evaluate Q&A in deterministic tool-only fallback mode (0 LLM calls)",
    )
    parser.add_argument(
        "--qa-delay",
        type=float,
        default=1.2,
        help="Seconds to wait between live Gemini Q&A calls",
    )
    args = parser.parse_args()

    if args.init_vlm_labels:
        init_vlm_ground_truth(max_frames=20)
        return

    print("1/5 Evaluating deterministic rules (positive + negative scenarios)...")
    rules_res = evaluate_rules()

    print("2/5 Evaluating coverage-aware entity memory A/B...")
    mem_res = evaluate_coverage_memory()

    print("3/5 Evaluating VLM hand-labelled keyframes...")
    vlm_res = evaluate_vlm()

    print("4/5 Evaluating 10-question Q&A benchmark (7 positive, 3 negative)...")
    qa_res = evaluate_qa(use_llm=not args.qa_fallback, delay_s=args.qa_delay)

    print("5/5 Collecting perception cost cascade metrics...")
    cost_res = evaluate_cost()

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rules": rules_res,
        "coverage_memory_ab": mem_res,
        "vlm": vlm_res,
        "qa": qa_res,
        "cost": cost_res,
    }

    EVAL_RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_summary(report)

    print("\n=== Block 6 Evaluation Complete ===")
    print(
        f"Rules:    Precision={rules_res['precision'] * 100:.1f}% | "
        f"Recall={rules_res['recall'] * 100:.1f}% | "
        f"Negatives={rules_res['negative_scenarios_passed']}"
    )
    print(
        f"Memory:   True={mem_res['true_visits']} | "
        f"Coverage-Aware={mem_res['coverage_aware_visits']} | "
        f"Naive={mem_res['naive_baseline_visits']}"
    )
    vlm_status = vlm_res.get("status")
    if vlm_status == "scored":
        vlm_extra = (
            f" | Presence={vlm_res['presence_accuracy'] * 100:.1f}% | "
            f"TypeR={vlm_res['type_recall'] * 100:.1f}%"
        )
    else:
        vlm_extra = ""
    print(f"VLM:      Status={vlm_status}{vlm_extra}")
    print(
        f"Q&A:      Overall={qa_res['overall_accuracy'] * 100:.1f}% | "
        f"Pos={qa_res['positive_passed']} | "
        f"Neg={qa_res['negative_rejection']} | "
        f"Citations={qa_res['citation_accuracy'] * 100:.1f}% | "
        f"Avg={qa_res['avg_latency_ms']}ms"
    )
    if cost_res.get("status") == "measured":
        print(
            f"Cost:     Sampled={cost_res['frames_sampled_1fps']} -> "
            f"Keyframes={cost_res['keyframes_selected']} "
            f"({cost_res['frame_reduction_pct']}% saved) | "
            f"Tokens={cost_res['total_tokens']}"
        )
    print(f"\nSaved full JSON: {EVAL_RESULTS_JSON}")
    print(f"Saved report tables: {EVAL_SUMMARY_MD}")


if __name__ == "__main__":
    main()