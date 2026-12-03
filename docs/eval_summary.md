# Evaluation Results (Measured)

**Generated (UTC):** 2026-12-03T22:24:25Z

## 1. Deterministic Rules (Specification Validation)
> Rule results on labelled scripted scenarios verify correctness against the specification, not real-world field accuracy.

| Metric | Measured Value |
|---|---|
| Scenarios tested | 6 (Negative clean: 2/2) |
| TP / FP / FN | 9 / 0 / 0 |
| Precision | 100.0% |
| Recall | 100.0% |
| F1 Score | 100.0% |

## 2. Coverage-Aware Entity Memory A/B (`truck_twice`)
| Variant | Expected Visits | Measured Visits | Error |
|---|---|---|---|
| Coverage-aware memory | 2 | 2 | 0 |
| Naive baseline (no zone check) | 2 | 3 | +1 false visit |

## 3. VLM Perception (Hand-Labelled Keyframes)
- Status: `pending_review` - Open vlm_ground_truth.json, verify thumbnails, set 'reviewed': true on ~20 frames, and re-run evaluate.py.

## 4. Q&A Grounding Benchmark (`tool_fallback`)
| Metric | Measured Value |
|---|---|
| Overall accuracy (10 questions) | 100.0% |
| Positive questions passed | 7/7 |
| Negative rejection ("Not found in the log.") | 3/3 |
| Frame citation validity (positives) | 100.0% |
| Average latency | 4.27 ms |

## 5. Perception Cost Cascade
| Metric | Measured Value |
|---|---|
| Clip / Model | `raw_clip.mp4` (84s) / `gemini-3.5-flash-lite` |
| Frames sampled (1 fps) | 85 |
| Keyframes sent to VLM | 23 (62 dropped = **72.9% saved**) |
| Average VLM latency | 2530.64 ms |
| Total VLM tokens | 29914 |
| Unparsed fallback frames | 0 |
