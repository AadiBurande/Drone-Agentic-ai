# Drone Security Analyst Agent — Specification

## User Value
Nobody has to watch raw drone footage. The agent converts telemetry and frames into structured, queryable logs, raises deterministic security and safety alerts, tracks object identity across visits, and answers questions with frame citations.

## Core Requirements
1. Structured, queryable logs from video frames and drone telemetry (indexed by time, object, zone, and full-text search).
2. Deterministic, explainable security and safety alerts defined in YAML rules (LLM explains, never decides alerts).
3. Coverage-aware entity memory across the full timeline (visits and dwell time).
4. Publicly accessible deployed dashboard (no login) with logs, alerts, frame index, summary, and cited Q&A.

## Exact Behavioral Contracts
- **Timestamps:** Stored in UTC; time-window rules evaluated in `Asia/Kolkata`. Night window wraps midnight (`t >= 22:00` or `t < 06:00`).
- **Telemetry Join:** Match frame to nearest telemetry sample within 2 seconds; otherwise set `telemetry_stale = true`.
- **Entity Identity:** Match on `(type, colour)`. Show exact vehicle make only when `make_conf >= 0.8`; otherwise label as `likely <make>`.
- **Coverage-Aware Departure:** An entity is marked departed only when the drone observes its last known zone twice consecutively without seeing it. Viewing another zone does not trigger departure.
- **Alert Deduplication:** Deduplicate on `(rule, entity_id, zone)` within a configurable cooldown window.
- **VLM Resilience:** Validate JSON strictly with Pydantic, retry once on failure, then fall back to a plain caption flagged `unparsed = true`.