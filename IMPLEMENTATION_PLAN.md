# Drone Security Analyst Agent: Implementation Plan

**Plan written:** Thu 3 Dec 2026, 23:51 IST
**Target submission:** Fri 4 Dec, 20:30 IST
**Assumed hard deadline:** about 23:30 IST on 4 Dec. **Check the assignment email now.** If it is earlier, shift everything and apply the cut lines in section 3.

About 14 hours of planned work, about 6 hours of sleep, and a 3-hour buffer.

---

## 1. Goal and definition of done

**Value to the property owner:** nobody has to watch the footage. The agent records what happened, flags what needs attention now, and answers questions about it with evidence.

**Key requirements**
1. Turn telemetry and frames into structured, queryable logs.
2. Raise reliable, explainable security and safety alerts.
3. Remember objects across the whole video (visits, dwell time), not only single frames.

**Done means**
- [ ] A deployed app that opens logged out and shows logs, alerts, frame index, summary and Q&A
- [ ] A report (Drive link) with diagram, decisions, tests, measured results, AI usage, scale, next steps
- [ ] A 5-8 min video with your voiceover (about 80% demo, 20% process)

## 2. Decisions

| Area | Decision | Why |
|---|---|---|
| Backend | Python 3.11, FastAPI, Pydantic | Fast to build, typed contracts |
| Storage and index | SQLite with indexes on time, object and zone, plus FTS5 | Covers "query by time or object" with no extra service |
| Perception | Hosted Gemini Flash or Flash-Lite, run **offline**, results cached | Review does not depend on a live VLM call |
| Alerting | Deterministic YAML rules | Testable, repeatable; the LLM never decides whether to alert |
| Agent | LangGraph: Triage, Q&A, Summary | Small, visible multi-agent design |
| Frontend | One static HTML page with vanilla JS and a CSS CDN | No Node build step, fewer deploy failures |
| Hosting | Render free web service, Docker or native Python | Hugging Face now needs a paid plan to create Docker Spaces |
| Embeddings, local VLM | Stretch only (P2) | Not needed for any core requirement |

**Hosting and API constraints**
- Render free services sleep after 15 minutes idle and take about a minute to wake. Set a 10-minute pinger (for example cron-job.org) on `/health`.
- Render free disk is ephemeral. Ship the seeded SQLite file with the app. Acknowledge/dismiss actions reset after a restart; say so in the report.
- Gemini limits differ by model and project. Read yours in AI Studio before the VLM run. Keep the model name in `VLM_MODEL`, and avoid the deprecated 2.5 Flash.
- Free-tier Gemini content may be used to improve Google's products. Use free-licence footage only, and never send the confidential assignment PDF.
- No Gemini key? Use any vision API you have behind the same `analyze(image) -> Detections` function.

## 3. Schedule (IST)

| When | Block | Done when | If late, cut |
|---|---|---|---|
| Thu 23:50 - Fri 00:45 | **0. Setup** | Spec, prompt log, accounts, API key, clip downloaded, private repo | Spend no more than 15 min choosing a clip |
| 00:45 - 02:00 | **1. Skeleton** | Schemas, DB, 3 scenarios, `/health` and `/frames` **live on Render** | Scenarios can be finished in the morning; the deploy cannot |
| 02:00 - 08:00 | Sleep | | |
| 08:00 - 10:00 | **2. Memory and rules** | Entity memory, rules, tests green, redeployed | Drop GPS-jump and altitude rules |
| 10:00 - 11:30 | **3. Real video** | Clip analysed, cached, loaded through the same pipeline | Analyse fewer keyframes (20-30 is enough) |
| 11:30 - 13:00 | **4. API and agent** | Query endpoints, Q&A with citations, summary, triage | Precompute triage text; keep Q&A and summary |
| 13:00 - 13:30 | Lunch | | |
| 13:30 - 16:00 | **5. Dashboard** | All views working on the deployed URL | Drop zone map, then entity cards |
| **16:00** | **Feature freeze** | Only bug fixes after this | |
| 16:00 - 16:30 | **6. Evaluate** | Real numbers collected, incognito check | Smaller labelled set |
| 16:30 - 18:30 | **7. Report** | PDF on Drive | Never cut this block |
| 18:30 - 19:45 | **8. Video** | Recorded, under 8:00, audio checked | One take with small mistakes is fine |
| 19:45 - 20:30 | **9. Submit** | 3 links tested logged out, submitted, screenshot saved | |
| 20:30 - 23:30 | Buffer | Fix only what is broken | |

**Priorities**
- **P0:** pipeline, rules, index, tests, deployed dashboard, report, video
- **P1:** Q&A agent, video summary, entity memory, human-in-the-loop buttons, trace table
- **P2:** embeddings search, live "analyze" mode, LangSmith, local-VLM comparison

## 4. Architecture

```mermaid
flowchart LR
  S[Scripted scenarios] --> I[Ingest: join by timestamp]
  V[Video clip] --> K[Keyframe filter] --> L[VLM: strict JSON] --> I
  T[Simulated telemetry] --> I
  I --> M[Entity memory] --> R[Rule engine]
  M --> DB[(SQLite + FTS5)]
  R --> DB
  DB --> A[LangGraph: Triage / QA / Summary]
  DB --> API[FastAPI]
  A --> API --> UI[Dashboard]
```

### Repo layout
```
app/
  schemas.py      ingest.py    perception.py   memory.py
  rules.py        db.py        agent.py        main.py
  static/index.html
config/  rules.yaml  zones.yaml
data/    scenarios/*.json  clip_cache/  keyframes/  seed.db
scripts/ run_vlm.py  build_db.py  evaluate.py
tests/   test_memory.py  test_rules.py  test_index.py  test_agent_tools.py
docs/    spec.md  prompt_log.md
```

### Data model
| Table | Main fields |
|---|---|
| `frames` | frame_id, source, ts_utc, zone, description, image_path, is_keyframe |
| `telemetry` | ts_utc, lat, lon, altitude_m, battery_pct, signal, zone |
| `detections` | frame_id, entity_id, type, colour, make, make_conf, action, confidence |
| `entities` | entity_id, type, colour, label, first_seen, last_seen, visit_count, dwell_s |
| `alerts` | alert_id, rule, severity, entity_id, frame_id, ts_utc, message, recommendation, status |
| `traces` | ts, node, input, tool_calls, output, latency_ms |

### Behaviour that must be exact
- **Time:** store UTC, evaluate rules in `Asia/Kolkata`. The night window wraps: `t >= 22:00 or t < 06:00`.
- **Telemetry join:** nearest sample within 2 s; otherwise mark `telemetry_stale`.
- **Identity:** match on type and colour. Use make only at confidence 0.8 or higher, otherwise show "likely F-150".
- **Coverage-aware visits:** an entity has left only if the drone **looked at its last zone** twice in a row and did not see it. Looking elsewhere does not count. Reappearing adds a visit.
- **Alert dedup:** key is rule + entity + zone, with a cooldown.
- **VLM output:** validate with Pydantic, retry once, then fall back to a plain caption flagged `unparsed`.

### Rules
| Rule | Condition (configurable) | Severity |
|---|---|---|
| after_hours_person | Person seen 22:00-06:00 | High |
| loitering | Person in one zone for 120 s or more | Medium; Critical at night |
| restricted_zone | Person or vehicle in a restricted zone | High |
| repeated_entry | Vehicle visit_count of 2 or more in a day | Low |
| unknown_vehicle | Vehicle not on the allow-list | Medium |
| low_battery | Below 20% | High |
| signal_loss | No telemetry for more than 10 s | Critical |
| altitude_breach | Outside the configured band | High |
| gps_jump | Implied speed above the drone's limit | Medium |

### API
`GET /health` · `GET /frames?from=&to=&object=&zone=&q=` · `GET /entities` · `GET /entities/{id}` · `GET /alerts` · `POST /alerts/{id}/action` · `GET /summary` · `POST /ask` · `GET /traces` · `GET /stats`

## 5. Build blocks

### Block 0: Setup
- [ ] Start `docs/prompt_log.md`. Save the earlier planning chat and your first prompt as entry 1.
- [ ] Write 5 lines **in your own words** on how you saw the problem before prompting (needed for the video).
- [ ] Write `docs/spec.md` from section 1.
- [ ] Create a private repo, a Render account and an API key. Put the key in `.env` and Render's environment settings.
- [ ] Download one 30-90 s clip with vehicles and people (Pexels or Pixabay). Note its URL and licence.

### Block 1: Skeleton
- [ ] `schemas.py`, `db.py`, `build_db.py`
- [ ] Scenario frames carry a text description ("Frame 1: blue truck at gate"), structured detections, and matching telemetry ("00:01, location: gate")
- [ ] Scenarios: **normal_day**; **midnight_loiterer** (person first seen 23:59 at main gate, alert at 00:01); **truck_twice** (blue F150 arrives, departs, returns at 12:00)
- [ ] FastAPI with `/health` and `/frames`, deployed

> Prompt: "Read docs/spec.md. Write Pydantic schemas for Frame, Telemetry, Detection, Entity and Alert, then the SQLite layer. Show me the schemas before writing the database code."

### Block 2: Memory and rules
- [ ] `memory.py`, `rules.py`, `rules.yaml`
- [ ] Tests (write the expected behaviour yourself, let AI write the code):

| Test | Expected |
|---|---|
| Truck logged correctly | "Blue Ford F150 spotted at garage, 12:00." |
| Truck enters twice | 1 entity, visit_count 2 |
| Drone looks away and back | visit_count stays 1 |
| Midnight loiterer | Loitering alert at 00:01 at main gate |
| Window wraparound | 23:59 and 00:01 are night; 12:00 is not |
| Person walking through | No loitering alert |
| 40 frames of one person | One alert per rule, not 40 |
| Low battery, signal loss | Safety alert raised |
| Query "truck" | Only truck events returned |
| Invalid VLM JSON | No crash, frame flagged |

### Block 3: Real video
- [ ] `run_vlm.py`: sample 1 fps, drop near-duplicates (image difference threshold), force a keyframe every 10 s
- [ ] Throttle to your rate limit; cache each response by image hash so reruns cost nothing
- [ ] Simulate telemetry aligned to clip time, and label it as simulated
- [ ] Record: frames sampled, VLM calls, latency per call, tokens

> VLM prompt: "You are analysing one drone security frame. Return only JSON matching this schema: description (one sentence), objects [type, colour, make or null, make_confidence 0-1, action, position, confidence 0-1]. Report only what is visible. Use null when unsure."

### Block 4: API and agent
- [ ] Tools: `list_objects` (for "What objects were in the video?"), `query_by_time`, `query_by_object`, `entity_history`, `get_alerts`
- [ ] **Q&A:** answers only from tool results, cites frame IDs, says "not found in the log" when empty
- [ ] **Triage:** explanation and recommended action per alert, precomputed for seeded data
- [ ] **Summary:** one sentence per video, precomputed
- [ ] Protect the public link: key stays server-side, rate limit `/ask`, and show a plain tool-based answer if the quota is exhausted

### Block 5: Dashboard
Build in this order, deploying after each:
1. [ ] Source selector (3 scenarios and the real clip) and summary banner
2. [ ] Alerts feed with severity, recommendation, acknowledge / dismiss / escalate
3. [ ] Timeline with frame thumbnail, description and detections
4. [ ] Filters by object, zone, time and text
5. [ ] Chat box with example questions, citations clickable
6. [ ] Entity cards ("Blue F150: 2 visits")
7. [ ] Stats panel (frames, VLM calls, saved) and trace view
8. [ ] Zone map with drone path

### Block 6: Evaluate
- [ ] **Rules:** alert precision and recall over labelled scenarios, including negative ones
- [ ] **VLM:** hand-label about 20 keyframes; score object presence, type and colour; keep 3 failure examples
- [ ] **Q&A:** 10 questions, at least 3 whose true answer is "none"
- [ ] **Cost:** actual sampled frames against VLM calls

Report only numbers you measured. Rule results on your own scenarios show correctness against your spec, not real-world accuracy; say that.

## 6. Innovation story (30% of the grade)

Lead with three ideas and show evidence for each:
1. **Coverage-aware memory:** a patrolling drone not seeing a truck is not the same as the truck leaving. Show the test with and without it.
2. **Rules alert, LLM explains:** reliable alerts, readable recommendations.
3. **Cost cascade:** image diff, then VLM on keyframes, then LLM for questions and explanations.

Also keep a short "what I tried and changed" list as you go. It is the raw material for this criterion.

## 7. Report outline (4-6 pages)

1. Problem, user value, key requirements
2. Architecture diagram and data flow
3. Decisions and alternatives rejected
4. Assumptions (clip, simulated telemetry, one site, identity by appearance)
5. Entity memory and alert rules
6. Testing and measured results, with screenshots and failure cases
7. Scale: at 1 fps one drone produces 86,400 frames a day. Add an edge pre-filter at the dock, a queue with stateless perception workers, Postgres/TimescaleDB with pgvector or Qdrant, per-site memory, and retention tiers
8. AI tool usage, specific: what each tool wrote, what you changed, where it was wrong
9. New tools and how you learned them
10. Limitations and next steps (two identical vehicles can merge; re-identification, live streams, auth)

## 8. Video script (about 7:30)

| Time | Content |
|---|---|
| 0:00 - 1:30 | Problem, your thinking before prompting, first prompt, IDE and prompt log |
| 1:30 - 2:30 | Clip to keyframes to VLM JSON, with the cost numbers |
| 2:30 - 3:45 | Midnight scenario: alert, recommendation, human action |
| 3:45 - 4:45 | Truck twice: entity memory and the coverage-aware case |
| 4:45 - 5:45 | "Show all truck events", follow-up questions including a "not found", summary |
| 5:45 - 6:30 | Architecture and scale |
| 6:30 - 7:30 | Tests running, one failure you found and fixed, next steps |

Record short screen clips of your process during the build. Open the app a few minutes before recording so it is awake.

## 9. Risks to watch

| Risk | Response |
|---|---|
| Deploy fails late | Deployed in block 1; redeploy after every block |
| Quota or outage | Cached perception; tool-based fallback for Q&A |
| VLM guesses a make | Confidence gate and "likely" label |
| Public footage lacks a night intruder | Scripted scenarios for rules, real clip for perception; state this |
| Agent invents an answer | Tool-only answers, citations, negative test questions |
| Video rejected | Voiceover, 5-8 minutes, do a 20 s audio test |
| Cannot explain your own build | After each block, explain the module aloud; ask AI about anything unclear |

## 10. Submission checklist

- [ ] App opens in incognito; pinger running and left on during review
- [ ] Report is "anyone with the link can view"
- [ ] Video link plays logged out, voice audible, length 5:00-8:00
- [ ] No API keys or the assignment PDF in anything shared
- [ ] Confirmation screenshot saved
