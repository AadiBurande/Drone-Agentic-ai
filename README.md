# Drone Security Analyst Agent

[![Live Demo](https://img.shields.io/badge/Live%20Console-Render-0ea5e9?style=for-the-badge&logo=render&logoColor=white)](https://drone-security-analyst-flj4.onrender.com)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Pytest-15%2F15%20Passed-22c55e?style=for-the-badge&logo=pytest&logoColor=white)](#automated-tests--measured-evaluation)

An autonomous drone security monitoring and analyst console that converts aerial video and flight telemetry into a structured, searchable security ledger—combining **cost-controlled VLM perception**, **coverage-aware entity memory**, **deterministic YAML alerting**, and **strictly cited LangGraph Q&A** backed by SQLite FTS5.

**Live Deployment:** [https://drone-security-analyst-flj4.onrender.com](https://drone-security-analyst-flj4.onrender.com)  
**Interactive API Docs:** [https://drone-security-analyst-flj4.onrender.com/docs](https://drone-security-analyst-flj4.onrender.com/docs)

---

## Feature Specification

### User Value Proposition
Security drones generate hours of continuous video and flight telemetry, creating an operational bottleneck: operators cannot manually review raw footage to catch brief intrusions, repeat vehicles, or drone safety faults. Streaming every frame to a Vision-Language Model (VLM) is cost-prohibitive, and relying on an LLM to raise security alerts is non-deterministic.

The **Drone Security Analyst Agent** solves both by separating perception, deterministic alerting, and tool-grounded reasoning—giving operators immediate, auditable threat escalations and one-click `[frame_id]` verification back to the exact source frame.

### Key Requirements

| ID | Requirement | Measurable Acceptance Criterion | Verification |
|---|---|---|---|
| **REQ-1** | **Deterministic Security & Safety Alerting** | Evaluate 9 configurable YAML rules (5 security, 4 telemetry safety) in `Asia/Kolkata` (IST) with midnight wraparound (`22:00–06:00`) and 600s cooldown deduplication; raise **0 false alerts** on normal daytime patrols. | `tests/test_rules.py` + 6-scenario benchmark (`100%` precision/recall, `2/2` clean negatives). |
| **REQ-2** | **Coverage-Aware Entity Memory** | Track recurring objects across frames by `(type, colour)` with a `make_conf >= 0.8` gate (`likely <make>` below threshold), and confirm departure only after **2 consecutive empty checks of the entity's last zone** to prevent false repeat visits when the drone pans away. | `tests/test_memory.py` + `truck_twice` A/B test (`2` visits measured vs. `3` on naive baseline). |
| **REQ-3** | **Cost-Controlled Perception & Grounded Q&A** | Reduce VLM calls by `>= 60%` via keyframe deduplication + SHA-256 caching; answer operator questions strictly through SQLite tools with clickable `[frame_id]` citations and return `"Not found in the log."` for absent entities. | `72.9%` VLM frame reduction (`85 -> 23`) + 10-question Q&A benchmark (`7/7` positive, `3/3` negative, `100%` citation validity). |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["1. Perception & Telemetry Pipeline"]
        V[Drone Video MP4] -->|1 fps + Grayscale Dedup| KF[Keyframes JPEG]
        KF -->|SHA-256 Cache| VLM[Gemini 3.5 Flash-Lite VLM]
        VLM -->|Pydantic v2 Coercion + Retry| DET[Structured Detections]
        TEL[Drone Telemetry 1 Hz] -->|Nearest <= 2s Align| ALIGN[Aligned Frame + Telemetry]
        DET --> ALIGN
    end

    subgraph Core ["2. Deterministic State & Alert Engine"]
        ALIGN --> MEM[Coverage-Aware Entity Memory]
        MEM --> RULES[YAML Rules Engine - 9 Rules + 600s Dedup]
        RULES --> DB[(SQLite + FTS5 Index)]
        MEM --> DB
        ALIGN --> DB
    end

    subgraph Agent ["3. LangGraph Multi-Node Agent"]
        DB <-->|5 SQLite Tools| QA[qa_plan -> qa_tools -> qa_synthesize]
        DB --> TRI[triage_node]
        DB --> SUM[summary_node]
    end

    subgraph Serving ["4. FastAPI & SOC Dashboard"]
        QA --> API[FastAPI REST API + /ask Rate Limit]
        TRI --> API
        SUM --> API
        DB --> API
        API --> UI[Single-Page SOC Dashboard]
    end
```

### Core Capabilities
- **Video Analysis & Cost Cascade (`scripts/run_vlm.py`, `app/perception.py`):** Samples video at 1 fps, drops near-duplicate frames via grayscale pixel-differencing with a 10-second heartbeat, hashes keyframes with SHA-256 for zero-cost re-runs (`data/clip_cache/`), and validates VLM JSON with Pydantic v2 pre-validators (`app/schemas.py`).
- **Telemetry Processing (`scripts/build_db.py`, `app/rules.py`):** Aligns frames to nearest 1 Hz telemetry (`<= 2.0 s`, flagging `telemetry_stale` otherwise) and monitors `low_battery`, `signal_loss`, `altitude_breach`, and `gps_jump` (Haversine speed > 25 m/s).
- **Coverage-Aware Entity Memory (`app/memory.py`):** Links detections across frames, computes zone dwell time, uses human-centric person labels (`Person in black clothing`), and prevents false visit increments when the drone pans away.
- **Frame Indexing & Grounded Q&A (`app/db.py`, `app/agent.py`):** Indexes frames in SQLite with `frames_fts` (FTS5) and B-tree indexes. A 3-node LangGraph workflow (`qa_plan -> qa_tools -> qa_synthesize`) answers operator questions strictly from 5 SQLite tools with clickable `[frame_id]` citations and full execution tracing.
- **Modern SOC Dashboard (`app/static/index.html`):** Tabbed workspace (**Alerts & Triage**, **Frame Timeline**, **Entities & Map**, **System & Traces**) with mission selector pills, keyframe lightbox inspection, SVG patrol zone mapping, visual VLM cost-cascade bar, and a sticky **AI Security Analyst** copilot.

---

## Automated Tests & Measured Evaluation

### Automated Test Suite (`pytest -v`)
All **15 unit and integration tests** pass in **1.57s**:

| Test Module | Coverage | Status |
|---|---|---|
| `tests/test_memory.py` (3) | Repeat entry (`2` visits), drone pan-away stability (`1` visit vs. naive `2`), low `make_conf` hedging (`likely Ford F150`) | **3/3 PASSED** |
| `tests/test_rules.py` (5) | IST midnight wraparound, CRITICAL loitering at `00:01`, daytime walker (`0` alerts), 40-frame deduplication, battery & signal safety faults | **5/5 PASSED** |
| `tests/test_index.py` (2) | FTS5 + structured truck filtering (`0` alerts on `normal_day`), invalid VLM JSON retry and `unparsed` fallback | **2/2 PASSED** |
| `tests/test_agent_tools.py` (5) | SQLite tool queries, cited Q&A + trace logging, `"Not found in the log."` rejection, summary & triage nodes | **5/5 PASSED** |

### Measured Benchmark (`scripts/evaluate.py`)

| Dimension | Metric | Measured Result |
|---|---|---|
| **Deterministic Rules** | Precision / Recall / F1 (6 labelled scenarios, 2 clean negatives) | **100.0% / 100.0% / 100.0%** (`9` TP, `0` FP, `0` FN) |
| **Coverage-Aware Memory** | `truck_twice` visit count (Ground truth: `2`) | **2 visits** (Naive baseline: `3`, +1 false visit) |
| **Grounded Q&A (Live LLM)** | 10-question benchmark (`7` positive, `3` negative) | **100.0% (10/10)**, `100%` valid citations, `2030 ms` avg |
| **Grounded Q&A (Fallback)** | Deterministic tool-only mode (0 LLM calls) | **100.0% (10/10)**, `100%` valid citations, `4.27 ms` avg |
| **VLM Cost Cascade** | `raw_clip.mp4` (`84s`, `gemini-3.5-flash-lite`) | **72.9% saved** (`85` sampled → `23` keyframes), `23/23` cache hits, `0` unparsed |

---

## Local Setup & Quickstart (Windows PowerShell)

1. **Clone the repository and activate the virtual environment:**
   ```powershell
   git clone https://github.com/AadiBurande/Drone-Agentic-ai.git
   cd Drone-Agentic-ai
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set your `GEMINI_API_KEY` (optional for local fallback mode; required for live Gemini Q&A and uncached VLM inference).

3. **Seed the SQLite database and run tests:**
   ```powershell
   python scripts\build_db.py
   pytest -v
   ```

4. **Start the FastAPI server and open the dashboard:**
   ```powershell
   uvicorn app.main:app --reload
   ```
   Open **`http://127.0.0.1:8000`** in your browser.

5. **Reproduce the evaluation benchmark:**
   ```powershell
   python scripts\evaluate.py --qa-fallback
   ```

---

## Key API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Single-page SOC Dashboard |
| `GET` | `/health` | Service status, DB row counts, and active mission sources |
| `GET` | `/zones` | Property patrol & restricted zones from `config/zones.yaml` |
| `GET` | `/frames` | Filter indexed frames by `source`, `object`, `zone`, `from`, `to`, and FTS5 `q` |
| `GET` | `/entities` | List coverage-aware tracked entities and visit/dwell stats |
| `GET` | `/alerts` | List security & safety alerts with AI triage recommendations |
| `POST` | `/alerts/{alert_id}/action` | Update alert status (`acknowledged`, `escalated`, `dismissed`) |
| `POST` | `/ask` | Grounded LangGraph Q&A with clickable `[frame_id]` citations (rate-limited) |
| `GET` | `/telemetry` | 1 Hz drone GPS, altitude, battery, and signal waypoints |
| `GET` | `/traces` | LangGraph execution audit log (node, tools called, latency) |
| `GET` | `/stats` | Database counts and VLM cost-cascade metrics |

---

## Project Structure

```text
├── app/
│   ├── main.py           # FastAPI routes, rate limiting, static serving
│   ├── agent.py          # LangGraph Q&A, triage, and summary workflows
│   ├── db.py             # SQLite schema, FTS5 indexing, query helpers
│   ├── memory.py         # Coverage-aware entity tracker
│   ├── rules.py          # Deterministic 9-rule YAML engine + cooldown dedup
│   ├── perception.py     # Gemini VLM client, SHA-256 caching, retry/fallback
│   ├── schemas.py        # Pydantic v2 models & VLM output coercion
│   └── static/index.html # Tabbed glassmorphic SOC dashboard
├── config/
│   ├── rules.yaml        # Security & telemetry rule thresholds
│   └── zones.yaml        # Property zones & restricted area coordinates
├── data/
│   ├── scenarios/        # Scripted test missions (midnight_loiterer, truck_twice, normal_day)
│   ├── keyframes/        # Extracted real-clip JPEG thumbnails
│   ├── seed.db           # Pre-seeded SQLite database
│   └── real_clip_stats.json
├── docs/
│   ├── eval_summary.md   # Measured Block 6 evaluation tables
│   └── prompt_log.md     # Pre-prompt design & engineering iteration log
├── scripts/
│   ├── run_vlm.py        # 1 fps sampling, dedup, cached VLM pipeline
│   ├── build_db.py       # Scenario + real-clip ingestion & DB seeder
│   └── evaluate.py       # Rules, memory A/B, VLM, Q&A, and cost benchmark
├── tests/                # 15 automated pytest unit & integration tests
└── render.yaml           # Render deployment Blueprint
```