# VIGILANCE AI — Submission Report Outline

## 1. Executive Summary
- Goal: Prototype a Verkos-style General Security autonomous drone analyst for FlytBase's Agentic AI Engineer hiring assignment.
- Outcome: End-to-end dark-themed Streamlit command center backed by a checkpointed LangGraph `StateGraph`, Pydantic-validated VLM adapter (open-source `Qwen3-VL`/`Molmo 2` slot + zero-key fallback), geo-anchored false-alarm overrides, HITL interrupt/resume, Langfuse observability, forensic Q&A, and JSON/Excel exports.

## 2. Verkos AI Comparison & Architectural Gaps
| Capability | Verkos / Enterprise Reference | VIGILANCE AI Prototype | Gap / Next Production Step |
| --- | --- | --- | --- |
| Live Multi-Feed Ingestion | Multi-drone RTSP/WebRTC fleet streams | 4-feed switcher (`DRONE_02_WAREHOUSE` live 4K MP4 + 3 standby cams) | Connect live MediaMTX/WebRTC ingestion & GPU frame decoder |
| Compute-Aware Frame Gating | Edge motion/object pre-filtering before VLM | `PerceptionGate` (Adaptive motion/flame HSV ratio vs Fixed 5–30s) | Add lightweight YOLOv11-nano / TensorRT tracker on edge |
| Scene Understanding | Hosted multimodal VLM + RAG memory | Pluggable `OpenSourceVLMAdapter` (`Qwen3-VL` / `Molmo 2`) + deterministic keyframe fallback | Fine-tune / evaluate on thermal + night-vision aerial datasets |
| Human-in-the-Loop Escalation | Auditable dispatch approval workflow | LangGraph `interrupt()` + `Command(resume=...)`, idempotent per `incident_id + action` | Replace `MemorySaver` with Postgres checkpointer + RBAC auth |
| False-Alarm Suppression | Site-aware contextual rules & overrides | Geo-anchored `ZoneNote` (zone name + Haversine `radius_m`) | Add schedule windows (cron/time-of-day) & polygon geofences |
| Forensic Search & Reporting | Vector + metadata video search & exports | Synonym-aware filter (`"show all truck events"`), Q&A, JSON/Excel | Add CLIP/SigLIP frame embeddings in Qdrant/pgvector |
| Observability & Evals | Full trace lineage & cost tracking | Optional Langfuse `CallbackHandler` via `.env` (safe no-op) | Add automated Golden-set regression evals in CI |

## 3. Tool & Architecture Choices
- **LangGraph**: Chosen for explicit cyclic/branching state control (`perception_gate` skip path, `human_review_interrupt` pause/resume via checkpointing) over ad-hoc prompt chains.
- **Pydantic v2**: Guarantees strict schema validation between VLM JSON outputs, rule evaluation, UI cards, and exports.
- **Open-Source VLM Slot + Zero-Key Fallback**: Demonstrates production extensibility (`Qwen3-VL` / `Molmo 2`) while ensuring reviewers can run the deployed app immediately with zero paid API keys.
- **OpenCV + Pillow HUD**: Renders crisp real-time aerial HUD telemetry overlays and bounding-box isolation frames directly on pre-extracted keyframes (`assets/keyframes/`), keeping cloud deployments fast without a 321 MB MP4 upload.
- **Langfuse (`.env`)**: Cleanly reads `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_BASE_URL` (falling back to `LANGFUSE_HOST`), avoiding hard failures when keys are omitted.

## 4. Verification & Test Results
- Automated suite (`tests/test_pipeline.py`) — **6/6 passing**:
  1. `test_structure_fire_critical_alert_and_hitl_resume`: Verifies CRITICAL barn fire alert, LangGraph `interrupt()`, `Command(resume="DISPATCH_UNITS")`, and duplicate action idempotency.
  2. `test_midnight_loitering_alert`: Verifies `"Person loitering at main gate, 00:01."` escalates to `CRITICAL` and pauses for HITL.
  3. `test_repeat_vehicle_logging`: Verifies repeat `"Blue Ford F150 spotted at garage, 12:00."` sightings are preserved with incremented occurrence counts.
  4. `test_zone_note_false_alarm_suppression`: Verifies active geo-anchored `ZoneNote` suppresses false alarms and bypasses HITL interrupt while retaining audit frame.
  5. `test_frame_index_filtering_and_truck_queries`: Verifies timestamp range, zone filter, and `"show all truck events"` synonym search + summary.
  6. `test_perception_gate_skip_vlm_and_exports_and_langfuse_noop`: Verifies VLM skip routing on low motion, safe Langfuse no-op, and valid JSON/Excel (`.xlsx`) exports.

## 5. AI-Tool Directing Log
1. **Discovery & Asset Audit**: Inspected workspace layout (`assets/Videos/11584957-uhd_3840_2160_30fps.mp4`, `assets/UI_Reference/Gemini_Generated_Image_5ec18b1a90448082.png`), checked installed packages (`langgraph 1.2.24`, `langfuse 5.3.0`, `streamlit 1.52.1`), and visually inspected extracted frames across `00:00–01:44` to anchor exact normalized bounding boxes.
2. **Pass 1 — Core Pipeline & Tests**: Scaffolded `schemas.py`, `perception.py`, `rules.py`, `indexer.py`, `seed_data.py`, `vlm_adapter.py`, `graph.py`, and `tests/test_pipeline.py`. Verified Langfuse v5 `CallbackHandler` signature before writing `graph.py`.
3. **Pass 2 — Command-Center UI & Deployment Prep**: Built `app.py` matching the dark slate/navy visual reference with live HUD overlays, isolated detection boxes, HITL `Command(resume=...)` buttons, forensic tabs, and zero-key `assets/keyframes/` cloud fallback.
4. **Hardening & Smoke Test**: Ran `pytest`, checked Streamlit import/syntax & headless startup, and verified `.gitignore` excludes `.env` and the 321 MB MP4.
