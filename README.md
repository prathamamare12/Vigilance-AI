# VIGILANCE AI — External-Source Continuous Drone Security Analyst

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://vigilance-ai-phvnwcwexb8namwpsgvk3o.streamlit.app/)

**Live Deployed App:** [https://vigilance-ai-phvnwcwexb8namwpsgvk3o.streamlit.app/](https://vigilance-ai-phvnwcwexb8namwpsgvk3o.streamlit.app/)

A full-width, dark-themed, General Security drone analyst command center built with **Streamlit**, **OpenCV continuous multi-cue stream tracking**, **LangGraph** (checkpointing + human-in-the-loop interrupts), **Pydantic v2**, **Langfuse** observability (`.env`), and an open-source **VLM adapter slot** (`Qwen3-VL` / `Molmo 2`).

Built for the **FlytBase Agentic AI Engineer** hiring assignment.

## Key Features

- **Sidebar-Free Full-Width External Video Input:**
  - Launches directly into a clean **Load External Source Video** dropzone (no sidebar).
  - Supports **Upload Video File** (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, up to `500 MB`) AND **Local File Path / Direct HTTP(S) Video URL**.
  - Oversized (`>140 MB`) or non-browser codec/container videos (`.mov`, `.mkv`, `.avi`, HEVC, MPEG-4) are automatically transcoded via `imageio-ffmpeg` into smooth H.264 `yuv420p` `+faststart` web streams served from `/app/static/streams/`.
  - Compact **Replace Video** / **Clear Video** bar lets you swap or reset the external video at any time, cleanly re-keying the LangGraph `thread_id`, detections, and event index.
- **Single-Decoder Synchronized Dual-Video Playback:**
  - **MAIN SCREEN - DRONE FOOTAGE** plays the **raw, unannotated video feed** with shared Play/Pause, timeline scrubber, speed (`0.5×`–`2×`), and restart controls.
  - **DETECTION FRAME** mirrors the exact hardware-decoded GPU frames from `#rawVid` onto a HiDPI `<canvas>` (`ctx.drawImage(rawVid, ...)`) — zero duplicate video buffering, zero seek stalls, smoothly interpolated bounding boxes, confidence scores, and edge-safe labels.
- **Continuous Multi-Cue Tracking (Curated + Generic External Videos):**
  - Detects **Active Fire**, **Smoke Plumes** (cool-tinted dusk smoke + neutral dark smoke with texture filtering), **Red Emergency Vehicles / Fire Trucks** (strict crimson chroma + fill guard to reject flasher wall reflections), **Fluid Spill Hazards** (specular glare + connected wet pool), and **Moving Objects / Vehicles** (with global camera-pan suppression and empty-asphalt ghost rejection).
  - Works on **any arbitrary external video**, dynamically deriving `event_type`, `severity`, `detection_tag`, `caption`, and grounded one-sentence summary from what was actually detected.
  - Known dataset filenames (e.g., `11584957`, `12901485`, `14424780`, `8365988`) automatically apply their tuned zone timelines when uploaded externally.
- **LangGraph StateGraph + Checkpointing + HITL:**
  ```text
  ingest_telemetry -> perception_gate
    -> (skip_vlm? index_and_persist : vlm_extract)
  vlm_extract -> rule_and_context_eval
    -> (CRITICAL & undecided? human_review_interrupt : index_and_persist)
  human_review_interrupt -> index_and_persist -> forensics_qa -> END
  ```
  Uses `langgraph.types.interrupt()` to pause on `CRITICAL` alerts and resumes via `Command(resume=...)` when the operator clicks **CONFIRM INCIDENT**, **DISPATCH UNITS**, or **NOTIFY MANAGEMENT**. Side effects are strictly idempotent per `incident_id:action`.
- **Stream Indexing & Export Tabs:**
  - `Indexed Stream Events` (filter by timestamp, zone, object/keyword, severity)
  - `Export (JSON / Excel)` (download structured report JSON or multi-sheet `.xlsx` workbook)
- **Langfuse Observability (`.env`):**
  - Reads `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_BASE_URL` (falling back to `LANGFUSE_HOST`), shows `LANGFUSE: ON` / `LANGFUSE: NO-OP` in the top bar, and no-ops safely when keys are absent.

## Enabling Open-Source VLM (Qwen2.5-VL / Qwen3-VL) for Any Drone Footage

By default, **Demo Fallback Mode** is ON so the app runs immediately with zero API keys using the built-in OpenCV multi-cue tracker.

To enable zero-shot **2D bounding-box + reasoning** on *any* arbitrary uploaded video:
1. Add your Hugging Face token (or OpenAI-compatible vLLM / Ollama / OpenRouter URL) to `.env`:
   ```env
   VLM_MODEL_NAME=Qwen/Qwen2.5-VL-7B-Instruct
   # Or: VLM_MODEL_NAME=Qwen/Qwen3-VL-8B-Instruct
   HF_TOKEN=hf_your_token_here
   # Optional custom endpoint:
   # VLM_ENDPOINT_URL=http://localhost:8000/v1/chat/completions
   ```
2. Restart `streamlit run app.py` and toggle **Demo Fallback Mode** **OFF**.
3. VIGILANCE AI will sample the uploaded video, parse native `bbox_2d` coordinates (`[0..1000]`, `[0..1]`, or pixels) into smooth interpolated `<canvas>` tracks, update the **EVENT DETECTION AGENT** and `Indexed Stream Events` table, and cache results separately under `assets/streams/*_vlm_*_tracks.json`. Any failed frame safely falls back to OpenCV.

## Quick Start (Local)

```powershell
python -m pip install -r requirements.txt
copy .env.example .env   # optional — add Langfuse keys or leave empty for safe no-op

# Run automated tests
python -m pytest -v tests/test_pipeline.py

# Launch external-source dual-stream dashboard
streamlit run app.py
```

Open `http://localhost:8501`, upload any video file (or enter a local file path / direct video URL), and both the raw feed and synchronized detection stream will launch immediately.

## Test Coverage

Run `python -m pytest -v tests/test_pipeline.py` to verify:
- External video upload ingestion (`ingest_uploaded_video` & `create_feed_from_video_path`), generic continuous tracking, grounded summary generation, and LangGraph execution with uploaded video telemetry.
- Continuous OpenCV stream tracking (`_tracks.json`) with normalized `[0, 1]` bounding boxes.
- Structure fire and trailer fire `CRITICAL` alerts + LangGraph `interrupt()` / `Command(resume=...)` + idempotency.
- Midnight loitering escalation (`00:01` at `main_gate`).
- Repeat vehicle sighting retention (`Blue Ford F150`).
- Geo-anchored zone-note false-alarm suppression.
- Stream event filtering & `"show all truck events"` synonym search.
- Low-motion perception gate VLM-skip routing, Langfuse no-op safety, and JSON/Excel exports.
