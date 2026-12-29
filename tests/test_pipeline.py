"""Pytest suite for VIGILANCE AI external-source stream detection, LangGraph HITL, rules, and indexing."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import openpyxl
from langgraph.checkpoint.memory import MemorySaver

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph import build_langfuse_handler, build_vigilance_graph, make_run_config, resume_hitl_decision
from indexer import (
    answer_followup_qa,
    export_excel_bytes,
    export_json,
    filter_frames,
    generate_one_sentence_summary,
    search_events,
)
from rules import apply_human_action
from schemas import EventType, IncidentRecord, Severity, VLMResult, ZoneNote
from seed_data import (
    build_indexed_records_for_feed,
    create_feed_from_video_path,
    discover_video_files,
    get_feeds,
    get_seed_indexed_frames,
    get_seed_logs,
    ingest_uploaded_video,
)
from stream_processor import (
    STREAMS_CACHE_DIR,
    _model_slug,
    analyze_video_stream,
    summarize_stream_windows,
)
from vlm_adapter import (
    OpenSourceVLMAdapter,
    _extract_json_object,
    _parse_bbox_2d,
    get_vlm_status,
)


def test_source_video_library_autodiscovery():
    """All 4 videos in assets/videos/ remain discoverable and stream-ready."""
    video_files = discover_video_files()
    assert len(video_files) == 4, f"Expected 4 videos, found {len(video_files)}: {video_files}"
    feeds = get_feeds()
    assert len(feeds) == 4
    for f in feeds:
        assert f.stream_url and f.stream_url.startswith("app/static/streams/")
        assert f.duration_s > 0
        assert f.preview_image_path and Path(f.preview_image_path).exists()


def test_external_video_upload_and_generic_stream_pipeline():
    """Uploading an arbitrary renamed external video works end-to-end with LangGraph & dynamic summary."""
    sample_src = Path(ROOT / "assets" / "Videos" / "12901485-uhd_3840_2160_24fps.mp4")
    assert sample_src.exists()

    # Simulate uploading the file externally under a brand-new generic filename.
    with sample_src.open("rb") as fh:
        feed = ingest_uploaded_video("external_patrol_clip.mp4", fh)

    try:
        assert feed.feed_id.startswith("UPLOAD_")
        assert feed.stream_url and feed.stream_url.startswith("app/static/streams/")
        assert feed.preview_image_path and Path(feed.preview_image_path).exists()
        assert feed.duration_s > 0

        stream_data = analyze_video_stream(feed, target_hz=1.2)
        assert stream_data["sample_count"] >= 5
        for s in stream_data["samples"]:
            for b in s["boxes"]:
                assert 0.0 <= b["x1"] < b["x2"] <= 1.0
                assert 0.0 <= b["y1"] < b["y2"] <= 1.0

        windows = build_indexed_records_for_feed(feed, stream_data)
        assert len(windows) >= 1
        win = windows[0]
        summary = generate_one_sentence_summary(windows, [], [])
        # Grounded summary must NOT hardcode "barn structure fire" for an arbitrary upload!
        assert "barn structure fire" not in summary.lower()
        assert win.zone in summary

        # Verify LangGraph accepts the external upload cleanly via grounded vlm_result seed.
        graph = build_vigilance_graph(checkpointer=MemorySaver())
        config, _ = make_run_config(f"{feed.feed_id}_test")
        vlm_seed = VLMResult(
            frame_id=win.frame_id,
            timestamp_s=win.timestamp_s,
            timestamp_str=win.timestamp_str,
            zone=win.zone,
            location_label=win.location_label,
            event_type=win.event_type,
            detection_tag=win.detection_tag,
            caption=win.caption,
            confidence=win.confidence,
            detections=win.detections,
            objects=win.objects,
            model_name=win.model_name,
            inference_ms=win.inference_ms,
            is_fallback=True,
            image_path=feed.preview_image_path,
        ).model_dump(mode="json")

        out = graph.invoke(
            {
                "feed_id": feed.feed_id,
                "timestamp_s": win.timestamp_s,
                "sampling_mode": "adaptive",
                "demo_fallback": True,
                "vlm_result": vlm_seed,
                "zone_notes": [],
                "indexed_frames": [w.model_dump(mode="json") for w in windows],
                "event_logs": [],
                "incidents": [],
                "applied_action_keys": [],
                "node_trace": [],
                "telemetry": {
                    "resolution": feed.resolution,
                    "fps": feed.fps,
                    "video_path": feed.video_path,
                    "image_path": feed.preview_image_path,
                    "motion_score": 0.7,
                    "frame_diff": 0.7,
                },
            },
            config=config,
        )
        assert "ingest_telemetry" in out["node_trace"]
        assert "vlm_extract" in out["node_trace"]
        assert out["indexed_frame"]["feed_id"] == feed.feed_id
        assert out["indexed_frame"]["caption"] == win.caption

        # Also test direct local path helper.
        feed_local = create_feed_from_video_path(sample_src)
        assert feed_local.duration_s > 0
        assert feed_local.stream_url and feed_local.stream_url.startswith("app/static/streams/")
    finally:
        # Clean up temporary upload test artifacts so workspace stays tidy.
        for p in (
            Path(feed.video_path) if feed.video_path else None,
            Path(feed.preview_image_path) if feed.preview_image_path else None,
            ROOT / "assets" / "streams" / f"{feed.feed_id}_tracks.json",
            ROOT / "static" / "streams" / f"{feed.feed_id}.mp4",
        ):
            if p and p.exists():
                p.unlink(missing_ok=True)


def test_continuous_stream_tracker_outputs_tracks():
    """Continuous OpenCV stream detector produces timestamped tracks across video playback."""
    feeds = get_feeds()
    shortest = min(feeds, key=lambda f: f.duration_s)
    stream_data = analyze_video_stream(shortest, target_hz=1.5)
    assert stream_data["sample_count"] >= 5
    samples = stream_data["samples"]
    assert samples[0]["t"] < samples[-1]["t"]
    assert any(len(s["boxes"]) > 0 for s in samples)
    for s in samples:
        for b in s["boxes"]:
            assert 0.0 <= b["x1"] < b["x2"] <= 1.0
            assert 0.0 <= b["y1"] < b["y2"] <= 1.0
    windows = summarize_stream_windows(shortest, stream_data)
    assert len(windows) >= 1


def test_structure_fire_critical_alert_and_hitl_resume():
    """Continuous fire alert triggers CRITICAL escalation, LangGraph interrupt(), and idempotent resume."""
    graph = build_vigilance_graph(checkpointer=MemorySaver())
    thread_id = "test_fire_hitl"
    config, _ = make_run_config(thread_id)

    initial_state = {
        "feed_id": "DRONE_02_WAREHOUSE",
        "timestamp_s": 18.0,
        "sampling_mode": "adaptive",
        "demo_fallback": True,
        "zone_notes": [],
        "indexed_frames": [],
        "event_logs": [],
        "incidents": [],
        "applied_action_keys": [],
        "node_trace": [],
        "telemetry": {"wall_clock_hhmm": "18:42", "motion_score": 0.85, "frame_diff": 0.80},
    }

    paused = graph.invoke(initial_state, config=config)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "HITL_CRITICAL_ALERT"
    assert "DISPATCH_UNITS" in payload["allowed_actions"]

    snapshot = graph.get_state(config)
    assert snapshot.next == ("human_review_interrupt",)

    resumed = resume_hitl_decision(
        graph,
        thread_id=thread_id,
        action="DISPATCH_UNITS",
        actor="Shift Lead",
        note="Engine 2 rolling",
    )
    assert "__interrupt__" not in resumed
    assert resumed["incident"]["status"] == "DISPATCHED"
    assert resumed["incident"]["human_decision"] == "DISPATCH_UNITS"
    assert "human_review_interrupt" in resumed["node_trace"]
    assert "index_and_persist" in resumed["node_trace"]
    assert "forensics_qa" in resumed["node_trace"]

    inc = IncidentRecord.model_validate(resumed["incident"])
    _, keys_after_first, applied_1 = apply_human_action(
        inc, "DISPATCH_UNITS", actor="Shift Lead", note="Engine 2 rolling"
    )
    assert applied_1 is False
    assert len(keys_after_first) == len(resumed["applied_action_keys"])
    assert len(inc.actions_taken) == 1

    inc2, keys_after_second, applied_2 = apply_human_action(
        inc, "NOTIFY_MANAGEMENT", actor="Shift Lead", note="VP Ops paged"
    )
    assert applied_2 is True
    assert len(keys_after_second) == 2
    assert len(inc2.actions_taken) == 2


def test_vehicle_fire_feed_triggers_critical_alert():
    """Trailer-fire feed (DRONE_03_YARD_FIRE) triggers CRITICAL alert."""
    graph = build_vigilance_graph(checkpointer=MemorySaver())
    config, _ = make_run_config("test_trailer_fire")
    paused = graph.invoke(
        {
            "feed_id": "DRONE_03_YARD_FIRE",
            "timestamp_s": 5.0,
            "sampling_mode": "adaptive",
            "demo_fallback": True,
            "zone_notes": [],
            "indexed_frames": [],
            "event_logs": [],
            "incidents": [],
            "applied_action_keys": [],
            "node_trace": [],
            "telemetry": {"wall_clock_hhmm": "15:10", "motion_score": 0.75, "frame_diff": 0.7},
        },
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["indexed_frame"]["event_type"] == EventType.VEHICLE_FIRE.value
    assert paused["indexed_frame"]["severity"] == Severity.CRITICAL.value


def test_midnight_loitering_alert():
    """Person loitering at main gate at 00:01 escalates to CRITICAL and triggers HITL."""
    graph = build_vigilance_graph(checkpointer=MemorySaver())
    config, _ = make_run_config("test_midnight_loiter")

    paused = graph.invoke(
        {
            "feed_id": "PERIMETER_RTSP_FEED",
            "timestamp_s": 5.0,
            "sampling_mode": "adaptive",
            "demo_fallback": True,
            "zone_notes": [],
            "indexed_frames": [],
            "event_logs": [],
            "incidents": [],
            "applied_action_keys": [],
            "node_trace": [],
            "telemetry": {
                "wall_clock_hhmm": "00:01",
                "motion_score": 0.65,
                "frame_diff": 0.50,
                "lat": 41.8768,
                "lon": -87.6305,
            },
        },
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["indexed_frame"]["event_type"] == EventType.LOITERING.value
    assert paused["indexed_frame"]["severity"] == Severity.CRITICAL.value
    assert "00:01" in paused["indexed_frame"]["caption"]


def test_repeat_vehicle_logging():
    """Repeat Blue Ford F150 sightings are retained and count incremented (never dropped)."""
    graph = build_vigilance_graph(checkpointer=MemorySaver())
    seed_logs = [lg.model_dump(mode="json") for lg in get_seed_logs()]

    config, _ = make_run_config("test_repeat_vehicle")
    out = graph.invoke(
        {
            "feed_id": "FIXED_CAM_EAST_YARD",
            "timestamp_s": 22.0,
            "sampling_mode": "adaptive",
            "demo_fallback": True,
            "zone_notes": [],
            "indexed_frames": [],
            "event_logs": seed_logs,
            "incidents": [],
            "applied_action_keys": [],
            "node_trace": [],
            "telemetry": {
                "wall_clock_hhmm": "12:12",
                "motion_score": 0.42,
                "frame_diff": 0.40,
                "lat": 41.8774,
                "lon": -87.6275,
            },
        },
        config=config,
    )
    assert "__interrupt__" not in out
    assert out["indexed_frame"]["dedup_count"] >= 3
    f150_logs = [lg for lg in out["event_logs"] if "f150" in lg["message"].lower()]
    assert len(f150_logs) == 3
    assert any("12:00" in lg["message"] for lg in f150_logs)


def test_zone_note_false_alarm_suppression():
    """Active geo-anchored zone note suppresses fire false alarm & skips HITL interrupt."""
    graph = build_vigilance_graph(checkpointer=MemorySaver())
    config, _ = make_run_config("test_zone_suppression")

    override_note = ZoneNote(
        note_id="zn_test_drill",
        zone="barn_north",
        lat=41.8781,
        lon=-87.6298,
        radius_m=200.0,
        note_text="Authorized firefighter live-burn training drill",
        suppress_event_types=[EventType.STRUCTURE_FIRE.value, EventType.SMOKE.value],
        active=True,
    )

    out = graph.invoke(
        {
            "feed_id": "DRONE_02_WAREHOUSE",
            "timestamp_s": 18.0,
            "sampling_mode": "adaptive",
            "demo_fallback": True,
            "zone_notes": [override_note.model_dump(mode="json")],
            "indexed_frames": [],
            "event_logs": [],
            "incidents": [],
            "applied_action_keys": [],
            "node_trace": [],
            "telemetry": {"wall_clock_hhmm": "14:15", "motion_score": 0.90, "frame_diff": 0.85},
        },
        config=config,
    )
    assert "__interrupt__" not in out
    assert out["indexed_frame"]["suppressed"] is True
    assert out["indexed_frame"]["severity"] == Severity.INFO.value
    assert "zn_test_drill" in (out["indexed_frame"]["suppression_reason"] or "")
    assert out["incident"]["status"] == "SUPPRESSED_FALSE_ALARM"


def test_stream_index_filtering_and_truck_queries():
    """Filter stream event windows by timestamp, zone, and 'show all truck events'."""
    frames = get_seed_indexed_frames()
    logs = get_seed_logs()

    mid = filter_frames(frames, timestamp_range=(35.0, 75.0))
    assert len(mid) == 1
    assert mid[0].zone == "access_road"

    bale = filter_frames(frames, zone="bale_yard")
    assert len(bale) == 1
    assert bale[0].event_type == EventType.PROXIMITY_HAZARD

    truck_hits = search_events("show all truck events", frames, logs)
    assert len(truck_hits["frames"]) == 3
    assert len(truck_hits["logs"]) >= 1

    qa = answer_followup_qa("show all truck events", frames, logs, [], [])
    assert "access_road" in qa
    summary = generate_one_sentence_summary(frames, [], logs)
    assert "barn_north" in summary and "bale_yard" in summary


def test_perception_gate_skip_vlm_and_exports_and_langfuse_noop(monkeypatch):
    """Low-motion chunk skips VLM; Langfuse no-ops without keys; JSON/Excel exports are valid."""
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert build_langfuse_handler() is None

    graph = build_vigilance_graph(checkpointer=MemorySaver())
    config, lf_enabled = make_run_config("test_skip_vlm")
    assert lf_enabled is False

    out = graph.invoke(
        {
            "feed_id": "DRONE_02_WAREHOUSE",
            "timestamp_s": 21.0,
            "last_vlm_timestamp_s": 19.0,
            "sampling_mode": "adaptive",
            "demo_fallback": True,
            "zone_notes": [],
            "indexed_frames": [],
            "event_logs": [],
            "incidents": [],
            "telemetry": {"motion_score": 0.01, "frame_diff": 0.01},
        },
        config=config,
    )
    assert "vlm_extract" not in out["node_trace"]
    assert out["perception_decision"]["should_call_vlm"] is False

    frames = get_seed_indexed_frames()
    logs = get_seed_logs()
    parsed = json.loads(export_json(frames, [], logs, []))
    assert len(parsed["indexed_frames"]) == 3

    xlsx_bytes = export_excel_bytes(frames, [], logs, [])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert set(wb.sheetnames) == {"Indexed Frames", "Incidents", "Event Logs", "Zone Notes"}


def test_vlm_bbox_and_json_parsers():
    """Verify Qwen-VL [0..1000], [0..1], pixel, dict, swapped, and clamped bbox_2d parsing."""
    # Qwen-VL normalized [0, 1000] grid
    b_qwen = _parse_bbox_2d([100, 200, 600, 800])
    assert b_qwen is not None
    assert (b_qwen.x1, b_qwen.y1, b_qwen.x2, b_qwen.y2) == (0.1, 0.2, 0.6, 0.8)

    # Already normalized [0, 1]
    b_norm = _parse_bbox_2d([0.15, 0.25, 0.55, 0.75])
    assert b_norm is not None
    assert (b_norm.x1, b_norm.y1, b_norm.x2, b_norm.y2) == (0.15, 0.25, 0.55, 0.75)

    # Pixel coordinates (> 1000)
    b_px = _parse_bbox_2d([320, 180, 1280, 1080], img_w=1920, img_h=1080)
    assert b_px is not None
    assert round(b_px.x1, 3) == round(320 / 1920, 3)
    assert round(b_px.x2, 3) == round(1280 / 1920, 3)
    assert b_px.y2 == 0.995

    # Swapped coordinates and extreme clamping to [0.005, 0.995]
    b_swap = _parse_bbox_2d([999, 998, 0, 0])
    assert b_swap is not None
    assert b_swap.x1 == 0.005 and b_swap.y1 == 0.005
    assert b_swap.x2 == 0.995 and b_swap.y2 == 0.995

    # Dict format
    b_dict = _parse_bbox_2d({"x1": 250, "y1": 250, "x2": 750, "y2": 750})
    assert b_dict is not None
    assert (b_dict.x1, b_dict.y1, b_dict.x2, b_dict.y2) == (0.25, 0.25, 0.75, 0.75)

    # Invalid inputs safely return None
    assert _parse_bbox_2d([10, 20]) is None
    assert _parse_bbox_2d("bad") is None

    # Markdown-fenced JSON extraction
    fenced = '```json\n{"event_type": "structure_fire", "confidence": 0.94}\n```'
    assert _extract_json_object(fenced)["event_type"] == "structure_fire"

    # Prose-wrapped JSON extraction
    prose = 'Sure, here is the detection: {"zone": "loading_bay", "detections": []} Thanks.'
    assert _extract_json_object(prose)["zone"] == "loading_bay"


def test_vlm_status_configuration(monkeypatch):
    """get_vlm_status accurately reports configured vs unconfigured environment state."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("VLM_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("VLM_MODEL_NAME", raising=False)
    st_off = get_vlm_status()
    assert st_off["configured"] is False
    assert st_off["provider"] == "none"

    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
    monkeypatch.setenv("VLM_MODEL_NAME", "Qwen/Qwen3-VL-8B-Instruct")
    st_hf = get_vlm_status()
    assert st_hf["configured"] is True
    assert st_hf["provider"] == "Hugging Face Router"
    assert st_hf["model_name"] == "Qwen/Qwen3-VL-8B-Instruct"

    monkeypatch.setenv("VLM_ENDPOINT_URL", "http://localhost:8000/v1/chat/completions")
    st_ep = get_vlm_status()
    assert st_ep["configured"] is True
    assert st_ep["provider"] == "custom endpoint"


def test_vlm_adapter_analyze_image_bgr_mocked():
    """OpenSourceVLMAdapter parses mocked Qwen-VL 2D-bbox response into validated VLMResult."""
    fake_payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "zone": "north_depot",
                            "location_label": "North Fuel Depot",
                            "event_type": "warehouse_fire",
                            "detection_tag": "Active Fire & Engine",
                            "caption": "Visible roof fire with smoke and an emergency fire truck staged.",
                            "confidence": 0.95,
                            "objects": ["fire", "smoke plume", "fire truck"],
                            "detections": [
                                {
                                    "label": "Active Fire",
                                    "object_class": "fire",
                                    "confidence": 0.96,
                                    "bbox_2d": [300, 200, 620, 500],
                                },
                                {
                                    "label": "Fire Truck",
                                    "object_class": "truck",
                                    "confidence": 0.91,
                                    "bbox_2d": [100, 650, 420, 900],
                                },
                            ],
                        }
                    )
                }
            }
        ]
    }
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = fake_payload

    adapter = OpenSourceVLMAdapter(
        model_name="Qwen/Qwen2.5-VL-7B-Instruct",
        hf_token="hf_mock_token",
        endpoint_url="",
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with patch("httpx.post", return_value=mock_resp) as mock_post:
        res = adapter.analyze_image_bgr(frame, feed_id="TEST_FEED", timestamp_s=12.5)

    assert mock_post.called
    assert res is not None
    assert res.is_fallback is False
    assert res.event_type == EventType.STRUCTURE_FIRE
    assert res.zone == "north_depot"
    assert len(res.detections) == 2
    assert res.detections[0].color == "#ef4444"
    assert res.detections[0].bbox.x1 == 0.3
    assert res.detections[1].color == "#f59e0b"
    assert res.detections[1].bbox.y2 == 0.9


def test_stream_vlm_mode_and_fallback_on_error(monkeypatch):
    """analyze_video_stream uses VLM cache when mocked API succeeds, and falls back safely on error."""
    monkeypatch.setenv("HF_TOKEN", "hf_mock_token")
    monkeypatch.setenv("VLM_MODEL_NAME", "Qwen/Qwen2.5-VL-7B-Instruct")
    monkeypatch.delenv("VLM_ENDPOINT_URL", raising=False)

    shortest = min(get_feeds(), key=lambda f: f.duration_s)
    vlm_cache = STREAMS_CACHE_DIR / f"{shortest.feed_id}_vlm_{_model_slug('Qwen/Qwen2.5-VL-7B-Instruct')}_tracks.json"
    vlm_cache.unlink(missing_ok=True)

    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "zone": "corridor_alpha",
                            "location_label": "Highway Corridor Alpha",
                            "event_type": "highway_incident",
                            "detection_tag": "Jackknife Truck",
                            "caption": "Aerial view of a stopped semi truck on the roadway.",
                            "confidence": 0.93,
                            "objects": ["semi truck"],
                            "detections": [
                                {
                                    "label": "Semi Truck",
                                    "object_class": "truck",
                                    "confidence": 0.93,
                                    "bbox_2d": [250, 300, 700, 620],
                                }
                            ],
                        }
                    )
                }
            }
        ]
    }

    try:
        # 1) Successful VLM run writes dedicated _vlm_*_tracks.json cache
        with patch("httpx.post", return_value=fake_resp):
            data_ok = analyze_video_stream(shortest, target_hz=0.5, force_rebuild=True, use_vlm=True)

        assert data_ok["engine"] == "vlm"
        assert data_ok["model_name"] == "Qwen/Qwen2.5-VL-7B-Instruct"
        assert data_ok["vlm_success_count"] > 0
        assert data_ok["vlm_fallback_count"] == 0
        assert vlm_cache.exists()
        assert any(s["boxes"] for s in data_ok["samples"])

        # 2) Failed VLM run falls back cleanly to OpenCV and does NOT poison VLM cache
        vlm_cache.unlink(missing_ok=True)
        with patch("httpx.post", side_effect=RuntimeError("API unreachable")):
            data_fb = analyze_video_stream(shortest, target_hz=0.5, force_rebuild=True, use_vlm=True)

        assert data_fb["engine"] == "opencv"
        assert data_fb["vlm_success_count"] == 0
        assert data_fb["vlm_fallback_count"] > 0
        assert "API unreachable" in (data_fb["vlm_error"] or "")
        assert not vlm_cache.exists()
    finally:
        vlm_cache.unlink(missing_ok=True)
