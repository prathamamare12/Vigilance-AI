"""LangGraph workflow orchestration with checkpointing, HITL interrupt/resume, and Langfuse."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from indexer import answer_followup_qa, generate_one_sentence_summary
from perception import PerceptionGate
from rules import apply_human_action, build_incident_record, evaluate_event
from schemas import (
    IncidentRecord,
    IndexedFrame,
    LogEntry,
    SamplingMode,
    Severity,
    TelemetryFrame,
    VLMResult,
    VigilanceState,
    ZoneNote,
    format_mmss,
)
from seed_data import get_feeds, nearest_keyframe_path
from vlm_adapter import get_vlm_adapter

load_dotenv()


def get_langfuse_config() -> Dict[str, Any]:
    """Read Langfuse settings from environment with LANGFUSE_BASE_URL -> LANGFUSE_HOST fallback."""
    secret_key = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
    public_key = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()
    base_url = (os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "").strip()

    configured = bool(secret_key and public_key)
    return {
        "configured": configured,
        "public_key": public_key or None,
        "has_secret_key": bool(secret_key),
        "base_url": base_url or "https://cloud.langfuse.com",
    }


def build_langfuse_handler() -> Optional[Any]:
    """Return a Langfuse CallbackHandler when keys are configured, else None (safe no-op)."""
    cfg = get_langfuse_config()
    if not cfg["configured"]:
        return None
    try:
        secret_key = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
        # Ensure both env var aliases are populated for Langfuse SDK v2-v5 compatibility.
        if cfg["base_url"]:
            os.environ.setdefault("LANGFUSE_BASE_URL", cfg["base_url"])
            os.environ.setdefault("LANGFUSE_HOST", cfg["base_url"])

        # Langfuse v5 requires initializing the Langfuse client before CallbackHandler.
        try:
            from langfuse import Langfuse  # type: ignore

            Langfuse(
                public_key=cfg["public_key"],
                secret_key=secret_key,
                base_url=cfg["base_url"],
            )
        except Exception:
            pass

        from langfuse.langchain import CallbackHandler  # type: ignore

        try:
            return CallbackHandler(public_key=cfg["public_key"])
        except TypeError:
            return CallbackHandler()
    except Exception:
        return None


def make_run_config(
    thread_id: str,
    run_name: str = "vigilance_ai_pipeline",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Build LangGraph invoke/stream config with optional Langfuse callback attached."""
    handler = build_langfuse_handler()
    callbacks = [handler] if handler is not None else []
    config: Dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "run_name": run_name,
        "metadata": {"feed_id": thread_id, **(extra_metadata or {})},
    }
    if callbacks:
        config["callbacks"] = callbacks
    return config, handler is not None


# ---------------------------------------------------------------------------
# LangGraph Nodes
# ---------------------------------------------------------------------------


def _append_trace(state: VigilanceState, node_name: str) -> List[str]:
    trace = list(state.get("node_trace") or [])
    trace.append(node_name)
    return trace


def ingest_telemetry(state: VigilanceState) -> Dict[str, Any]:
    """Normalize feed telemetry (supports both external uploaded videos and preset feeds)."""
    feed_id = state.get("feed_id", "DRONE_02_WAREHOUSE")
    ts = float(state.get("timestamp_s", 18.0))
    raw_tel = dict(state.get("telemetry") or {})

    # Only fall back to assets/videos/ presets when telemetry didn't come from an external upload.
    spec = None
    if not raw_tel.get("video_path") and not feed_id.startswith("UPLOAD_"):
        feeds = {f.feed_id: f for f in get_feeds()}
        spec = feeds.get(feed_id)

    image_path = raw_tel.get("image_path")
    if not image_path:
        if feed_id == "DRONE_02_WAREHOUSE":
            image_path = nearest_keyframe_path(ts)
        elif spec:
            image_path = spec.preview_image_path

    telemetry = TelemetryFrame(
        feed_id=feed_id,
        timestamp_s=ts,
        timestamp_str=format_mmss(ts),
        altitude_m=float(raw_tel.get("altitude_m", spec.altitude_m if spec else 92.0)),
        lat=float(raw_tel.get("lat", spec.lat if spec else 41.8781)),
        lon=float(raw_tel.get("lon", spec.lon if spec else -87.6298)),
        heading_deg=float(raw_tel.get("heading_deg", spec.heading_deg if spec else 214.0)),
        pitch_deg=float(raw_tel.get("pitch_deg", -18.0)),
        roll_deg=float(raw_tel.get("roll_deg", 0.0)),
        resolution=str(raw_tel.get("resolution", spec.resolution if spec else "3840x2160")),
        fps=float(raw_tel.get("fps", spec.fps if spec else 30.0)),
        link_type=str(raw_tel.get("link_type", spec.protocol if spec else "EXTERNAL STREAM")),
        wall_clock_hhmm=str(raw_tel.get("wall_clock_hhmm", "18:42")),
        motion_score=raw_tel.get("motion_score"),
        frame_diff=raw_tel.get("frame_diff"),
        image_path=image_path,
        video_path=raw_tel.get("video_path") or (spec.video_path if spec else None),
    )
    return {
        "telemetry": telemetry.model_dump(mode="json"),
        "agent_status": "PROCESSING",
        "node_trace": _append_trace(state, "ingest_telemetry"),
    }


def perception_gate_node(state: VigilanceState) -> Dict[str, Any]:
    """Run lightweight motion/interval gate before paying for VLM extraction."""
    telemetry = TelemetryFrame.model_validate(state["telemetry"])
    mode_raw = state.get("sampling_mode", SamplingMode.ADAPTIVE.value)
    mode = SamplingMode(mode_raw) if mode_raw in SamplingMode._value2member_map_ else SamplingMode.ADAPTIVE
    fixed_interval = float(state.get("fixed_interval_s", 10.0))
    last_ts = state.get("last_vlm_timestamp_s")
    prev_path = state.get("prev_frame_path")

    gate = PerceptionGate()
    decision = gate.evaluate(
        telemetry=telemetry,
        sampling_mode=mode,
        last_vlm_timestamp_s=float(last_ts) if last_ts is not None else None,
        fixed_interval_s=fixed_interval,
        prev_image_path=prev_path,
    )
    updates: Dict[str, Any] = {
        "perception_decision": decision.model_dump(mode="json"),
        "node_trace": _append_trace(state, "perception_gate"),
    }
    if not decision.should_call_vlm:
        updates["vlm_result"] = None
        updates["rule_eval"] = {"skipped_vlm": True, "requires_hitl": False, "suppressed": False}
        updates["indexed_frame"] = None
    return updates


def route_after_perception(state: VigilanceState) -> str:
    decision = state.get("perception_decision") or {}
    return "vlm_extract" if decision.get("should_call_vlm", True) else "index_and_persist"


def vlm_extract_node(state: VigilanceState) -> Dict[str, Any]:
    """Invoke open-source VLM adapter (or stream-derived / deterministic fallback)."""
    telemetry = TelemetryFrame.model_validate(state["telemetry"])
    demo_fallback = bool(state.get("demo_fallback", True))
    adapter = get_vlm_adapter(demo_fallback=demo_fallback)

    # When continuous stream analysis already indexed the uploaded video's primary event window,
    # reuse that grounded result directly in fallback mode so arbitrary external videos never
    # receive stale hardcoded patrol captions.
    stream_seed = state.get("vlm_result")
    if demo_fallback and isinstance(stream_seed, dict) and stream_seed.get("caption"):
        result = VLMResult.model_validate(stream_seed)
    else:
        result = adapter.analyze_frame(telemetry)

    return {
        "vlm_result": result.model_dump(mode="json"),
        "last_vlm_timestamp_s": telemetry.timestamp_s,
        "prev_frame_path": telemetry.image_path,
        "node_trace": _append_trace(state, "vlm_extract"),
    }


def rule_and_context_eval_node(state: VigilanceState) -> Dict[str, Any]:
    """Evaluate VLM result against security rules, history, and geo-anchored zone notes."""
    telemetry = TelemetryFrame.model_validate(state["telemetry"])
    vlm_result = VLMResult.model_validate(state["vlm_result"])
    zone_notes = [ZoneNote.model_validate(z) for z in (state.get("zone_notes") or [])]
    existing_frames = [IndexedFrame.model_validate(f) for f in (state.get("indexed_frames") or [])]
    existing_logs = [LogEntry.model_validate(lg) for lg in (state.get("event_logs") or [])]

    eval_out = evaluate_event(
        telemetry=telemetry,
        vlm_result=vlm_result,
        zone_notes=zone_notes,
        existing_frames=existing_frames,
        existing_logs=existing_logs,
    )

    frame = IndexedFrame(
        frame_id=vlm_result.frame_id,
        feed_id=telemetry.feed_id,
        timestamp_s=vlm_result.timestamp_s,
        timestamp_str=vlm_result.timestamp_str,
        wall_clock_hhmm=telemetry.wall_clock_hhmm,
        zone=vlm_result.zone,
        location_label=vlm_result.location_label,
        event_type=vlm_result.event_type,
        severity=eval_out["severity"],
        confidence=vlm_result.confidence,
        detection_tag=vlm_result.detection_tag,
        objects=vlm_result.objects,
        caption=vlm_result.caption,
        image_path=vlm_result.image_path,
        lat=telemetry.lat,
        lon=telemetry.lon,
        altitude_m=telemetry.altitude_m,
        suppressed=eval_out["suppressed"],
        suppression_reason=eval_out["suppression_reason"],
        dedup_count=eval_out["dedup_count"],
        duplicate_of=eval_out["duplicate_of"],
        is_critical=eval_out["is_critical"],
        model_name=vlm_result.model_name,
        inference_ms=vlm_result.inference_ms,
        detections=vlm_result.detections,
        raw_telemetry=telemetry.model_dump(mode="json"),
    )

    incident_payload: Optional[Dict[str, Any]] = None
    if eval_out["severity"] in (Severity.CRITICAL, Severity.HIGH) or eval_out["suppressed"]:
        inc = build_incident_record(
            feed_id=telemetry.feed_id,
            frame=frame,
            agent_actions=eval_out["agent_actions"],
        )
        if eval_out["suppressed"]:
            inc.status = "SUPPRESSED_FALSE_ALARM"
        incident_payload = inc.model_dump(mode="json")

    serialized_eval = {
        **eval_out,
        "severity": eval_out["severity"].value,
    }
    return {
        "rule_eval": serialized_eval,
        "indexed_frame": frame.model_dump(mode="json"),
        "incident": incident_payload,
        "agent_status": "AWAITING_HITL" if eval_out["requires_hitl"] else "PROCESSING",
        "node_trace": _append_trace(state, "rule_and_context_eval"),
    }


def route_after_rules(state: VigilanceState) -> str:
    rule_eval = state.get("rule_eval") or {}
    human_decision = state.get("human_decision")
    if rule_eval.get("requires_hitl") and not human_decision:
        return "human_review_interrupt"
    return "index_and_persist"


def human_review_interrupt_node(state: VigilanceState) -> Dict[str, Any]:
    """Pause graph via LangGraph interrupt() until operator clicks an action button."""
    incident_dict = state.get("incident") or {}
    frame_dict = state.get("indexed_frame") or {}

    payload = {
        "type": "HITL_CRITICAL_ALERT",
        "incident_id": incident_dict.get("incident_id"),
        "title": incident_dict.get("title", "CRITICAL ALERT"),
        "zone": incident_dict.get("zone", frame_dict.get("zone")),
        "location_label": incident_dict.get("location_label", frame_dict.get("location_label")),
        "confidence": incident_dict.get("confidence", frame_dict.get("confidence")),
        "detection_tag": incident_dict.get("detection_tag", frame_dict.get("detection_tag")),
        "allowed_actions": ["CONFIRM_INCIDENT", "DISPATCH_UNITS", "NOTIFY_MANAGEMENT"],
    }
    # Suspends execution and returns whatever is passed to Command(resume=...).
    decision = interrupt(payload)
    if isinstance(decision, str):
        decision = {"action": decision, "actor": "Command Operator", "note": ""}
    elif not isinstance(decision, dict):
        decision = {"action": "CONFIRM_INCIDENT", "actor": "Command Operator", "note": str(decision)}

    return {
        "human_decision": decision,
        "agent_status": "PROCESSING",
        "node_trace": _append_trace(state, "human_review_interrupt"),
    }


def index_and_persist_node(state: VigilanceState) -> Dict[str, Any]:
    """Idempotently persist frame, incident, HITL decision, and event log entries."""
    frames = list(state.get("indexed_frames") or [])
    incidents = list(state.get("incidents") or [])
    logs = list(state.get("event_logs") or [])
    applied_keys = list(state.get("applied_action_keys") or [])

    frame_dict = state.get("indexed_frame")
    if frame_dict:
        # Upsert by frame_id so re-evaluating the same timestamp updates cleanly.
        frames = [f for f in frames if f.get("frame_id") != frame_dict.get("frame_id")]
        frames.append(frame_dict)

        rule_eval = state.get("rule_eval") or {}
        v_key = rule_eval.get("vehicle_key")
        dedup_count = int(rule_eval.get("dedup_count", 1))
        entry_id = f"log_{frame_dict['frame_id']}"
        logs = [lg for lg in logs if lg.get("entry_id") != entry_id]
        logs.append(
            LogEntry(
                entry_id=entry_id,
                timestamp_str=frame_dict.get("wall_clock_hhmm") or frame_dict.get("timestamp_str", "00:00"),
                message=frame_dict.get("caption", ""),
                category=(
                    "SUPPRESSED_OVERRIDE"
                    if frame_dict.get("suppressed")
                    else frame_dict.get("event_type", "OBSERVATION").upper()
                ),
                zone=frame_dict.get("zone", "unknown"),
                severity=Severity(frame_dict.get("severity", "INFO")),
                vehicle_key=v_key,
                occurrence_count=dedup_count,
                source=frame_dict.get("feed_id", "DRONE_02_WAREHOUSE"),
                incident_id=(state.get("incident") or {}).get("incident_id"),
            ).model_dump(mode="json")
        )

    incident_dict = state.get("incident")
    human_decision = state.get("human_decision")
    if incident_dict:
        inc_model = IncidentRecord.model_validate(incident_dict)
        if human_decision:
            inc_model, applied_keys, newly_applied = apply_human_action(
                incident=inc_model,
                action=human_decision.get("action", "CONFIRM_INCIDENT"),
                actor=human_decision.get("actor", "Command Operator"),
                note=human_decision.get("note", ""),
                applied_action_keys=applied_keys,
            )
            if newly_applied:
                logs.append(
                    LogEntry(
                        entry_id=f"log_hitl_{inc_model.incident_id}_{human_decision.get('action', '').lower()}",
                        timestamp_str=(frame_dict or {}).get("timestamp_str", "00:00"),
                        message=(
                            f"HITL action {human_decision.get('action')} executed on "
                            f"{inc_model.incident_id} by {human_decision.get('actor', 'Command Operator')}."
                        ),
                        category="HITL_ACTION",
                        zone=inc_model.zone,
                        severity=inc_model.severity,
                        source="HUMAN_OPERATOR",
                        incident_id=inc_model.incident_id,
                    ).model_dump(mode="json")
                )
        incident_dict = inc_model.model_dump(mode="json")
        incidents = [i for i in incidents if i.get("incident_id") != inc_model.incident_id]
        incidents.append(incident_dict)

    return {
        "indexed_frames": frames,
        "incidents": incidents,
        "incident": incident_dict,
        "event_logs": logs,
        "applied_action_keys": applied_keys,
        "node_trace": _append_trace(state, "index_and_persist"),
    }


def forensics_qa_node(state: VigilanceState) -> Dict[str, Any]:
    """Refresh one-sentence summary and answer optional follow-up forensic query."""
    frames = [IndexedFrame.model_validate(f) for f in (state.get("indexed_frames") or [])]
    incidents = [IncidentRecord.model_validate(i) for i in (state.get("incidents") or [])]
    logs = [LogEntry.model_validate(lg) for lg in (state.get("event_logs") or [])]
    zone_notes = [ZoneNote.model_validate(z) for z in (state.get("zone_notes") or [])]

    summary = generate_one_sentence_summary(frames, incidents, logs)
    query = state.get("user_query")
    qa_response = (
        answer_followup_qa(query, frames, logs, incidents, zone_notes)
        if query
        else state.get("qa_response")
    )

    return {
        "video_summary": summary,
        "qa_response": qa_response,
        "agent_status": "MONITORING",
        "node_trace": _append_trace(state, "forensics_qa"),
    }


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------


def build_vigilance_graph(checkpointer: Optional[Any] = None) -> Any:
    """Compile the VIGILANCE AI LangGraph StateGraph with checkpointing."""
    builder = StateGraph(VigilanceState)

    builder.add_node("ingest_telemetry", ingest_telemetry)
    builder.add_node("perception_gate", perception_gate_node)
    builder.add_node("vlm_extract", vlm_extract_node)
    builder.add_node("rule_and_context_eval", rule_and_context_eval_node)
    builder.add_node("human_review_interrupt", human_review_interrupt_node)
    builder.add_node("index_and_persist", index_and_persist_node)
    builder.add_node("forensics_qa", forensics_qa_node)

    builder.add_edge(START, "ingest_telemetry")
    builder.add_edge("ingest_telemetry", "perception_gate")
    builder.add_conditional_edges(
        "perception_gate",
        route_after_perception,
        {
            "vlm_extract": "vlm_extract",
            "index_and_persist": "index_and_persist",
        },
    )
    builder.add_edge("vlm_extract", "rule_and_context_eval")
    builder.add_conditional_edges(
        "rule_and_context_eval",
        route_after_rules,
        {
            "human_review_interrupt": "human_review_interrupt",
            "index_and_persist": "index_and_persist",
        },
    )
    builder.add_edge("human_review_interrupt", "index_and_persist")
    builder.add_edge("index_and_persist", "forensics_qa")
    builder.add_edge("forensics_qa", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=saver)


def resume_hitl_decision(
    graph: Any,
    thread_id: str,
    action: str,
    actor: str = "Command Operator",
    note: str = "",
) -> Dict[str, Any]:
    """Resume a paused LangGraph execution using Command(resume=...)."""
    config, lf_enabled = make_run_config(
        thread_id=thread_id,
        run_name=f"vigilance_hitl_resume_{action.lower()}",
        extra_metadata={"hitl_action": action, "actor": actor},
    )
    out = graph.invoke(
        Command(resume={"action": action, "actor": actor, "note": note}),
        config=config,
    )
    if isinstance(out, dict):
        out["langfuse_enabled"] = lf_enabled
    return out
