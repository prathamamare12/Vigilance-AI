"""Forensic frame indexing, multi-field search, Q&A, summary, and JSON/Excel export."""

from __future__ import annotations

import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from schemas import IncidentRecord, IndexedFrame, LogEntry, Severity, ZoneNote

QUERY_SYNONYMS: Dict[str, List[str]] = {
    "truck": [
        "truck",
        "tanker",
        "fire engine",
        "engine",
        "pumper",
        "f150",
        "f-150",
        "pickup",
        "ford",
        "apparatus",
        "vehicle",
    ],
    "fire": ["fire", "flame", "blaze", "burning", "structure_fire", "smoke", "plume"],
    "smoke": ["smoke", "plume", "haze", "fire"],
    "person": ["person", "firefighter", "crew", "loiter", "loitering", "human", "responder"],
    "loiter": ["loiter", "loitering", "midnight", "00:01", "main gate", "gate"],
    "bale": ["bale", "bales", "hay", "bale_yard", "proximity"],
    "midnight": ["midnight", "00:01", "00:", "23:", "01:", "02:", "after-hours", "loitering"],
}


def expand_query_terms(query: str) -> List[str]:
    """Expand natural search tokens with security-domain synonyms."""
    raw_tokens = [t for t in re.split(r"[^a-z0-9_:.-]+", query.lower()) if t]
    stop = {
        "show",
        "all",
        "the",
        "find",
        "list",
        "me",
        "in",
        "at",
        "of",
        "for",
        "events",
        "event",
        "any",
        "what",
        "where",
        "were",
        "was",
        "are",
        "is",
        "when",
        "did",
        "happen",
        "happened",
        "from",
        "with",
        "and",
        "or",
        "please",
    }
    meaningful = [t for t in raw_tokens if t not in stop]
    if not meaningful:
        meaningful = raw_tokens

    expanded: List[str] = []
    for tok in meaningful:
        expanded.append(tok)
        for key, syns in QUERY_SYNONYMS.items():
            if tok == key or tok.rstrip("s") == key:
                expanded.extend(syns)
    # preserve order & deduplicate
    seen = set()
    return [t for t in expanded if not (t in seen or seen.add(t))]


def _frame_text(frame: IndexedFrame) -> str:
    return " ".join(
        [
            frame.frame_id,
            frame.feed_id,
            frame.timestamp_str,
            frame.wall_clock_hhmm,
            frame.zone,
            frame.location_label,
            frame.event_type.value,
            frame.severity.value,
            frame.detection_tag,
            frame.caption,
            " ".join(frame.objects),
            frame.suppression_reason or "",
        ]
    ).lower()


def filter_frames(
    frames: List[IndexedFrame],
    timestamp_range: Optional[Tuple[float, float]] = None,
    zone: Optional[str] = None,
    object_query: Optional[str] = None,
    severity: Optional[str] = None,
    include_suppressed: bool = True,
) -> List[IndexedFrame]:
    """Filter indexed frames by timestamp range, zone, object/keyword query, and severity."""
    results: List[IndexedFrame] = []
    zone_norm = zone.strip().lower() if zone and zone.strip().lower() not in ("all", "") else None
    sev_norm = severity.strip().upper() if severity and severity.strip().upper() not in ("ALL", "") else None
    terms = expand_query_terms(object_query) if object_query and object_query.strip() else []

    for f in frames:
        if not include_suppressed and f.suppressed:
            continue
        if timestamp_range is not None:
            t_min, t_max = timestamp_range
            if not (t_min <= f.timestamp_s <= t_max):
                continue
        if zone_norm and zone_norm not in f.zone.lower() and zone_norm not in f.location_label.lower():
            continue
        if sev_norm and f.severity.value.upper() != sev_norm:
            continue
        if terms:
            hay = _frame_text(f)
            if not any(term in hay for term in terms):
                continue
        results.append(f)

    return sorted(results, key=lambda x: x.timestamp_s)


def search_events(
    query: str,
    frames: List[IndexedFrame],
    logs: List[LogEntry],
) -> Dict[str, List[Any]]:
    """Search across both indexed drone frames and seeded/live event logs."""
    q = (query or "").strip()
    if not q:
        return {"frames": sorted(frames, key=lambda x: x.timestamp_s), "logs": list(logs)}

    terms = expand_query_terms(q)
    matched_frames = [f for f in frames if any(t in _frame_text(f) for t in terms)]
    matched_logs = []
    for lg in logs:
        hay = " ".join(
            [
                lg.timestamp_str,
                lg.message,
                lg.category,
                lg.zone,
                lg.severity.value,
                lg.vehicle_key or "",
                lg.source,
            ]
        ).lower()
        if any(t in hay for t in terms):
            matched_logs.append(lg)

    return {
        "frames": sorted(matched_frames, key=lambda x: x.timestamp_s),
        "logs": matched_logs,
    }


def generate_one_sentence_summary(
    frames: List[IndexedFrame],
    incidents: List[IncidentRecord],
    logs: Optional[List[LogEntry]] = None,
) -> str:
    """Produce a concise, grounded one-sentence video/mission summary."""
    logs = logs or []
    if not frames:
        return "No video frames have been indexed yet; standby feeds remain ready for ingestion."

    ordered = sorted(frames, key=lambda x: x.timestamp_s)
    start_ts = ordered[0].timestamp_str
    end_ts = ordered[-1].timestamp_str
    zones = []
    for f in ordered:
        if f.zone not in zones:
            zones.append(f.zone)
    active_critical = [i for i in incidents if i.severity == Severity.CRITICAL and not i.suppressed]
    suppressed_count = sum(1 for f in ordered if f.suppressed)
    truck_hits = search_events("truck", ordered, logs)
    truck_count = len(truck_hits["frames"]) + len(truck_hits["logs"])

    status_part = (
        f"{len(active_critical)} active critical alert(s) requiring operator action"
        if active_critical
        else "no unresolved critical alerts"
    )
    supp_part = (
        f", with {suppressed_count} false-alarm override(s) suppressed by zone notes"
        if suppressed_count
        else ""
    )
    event_labels = []
    for f in ordered:
        lbl = f.detection_tag or f.event_type.value.replace("_", " ")
        if lbl not in event_labels:
            event_labels.append(lbl)
    events_part = ", ".join(event_labels[:3])
    truck_part = f" ({truck_count} truck-related record(s))" if truck_count > 0 else ""

    return (
        f"Across {start_ts}–{end_ts}, VIGILANCE AI indexed {len(ordered)} stream window(s) covering "
        f"{', '.join(zones)}, tracking {events_part}{truck_part} with "
        f"{status_part}{supp_part}."
    )


def answer_followup_qa(
    question: str,
    frames: List[IndexedFrame],
    logs: List[LogEntry],
    incidents: List[IncidentRecord],
    zone_notes: List[ZoneNote],
) -> str:
    """Answer forensic follow-up questions with exact grounded timestamps and citations."""
    q = (question or "").strip()
    if not q:
        return "Ask about truck events, fire progression, repeat vehicles, midnight loitering, or zone notes."

    ql = q.lower()

    if "summary" in ql or "summarize" in ql:
        return generate_one_sentence_summary(frames, incidents, logs)

    if "zone note" in ql or "override" in ql or "suppress" in ql or "false alarm" in ql:
        suppressed = [f for f in frames if f.suppressed]
        active_notes = [n for n in zone_notes if n.active]
        if not active_notes and not suppressed:
            return "No active geo-anchored zone notes or suppressed false alarms are currently recorded."
        lines = [f"Active zone notes: {len(active_notes)} | Suppressed frames: {len(suppressed)}."]
        for n in active_notes:
            lines.append(
                f"- [{n.zone}] {n.note_text} (radius {int(n.radius_m)}m, suppresses {', '.join(n.suppress_event_types)})"
            )
        for sf in suppressed[:5]:
            lines.append(f"- Suppressed {sf.timestamp_str} ({sf.zone}): {sf.suppression_reason}")
        return "\n".join(lines)

    if "repeat" in ql or "f150" in ql or "ford" in ql or "garage" in ql:
        hits = [
            lg
            for lg in logs
            if "f150" in lg.message.lower()
            or "garage" in lg.message.lower()
            or lg.occurrence_count > 1
        ]
        if not hits:
            return "No repeat vehicle sightings were found in the current event logs."
        lines = [f"Found {len(hits)} matching vehicle log entry/entries (repeats retained, never dropped):"]
        for lg in hits:
            lines.append(
                f"- [{lg.timestamp_str}] {lg.message} (zone={lg.zone}, occurrence=#{lg.occurrence_count})"
            )
        return "\n".join(lines)

    if "loiter" in ql or "midnight" in ql or "00:01" in ql or "main gate" in ql:
        hits = search_events("loitering midnight", frames, logs)
        lines = []
        for lg in hits["logs"]:
            lines.append(f"- LOG [{lg.timestamp_str}] ({lg.severity.value}) {lg.message}")
        for f in hits["frames"]:
            lines.append(f"- FRAME [{f.timestamp_str}] ({f.severity.value}, {f.zone}) {f.caption}")
        if not lines:
            return "No loitering alerts found in the current index."
        return "Midnight/after-hours loitering findings:\n" + "\n".join(lines)

    if "incident" in ql or "status" in ql or "dispatch" in ql or "confirm" in ql:
        if not incidents:
            return "No formal incidents have been escalated yet."
        lines = [f"Tracked incidents ({len(incidents)}):"]
        for inc in incidents:
            actions = "; ".join(inc.actions_taken) if inc.actions_taken else "Pending operator decision"
            lines.append(
                f"- {inc.incident_id} | {inc.title} | status={inc.status} | conf={inc.confidence:.1%} | {actions}"
            )
        return "\n".join(lines)

    # General semantic/synonym search (handles "show all truck events", "bale yard", "fire", etc.)
    hits = search_events(q, frames, logs)
    if not hits["frames"] and not hits["logs"]:
        return f"No indexed frames or logs matched '{q}'. Try 'show all truck events', 'barn_north fire', 'Blue Ford F150', or 'midnight loitering'."

    lines = [
        f"Matched {len(hits['frames'])} frame(s) and {len(hits['logs'])} log record(s) for \"{q}\":"
    ]
    for f in hits["frames"]:
        tag = " [SUPPRESSED]" if f.suppressed else f" [{f.severity.value}]"
        lines.append(
            f"- FRAME {f.timestamp_str} ({f.zone}){tag}: {f.detection_tag} — {f.caption}"
        )
    for lg in hits["logs"]:
        rep = f" [repeat #{lg.occurrence_count}]" if lg.occurrence_count > 1 else ""
        lines.append(f"- LOG {lg.timestamp_str} ({lg.zone}) [{lg.severity.value}]{rep}: {lg.message}")
    return "\n".join(lines)


def frames_to_dataframe(frames: List[IndexedFrame]) -> pd.DataFrame:
    rows = [
        {
            "frame_id": f.frame_id,
            "feed_id": f.feed_id,
            "timestamp": f.timestamp_str,
            "timestamp_s": round(f.timestamp_s, 1),
            "wall_clock": f.wall_clock_hhmm,
            "zone": f.zone,
            "location": f.location_label,
            "event_type": f.event_type.value,
            "severity": f.severity.value,
            "confidence": round(f.confidence * 100.0, 1),
            "detection_tag": f.detection_tag,
            "objects": ", ".join(f.objects),
            "suppressed": f.suppressed,
            "suppression_reason": f.suppression_reason or "",
            "dedup_count": f.dedup_count,
            "caption": f.caption,
        }
        for f in sorted(frames, key=lambda x: x.timestamp_s)
    ]
    return pd.DataFrame(rows)


def export_json(
    frames: List[IndexedFrame],
    incidents: List[IncidentRecord],
    logs: List[LogEntry],
    zone_notes: List[ZoneNote],
) -> str:
    payload = {
        "summary": generate_one_sentence_summary(frames, incidents, logs),
        "indexed_frames": [f.model_dump(mode="json") for f in sorted(frames, key=lambda x: x.timestamp_s)],
        "incidents": [i.model_dump(mode="json") for i in incidents],
        "event_logs": [lg.model_dump(mode="json") for lg in logs],
        "zone_notes": [zn.model_dump(mode="json") for zn in zone_notes],
    }
    return json.dumps(payload, indent=2)


def export_excel_bytes(
    frames: List[IndexedFrame],
    incidents: List[IncidentRecord],
    logs: List[LogEntry],
    zone_notes: List[ZoneNote],
) -> bytes:
    """Export all forensic artifacts to a multi-sheet .xlsx workbook in memory."""
    buf = io.BytesIO()
    df_frames = frames_to_dataframe(frames)
    df_incidents = pd.DataFrame(
        [
            {
                "incident_id": i.incident_id,
                "feed_id": i.feed_id,
                "zone": i.zone,
                "title": i.title,
                "severity": i.severity.value,
                "status": i.status,
                "confidence": round(i.confidence * 100.0, 1),
                "suppressed": i.suppressed,
                "human_decision": i.human_decision or "",
                "actions_taken": " | ".join(i.actions_taken),
                "summary": i.summary,
            }
            for i in incidents
        ]
    )
    df_logs = pd.DataFrame(
        [
            {
                "entry_id": lg.entry_id,
                "timestamp": lg.timestamp_str,
                "zone": lg.zone,
                "severity": lg.severity.value,
                "category": lg.category,
                "vehicle_key": lg.vehicle_key or "",
                "occurrence_count": lg.occurrence_count,
                "source": lg.source,
                "message": lg.message,
            }
            for lg in logs
        ]
    )
    df_notes = pd.DataFrame(
        [
            {
                "note_id": n.note_id,
                "zone": n.zone,
                "lat": n.lat,
                "lon": n.lon,
                "radius_m": n.radius_m,
                "active": n.active,
                "suppress_event_types": ", ".join(n.suppress_event_types),
                "note_text": n.note_text,
                "created_by": n.created_by,
            }
            for n in zone_notes
        ]
    )

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_frames.to_excel(writer, sheet_name="Indexed Frames", index=False)
        df_incidents.to_excel(writer, sheet_name="Incidents", index=False)
        df_logs.to_excel(writer, sheet_name="Event Logs", index=False)
        df_notes.to_excel(writer, sheet_name="Zone Notes", index=False)
    buf.seek(0)
    return buf.getvalue()
