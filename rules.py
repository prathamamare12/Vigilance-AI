"""Deterministic rule, geo-anchored zone-note, and incident escalation engine."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from schemas import (
    EventType,
    IncidentAction,
    IncidentRecord,
    IndexedFrame,
    LogEntry,
    Severity,
    TelemetryFrame,
    VLMResult,
    ZoneNote,
    utc_now_iso,
)

# Normalized synonyms for vehicle deduplication / repeat sighting logging.
VEHICLE_COLOR_WORDS = {
    "blue",
    "red",
    "white",
    "black",
    "silver",
    "gray",
    "grey",
    "green",
    "yellow",
    "tan",
    "brown",
}

VEHICLE_KEYWORDS = (
    "ford f150",
    "f150",
    "f-150",
    "pickup",
    "truck",
    "tanker",
    "fire engine",
    "pumper",
    "van",
    "sedan",
    "suv",
)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r = 6_371_000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def is_night_time(hhmm: str) -> bool:
    """Return True for after-hours security window (22:00 - 05:00)."""
    match = re.search(r"(\d{1,2}):(\d{2})", hhmm or "")
    if not match:
        return False
    hour = int(match.group(1))
    return hour >= 22 or hour < 5


def normalize_vehicle_key(text: str, zone: str = "") -> Optional[str]:
    """Extract canonical vehicle sighting signature so repeats are tracked & logged."""
    lower = text.lower()
    lower = lower.replace("f-150", "f150")
    matched_vehicle = None
    for kw in VEHICLE_KEYWORDS:
        if kw in lower:
            matched_vehicle = kw.replace(" ", "_")
            break
    if not matched_vehicle:
        return None
    color = next((c for c in VEHICLE_COLOR_WORDS if re.search(rf"\b{c}\b", lower)), "")
    zone_clean = re.sub(r"[^a-z0-9_]+", "_", (zone or "site").lower()).strip("_")
    parts = [p for p in (color, matched_vehicle, zone_clean) if p]
    return ":".join(parts)


def find_matching_zone_note(
    zone: str,
    event_type: EventType,
    lat: float,
    lon: float,
    zone_notes: List[ZoneNote],
) -> Optional[ZoneNote]:
    """Return the first active ZoneNote suppressing this event via zone or GPS radius."""
    ev = event_type.value
    norm_zone = zone.strip().lower()
    for note in zone_notes:
        if not note.active:
            continue
        allowed = [t.strip().lower() for t in note.suppress_event_types]
        type_match = "*" in allowed or "all" in allowed or ev in allowed
        if not type_match:
            continue
        zone_match = note.zone.strip().lower() == norm_zone
        geo_match = haversine_m(lat, lon, note.lat, note.lon) <= float(note.radius_m)
        if zone_match or geo_match:
            return note
    return None


def compute_repeat_vehicle_info(
    vlm_result: VLMResult,
    existing_frames: List[IndexedFrame],
    existing_logs: List[LogEntry],
) -> Tuple[Optional[str], int, Optional[str]]:
    """Check if this vehicle sighting repeats an earlier sighting; never drop repeats."""
    haystack = " ".join([vlm_result.caption, vlm_result.detection_tag, " ".join(vlm_result.objects)])
    v_key = normalize_vehicle_key(haystack, vlm_result.zone)
    if not v_key:
        return None, 1, None

    count = 1
    first_id: Optional[str] = None
    for f in existing_frames:
        f_key = normalize_vehicle_key(
            " ".join([f.caption, f.detection_tag, " ".join(f.objects)]),
            f.zone,
        )
        if f_key == v_key:
            count += 1
            if first_id is None:
                first_id = f.frame_id

    for lg in existing_logs:
        if lg.vehicle_key == v_key:
            count = max(count, lg.occurrence_count + 1)
            if first_id is None:
                first_id = lg.entry_id

    return v_key, count, first_id


def evaluate_event(
    telemetry: TelemetryFrame,
    vlm_result: VLMResult,
    zone_notes: List[ZoneNote],
    existing_frames: Optional[List[IndexedFrame]] = None,
    existing_logs: Optional[List[LogEntry]] = None,
) -> Dict[str, Any]:
    """Evaluate a VLM observation against security rules, history, and zone overrides."""
    existing_frames = existing_frames or []
    existing_logs = existing_logs or []

    severity = Severity.INFO
    reasons: List[str] = []
    agent_actions: List[str] = []
    ev = vlm_result.event_type
    caption_lower = vlm_result.caption.lower()
    objects_lower = {o.lower() for o in vlm_result.objects}

    # 1) Core threat / operational classification rules.
    if ev in (EventType.STRUCTURE_FIRE, EventType.VEHICLE_FIRE) or (
        ev == EventType.SMOKE and "fire" in caption_lower
    ):
        severity = Severity.CRITICAL
        reasons.append("Active fire and dense smoke plume detected on continuous stream")
        agent_actions = [
            "Continuous Fire Tracking Engaged",
            "Dispatch Alerts Prepared for Emergency Responders",
            "Human Verification Requested",
        ]
    elif ev == EventType.HIGHWAY_INCIDENT:
        severity = Severity.HIGH
        reasons.append("Highway semi-truck incident and potential fluid spill tracked")
        agent_actions = [
            "Corridor Traffic Flow Monitoring Active",
            "Spill Hazard Zone Logged for Hazmat Review",
            "Incident Summary Indexed",
        ]
    elif ev == EventType.SMOKE:
        severity = Severity.HIGH
        reasons.append("Unexplained smoke plume detected on perimeter")
        agent_actions = [
            "Thermal Verification Queued",
            "Operator Visual Confirmation Requested",
        ]
    elif ev == EventType.PROXIMITY_HAZARD:
        severity = Severity.HIGH
        reasons.append("Fire/ember proximity risk to combustible bale storage yard")
        agent_actions = [
            "Bale Yard Exposure Monitoring Engaged",
            "Water Dump Tank & Tanker Staging Verified",
            "Wind-Shift Escalation Watch Active",
        ]
    elif ev == EventType.EMERGENCY_VEHICLE:
        severity = Severity.MEDIUM
        reasons.append("Emergency response vehicle maneuvering on site access road")
        agent_actions = [
            "Access Corridor Clearance Logged",
            "Reinforcement Truck Timestamp Indexed",
        ]
    elif ev == EventType.LOITERING or (
        ("person" in objects_lower or "person" in caption_lower)
        and "loiter" in caption_lower
    ):
        if is_night_time(telemetry.wall_clock_hhmm):
            severity = Severity.CRITICAL
            reasons.append(
                f"After-hours person loitering detected at {telemetry.wall_clock_hhmm}"
            )
            agent_actions = [
                "Perimeter Floodlight & Audio Deterrent Armed",
                "Security Patrol Alert Prepared",
                "Human Verification Requested",
            ]
        else:
            severity = Severity.HIGH
            reasons.append("Daytime loitering anomaly logged for review")
            agent_actions = ["Monitor Subject Dwell Time", "Log Frame Snapshot"]
    elif ev == EventType.VEHICLE_SIGHTING:
        severity = Severity.LOW
        reasons.append("Routine vehicle sighting indexed for forensic recall")
        agent_actions = ["Append Sighting to Vehicle History Log"]
    else:
        severity = Severity.INFO
        reasons.append("Routine patrol observation")
        agent_actions = ["Index Baseline Patrol Frame"]

    # 2) Repeat vehicle detection (explicitly logged, never silently dropped).
    vehicle_key, occurrence_count, duplicate_of = compute_repeat_vehicle_info(
        vlm_result, existing_frames, existing_logs
    )
    if vehicle_key and occurrence_count > 1:
        reasons.append(
            f"Repeat vehicle sighting #{occurrence_count} logged ({vehicle_key})"
        )
        agent_actions.append(f"Logged Repeat Sighting (#{occurrence_count})")

    # 3) Geo-anchored zone-note false-alarm override.
    matching_note = find_matching_zone_note(
        zone=vlm_result.zone,
        event_type=ev,
        lat=telemetry.lat,
        lon=telemetry.lon,
        zone_notes=zone_notes,
    )
    suppressed = False
    suppression_reason: Optional[str] = None
    if matching_note is not None:
        suppressed = True
        suppression_reason = (
            f"Suppressed by active zone note ({matching_note.note_id}) in "
            f"{matching_note.zone}: {matching_note.note_text}"
        )
        severity = Severity.INFO
        reasons.append(suppression_reason)
        agent_actions = [
            "False-Alarm Override Applied (Zone Note)",
            "Frame Retained in Forensic Index for Audit",
        ]

    is_critical = (severity == Severity.CRITICAL) and (not suppressed)
    requires_hitl = is_critical

    return {
        "severity": severity,
        "is_critical": is_critical,
        "requires_hitl": requires_hitl,
        "suppressed": suppressed,
        "suppression_reason": suppression_reason,
        "matching_note_id": matching_note.note_id if matching_note else None,
        "reasons": reasons,
        "agent_actions": agent_actions,
        "vehicle_key": vehicle_key,
        "dedup_count": occurrence_count,
        "duplicate_of": duplicate_of,
    }


def build_incident_record(
    feed_id: str,
    frame: IndexedFrame,
    agent_actions: List[str],
) -> IncidentRecord:
    """Create a structured IncidentRecord for CRITICAL/HIGH events."""
    title_map = {
        EventType.STRUCTURE_FIRE: "CRITICAL: Structure Fire Detected",
        EventType.VEHICLE_FIRE: "CRITICAL: Vehicle / Trailer Fire Detected",
        EventType.HIGHWAY_INCIDENT: "HIGH: Highway Truck Incident & Spill",
        EventType.SMOKE: "HIGH: Smoke Plume Detected",
        EventType.LOITERING: "CRITICAL: After-Hours Loitering Detected",
        EventType.PROXIMITY_HAZARD: "HIGH: Bale Yard Fire Proximity Risk",
    }
    title = title_map.get(frame.event_type, f"{frame.severity.value}: {frame.detection_tag}")
    incident_id = f"inc_{feed_id.lower()}_{frame.zone}_{int(frame.timestamp_s):03d}"
    return IncidentRecord(
        incident_id=incident_id,
        feed_id=feed_id,
        frame_id=frame.frame_id,
        zone=frame.zone,
        location_label=frame.location_label,
        event_type=frame.event_type,
        severity=frame.severity,
        confidence=frame.confidence,
        detection_tag=frame.detection_tag,
        title=title,
        summary=frame.caption,
        agent_actions=list(agent_actions),
        status="AWAITING_HITL" if frame.is_critical else "LOGGED",
        suppressed=frame.suppressed,
    )


def apply_human_action(
    incident: IncidentRecord,
    action: IncidentAction | str,
    actor: str = "Command Operator",
    note: str = "",
    applied_action_keys: Optional[List[str]] = None,
) -> Tuple[IncidentRecord, List[str], bool]:
    """Apply a HITL action idempotently keyed by incident_id + action.

    Returns (updated_incident, updated_applied_keys, was_newly_applied).
    """
    action_str = action.value if isinstance(action, IncidentAction) else str(action).upper().strip()
    key = f"{incident.incident_id}:{action_str}"
    keys = list(applied_action_keys if applied_action_keys is not None else incident.applied_action_keys)

    if key in keys:
        return incident, keys, False

    keys.append(key)
    action_labels = {
        "CONFIRM_INCIDENT": "Incident confirmed by human operator",
        "DISPATCH_UNITS": "Emergency response units dispatched",
        "NOTIFY_MANAGEMENT": "Site management & safety officer notified",
    }
    status_map = {
        "CONFIRM_INCIDENT": "CONFIRMED",
        "DISPATCH_UNITS": "DISPATCHED",
        "NOTIFY_MANAGEMENT": "MANAGEMENT_NOTIFIED",
    }
    desc = action_labels.get(action_str, f"Operator executed {action_str}")
    if note:
        desc = f"{desc} — {note}"

    updated = incident.model_copy(deep=True)
    updated.applied_action_keys = keys
    if desc not in updated.actions_taken:
        updated.actions_taken.append(f"[{utc_now_iso()}] {desc} ({actor})")
    updated.human_decision = action_str
    updated.human_note = note or updated.human_note
    updated.decided_by = actor
    updated.status = status_map.get(action_str, action_str)
    updated.updated_at = utc_now_iso()
    return updated, keys, True
