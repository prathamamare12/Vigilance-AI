"""Pydantic v2 domain models and LangGraph state schema for VIGILANCE AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_mmss(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    return f"{mins:02d}:{rem:02d}"


class FeedStatus(str, Enum):
    LIVE = "LIVE"
    STANDBY = "STANDBY"
    OFFLINE = "OFFLINE"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class SamplingMode(str, Enum):
    ADAPTIVE = "adaptive"
    FIXED_INTERVAL = "fixed_interval"


class EventType(str, Enum):
    STRUCTURE_FIRE = "structure_fire"
    SMOKE = "smoke"
    HIGHWAY_INCIDENT = "highway_incident"
    VEHICLE_FIRE = "vehicle_fire"
    EMERGENCY_VEHICLE = "emergency_vehicle"
    VEHICLE_SIGHTING = "vehicle_sighting"
    PROXIMITY_HAZARD = "proximity_hazard"
    LOITERING = "loitering"
    ROUTINE_PATROL = "routine_patrol"
    PERIMETER_CLEAR = "perimeter_clear"


class IncidentAction(str, Enum):
    CONFIRM_INCIDENT = "CONFIRM_INCIDENT"
    DISPATCH_UNITS = "DISPATCH_UNITS"
    NOTIFY_MANAGEMENT = "NOTIFY_MANAGEMENT"


class BoundingBox(BaseModel):
    """Normalized bounding box coordinates in [0, 1]."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class Detection(BaseModel):
    track_id: Optional[str] = None
    label: str
    object_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    color: str = "#ef4444"
    attributes: Dict[str, Any] = Field(default_factory=dict)


class TelemetryFrame(BaseModel):
    feed_id: str
    timestamp_s: float = Field(ge=0.0)
    timestamp_str: str = ""
    altitude_m: float = 92.0
    lat: float = 41.8781
    lon: float = -87.6298
    heading_deg: float = 214.0
    pitch_deg: float = -18.0
    roll_deg: float = 0.0
    resolution: str = "3840x2160"
    fps: float = 30.0
    link_type: str = "5G RTMP"
    wall_clock_hhmm: str = "18:42"
    motion_score: Optional[float] = None
    frame_diff: Optional[float] = None
    image_path: Optional[str] = None
    video_path: Optional[str] = None

    def model_post_init(self, __context: Any) -> None:
        if not self.timestamp_str:
            self.timestamp_str = format_mmss(self.timestamp_s)


class PerceptionDecision(BaseModel):
    should_call_vlm: bool
    motion_score: float = Field(ge=0.0, le=1.0)
    frame_diff: float = Field(ge=0.0, le=1.0)
    fire_color_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str
    sampling_mode: SamplingMode
    next_interval_s: float = Field(ge=1.0)


class VLMResult(BaseModel):
    frame_id: str = Field(default_factory=lambda: f"seg_{uuid4().hex[:8]}")
    timestamp_s: float = 0.0
    timestamp_str: str = "00:00"
    zone: str
    location_label: str
    event_type: EventType
    detection_tag: str
    caption: str
    confidence: float = Field(ge=0.0, le=1.0)
    detections: List[Detection] = Field(default_factory=list)
    objects: List[str] = Field(default_factory=list)
    model_name: str = "continuous-opencv-vlm-v2"
    inference_ms: float = 15.0
    is_fallback: bool = True
    image_path: Optional[str] = None


class ZoneNote(BaseModel):
    note_id: str = Field(default_factory=lambda: f"zn_{uuid4().hex[:8]}")
    zone: str
    lat: float = 41.8781
    lon: float = -87.6298
    radius_m: float = 150.0
    note_text: str
    suppress_event_types: List[str] = Field(
        default_factory=lambda: [
            EventType.STRUCTURE_FIRE.value,
            EventType.SMOKE.value,
            EventType.VEHICLE_FIRE.value,
        ]
    )
    created_by: str = "Site Operator"
    created_at: str = Field(default_factory=utc_now_iso)
    active: bool = True


class IndexedFrame(BaseModel):
    """Represents a continuous stream event window/record indexed for forensic recall."""

    frame_id: str
    feed_id: str
    timestamp_s: float
    timestamp_str: str
    wall_clock_hhmm: str = "18:42"
    zone: str
    location_label: str
    event_type: EventType
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    detection_tag: str
    objects: List[str] = Field(default_factory=list)
    caption: str
    image_path: Optional[str] = None
    lat: float = 41.8781
    lon: float = -87.6298
    altitude_m: float = 92.0
    suppressed: bool = False
    suppression_reason: Optional[str] = None
    dedup_count: int = 1
    duplicate_of: Optional[str] = None
    is_critical: bool = False
    model_name: str = "continuous-opencv-vlm-v2"
    inference_ms: float = 15.0
    detections: List[Detection] = Field(default_factory=list)
    raw_telemetry: Dict[str, Any] = Field(default_factory=dict)


class IncidentRecord(BaseModel):
    incident_id: str
    feed_id: str
    frame_id: str
    zone: str
    location_label: str
    event_type: EventType
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    detection_tag: str
    title: str
    summary: str
    agent_actions: List[str] = Field(default_factory=list)
    status: str = "OPEN"
    actions_taken: List[str] = Field(default_factory=list)
    applied_action_keys: List[str] = Field(default_factory=list)
    human_decision: Optional[str] = None
    human_note: Optional[str] = None
    decided_by: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    suppressed: bool = False


class LogEntry(BaseModel):
    entry_id: str = Field(default_factory=lambda: f"log_{uuid4().hex[:8]}")
    timestamp_str: str
    message: str
    category: str = "OBSERVATION"
    zone: str = "unknown"
    severity: Severity = Severity.INFO
    vehicle_key: Optional[str] = None
    occurrence_count: int = 1
    source: str = "DRONE_02_WAREHOUSE"
    incident_id: Optional[str] = None


class FeedSpec(BaseModel):
    feed_id: str
    display_name: str
    subtitle: str
    status: FeedStatus
    protocol: str
    resolution: str
    fps: float
    duration_s: float = 0.0
    source_label: str
    zone: str
    location_label: str = ""
    video_path: Optional[str] = None
    stream_url: Optional[str] = None
    preview_image_path: Optional[str] = None
    altitude_m: float = 92.0
    lat: float = 41.8781
    lon: float = -87.6298
    heading_deg: float = 214.0
    file_size_mb: float = 0.0
    default_event_type: EventType = EventType.ROUTINE_PATROL


class VigilanceState(TypedDict, total=False):
    """LangGraph workflow state keyed by thread_id (per active video feed)."""

    feed_id: str
    timestamp_s: float
    sampling_mode: str
    fixed_interval_s: float
    demo_fallback: bool
    last_vlm_timestamp_s: float
    prev_frame_path: Optional[str]
    telemetry: Dict[str, Any]
    perception_decision: Dict[str, Any]
    vlm_result: Optional[Dict[str, Any]]
    rule_eval: Dict[str, Any]
    indexed_frame: Optional[Dict[str, Any]]
    indexed_frames: List[Dict[str, Any]]
    zone_notes: List[Dict[str, Any]]
    event_logs: List[Dict[str, Any]]
    incident: Optional[Dict[str, Any]]
    incidents: List[Dict[str, Any]]
    applied_action_keys: List[str]
    human_decision: Optional[Dict[str, Any]]
    user_query: Optional[str]
    qa_response: Optional[str]
    video_summary: Optional[str]
    agent_status: str
    node_trace: List[str]
    langfuse_enabled: bool
    error: Optional[str]
