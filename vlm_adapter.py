"""Open-source VLM adapter (Qwen2.5-VL / Qwen3-VL / Molmo 2) with 2D bbox grounding & fallback."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv

from schemas import (
    BoundingBox,
    Detection,
    EventType,
    TelemetryFrame,
    VLMResult,
    format_mmss,
)
from seed_data import get_feeds, get_segment_for_timestamp, nearest_keyframe_path

load_dotenv(override=False)

DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"


def get_vlm_status() -> Dict[str, Any]:
    """Return current open-source VLM configuration status from environment."""
    model_name = (os.getenv("VLM_MODEL_NAME") or DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL
    endpoint_url = (os.getenv("VLM_ENDPOINT_URL") or "").strip()
    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    configured = bool(endpoint_url or hf_token)
    provider = "custom endpoint" if endpoint_url else ("Hugging Face Router" if hf_token else "none")
    return {
        "configured": configured,
        "model_name": model_name,
        "endpoint_url": endpoint_url or DEFAULT_HF_ROUTER_URL,
        "has_hf_token": bool(hf_token),
        "has_endpoint": bool(endpoint_url),
        "provider": provider,
    }


def color_for_detection(object_class: str, label: str = "") -> str:
    """Map semantic detection classes onto the VIGILANCE AI command-center palette."""
    hay = f"{object_class} {label}".lower()
    # Strip compound nouns containing "fire" so "fire truck"/"firefighter" are not colored as active flames.
    hay_no_compounds = re.sub(
        r"\b(fire\s*truck|fire\s*engine|fire\s*fighter|firefighter|fire\s*station|fire\s*hydrant|fire\s*dept|fire\s*department|fire\s*lane)\b",
        " ",
        hay,
    )
    if any(k in hay_no_compounds for k in ("fire", "flame", "blaze", "explosion", "wildfire")):
        return "#ef4444"
    if any(k in hay for k in ("spill", "leak", "hazard", "debris", "crash", "wreck")):
        return "#ef4444"
    if any(k in hay for k in ("smoke", "plume", "steam", "haze")):
        return "#94a3b8"
    if any(k in hay for k in ("fire truck", "fire engine", "ladder", "tanker", "ambulance", "emergency", "truck", "semi")):
        return "#f59e0b"
    if any(k in hay for k in ("firefighter", "person", "people", "human", "pedestrian", "loiter", "crowd")):
        return "#a855f7"
    return "#38bdf8"


def _coerce_event_type(raw_event: Any, caption: str = "", objects: Optional[List[str]] = None) -> EventType:
    """Safely map free-form VLM event_type strings to valid EventType enum members."""
    val = str(raw_event or "").strip().lower().replace(" ", "_").replace("-", "_")
    if val in EventType._value2member_map_:
        return EventType(val)

    hay = " ".join([val, caption.lower(), " ".join(o.lower() for o in (objects or []))])
    if any(k in hay for k in ("vehicle_fire", "trailer_fire", "car_fire", "truck_fire")):
        return EventType.VEHICLE_FIRE
    hay_no_compounds = re.sub(
        r"\b(fire\s*truck|fire\s*engine|fire\s*fighter|firefighter|fire\s*station|fire\s*hydrant|fire\s*dept|fire\s*department|fire\s*lane)\b",
        " ",
        hay,
    )
    if any(k in hay_no_compounds for k in ("structure_fire", "building_fire", "warehouse_fire", "barn_fire", "fire", "flame", "blaze")):
        return EventType.STRUCTURE_FIRE
    if any(k in hay for k in ("smoke", "plume")):
        return EventType.SMOKE
    if any(k in hay for k in ("spill", "jackknife", "accident", "collision", "crash", "highway")):
        return EventType.HIGHWAY_INCIDENT
    if any(k in hay for k in ("loiter", "intruder", "trespass")):
        return EventType.LOITERING
    if any(k in hay for k in ("fire_truck", "fire truck", "fire engine", "ambulance", "emergency", "police", "tanker", "ladder_truck")):
        return EventType.EMERGENCY_VEHICLE
    if any(k in hay for k in ("proximity", "exposure", "bale")):
        return EventType.PROXIMITY_HAZARD
    if any(k in hay for k in ("car", "truck", "vehicle", "pickup", "suv", "van", "bus", "boat")):
        return EventType.VEHICLE_SIGHTING
    return EventType.ROUTINE_PATROL


def _parse_bbox_2d(
    raw_bbox: Any,
    img_w: int = 1000,
    img_h: int = 1000,
) -> Optional[BoundingBox]:
    """Parse VLM 2D bbox from [0..1], [0..1000] (Qwen-VL), or pixel [x1, y1, x2, y2] formats."""
    coords: Optional[List[float]] = None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            coords = [float(v) for v in raw_bbox]
        except (TypeError, ValueError):
            return None
    elif isinstance(raw_bbox, dict):
        keys = ("x1", "y1", "x2", "y2")
        if all(k in raw_bbox for k in keys):
            try:
                coords = [float(raw_bbox[k]) for k in keys]
            except (TypeError, ValueError):
                return None

    if not coords:
        return None

    x1, y1, x2, y2 = coords
    max_val = max(abs(c) for c in coords)
    if max_val <= 1.01:
        # Already normalized [0, 1]
        pass
    elif max_val <= 1000.5:
        # Standard Qwen2.5-VL / Qwen3-VL [0, 1000] coordinate grid
        x1, x2 = x1 / 1000.0, x2 / 1000.0
        y1, y2 = y1 / 1000.0, y2 / 1000.0
    else:
        # Raw pixel coordinates
        w = max(1.0, float(img_w))
        h = max(1.0, float(img_h))
        x1, x2 = x1 / w, x2 / w
        y1, y2 = y1 / h, y2 / h

    # Ensure proper ordering and strict clamping inside [0.005, 0.995]
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    x1 = max(0.005, min(0.985, x1))
    y1 = max(0.005, min(0.985, y1))
    x2 = max(x1 + 0.01, min(0.995, x2))
    y2 = max(y1 + 0.01, min(0.995, y2))
    return BoundingBox(x1=round(x1, 4), y1=round(y1, 4), x2=round(x2, 4), y2=round(y2, 4))


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw VLM text (tolerates markdown fences & prose)."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("VLM response did not contain a valid JSON object.")


def _parse_detections(
    raw_detections: Any,
    img_w: int,
    img_h: int,
) -> List[Detection]:
    """Validate and normalize VLM detection items into Pydantic Detection models."""
    if not isinstance(raw_detections, list):
        return []

    parsed: List[Detection] = []
    for item in raw_detections[:8]:
        if not isinstance(item, dict):
            continue
        raw_box = item.get("bbox_2d") or item.get("bbox") or item.get("box")
        bbox = _parse_bbox_2d(raw_box, img_w=img_w, img_h=img_h)
        if bbox is None:
            continue
        label = str(item.get("label") or item.get("object_class") or item.get("name") or "Object").strip()[:40]
        obj_cls = str(item.get("object_class") or item.get("class") or label).strip().lower()[:32]
        try:
            conf = float(item.get("confidence", 0.88))
        except (TypeError, ValueError):
            conf = 0.88
        conf = max(0.05, min(0.999, conf))
        parsed.append(
            Detection(
                label=label,
                object_class=obj_cls,
                confidence=round(conf, 3),
                bbox=bbox,
                color=color_for_detection(obj_cls, label),
                attributes={"source": "vlm"},
            )
        )
    return parsed


def _encode_bgr_jpeg(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 82) -> Tuple[str, int, int]:
    """Resize BGR frame preserving aspect ratio and return (base64_jpeg, width, height)."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))))
        h, w = frame_bgr.shape[:2]
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode frame as JPEG for VLM inference.")
    return base64.b64encode(buf.tobytes()).decode("ascii"), w, h


class VLMAdapter(ABC):
    """Protocol for stream-chunk-to-structured-event vision-language adapters."""

    @abstractmethod
    def analyze_frame(self, telemetry: TelemetryFrame) -> VLMResult:
        """Analyze a video stream chunk/sample and return a Pydantic-validated VLMResult."""


class SimulatedKeyframesAdapter(VLMAdapter):
    """Deterministic zero-key stream fallback mapped to all auto-discovered video feeds."""

    def __init__(self, model_name: str = "continuous-opencv-vlm-v2") -> None:
        self.model_name = model_name

    def analyze_frame(self, telemetry: TelemetryFrame) -> VLMResult:
        t0 = time.perf_counter()
        feed_id = telemetry.feed_id.upper()

        if feed_id == "DRONE_02_WAREHOUSE":
            seg = get_segment_for_timestamp(telemetry.timestamp_s)
            img_path = telemetry.image_path or nearest_keyframe_path(telemetry.timestamp_s)
            elapsed_ms = max(12.0, round((time.perf_counter() - t0) * 1000.0 + 13.8, 1))
            return VLMResult(
                frame_id=f"win_{feed_id.lower()}_{int(telemetry.timestamp_s):03d}",
                timestamp_s=telemetry.timestamp_s,
                timestamp_str=format_mmss(telemetry.timestamp_s),
                zone=seg["zone"],
                location_label=seg["location_label"],
                event_type=seg["event_type"],
                detection_tag=seg["detection_tag"],
                caption=seg["caption"],
                confidence=seg["confidence"],
                detections=list(seg["detections"]),
                objects=list(seg["objects"]),
                model_name=self.model_name,
                inference_ms=elapsed_ms,
                is_fallback=True,
                image_path=img_path,
            )

        if feed_id in ("DRONE_01_HIGHWAY", "DRONE_03_YARD_FIRE", "DRONE_04_INDUSTRIAL"):
            feeds = {f.feed_id.upper(): f for f in get_feeds()}
            spec = feeds.get(feed_id)
            seg = get_segment_for_timestamp(telemetry.timestamp_s, feed=spec)
            return VLMResult(
                frame_id=f"win_{feed_id.lower()}_{int(telemetry.timestamp_s):03d}",
                timestamp_s=telemetry.timestamp_s,
                timestamp_str=format_mmss(telemetry.timestamp_s),
                zone=seg["zone"],
                location_label=seg["location_label"],
                event_type=seg["event_type"],
                detection_tag=seg["detection_tag"],
                caption=seg["caption"],
                confidence=seg["confidence"],
                detections=list(seg["detections"]),
                objects=list(seg["objects"]),
                model_name=self.model_name,
                inference_ms=14.2,
                is_fallback=True,
                image_path=telemetry.image_path or (spec.preview_image_path if spec else None),
            )

        if feed_id == "FIXED_CAM_EAST_YARD":
            return VLMResult(
                frame_id=f"frm_east_yard_{int(telemetry.timestamp_s):03d}",
                timestamp_s=telemetry.timestamp_s,
                timestamp_str=format_mmss(telemetry.timestamp_s),
                zone="garage",
                location_label="East Yard Garage",
                event_type=EventType.VEHICLE_SIGHTING,
                detection_tag="Vehicle Sighting",
                caption="Blue Ford F150 spotted at garage, parked adjacent to bay door #2.",
                confidence=0.928,
                detections=[
                    Detection(
                        label="Blue Ford F150",
                        object_class="pickup truck",
                        confidence=0.928,
                        bbox=BoundingBox(x1=0.61, y1=0.52, x2=0.72, y2=0.64),
                        color="#38bdf8",
                        attributes={"color": "blue", "make_model": "Ford F150"},
                    )
                ],
                objects=["blue ford f150", "pickup truck", "truck", "garage"],
                model_name=self.model_name,
                inference_ms=13.5,
                is_fallback=True,
                image_path=telemetry.image_path,
            )

        if feed_id == "PERIMETER_RTSP_FEED":
            return VLMResult(
                frame_id=f"frm_perimeter_{int(telemetry.timestamp_s):03d}",
                timestamp_s=telemetry.timestamp_s,
                timestamp_str=format_mmss(telemetry.timestamp_s),
                zone="main_gate",
                location_label="Main Perimeter Gate",
                event_type=EventType.LOITERING,
                detection_tag="After-Hours Loitering",
                caption=f"Person loitering at main gate, {telemetry.wall_clock_hhmm}.",
                confidence=0.916,
                detections=[
                    Detection(
                        label="Person Loitering",
                        object_class="person",
                        confidence=0.916,
                        bbox=BoundingBox(x1=0.45, y1=0.48, x2=0.54, y2=0.80),
                        color="#ef4444",
                        attributes={"dwell_s": 145},
                    )
                ],
                objects=["person", "loitering", "main gate"],
                model_name=self.model_name,
                inference_ms=12.8,
                is_fallback=True,
                image_path=telemetry.image_path,
            )

        # External uploaded videos (not matching a curated filename or edge-case preset)
        if feed_id.startswith("UPLOAD_") or (
            telemetry.video_path
            and feed_id not in ("FIXED_CAM_EAST_YARD", "PERIMETER_RTSP_FEED", "DRONE_01_PATROL")
        ):
            from stream_processor import _detect_single_stream_frame

            dets_raw = []
            if telemetry.image_path and Path(telemetry.image_path).exists():
                img = cv2.imread(telemetry.image_path)
                if img is not None:
                    dets_raw, _, _, _ = _detect_single_stream_frame(img, None, "generic")

            det_objs = [
                Detection(
                    label=d["label"],
                    object_class=d["cls"],
                    confidence=float(d["conf"]),
                    bbox=BoundingBox(x1=d["x1"], y1=d["y1"], x2=d["x2"], y2=d["y2"]),
                    color=d.get("color", "#38bdf8"),
                )
                for d in dets_raw
            ]
            classes = {d["cls"] for d in dets_raw}
            if "fire" in classes:
                ev_type = EventType.STRUCTURE_FIRE
                tag = "Fire & Smoke Detection" if "smoke" in classes else "Active Fire Detected"
                cap = f"External stream detected active fire{' and smoke plume' if 'smoke' in classes else ''}."
            elif "smoke" in classes:
                ev_type = EventType.SMOKE
                tag = "Smoke Plume Detection"
                cap = "External stream detected billowing smoke plume."
            elif "spill" in classes:
                ev_type = EventType.HIGHWAY_INCIDENT
                tag = "Fluid Spill Hazard"
                cap = "External stream detected specular fluid spill hazard."
            elif "truck" in classes:
                ev_type = EventType.EMERGENCY_VEHICLE
                tag = "Red Vehicle / Truck Detected"
                cap = "External stream detected red emergency/commercial truck."
            else:
                ev_type = EventType.ROUTINE_PATROL
                tag = "Nominal Stream Scan"
                cap = f"Continuous external stream scan active on {telemetry.feed_id}."
            top_conf = max((d["conf"] for d in dets_raw), default=0.84)
            return VLMResult(
                frame_id=f"win_{feed_id.lower()}_{int(telemetry.timestamp_s):03d}",
                timestamp_s=telemetry.timestamp_s,
                timestamp_str=format_mmss(telemetry.timestamp_s),
                zone="sector_alpha",
                location_label=telemetry.feed_id,
                event_type=ev_type,
                detection_tag=tag,
                caption=cap,
                confidence=round(float(top_conf), 3),
                detections=det_objs,
                objects=sorted(classes) or ["stream"],
                model_name=self.model_name,
                inference_ms=14.0,
                is_fallback=True,
                image_path=telemetry.image_path,
            )

        # DRONE_01_PATROL (standby highway patrol)
        return VLMResult(
            frame_id=f"frm_patrol_{int(telemetry.timestamp_s):03d}",
            timestamp_s=telemetry.timestamp_s,
            timestamp_str=format_mmss(telemetry.timestamp_s),
            zone="corridor_west",
            location_label="West Highway Corridor",
            event_type=EventType.ROUTINE_PATROL,
            detection_tag="Nominal Traffic Flow",
            caption="Routine aerial patrol over west highway corridor; commercial semi truck and sedan moving normally.",
            confidence=0.904,
            detections=[
                Detection(
                    label="Commercial Truck",
                    object_class="truck",
                    confidence=0.904,
                    bbox=BoundingBox(x1=0.60, y1=0.61, x2=0.70, y2=0.69),
                    color="#10b981",
                    attributes={"traffic_flow": "nominal"},
                )
            ],
            objects=["truck", "semi truck", "highway", "sedan"],
            model_name=self.model_name,
            inference_ms=11.9,
            is_fallback=True,
            image_path=telemetry.image_path,
        )


class OpenSourceVLMAdapter(VLMAdapter):
    """Adapter for Qwen2.5-VL / Qwen3-VL / Molmo 2 via HF Router or OpenAI-compatible endpoint.

    Requests structured JSON with native 2D bounding boxes (`bbox_2d` in normalized [0..1000])
    for any arbitrary drone/CCTV footage. Falls back cleanly to SimulatedKeyframesAdapter /
    OpenCV when keys are missing or a call fails.
    """

    SYSTEM_PROMPT = (
        "You are an autonomous aerial security drone vision analyst. "
        "Inspect the provided video frame carefully and respond ONLY with a single valid JSON object "
        "(no markdown fences, no commentary) using this exact schema:\n"
        "{\n"
        '  "zone": "short_snake_case_zone_name",\n'
        '  "location_label": "Concise scene label",\n'
        '  "event_type": "structure_fire|vehicle_fire|smoke|highway_incident|emergency_vehicle|'
        'vehicle_sighting|proximity_hazard|loitering|routine_patrol|perimeter_clear",\n'
        '  "detection_tag": "2-4 word alert tag",\n'
        '  "caption": "Concise 1-sentence factual description of what is visible",\n'
        '  "confidence": 0.92,\n'
        '  "objects": ["fire", "smoke plume", "fire truck"],\n'
        '  "detections": [\n'
        '    {"label": "Fire Truck", "object_class": "truck", "confidence": 0.94, '
        '"bbox_2d": [x1, y1, x2, y2]}\n'
        "  ]\n"
        "}\n"
        "Rules for bbox_2d:\n"
        "- Use normalized integers in [0, 1000] where [0,0] is top-left and [1000,1000] is bottom-right.\n"
        "- Return at most 6 tight, accurate bounding boxes for the most important objects/hazards "
        "(e.g., active fire, billowing smoke plume, fire truck, semi truck, car, pickup truck, fluid spill, person, building).\n"
        "- Never label smoke or flames as vehicles, and never label walls/reflections as trucks.\n"
        "- If nothing notable is present, return an empty detections list and event_type 'routine_patrol'."
    )

    def __init__(
        self,
        model_name: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        hf_token: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model_name = (model_name or os.getenv("VLM_MODEL_NAME") or DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL
        self.endpoint_url = (endpoint_url if endpoint_url is not None else os.getenv("VLM_ENDPOINT_URL", "")).strip()
        self.hf_token = (hf_token if hf_token is not None else os.getenv("HF_TOKEN", "")).strip()
        self.timeout_s = timeout_s
        self.last_error: Optional[str] = None
        self.fallback = SimulatedKeyframesAdapter(model_name=f"{self.model_name} (fallback)")

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint_url or self.hf_token)

    def _call_vlm_api(
        self,
        img_b64: str,
        img_w: int,
        img_h: int,
        feed_id: str,
        timestamp_s: float,
        context_hint: str = "",
    ) -> VLMResult:
        """Send one base64 JPEG frame to the configured OpenAI-compatible VLM endpoint."""
        url = self.endpoint_url or DEFAULT_HF_ROUTER_URL
        headers = {"Content-Type": "application/json"}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"

        ts_str = format_mmss(timestamp_s)
        user_text = (
            f"Analyze frame from drone/camera feed '{feed_id}' at timestamp {ts_str}. "
            f"Return tight bbox_2d coordinates in [0, 1000] JSON only."
        )
        if context_hint:
            user_text += f" {context_hint}"

        payload = {
            "model": self.model_name,
            "temperature": 0.1,
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                },
            ],
        }

        t0 = time.perf_counter()
        resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        body = resp.json()
        raw_content = body["choices"][0]["message"]["content"]
        if isinstance(raw_content, list):
            raw_text = " ".join(
                str(part.get("text", "")) for part in raw_content if isinstance(part, dict)
            )
        else:
            raw_text = str(raw_content)

        parsed = _extract_json_object(raw_text)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        detections = _parse_detections(parsed.get("detections"), img_w=img_w, img_h=img_h)
        raw_objects = parsed.get("objects") or []
        objects = sorted(
            {str(o).strip().lower() for o in raw_objects if str(o).strip()}
            | {d.object_class for d in detections}
        )
        caption = str(parsed.get("caption") or f"VLM analysis completed on {feed_id} at {ts_str}.").strip()
        event_type = _coerce_event_type(parsed.get("event_type"), caption=caption, objects=objects)

        zone = re.sub(r"[^a-z0-9_]+", "_", str(parsed.get("zone") or "aerial_sector").lower()).strip("_") or "aerial_sector"
        loc_label = str(parsed.get("location_label") or zone.replace("_", " ").title()).strip()
        det_tag = str(parsed.get("detection_tag") or event_type.value.replace("_", " ").title()).strip()

        try:
            top_conf = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            top_conf = 0.0
        if top_conf <= 0.0:
            top_conf = max((d.confidence for d in detections), default=0.88)
        top_conf = max(0.05, min(0.999, top_conf))

        self.last_error = None
        return VLMResult(
            frame_id=f"vlm_{feed_id.lower()}_{int(timestamp_s):03d}",
            timestamp_s=float(timestamp_s),
            timestamp_str=ts_str,
            zone=zone,
            location_label=loc_label,
            event_type=event_type,
            detection_tag=det_tag,
            caption=caption,
            confidence=round(top_conf, 3),
            detections=detections,
            objects=objects or ["aerial"],
            model_name=self.model_name,
            inference_ms=elapsed_ms,
            is_fallback=False,
        )

    def analyze_image_bgr(
        self,
        frame_bgr: np.ndarray,
        feed_id: str,
        timestamp_s: float,
        context_hint: str = "",
    ) -> Optional[VLMResult]:
        """Run VLM 2D-bbox detection on an in-memory OpenCV BGR frame; returns None on failure."""
        if not self.is_configured or frame_bgr is None or frame_bgr.size == 0:
            return None
        try:
            img_b64, w, h = _encode_bgr_jpeg(frame_bgr)
            return self._call_vlm_api(
                img_b64=img_b64,
                img_w=w,
                img_h=h,
                feed_id=feed_id,
                timestamp_s=timestamp_s,
                context_hint=context_hint,
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def analyze_frame(self, telemetry: TelemetryFrame) -> VLMResult:
        if not self.is_configured:
            self.last_error = "No HF_TOKEN or VLM_ENDPOINT_URL configured."
            return self.fallback.analyze_frame(telemetry)

        if not telemetry.image_path or not Path(telemetry.image_path).exists():
            self.last_error = "Missing image_path for VLM analysis."
            return self.fallback.analyze_frame(telemetry)

        try:
            img = cv2.imread(telemetry.image_path)
            if img is None:
                raise ValueError(f"Could not decode image: {telemetry.image_path}")
            img_b64, w, h = _encode_bgr_jpeg(img)
            hint = f"Coordinates: lat={telemetry.lat}, lon={telemetry.lon}, alt={telemetry.altitude_m}m."
            result = self._call_vlm_api(
                img_b64=img_b64,
                img_w=w,
                img_h=h,
                feed_id=telemetry.feed_id,
                timestamp_s=telemetry.timestamp_s,
                context_hint=hint,
            )
            result.image_path = telemetry.image_path
            return result
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fallback.analyze_frame(telemetry)


def get_vlm_adapter(demo_fallback: bool = True) -> VLMAdapter:
    """Instantiate the active VLM adapter based on Demo Fallback Mode toggle."""
    if demo_fallback:
        return SimulatedKeyframesAdapter()
    return OpenSourceVLMAdapter()
