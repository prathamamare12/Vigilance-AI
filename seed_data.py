"""Video library auto-discovery, thumbnail generation, and seeded edge-case presets."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional
from urllib.parse import urlparse

import cv2
import httpx

from schemas import (
    BoundingBox,
    Detection,
    EventType,
    FeedSpec,
    FeedStatus,
    IncidentRecord,
    IndexedFrame,
    LogEntry,
    Severity,
    ZoneNote,
    format_mmss,
)
from stream_processor import (
    analyze_video_stream,
    get_profile_for_filename,
    publish_static_stream,
    summarize_stream_windows,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = WORKSPACE_ROOT / "assets"
KEYFRAMES_DIR = ASSETS_DIR / "keyframes"
PREVIEWS_DIR = ASSETS_DIR / "previews"
UPLOADS_DIR = ASSETS_DIR / "uploads"

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024


def _make_external_feed_id(filename: str, size_bytes: int, head_bytes: bytes) -> str:
    """Create a deterministic feed ID (reusing curated ID when a known dataset clip is uploaded)."""
    profile = get_profile_for_filename(filename)
    if profile["feed_id"] in (
        "DRONE_02_WAREHOUSE",
        "DRONE_01_HIGHWAY",
        "DRONE_03_YARD_FIRE",
        "DRONE_04_INDUSTRIAL",
    ):
        return profile["feed_id"]
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(filename).stem).strip("_").upper()[:16] or "VIDEO"
    digest = hashlib.sha256(f"{filename}:{size_bytes}:".encode("utf-8") + head_bytes).hexdigest()[:8].upper()
    return f"UPLOAD_{stem}_{digest}"


def create_feed_from_video_path(
    video_path: str | Path,
    original_name: Optional[str] = None,
    feed_id: Optional[str] = None,
) -> FeedSpec:
    """Build a FeedSpec, preview thumbnail, and static web stream URL for any external video path."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.exists() or not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    if vpath.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(
            f"Unsupported video format '{vpath.suffix}'. Allowed: {', '.join(sorted(SUPPORTED_VIDEO_EXTS))}"
        )

    display_source_name = original_name or vpath.name
    size_bytes = vpath.stat().st_size
    with vpath.open("rb") as fh:
        head = fh.read(65536)

    resolved_id = feed_id or _make_external_feed_id(display_source_name, size_bytes, head)
    profile = get_profile_for_filename(display_source_name)
    is_curated = profile["feed_id"] in (
        "DRONE_02_WAREHOUSE",
        "DRONE_01_HIGHWAY",
        "DRONE_03_YARD_FIRE",
        "DRONE_04_INDUSTRIAL",
    )

    meta = _probe_video_meta(vpath)
    if meta["duration_s"] <= 0:
        raise ValueError(f"Could not decode video stream metadata from '{display_source_name}'.")

    res_str = f"{meta['width']}x{meta['height']}"
    res_badge = "4K" if meta["width"] >= 3800 else "2.5K" if meta["width"] >= 2500 else "HD"
    thumb = _extract_preview_thumbnail(vpath, PREVIEWS_DIR / f"{resolved_id.lower()}.jpg")
    stream_url = publish_static_stream(str(vpath), resolved_id)

    clean_stem = Path(display_source_name).stem
    display_name = profile["display_name"] if is_curated else clean_stem[:28]
    source_label = profile["source_label"] if is_curated else f"External Upload ({display_source_name})"

    return FeedSpec(
        feed_id=resolved_id,
        display_name=display_name,
        subtitle=f"LIVE • {res_badge} • {int(round(meta['fps']))} FPS • {format_mmss(meta['duration_s'])}",
        status=FeedStatus.LIVE,
        protocol="EXTERNAL STREAM",
        resolution=res_str,
        fps=meta["fps"],
        duration_s=meta["duration_s"],
        source_label=source_label,
        zone=profile["zone"],
        location_label=profile["location_label"] if is_curated else clean_stem,
        video_path=str(vpath),
        stream_url=stream_url,
        preview_image_path=thumb,
        altitude_m=profile["alt_m"],
        lat=profile["lat"],
        lon=profile["lon"],
        heading_deg=profile["heading_deg"],
        file_size_mb=round(size_bytes / 1e6, 1),
        default_event_type=profile["event_type"],
    )


def ingest_uploaded_video(filename: str, file_obj: BinaryIO) -> FeedSpec:
    """Stream-save an externally uploaded Streamlit video file to assets/uploads/ and prepare FeedSpec."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower() or ".mp4"
    if ext not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_VIDEO_EXTS))}"
        )

    file_obj.seek(0)
    head = file_obj.read(65536)
    file_obj.seek(0, 2)
    size_bytes = file_obj.tell()
    file_obj.seek(0)

    feed_id = _make_external_feed_id(filename, size_bytes, head)
    safe_name = f"{feed_id}{ext}"
    dest = UPLOADS_DIR / safe_name

    # Reuse already-saved file if identical size to avoid rewriting large 4K uploads on reruns.
    if not dest.exists() or dest.stat().st_size != size_bytes:
        tmp = dest.with_suffix(f".tmp{ext}")
        with tmp.open("wb") as out:
            while True:
                chunk = file_obj.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if dest.exists():
            dest.unlink()
        tmp.replace(dest)

    return create_feed_from_video_path(dest, original_name=filename, feed_id=feed_id)


def ingest_video_url(url: str) -> FeedSpec:
    """Download a remote http(s) video into assets/uploads/ (up to 500 MB) and prepare FeedSpec."""
    clean_url = (url or "").strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please provide a valid http:// or https:// direct video URL.")

    raw_name = Path(parsed.path).name or "remote_stream.mp4"
    ext = Path(raw_name).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTS:
        ext = ".mp4"
        raw_name = f"{Path(raw_name).stem or 'remote_stream'}{ext}"

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    url_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:10].upper()
    tmp_path = UPLOADS_DIR / f"url_{url_hash}.tmp{ext}"
    total = 0

    with httpx.stream("GET", clean_url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError("Remote video exceeds 500 MB safety limit.")
                out.write(chunk)

    with tmp_path.open("rb") as fh:
        head = fh.read(65536)
    feed_id = _make_external_feed_id(raw_name, total, head)
    dest = UPLOADS_DIR / f"{feed_id}{ext}"
    if dest.exists():
        dest.unlink()
    tmp_path.replace(dest)
    return create_feed_from_video_path(dest, original_name=raw_name, feed_id=feed_id)


def discover_video_files() -> List[Path]:
    """Auto-discover all .mp4/.mov/.mkv videos in assets/videos/ (case-insensitive dedup)."""
    seen: set[str] = set()
    found: List[Path] = []
    for folder in (ASSETS_DIR / "Videos", ASSETS_DIR / "videos"):
        if not folder.exists():
            continue
        for entry in sorted(folder.iterdir()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
                continue
            key = str(entry.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(entry)

    # Pin the primary barn fire feed first, then deterministic alphabetical order.
    found.sort(key=lambda p: (0 if "11584957" in p.name else 1, p.name.lower()))
    return found


def resolve_demo_video_path() -> Optional[Path]:
    files = discover_video_files()
    return files[0] if files else None


def _extract_preview_thumbnail(video_path: Path, out_path: Path, frac: float = 0.28) -> Optional[str]:
    """Extract a real 16:9 sidebar preview thumbnail from the video file."""
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1000:
        return str(out_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target = min(max(0, fc - 1), int(fc * frac))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    resized = cv2.resize(frame, (640, 360))
    cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    return str(out_path)


def _probe_video_meta(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"width": 1920, "height": 1080, "fps": 30.0, "duration_s": 0.0}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fc = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    return {
        "width": w,
        "height": h,
        "fps": round(fps, 1),
        "duration_s": round(fc / fps, 2) if fps > 0 else 0.0,
    }


def get_feeds() -> List[FeedSpec]:
    """Auto-discover all videos in assets/videos/ and publish static stream URLs."""
    video_files = discover_video_files()
    feeds: List[FeedSpec] = []

    for idx, vpath in enumerate(video_files):
        profile = get_profile_for_filename(vpath.name)
        feed_id = profile["feed_id"]
        meta = _probe_video_meta(vpath)
        res_str = f"{meta['width']}x{meta['height']}"
        res_badge = "4K" if meta["width"] >= 3800 else "2.5K" if meta["width"] >= 2500 else "HD"
        thumb = _extract_preview_thumbnail(vpath, PREVIEWS_DIR / f"{feed_id.lower()}.jpg")
        stream_url = publish_static_stream(str(vpath), feed_id)

        feeds.append(
            FeedSpec(
                feed_id=feed_id,
                display_name=profile["display_name"],
                subtitle=f"LIVE • {res_badge} • {int(round(meta['fps']))} FPS • {format_mmss(meta['duration_s'])}",
                status=FeedStatus.LIVE if idx == 0 else FeedStatus.STANDBY,
                protocol="H.264 STREAM",
                resolution=res_str,
                fps=meta["fps"],
                duration_s=meta["duration_s"],
                source_label=profile["source_label"],
                zone=profile["zone"],
                location_label=profile["location_label"],
                video_path=str(vpath),
                stream_url=stream_url,
                preview_image_path=thumb,
                altitude_m=profile["alt_m"],
                lat=profile["lat"],
                lon=profile["lon"],
                heading_deg=profile["heading_deg"],
                file_size_mb=round(vpath.stat().st_size / 1e6, 1),
                default_event_type=profile["event_type"],
            )
        )

    return feeds


def get_segment_for_timestamp(timestamp_s: float, feed: Optional[FeedSpec] = None) -> Dict[str, Any]:
    """Compatibility helper returning semantic segment metadata for any timestamp."""
    if feed is not None:
        profile = get_profile_for_filename(Path(feed.video_path).name if feed.video_path else feed.feed_id)
    else:
        profile = get_profile_for_filename("11584957")

    ts = max(0.0, float(timestamp_s))
    return {
        "zone": profile["zone_fn"](ts),
        "location_label": profile["loc_fn"](ts),
        "event_type": profile["event_fn"](ts),
        "detection_tag": profile["tag_fn"](ts),
        "caption": profile["caption_fn"](ts),
        "confidence": 0.96 if profile["severity"] == Severity.CRITICAL else 0.91,
        "objects": list(profile["base_objects"]),
        "altitude_m": profile["alt_m"],
        "lat": profile["lat"],
        "lon": profile["lon"],
        "heading_deg": profile["heading_deg"],
        "detections": [
            Detection(
                track_id="trk_0",
                label=profile["tag_fn"](ts),
                object_class=profile["base_objects"][0] if profile["base_objects"] else "object",
                confidence=0.96,
                bbox=BoundingBox(x1=0.28, y1=0.18, x2=0.68, y2=0.62),
                color="#ef4444" if profile["severity"] == Severity.CRITICAL else "#f59e0b",
            )
        ],
    }


def nearest_keyframe_path(timestamp_s: float) -> Optional[str]:
    """Return cached preview path if available (kept for backward-compatible callers)."""
    if KEYFRAMES_DIR.exists():
        kfs = sorted(KEYFRAMES_DIR.glob("kf_*.jpg"))
        if kfs:
            return str(kfs[0])
    if PREVIEWS_DIR.exists():
        pvs = sorted(PREVIEWS_DIR.glob("*.jpg"))
        if pvs:
            return str(pvs[0])
    return None


def ensure_media_assets() -> None:
    """Ensure preview thumbnails & static stream links exist for all discovered videos."""
    get_feeds()


def build_indexed_records_for_feed(
    feed: FeedSpec,
    stream_data: Optional[Dict[str, Any]] = None,
) -> List[IndexedFrame]:
    """Build forensic stream event-window records from continuous OpenCV stream tracking."""
    data = stream_data or analyze_video_stream(feed)
    windows = summarize_stream_windows(feed, data)
    records: List[IndexedFrame] = []

    for idx, w in enumerate(windows):
        ev_type = EventType(w["event_type"])
        severity = Severity(w["severity"])
        dets = [
            Detection(
                track_id=b.get("id"),
                label=b["label"],
                object_class=b["cls"],
                confidence=float(b["conf"]),
                bbox=BoundingBox(x1=b["x1"], y1=b["y1"], x2=b["x2"], y2=b["y2"]),
                color=b.get("color", "#ef4444"),
            )
            for b in w.get("boxes", [])
        ]
        records.append(
            IndexedFrame(
                frame_id=f"win_{feed.feed_id.lower()}_{w['zone']}_{int(w['t']):03d}",
                feed_id=feed.feed_id,
                timestamp_s=float(w["t"]),
                timestamp_str=w["ts_str"],
                wall_clock_hhmm=f"18:4{idx % 10}",
                zone=w["zone"],
                location_label=w["location_label"],
                event_type=ev_type,
                severity=severity,
                confidence=float(w["confidence"]),
                detection_tag=w["detection_tag"],
                objects=list(w.get("objects", [])),
                caption=w["caption"],
                image_path=feed.preview_image_path,
                lat=feed.lat,
                lon=feed.lon,
                altitude_m=feed.altitude_m,
                suppressed=False,
                is_critical=(severity == Severity.CRITICAL),
                model_name=str(data.get("model_name") or "continuous-opencv-vlm-v2"),
                inference_ms=float(data.get("avg_inference_ms", 14.0)),
                detections=dets,
                raw_telemetry={
                    "feed_id": feed.feed_id,
                    "engine": data.get("engine", "opencv"),
                    "sample_hz": data.get("sample_hz", 1.5),
                    "sample_count": data.get("sample_count", len(windows)),
                    "source_file": data.get("source_file", ""),
                },
            )
        )
    return records


def get_seed_logs(feed_id: str = "DRONE_02_WAREHOUSE") -> List[LogEntry]:
    """Assignment edge-case preset logs keyed alongside the active video feed."""
    return [
        LogEntry(
            entry_id="log_seed_f150_1",
            timestamp_str="12:00",
            message="Blue Ford F150 spotted at garage, 12:00.",
            category="VEHICLE_SIGHTING",
            zone="garage",
            severity=Severity.LOW,
            vehicle_key="blue:ford_f150:garage",
            occurrence_count=1,
            source="EDGE_PRESET_GARAGE",
        ),
        LogEntry(
            entry_id="log_seed_f150_2",
            timestamp_str="12:04",
            message="Blue Ford F150 spotted at garage, 12:04. (Repeat pickup truck sighting retained)",
            category="VEHICLE_SIGHTING",
            zone="garage",
            severity=Severity.LOW,
            vehicle_key="blue:ford_f150:garage",
            occurrence_count=2,
            source="EDGE_PRESET_GARAGE",
        ),
        LogEntry(
            entry_id="log_seed_loiter_1",
            timestamp_str="00:01",
            message="Person loitering at main gate, 00:01.",
            category="SECURITY_ALERT",
            zone="main_gate",
            severity=Severity.CRITICAL,
            occurrence_count=1,
            source="EDGE_PRESET_PERIMETER",
        ),
        LogEntry(
            entry_id="log_seed_tanker_1",
            timestamp_str="00:48",
            message="Reinforcement water-tanker truck arrived on access_road to support barn_north fire suppression.",
            category="EMERGENCY_VEHICLE",
            zone="access_road",
            severity=Severity.MEDIUM,
            vehicle_key="red:tanker:access_road",
            occurrence_count=1,
            source=feed_id,
        ),
    ]


def get_seed_zone_notes() -> List[ZoneNote]:
    """Default geo-anchored zone notes (inactive drill preset + active boiler steam note)."""
    return [
        ZoneNote(
            note_id="zn_preset_barn_drill",
            zone="barn_north",
            lat=41.8781,
            lon=-87.6298,
            radius_m=150.0,
            note_text="Scheduled fire-department controlled burn training (toggle active to suppress alerts).",
            suppress_event_types=[
                EventType.STRUCTURE_FIRE.value,
                EventType.SMOKE.value,
                EventType.VEHICLE_FIRE.value,
            ],
            created_by="Training Officer",
            active=False,
        ),
        ZoneNote(
            note_id="zn_preset_east_steam",
            zone="east_boiler_pad",
            lat=41.8762,
            lon=-87.6251,
            radius_m=75.0,
            note_text="Routine winter boiler steam vent creates harmless white plume 06:00–09:00.",
            suppress_event_types=[EventType.SMOKE.value],
            created_by="Facilities Lead",
            active=True,
        ),
    ]


def get_seed_indexed_frames() -> List[IndexedFrame]:
    """Return baseline indexed event windows for the primary barn fire stream."""
    feeds = get_feeds()
    if not feeds:
        return []
    primary = feeds[0]
    # Fast lightweight deterministic windows (for unit tests without decoding 104s video).
    windows = [
        ("barn_north", 18.0, "Sector 4 Storage (Barn North)", EventType.STRUCTURE_FIRE, Severity.CRITICAL, 0.984,
         "Fire & Smoke Detection",
         ["fire", "smoke", "barn", "fire engine", "fire truck", "firefighter", "hay bales"],
         "Active structure fire erupting through north metal barn roof with heavy dark smoke plume and red fire engine staged."),
        ("access_road", 48.0, "North Access Road", EventType.EMERGENCY_VEHICLE, Severity.MEDIUM, 0.961,
         "Reinforcement Truck Arrival",
         ["water tanker", "tanker truck", "truck", "fire truck", "firefighter", "fire", "smoke"],
         "Reinforcement water-tanker truck arrives on access_road beside primary engine while barn fire continues."),
        ("bale_yard", 82.0, "East Bale Storage Yard", EventType.PROXIMITY_HAZARD, Severity.HIGH, 0.947,
         "Bale Yard Proximity Check",
         ["hay bales", "fire", "smoke", "fire truck", "water tanker", "truck", "dump tank"],
         "Aerial proximity check shows intense rear-wall fire adjacent to wrapped white hay bales and water dump tank."),
    ]
    out: List[IndexedFrame] = []
    for idx, (zone, ts, loc, ev, sev, conf, tag, objs, cap) in enumerate(windows, start=1):
        out.append(
            IndexedFrame(
                frame_id=f"win_{zone}_{int(ts):03d}",
                feed_id=primary.feed_id,
                timestamp_s=ts,
                timestamp_str=format_mmss(ts),
                wall_clock_hhmm=f"18:4{idx}",
                zone=zone,
                location_label=loc,
                event_type=ev,
                severity=sev,
                confidence=conf,
                detection_tag=tag,
                objects=objs,
                caption=cap,
                image_path=primary.preview_image_path,
                lat=primary.lat,
                lon=primary.lon,
                altitude_m=primary.altitude_m,
                is_critical=(sev == Severity.CRITICAL),
                model_name="continuous-opencv-vlm-v2",
                inference_ms=14.5,
            )
        )
    return out


def get_seed_incidents(seed_frames: Optional[List[IndexedFrame]] = None) -> List[IncidentRecord]:
    frames = seed_frames or get_seed_indexed_frames()
    if not frames:
        return []
    fire_frame = next((f for f in frames if f.is_critical), frames[0])
    return [
        IncidentRecord(
            incident_id=f"inc_{fire_frame.feed_id.lower()}_{fire_frame.zone}_{int(fire_frame.timestamp_s):03d}",
            feed_id=fire_frame.feed_id,
            frame_id=fire_frame.frame_id,
            zone=fire_frame.zone,
            location_label=fire_frame.location_label,
            event_type=fire_frame.event_type,
            severity=fire_frame.severity,
            confidence=fire_frame.confidence,
            detection_tag=fire_frame.detection_tag,
            title=f"{fire_frame.severity.value}: {fire_frame.detection_tag}",
            summary=fire_frame.caption,
            agent_actions=[
                "Continuous Stream Tracking Active",
                "Dispatch Alerts Prepared for Emergency Responders",
                "Human Verification Requested",
            ],
            status="AWAITING_HITL" if fire_frame.is_critical else "LOGGED",
        )
    ]
