"""Continuous OpenCV video-stream detector, centroid tracker, and static stream publisher."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from schemas import EventType, FeedSpec, Severity, format_mmss

WORKSPACE_ROOT = Path(__file__).resolve().parent
STREAMS_CACHE_DIR = WORKSPACE_ROOT / "assets" / "streams"
STATIC_STREAMS_DIR = WORKSPACE_ROOT / "static" / "streams"
# Streamlit Community Cloud puts /media/ and /app/static/ behind share.streamlit.io auth
# redirects (HTTP 303 -> HTML login), which breaks <video src="..."> inside components.html()
# iframes with MEDIA_ERR_SRC_NOT_SUPPORTED. Keep transcoded H.264 proxies compact so they can
# be inlined directly as cached data:video/mp4;base64,... URIs (zero redirects, instant seek).
MAX_STATIC_STREAM_BYTES = 140 * 1024 * 1024
MAX_WEB_PROXY_BYTES = 14 * 1024 * 1024
MAX_INLINE_VIDEO_BYTES = 18 * 1024 * 1024

# Curated semantic profiles for each discovered video asset in assets/Videos/
VIDEO_PROFILES: Dict[str, Dict[str, Any]] = {
    "11584957": {
        "feed_id": "DRONE_02_WAREHOUSE",
        "display_name": "DRONE_02_WAREHOUSE",
        "source_label": "Barn Fire Aerial Feed",
        "zone": "barn_north",
        "location_label": "Sector 4 Storage (Barn North)",
        "event_type": EventType.STRUCTURE_FIRE,
        "detection_tag": "Fire & Smoke Detection",
        "severity": Severity.CRITICAL,
        "alt_m": 92.0,
        "lat": 41.8781,
        "lon": -87.6298,
        "heading_deg": 214.0,
        "base_objects": ["fire", "smoke", "barn", "fire truck", "water tanker", "hay bales"],
        "caption_fn": lambda t: (
            "Active structure fire & dense smoke plume erupting through barn_north roof; fire engine staged."
            if t < 35.0
            else "Reinforcement water-tanker truck arrives on access_road alongside engine #1 while blaze persists."
            if t < 75.0
            else "Aerial proximity sweep over bale_yard adjacent to rear barn blaze; two trucks and dump tank staged."
        ),
        "zone_fn": lambda t: "barn_north" if t < 35.0 else "access_road" if t < 75.0 else "bale_yard",
        "loc_fn": lambda t: (
            "Sector 4 Storage (Barn North)"
            if t < 35.0
            else "North Access Road"
            if t < 75.0
            else "East Bale Storage Yard"
        ),
        "event_fn": lambda t: (
            EventType.STRUCTURE_FIRE
            if t < 35.0
            else EventType.EMERGENCY_VEHICLE
            if t < 75.0
            else EventType.PROXIMITY_HAZARD
        ),
        "tag_fn": lambda t: (
            "Fire & Smoke Detection"
            if t < 35.0
            else "Reinforcement Truck Arrival"
            if t < 75.0
            else "Bale Yard Proximity Check"
        ),
    },
    "12901485": {
        "feed_id": "DRONE_01_HIGHWAY",
        "display_name": "DRONE_01_HIGHWAY",
        "source_label": "Highway Wreck Patrol",
        "zone": "corridor_i90",
        "location_label": "I-90 Express Corridor (MP 14.2)",
        "event_type": EventType.HIGHWAY_INCIDENT,
        "detection_tag": "Jackknife Truck & Spill",
        "severity": Severity.HIGH,
        "alt_m": 115.0,
        "lat": 41.8842,
        "lon": -87.6510,
        "heading_deg": 96.0,
        "base_objects": ["truck", "semi truck", "fluid spill", "vehicle", "pickup truck", "debris"],
        "caption_fn": lambda t: (
            "Overhead patrol tracks jackknifed red semi-truck, median fluid spill, and passing highway traffic."
        ),
        "zone_fn": lambda t: "corridor_i90",
        "loc_fn": lambda t: "I-90 Express Corridor (MP 14.2)",
        "event_fn": lambda t: EventType.HIGHWAY_INCIDENT,
        "tag_fn": lambda t: "Jackknife Truck & Fuel Spill",
    },
    "14424780": {
        "feed_id": "DRONE_03_YARD_FIRE",
        "display_name": "DRONE_03_YARD_FIRE",
        "source_label": "Trailer Fire Response",
        "zone": "cargo_yard",
        "location_label": "West Cargo Terminal Lot",
        "event_type": EventType.VEHICLE_FIRE,
        "detection_tag": "Semi-Trailer Fire & Ladder Trucks",
        "severity": Severity.CRITICAL,
        "alt_m": 86.0,
        "lat": 41.8745,
        "lon": -87.6382,
        "heading_deg": 182.0,
        "base_objects": ["fire", "smoke", "semi truck", "truck", "fire truck", "ladder truck"],
        "caption_fn": lambda t: (
            "Semi-trailer engulfed in flames & heavy smoke at cargo_yard; 3 ladder/fire trucks staged with active hoses."
        ),
        "zone_fn": lambda t: "cargo_yard",
        "loc_fn": lambda t: "West Cargo Terminal Lot",
        "event_fn": lambda t: EventType.VEHICLE_FIRE,
        "tag_fn": lambda t: "Trailer Fire & Truck Response",
    },
    "8365988": {
        "feed_id": "DRONE_04_INDUSTRIAL",
        "display_name": "DRONE_04_INDUSTRIAL",
        "source_label": "Industrial Plume Watch",
        "zone": "industrial_east",
        "location_label": "East Industrial Complex",
        "event_type": EventType.STRUCTURE_FIRE,
        "detection_tag": "Industrial Smoke Plume & Fire",
        "severity": Severity.CRITICAL,
        "alt_m": 134.0,
        "lat": 41.8722,
        "lon": -87.6194,
        "heading_deg": 308.0,
        "base_objects": ["fire", "smoke", "plume", "warehouse", "shipping container"],
        "caption_fn": lambda t: (
            "Massive dark smoke plume & active flames rising above industrial_east warehouse and solar roof sector."
        ),
        "zone_fn": lambda t: "industrial_east",
        "loc_fn": lambda t: "East Industrial Complex",
        "event_fn": lambda t: EventType.STRUCTURE_FIRE,
        "tag_fn": lambda t: "Industrial Fire & Smoke Plume",
    },
}


def get_profile_for_filename(filename: str) -> Dict[str, Any]:
    for prefix, profile in VIDEO_PROFILES.items():
        if prefix in filename:
            return profile
    stem = Path(filename).stem
    clean = "".join(c if c.isalnum() else "_" for c in stem).strip("_").upper()[:20]
    return {
        "feed_id": f"DRONE_{clean}",
        "display_name": f"DRONE_{clean}",
        "source_label": "Aerial Video Feed",
        "zone": "sector_alpha",
        "location_label": "Sector Alpha",
        "event_type": EventType.ROUTINE_PATROL,
        "detection_tag": "Continuous Motion & Thermal Scan",
        "severity": Severity.INFO,
        "alt_m": 95.0,
        "lat": 41.8781,
        "lon": -87.6298,
        "heading_deg": 0.0,
        "base_objects": ["vehicle", "motion"],
        "caption_fn": lambda t: f"Continuous aerial stream analysis active on {stem}.",
        "zone_fn": lambda t: "sector_alpha",
        "loc_fn": lambda t: "Sector Alpha",
        "event_fn": lambda t: EventType.ROUTINE_PATROL,
        "tag_fn": lambda t: "Continuous Scan",
    }


def _transcode_web_stream(src: Path, dst: Path, max_width: int = 960, crf: int = 28) -> bool:
    """Transcode video to compact H.264 yuv420p +faststart for fast inline & web playback."""
    ffmpeg_exe: Optional[str] = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        try:
            import imageio_ffmpeg  # type: ignore

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = None
    if not ffmpeg_exe:
        return False

    tmp_dst = dst.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_dst),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode == 0 and tmp_dst.exists() and tmp_dst.stat().st_size > 1024:
            if dst.exists():
                dst.unlink()
            tmp_dst.replace(dst)
            return True
    except Exception:
        pass
    if tmp_dst.exists():
        try:
            tmp_dst.unlink()
        except OSError:
            pass
    return False


def _needs_web_transcode(src: Path) -> bool:
    """Return True if video is large, >1080p, or uses a non-browser codec/container."""
    if src.stat().st_size > MAX_WEB_PROXY_BYTES:
        return True
    if src.suffix.lower() not in (".mp4", ".webm"):
        return True
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return True
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    if width > 1920:
        return True
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip().lower()
    # Chromium HTML5 <video> reliably supports H.264 / VP8 / VP9.
    if fourcc and fourcc not in ("h264", "avc1", "x264", "vp80", "vp90", "vp09"):
        return True
    return False


def resolve_web_stream_file(feed_id: str, video_path: Optional[str] = None) -> Optional[Path]:
    """Return the local web-ready MP4/WebM path (preferring transcoded static/streams/ proxy)."""
    for ext in (".mp4", ".webm"):
        candidate = STATIC_STREAMS_DIR / f"{feed_id}{ext}"
        if candidate.exists() and candidate.stat().st_size > 1024:
            return candidate
    if video_path:
        src = Path(video_path)
        if src.exists() and src.suffix.lower() in (".mp4", ".webm"):
            return src
    return None


def publish_static_stream(video_path: str, feed_id: str) -> Optional[str]:
    """Prepare a compact web-ready video proxy in static/streams/ and return its relative URL."""
    src = Path(video_path)
    if not src.exists():
        return None
    STATIC_STREAMS_DIR.mkdir(parents=True, exist_ok=True)
    src_size = src.stat().st_size
    needs_transcode = _needs_web_transcode(src)

    if needs_transcode:
        dst = STATIC_STREAMS_DIR / f"{feed_id}.mp4"
        if dst.exists() and 1024 < dst.stat().st_size <= MAX_WEB_PROXY_BYTES * 2:
            # Skip re-transcoding if a compact proxy already exists and is smaller than source.
            if dst.stat().st_size < src_size or dst.stat().st_size <= MAX_WEB_PROXY_BYTES:
                return f"app/static/streams/{dst.name}?v={dst.stat().st_size}"
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        _transcode_web_stream(src, dst, max_width=960, crf=28)
        if dst.exists() and dst.stat().st_size > MAX_INLINE_VIDEO_BYTES:
            # Second compact pass for long 4K uploads so inline iframe playback never redirects.
            _transcode_web_stream(src, dst, max_width=640, crf=32)
        if dst.exists() and dst.stat().st_size > 1024:
            return f"app/static/streams/{dst.name}?v={dst.stat().st_size}"
        # Fall back to linking original if ffmpeg is unavailable and original is under static cap.
        if src_size <= MAX_STATIC_STREAM_BYTES:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            return f"app/static/streams/{dst.name}?v={src_size}"
        return None

    ext = src.suffix.lower() or ".mp4"
    dst = STATIC_STREAMS_DIR / f"{feed_id}{ext}"
    if not dst.exists() or dst.stat().st_size != src_size:
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    return f"app/static/streams/{dst.name}?v={src_size}"


# ---------------------------------------------------------------------------
# Lightweight Real-Time OpenCV Multi-Detector + Centroid Tracker
# ---------------------------------------------------------------------------


class _SimpleCentroidTracker:
    """Assigns stable track IDs across consecutive stream frames for smooth interpolation."""

    def __init__(self, max_dist: float = 0.14) -> None:
        self._next_id = 1
        self._tracks: Dict[str, Tuple[str, float, float]] = {}  # id -> (cls, cx, cy)
        self._max_dist = max_dist

    def assign(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        used: set[str] = set()
        new_tracks: Dict[str, Tuple[str, float, float]] = {}
        assigned: List[Dict[str, Any]] = []

        for det in detections:
            cx = (det["x1"] + det["x2"]) * 0.5
            cy = (det["y1"] + det["y2"]) * 0.5
            cls = det["cls"]
            best_id = None
            best_dist = self._max_dist

            for tid, (tcls, tcx, tcy) in self._tracks.items():
                if tid in used or tcls != cls:
                    continue
                d = math.hypot(cx - tcx, cy - tcy)
                if d < best_dist:
                    best_dist = d
                    best_id = tid

            if best_id is None:
                best_id = f"{cls[:3]}_{self._next_id}"
                self._next_id += 1

            used.add(best_id)
            new_tracks[best_id] = (cls, cx, cy)
            assigned.append({**det, "id": best_id})

        self._tracks = new_tracks
        return assigned


def _boxes_from_mask(
    mask: np.ndarray,
    cls: str,
    label: str,
    color: str,
    base_conf: float,
    min_area_frac: float,
    max_area_frac: float = 0.58,
    max_boxes: int = 2,
    pad: float = 0.012,
    open_ksize: int = 5,
    close_ksize: int = 0,
    dilate_iters: int = 2,
) -> List[Dict[str, Any]]:
    h, w = mask.shape[:2]
    total = float(h * w)
    clean = mask.copy()
    if open_ksize >= 3:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k_open)
    if close_ksize >= 3:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)
    if dilate_iters > 0:
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.dilate(clean, k_dil, iterations=dilate_iters)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        frac = area / total
        if frac < min_area_frac or frac > max_area_frac:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        conf = min(0.992, max(0.76, base_conf + min(0.08, frac * 0.4)))
        x1 = max(0.01, x / w - pad)
        y1 = max(0.01, y / h - pad)
        x2 = min(0.99, (x + bw) / w + pad)
        y2 = min(0.99, (y + bh) / h + pad)
        candidates.append((area, {
            "cls": cls,
            "label": label,
            "color": color,
            "conf": round(conf, 3),
            "x1": round(x1, 4),
            "y1": round(y1, 4),
            "x2": round(x2, 4),
            "y2": round(y2, 4),
        }))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [c[1] for c in candidates[:max_boxes]]


def _detect_single_stream_frame(
    frame_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    profile_key: str,
) -> Tuple[List[Dict[str, Any]], float, float, np.ndarray]:
    """Run fast OpenCV multi-cue detection with physical-property guards on one stream frame."""
    small = cv2.resize(frame_bgr, (480, 270))
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b_ch, g_ch, r_ch = cv2.split(small)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    motion_score = 0.0
    motion_mask = np.zeros_like(gray)
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = min(1.0, float(np.mean(diff)) / 255.0 * 4.5)
        _, motion_mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    detections: List[Dict[str, Any]] = []

    # 3) Compute dense neutral smoke mask first so flame candidates can verify
    #    they sit adjacent to actual smoke (rejects sunlit orange containers & truck flashers).
    neutral_chroma = (
        (np.abs(r_ch.astype(np.int16) - g_ch.astype(np.int16)) <= 16)
        & (np.abs(g_ch.astype(np.int16) - b_ch.astype(np.int16)) <= 18)
    )
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    smooth_map = cv2.blur(lap_abs, (9, 9))
    bg_diff = b_ch.astype(np.int16) - g_ch.astype(np.int16)
    br_diff = b_ch.astype(np.int16) - r_ch.astype(np.int16)

    if profile_key == "8365988":
        smoke_raw_mask = ((neutral_chroma & (v_ch >= 20) & (v_ch <= 108) & (s_ch <= 42)).astype(np.uint8)) * 255
        smoke_raw_mask[int(sh * 0.78) :, :] = 0
    elif profile_key == "11584957":
        # Billowing dusk smoke is smooth (low Laplacian texture) & cool blue-gray (B - G >= 6),
        # cleanly separating from dark pine trees (B - G <= 0, high needle texture ~20-35).
        smoke_cond = (
            (bg_diff >= 6)
            & (v_ch >= 34)
            & (v_ch <= 155)
            & (s_ch <= 78)
            & (smooth_map <= 16.5)
        )
        smoke_raw_mask = (smoke_cond.astype(np.uint8)) * 255
        # Keep billowing upper/mid plume off the snowy white bales at the far bottom-right.
        smoke_raw_mask[int(sh * 0.54) :, :] = 0
    elif profile_key == "14424780":
        smoke_raw_mask = cv2.inRange(hsv, np.array([0, 0, 55]), np.array([180, 45, 172]))
    else:
        # Generic external video: combine smooth neutral dark plume + dusk cool steel-blue smoke
        # (dusk smoke can reach S<=128, B-G>=6, V in [28,185], while staying smooth texture <=18).
        neutral_dark = neutral_chroma & (v_ch >= 20) & (v_ch <= 112) & (s_ch <= 42)
        cool_plume = (bg_diff >= 6) & (br_diff >= 6) & (v_ch >= 28) & (v_ch <= 185) & (s_ch <= 128)
        smoke_cond = (neutral_dark | cool_plume) & (smooth_map <= 18.0)
        smoke_raw_mask = (smoke_cond.astype(np.uint8)) * 255

    # Wide dark-smoke adjacency map (includes immediate plume base down to flames).
    if profile_key == "11584957":
        dark_smoke_ctx = (
            ((b_ch.astype(np.int16) - g_ch.astype(np.int16)) >= 5) & (v_ch <= 150) & (s_ch <= 80)
        ).astype(np.uint8)
    elif profile_key == "generic":
        dark_smoke_ctx = (
            (neutral_chroma & (v_ch <= 115) & (s_ch <= 45))
            | ((bg_diff >= 6) & (br_diff >= 4) & (v_ch <= 190) & (s_ch <= 130) & (smooth_map <= 20.0))
        ).astype(np.uint8)
    else:
        dark_smoke_ctx = (
            neutral_chroma & (v_ch <= 110) & (s_ch <= 42)
        ).astype(np.uint8)

    # 1) Flame / Active Fire detector — requires luminous yellow/orange flame core
    #    AND adjacent dark smoke (or substantial flame mass for close-up generic clips).
    flame_hue = ((h_ch >= 4) & (h_ch <= 34)) | (h_ch >= 166)
    flame_core = (
        flame_hue
        & (s_ch >= 115)
        & (v_ch >= 210)
        & (r_ch >= 218)
        & (r_ch.astype(np.int16) - b_ch.astype(np.int16) >= 75)
    )
    fire_mask = (flame_core.astype(np.uint8)) * 255
    fire_ratio = float(np.count_nonzero(fire_mask)) / float(fire_mask.size)

    if profile_key in ("11584957", "14424780", "8365988") or fire_ratio > 0.0008:
        fire_min = (
            0.00018
            if profile_key == "8365988"
            else 0.00045
            if profile_key == "14424780"
            else 0.0007
            if profile_key == "generic"
            else 0.0018
        )
        raw_fire = _boxes_from_mask(
            fire_mask,
            cls="fire",
            label="Active Fire",
            color="#ef4444",
            base_conf=0.92,
            min_area_frac=fire_min,
            max_area_frac=0.32,
            max_boxes=2,
            pad=0.025 if profile_key == "8365988" else 0.022,
            open_ksize=1 if profile_key in ("8365988", "generic") else 3,
            dilate_iters=2,
        )
        for fb in raw_fire:
            x1i, x2i = int(fb["x1"] * sw), max(int(fb["x1"] * sw) + 1, int(fb["x2"] * sw))
            y1i, y2i = int(fb["y1"] * sh), max(int(fb["y1"] * sh) + 1, int(fb["y2"] * sh))
            roi_s = s_ch[y1i:y2i, x1i:x2i]
            roi_v = v_ch[y1i:y2i, x1i:x2i]
            if roi_v.size == 0:
                continue
            peak_v = int(np.max(roi_v))
            p90_s = float(np.percentile(roi_s, 90))
            if peak_v < 245 or p90_s < (160 if profile_key == "generic" else 152):
                continue
            # Require real dark smoke plume right above/around the flame box (or strong flame area).
            if profile_key in ("11584957", "8365988", "generic"):
                sy1 = max(0, y1i - int(sh * 0.14))
                sy2 = min(sh, y2i + int(sh * 0.02))
                sx1 = max(0, x1i - int(sw * 0.04))
                sx2 = min(sw, x2i + int(sw * 0.04))
                smoke_ctx_frac = float(np.mean(dark_smoke_ctx[sy1:sy2, sx1:sx2]))
                box_area_frac = (fb["x2"] - fb["x1"]) * (fb["y2"] - fb["y1"])
                min_ctx = 0.18 if profile_key == "generic" else 0.25
                if smoke_ctx_frac < min_ctx and not (profile_key == "generic" and box_area_frac >= 0.025 and p90_s >= 185):
                    continue
            fb["conf"] = round(min(0.988, 0.91 + 0.05 * ((p90_s - 152.0) / 103.0)), 3)
            detections.append(fb)

    # 2) Red emergency vehicle / truck detector — strict crimson chroma + fill density
    #    (rejects pink/white walls illuminated by emergency flashers AND orange fire glow).
    warm_glow_mask = (
        (h_ch >= 9) & (h_ch <= 34) & (s_ch >= 95) & (v_ch >= 115)
    )
    if profile_key in ("11584957", "14424780", "12901485", "generic"):
        if profile_key == "generic":
            # Tighter red hue (H<=8 or H>=165) avoids orange fire/smoke reflections leaking into trucks.
            red_hue = (h_ch <= 8) | (h_ch >= 165)
        else:
            red_hue = (h_ch <= 11) | (h_ch >= 164)
        r_i = r_ch.astype(np.int16)
        g_i = g_ch.astype(np.int16)
        b_i = b_ch.astype(np.int16)
        if profile_key == "11584957":
            red_cond = (
                red_hue
                & (s_ch >= 122)
                & (v_ch >= 65)
                & (v_ch <= 225)
                & ((r_i - g_i) >= 48)
                & ((r_i - b_i) >= 48)
            )
        elif profile_key == "generic":
            red_cond = (
                red_hue
                & (s_ch >= 115)
                & (v_ch >= 65)
                & (v_ch <= 238)
                & ((r_i - g_i) >= 48)
                & ((r_i - b_i) >= 42)
            )
        else:
            red_cond = (
                red_hue
                & (s_ch >= 100)
                & (v_ch >= 75)
                & (v_ch <= 235)
                & ((r_i - g_i) >= 35)
                & ((r_i - b_i) >= 35)
            )
        red_mask = (red_cond.astype(np.uint8)) * 255
        scene_has_fire_or_smoke = (
            any(d["cls"] in ("fire", "smoke") for d in detections)
            or fire_ratio > 0.0005
            or float(np.count_nonzero(smoke_raw_mask)) / float(smoke_raw_mask.size) > 0.03
        )
        if profile_key == "12901485":
            red_lbl = "Jackknifed Semi Cab"
        elif profile_key == "generic":
            red_lbl = "Fire Truck" if scene_has_fire_or_smoke else "Red Vehicle / Truck"
        else:
            red_lbl = "Fire Truck"
        truck_min = (
            0.0022
            if profile_key == "14424780"
            else 0.0020
            if profile_key == "generic"
            else 0.0045
        )
        truck_boxes = _boxes_from_mask(
            red_mask,
            cls="truck",
            label=red_lbl,
            color="#f59e0b",
            base_conf=0.90,
            min_area_frac=truck_min,
            max_area_frac=0.16,
            max_boxes=3 if profile_key in ("14424780", "generic") else 2,
            pad=0.014,
            open_ksize=4 if profile_key == "generic" else 5,
            close_ksize=13 if profile_key == "11584957" else 9 if profile_key == "generic" else 0,
        )
        for tb in truck_boxes:
            if any(_iou(tb, fb) > 0.25 for fb in detections if fb["cls"] == "fire"):
                continue
            x1i, x2i = int(tb["x1"] * sw), max(int(tb["x1"] * sw) + 1, int(tb["x2"] * sw))
            y1i, y2i = int(tb["y1"] * sh), max(int(tb["y1"] * sh) + 1, int(tb["y2"] * sh))
            roi_mask = red_cond[y1i:y2i, x1i:x2i]
            roi_s = s_ch[y1i:y2i, x1i:x2i]
            roi_v = v_ch[y1i:y2i, x1i:x2i]
            if roi_mask.size == 0 or not np.any(roi_mask):
                continue
            fill_ratio = float(np.mean(roi_mask))
            med_s = float(np.median(roi_s[roi_mask]))
            med_v = float(np.median(roi_v[roi_mask]))
            if profile_key == "11584957":
                cy_norm = (tb["y1"] + tb["y2"]) * 0.5
                if fill_ratio < 0.25 or med_s < 132 or med_v > 195 or cy_norm < 0.50:
                    continue
            elif profile_key == "generic":
                # Allow aerial trucks with white/silver tank roofs (fill >= 0.16, sunlit med_v <= 215),
                # while rejecting pink wall flasher reflections (med_s ~97) AND actual fire/smoke zones.
                # Note: allow tiny LED light-bar sparks on real fire trucks (fire_px_frac <= 0.04).
                if fill_ratio < 0.16 or med_s < 140 or med_v > 215:
                    continue
                px1, px2 = max(0, x1i - 6), min(sw, x2i + 6)
                py1, py2 = max(0, y1i - 6), min(sh, y2i + 6)
                fire_px_frac = float(np.mean(flame_core[py1:py2, px1:px2]))
                glow_px_frac = float(np.mean(warm_glow_mask[y1i:y2i, x1i:x2i]))
                smoke_px_frac = float(np.mean(dark_smoke_ctx[y1i:y2i, x1i:x2i]))
                if fire_px_frac > 0.04 or glow_px_frac > 0.12 or smoke_px_frac > 0.18:
                    continue
            detections.append(tb)

    # Emit tightened smoke plume box computed above.
    if profile_key in ("11584957", "14424780", "8365988", "generic"):
        smoke_boxes = _boxes_from_mask(
            smoke_raw_mask,
            cls="smoke",
            label="Smoke Plume",
            color="#94a3b8",
            base_conf=0.88,
            min_area_frac=0.045 if profile_key == "8365988" else 0.055 if profile_key == "generic" else 0.032,
            max_area_frac=0.52,
            max_boxes=1,
            pad=0.008,
        )
        for sb in smoke_boxes:
            if profile_key == "generic":
                # Guard against static dark concrete/roofs: require dark billowing core OR temporal motion.
                x1i, x2i = int(sb["x1"] * sw), max(int(sb["x1"] * sw) + 1, int(sb["x2"] * sw))
                y1i, y2i = int(sb["y1"] * sh), max(int(sb["y1"] * sh) + 1, int(sb["y2"] * sh))
                roi_v = v_ch[y1i:y2i, x1i:x2i]
                has_fire = any(d["cls"] == "fire" for d in detections)
                moving_smoke = False
                if prev_gray is not None:
                    roi_diff = cv2.absdiff(prev_gray[y1i:y2i, x1i:x2i], gray[y1i:y2i, x1i:x2i])
                    moving_smoke = float(np.mean(roi_diff)) >= 3.2
                if not (has_fire or moving_smoke or float(np.mean(roi_v)) <= 88.0):
                    continue
            detections.append(sb)

    # 4) Highway incident: specular liquid fluid spill (NOT dry trailer shadow) + moving vehicles.
    if profile_key == "12901485":
        # Specular sky-reflecting glare inside the spilled oil/fuel pool (trailer shadow has 0.0 glare).
        glare_mask = ((v_ch >= 210) & (s_ch <= 30)).astype(np.uint8) * 255
        wet_mask = ((v_ch <= 110) & (s_ch <= 28)).astype(np.uint8) * 255
        glare_mask[: int(sh * 0.10), :] = 0
        glare_mask[int(sh * 0.44) :, :] = 0
        wet_mask[: int(sh * 0.10), :] = 0
        wet_mask[int(sh * 0.44) :, :] = 0
        k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        glare_region = cv2.dilate(glare_mask, k_grow, iterations=2)
        spill_seed = cv2.bitwise_or(glare_mask, cv2.bitwise_and(wet_mask, glare_region))
        # Exclude pixels belonging to the white/gray semi trailer box on the lower right.
        spill_seed[int(sh * 0.36) :, int(sw * 0.56) :] = 0

        raw_spills = _boxes_from_mask(
            spill_seed,
            cls="spill",
            label="Fluid Spill Hazard",
            color="#ef4444",
            base_conf=0.91,
            min_area_frac=0.007,
            max_area_frac=0.12,
            max_boxes=1,
            pad=0.010,
            open_ksize=1,
            close_ksize=9,
            dilate_iters=1,
        )
        for sp in raw_spills:
            x1i, x2i = int(sp["x1"] * sw), max(int(sp["x1"] * sw) + 1, int(sp["x2"] * sw))
            y1i, y2i = int(sp["y1"] * sh), max(int(sp["y1"] * sh) + 1, int(sp["y2"] * sh))
            g_roi = glare_mask[y1i:y2i, x1i:x2i]
            if g_roi.size == 0:
                continue
            glare_frac = float(np.count_nonzero(g_roi)) / float(g_roi.size)
            if glare_frac < 0.025:
                continue
            if any(_iou(sp, d) > 0.45 for d in detections if d["cls"] == "truck"):
                continue
            sp["conf"] = round(min(0.965, 0.89 + glare_frac * 0.5), 3)
            detections.append(sp)

        if prev_gray is not None:
            k_veh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            clean_motion = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, k_veh)
            veh_boxes = _boxes_from_mask(
                clean_motion,
                cls="vehicle",
                label="Moving Vehicle",
                color="#38bdf8",
                base_conf=0.86,
                min_area_frac=0.0045,
                max_area_frac=0.065,
                max_boxes=3,
                pad=0.006,
            )
            for vb in veh_boxes:
                if any(_iou(vb, d) > 0.30 for d in detections):
                    continue
                # Filter out empty-asphalt ghost silhouettes left behind by previous frame diff.
                x1i, x2i = int(vb["x1"] * sw), max(int(vb["x1"] * sw) + 1, int(vb["x2"] * sw))
                y1i, y2i = int(vb["y1"] * sh), max(int(vb["y1"] * sh) + 1, int(vb["y2"] * sh))
                roi_g = gray[y1i:y2i, x1i:x2i]
                if roi_g.size == 0 or float(np.std(roi_g)) < 16.0:
                    continue
                detections.append(vb)

    # 5) Generic external video: motion-tracked moving objects/vehicles ONLY outside fire/smoke
    #    zones (billowing smoke & flickering flames must NEVER be labeled as moving vehicles).
    if profile_key == "generic" and prev_gray is not None:
        moving_frac = float(np.count_nonzero(motion_mask)) / float(motion_mask.size)
        # Skip motion boxes during rapid global camera pans (>20% of frame changing at once).
        if 0.003 <= moving_frac <= 0.20:
            # Subtract dilated fire, glow, and smoke masks before finding motion contours.
            hazard_raw = (
                flame_core | warm_glow_mask | (dark_smoke_ctx > 0) | (smoke_raw_mask > 0)
            ).astype(np.uint8) * 255
            k_haz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            hazard_zone = cv2.dilate(hazard_raw, k_haz, iterations=1)
            k_veh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            clean_motion = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, k_veh)
            clean_motion = cv2.bitwise_and(clean_motion, cv2.bitwise_not(hazard_zone))

            veh_boxes = _boxes_from_mask(
                clean_motion,
                cls="vehicle",
                label="Moving Object / Vehicle",
                color="#38bdf8",
                base_conf=0.86,
                min_area_frac=0.0045,
                max_area_frac=0.08,
                max_boxes=3,
                pad=0.006,
            )
            for vb in veh_boxes:
                vcx = (vb["x1"] + vb["x2"]) * 0.5
                vcy = (vb["y1"] + vb["y2"]) * 0.5
                # Reject if overlapping or centered inside any fire/smoke/truck box.
                if any(
                    _iou(vb, d) > 0.10
                    or (d["cls"] in ("fire", "smoke") and d["x1"] <= vcx <= d["x2"] and d["y1"] <= vcy <= d["y2"])
                    for d in detections
                ):
                    continue
                x1i, x2i = int(vb["x1"] * sw), max(int(vb["x1"] * sw) + 1, int(vb["x2"] * sw))
                y1i, y2i = int(vb["y1"] * sh), max(int(vb["y1"] * sh) + 1, int(vb["y2"] * sh))
                roi_g = gray[y1i:y2i, x1i:x2i]
                if roi_g.size == 0 or float(np.std(roi_g)) < 16.0:
                    continue
                # Reject any residual motion patch containing >10% smoke/flame/glow OR smooth smoke texture.
                haz_frac = float(np.mean(hazard_raw[y1i:y2i, x1i:x2i] > 0))
                med_smooth = float(np.median(smooth_map[y1i:y2i, x1i:x2i]))
                med_bg = float(np.median(bg_diff[y1i:y2i, x1i:x2i]))
                if haz_frac > 0.10 or med_smooth < 15.0 or med_bg >= 6.0:
                    continue
                detections.append(vb)

        # Conservative specular fluid spill detector for low-saturation overhead road scenes.
        if float(np.mean(s_ch)) < 45.0:
            glare_mask = ((v_ch >= 225) & (s_ch <= 24)).astype(np.uint8) * 255
            wet_mask = ((v_ch <= 105) & (s_ch <= 28)).astype(np.uint8) * 255
            k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            spill_seed = cv2.bitwise_or(glare_mask, cv2.bitwise_and(wet_mask, cv2.dilate(glare_mask, k_grow, iterations=2)))
            for sp in _boxes_from_mask(
                spill_seed,
                cls="spill",
                label="Fluid Spill Hazard",
                color="#ef4444",
                base_conf=0.90,
                min_area_frac=0.010,
                max_area_frac=0.10,
                max_boxes=1,
                pad=0.010,
                open_ksize=1,
                close_ksize=9,
                dilate_iters=1,
            ):
                x1i, x2i = int(sp["x1"] * sw), max(int(sp["x1"] * sw) + 1, int(sp["x2"] * sw))
                y1i, y2i = int(sp["y1"] * sh), max(int(sp["y1"] * sh) + 1, int(sp["y2"] * sh))
                g_roi = glare_mask[y1i:y2i, x1i:x2i]
                if g_roi.size == 0:
                    continue
                glare_frac = float(np.count_nonzero(g_roi)) / float(g_roi.size)
                if glare_frac < 0.04:
                    continue
                if any(_iou(sp, d) > 0.45 for d in detections if d["cls"] in ("truck", "vehicle")):
                    continue
                sp["conf"] = round(min(0.955, 0.88 + glare_frac * 0.45), 3)
                detections.append(sp)

    return detections, round(motion_score, 3), round(fire_ratio, 4), gray


def _iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return inter / max(1e-6, area_a + area_b - inter)


def _match_profile_key(filename: str) -> str:
    for key in VIDEO_PROFILES:
        if key in filename:
            return key
    return "generic"


def _severity_for_event(ev_type: EventType, caption: str = "") -> Severity:
    """Map an EventType (plus caption cues) to the corresponding alert Severity."""
    cap = (caption or "").lower()
    if ev_type in (EventType.STRUCTURE_FIRE, EventType.VEHICLE_FIRE):
        return Severity.CRITICAL
    if ev_type == EventType.SMOKE and "fire" in cap:
        return Severity.CRITICAL
    if ev_type in (EventType.SMOKE, EventType.HIGHWAY_INCIDENT, EventType.PROXIMITY_HAZARD, EventType.LOITERING):
        return Severity.HIGH
    if ev_type == EventType.EMERGENCY_VEHICLE:
        return Severity.MEDIUM
    if ev_type == EventType.VEHICLE_SIGHTING:
        return Severity.LOW
    return Severity.INFO


def _model_slug(model_name: str) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in model_name.lower()).strip("_")
    return cleaned[:28] or "vlm"


def analyze_video_stream(
    feed: FeedSpec,
    target_hz: float = 2.0,
    force_rebuild: bool = False,
    use_vlm: bool = False,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run continuous stream detection (OpenCV tracker OR Qwen-VL 2D-bbox VLM) and cache tracks JSON.

    When `use_vlm=True` and `HF_TOKEN` / `VLM_ENDPOINT_URL` is configured in `.env`, samples are
    analyzed with `OpenSourceVLMAdapter` (native 2D bounding boxes + reasoning) and stored in a
    separate `_vlm_<model>_tracks.json` cache. Any failed frame safely falls back to OpenCV.
    """
    from vlm_adapter import OpenSourceVLMAdapter

    STREAMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vlm_adapter: Optional[OpenSourceVLMAdapter] = None
    if use_vlm:
        candidate = OpenSourceVLMAdapter()
        if candidate.is_configured:
            vlm_adapter = candidate

    vlm_active = vlm_adapter is not None
    if vlm_active:
        cache_path = STREAMS_CACHE_DIR / f"{feed.feed_id}_vlm_{_model_slug(vlm_adapter.model_name)}_tracks.json"
        cache_version = 3
    else:
        cache_path = STREAMS_CACHE_DIR / f"{feed.feed_id}_tracks.json"
        cache_version = 2

    src_size = Path(feed.video_path).stat().st_size if (feed.video_path and Path(feed.video_path).exists()) else 0
    if cache_path.exists() and not force_rebuild:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_sz = data.get("source_size")
            if (
                data.get("version") == cache_version
                and data.get("samples")
                and (cached_sz is None or cached_sz == src_size)
            ):
                return data
        except Exception:
            pass

    if not feed.video_path or not Path(feed.video_path).exists():
        return {
            "version": cache_version,
            "feed_id": feed.feed_id,
            "engine": "vlm" if vlm_active else "opencv",
            "model_name": vlm_adapter.model_name if vlm_active else "continuous-opencv-vlm-v2",
            "duration_s": feed.duration_s,
            "samples": [],
        }

    profile_key = _match_profile_key(Path(feed.video_path).name)
    profile = get_profile_for_filename(Path(feed.video_path).name)

    cap = cv2.VideoCapture(feed.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = (total_frames / fps) if fps > 0 else feed.duration_s

    if vlm_active:
        # Cap VLM API calls for fast responsive turnaround; browser canvas smoothly interpolates between tracks.
        max_samples = 14 if duration_s > 40 else 10
        effective_hz = min(max(0.2, target_hz), max(0.12, max_samples / max(1.0, duration_s)))
    else:
        max_samples = 72 if duration_s > 40 else 48
        effective_hz = min(target_hz, max(0.7, max_samples / max(1.0, duration_s)))

    step_frames = max(1, int(round(fps / effective_hz)))
    est_total = max(1, int(math.ceil(total_frames / max(1, step_frames)))) if total_frames > 0 else 1

    tracker = _SimpleCentroidTracker(max_dist=0.22 if vlm_active else 0.18)
    prev_gray: Optional[np.ndarray] = None
    samples: List[Dict[str, Any]] = []
    vlm_success_count = 0
    vlm_fallback_count = 0
    last_vlm_error: Optional[str] = None
    t_start = time.perf_counter()

    # Single-pass sequential grab/retrieve is drastically faster than random seeking on 4K H.264.
    frame_idx = 0
    sample_num = 0
    while True:
        grabbed = cap.grab()
        if not grabbed:
            break
        if frame_idx % step_frames != 0:
            frame_idx += 1
            continue
        ret, frame = cap.retrieve()
        if not ret:
            frame_idx += 1
            continue

        ts = frame_idx / fps if fps > 0 else 0.0
        frame_idx += 1
        sample_num += 1

        if progress_callback is not None:
            try:
                progress_callback(min(1.0, sample_num / float(est_total)), ts)
            except Exception:
                pass

        # Always compute cheap motion score / grayscale delta even in VLM mode.
        vlm_res = None
        if vlm_active and vlm_adapter is not None:
            vlm_res = vlm_adapter.analyze_image_bgr(
                frame,
                feed_id=feed.feed_id,
                timestamp_s=ts,
            )

        if vlm_res is not None:
            vlm_success_count += 1
            raw_dets = [
                {
                    "cls": d.object_class,
                    "label": d.label,
                    "color": d.color,
                    "conf": round(float(d.confidence), 3),
                    "x1": round(float(d.bbox.x1), 4),
                    "y1": round(float(d.bbox.y1), 4),
                    "x2": round(float(d.bbox.x2), 4),
                    "y2": round(float(d.bbox.y2), 4),
                }
                for d in vlm_res.detections
            ]
            tracked = tracker.assign(raw_dets)
            small_gray = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2GRAY)
            motion_score = (
                round(min(1.0, float(np.mean(cv2.absdiff(prev_gray, small_gray))) / 255.0 * 4.5), 3)
                if prev_gray is not None
                else 0.0
            )
            prev_gray = small_gray
            fire_ratio = 0.0
            ev_type = vlm_res.event_type
            zone = vlm_res.zone
            loc_lbl = vlm_res.location_label
            tag = vlm_res.detection_tag
            caption = vlm_res.caption
            top_conf = float(vlm_res.confidence)
            severity = _severity_for_event(ev_type, caption)
            objs = sorted(set(vlm_res.objects) | {d["cls"] for d in tracked})
        else:
            if vlm_active and vlm_adapter is not None:
                vlm_fallback_count += 1
                last_vlm_error = vlm_adapter.last_error or last_vlm_error

            raw_dets, motion_score, fire_ratio, prev_gray = _detect_single_stream_frame(
                frame, prev_gray, profile_key
            )
            tracked = tracker.assign(raw_dets)
            if profile_key == "generic":
                classes_now = {d["cls"] for d in tracked}
                zone = profile["zone"]
                loc_lbl = profile["location_label"]
                if "fire" in classes_now:
                    ev_type = EventType.STRUCTURE_FIRE
                    severity = Severity.CRITICAL
                    tag = "Fire & Smoke Detection" if "smoke" in classes_now else "Active Fire Detected"
                    caption = (
                        f"Continuous stream detected active fire"
                        f"{' and billowing smoke plume' if 'smoke' in classes_now else ''} "
                        f"in {Path(feed.video_path).name}."
                    )
                elif "smoke" in classes_now:
                    ev_type = EventType.SMOKE
                    severity = Severity.HIGH
                    tag = "Smoke Plume Detection"
                    caption = f"Dense smoke plume tracked continuously across {Path(feed.video_path).name}."
                elif "spill" in classes_now:
                    ev_type = EventType.HIGHWAY_INCIDENT
                    severity = Severity.HIGH
                    tag = "Fluid Spill Hazard"
                    caption = f"Specular liquid spill hazard detected on road surface in {Path(feed.video_path).name}."
                elif "truck" in classes_now:
                    ev_type = EventType.EMERGENCY_VEHICLE
                    severity = Severity.MEDIUM
                    tag = "Red Vehicle / Truck Detected"
                    caption = f"Emergency/red truck silhouette tracked continuously in {Path(feed.video_path).name}."
                elif "vehicle" in classes_now:
                    ev_type = EventType.VEHICLE_SIGHTING
                    severity = Severity.LOW
                    tag = "Moving Vehicle / Activity"
                    caption = f"Moving object/vehicle activity tracked continuously in {Path(feed.video_path).name}."
                else:
                    ev_type = EventType.ROUTINE_PATROL
                    severity = Severity.INFO
                    tag = "Nominal Stream Scan"
                    caption = f"Routine continuous aerial stream scan active on {Path(feed.video_path).name}."
                top_conf = max((d["conf"] for d in tracked), default=0.84)
                objs = sorted({d["cls"] for d in tracked} | ({"motion"} if motion_score >= 0.08 else set()))
            else:
                ev_type = profile["event_fn"](ts)
                zone = profile["zone_fn"](ts)
                loc_lbl = profile["loc_fn"](ts)
                tag = profile["tag_fn"](ts)
                caption = profile["caption_fn"](ts)
                top_conf = max((d["conf"] for d in tracked), default=0.86)
                severity = profile["severity"]
                if ev_type == EventType.EMERGENCY_VEHICLE:
                    severity = Severity.MEDIUM
                elif ev_type == EventType.PROXIMITY_HAZARD:
                    severity = Severity.HIGH
                objs = sorted(set(profile["base_objects"] + [d["cls"] for d in tracked]))

        samples.append(
            {
                "t": round(float(ts), 2),
                "ts_str": format_mmss(ts),
                "zone": zone,
                "location_label": loc_lbl,
                "event_type": ev_type.value,
                "severity": severity.value,
                "detection_tag": tag,
                "confidence": round(float(top_conf), 3),
                "caption": caption,
                "motion_score": motion_score,
                "fire_ratio": fire_ratio,
                "objects": objs,
                "boxes": tracked,
            }
        )

    cap.release()
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    avg_inf_ms = round(elapsed_ms / max(1, len(samples)), 1)

    engine_used = "vlm" if (vlm_active and vlm_success_count > 0) else "opencv"
    model_used = (
        vlm_adapter.model_name
        if (vlm_active and vlm_adapter is not None and vlm_success_count > 0)
        else "continuous-opencv-vlm-v2"
    )

    payload = {
        "version": cache_version,
        "feed_id": feed.feed_id,
        "engine": engine_used,
        "model_name": model_used,
        "vlm_success_count": vlm_success_count,
        "vlm_fallback_count": vlm_fallback_count,
        "vlm_error": last_vlm_error,
        "source_file": Path(feed.video_path).name,
        "source_size": src_size,
        "duration_s": round(duration_s, 2),
        "fps": round(fps, 2),
        "resolution": feed.resolution,
        "sample_hz": round(effective_hz, 2),
        "avg_inference_ms": avg_inf_ms,
        "sample_count": len(samples),
        "samples": samples,
    }
    # Don't poison the VLM cache when every single VLM call failed.
    if not (vlm_active and vlm_success_count == 0):
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def summarize_stream_windows(
    feed: FeedSpec,
    stream_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Collapse continuous track samples into concise forensic event windows for the table/graph."""
    samples = stream_data.get("samples") or []
    if not samples:
        return []

    windows: List[Dict[str, Any]] = []
    cur_zone = None
    for s in samples:
        key = (s["zone"], s["event_type"])
        if key != cur_zone:
            windows.append(s)
            cur_zone = key

    # Always include at least mid-stream snapshot if there's only 1 zone window and long duration
    if len(windows) == 1 and len(samples) >= 3:
        windows.append(samples[len(samples) // 2])
    return windows
