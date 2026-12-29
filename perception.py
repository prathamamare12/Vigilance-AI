"""Lightweight deterministic perception gate executed prior to VLM calls."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from schemas import PerceptionDecision, SamplingMode, TelemetryFrame


def estimate_fire_color_ratio(frame_bgr: np.ndarray) -> float:
    """Estimate ratio of bright red/orange flame pixels in a BGR image."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_orange = np.array([0, 120, 160], dtype=np.uint8)
    upper_orange = np.array([28, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower_orange, upper_orange)
    lower_red = np.array([165, 110, 150], dtype=np.uint8)
    upper_red = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_red, upper_red)
    mask = cv2.bitwise_or(mask1, mask2)
    return float(np.count_nonzero(mask)) / float(mask.size)


def compute_frame_diff(
    prev_image_path: Optional[str],
    curr_image_path: Optional[str],
) -> tuple[float, float]:
    """Compute normalized frame difference and fire color ratio between two frames."""
    if not curr_image_path or not Path(curr_image_path).exists():
        return 0.0, 0.0

    curr = cv2.imread(curr_image_path)
    if curr is None:
        return 0.0, 0.0
    curr_small = cv2.resize(curr, (320, 180))
    fire_ratio = estimate_fire_color_ratio(curr_small)

    if not prev_image_path or not Path(prev_image_path).exists():
        return 1.0, fire_ratio

    prev = cv2.imread(prev_image_path)
    if prev is None:
        return 1.0, fire_ratio
    prev_small = cv2.resize(prev, (320, 180))

    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, curr_gray)
    # Normalize mean absolute diff (0..255 -> 0..1)
    norm_diff = float(np.mean(diff)) / 255.0
    return min(1.0, max(0.0, norm_diff * 3.0)), fire_ratio


class PerceptionGate:
    """Gates expensive VLM extraction using adaptive motion/thermal or fixed intervals."""

    def __init__(
        self,
        motion_threshold: float = 0.14,
        fire_ratio_threshold: float = 0.008,
        min_adaptive_interval_s: float = 3.0,
        max_adaptive_interval_s: float = 15.0,
    ) -> None:
        self.motion_threshold = motion_threshold
        self.fire_ratio_threshold = fire_ratio_threshold
        self.min_adaptive_interval_s = min_adaptive_interval_s
        self.max_adaptive_interval_s = max_adaptive_interval_s

    def evaluate(
        self,
        telemetry: TelemetryFrame,
        sampling_mode: SamplingMode = SamplingMode.ADAPTIVE,
        last_vlm_timestamp_s: Optional[float] = None,
        fixed_interval_s: float = 10.0,
        prev_image_path: Optional[str] = None,
    ) -> PerceptionDecision:
        """Decide whether to invoke the VLM or skip to lightweight persistence."""
        elapsed = (
            float("inf")
            if last_vlm_timestamp_s is None
            else max(0.0, telemetry.timestamp_s - last_vlm_timestamp_s)
        )

        # Prefer explicit numeric hints from telemetry (useful for unit tests & edge detectors).
        if telemetry.frame_diff is not None or telemetry.motion_score is not None:
            frame_diff = float(telemetry.frame_diff if telemetry.frame_diff is not None else telemetry.motion_score or 0.0)
            motion_score = float(telemetry.motion_score if telemetry.motion_score is not None else frame_diff)
            fire_ratio = 0.0
        elif telemetry.image_path:
            frame_diff, fire_ratio = compute_frame_diff(prev_image_path, telemetry.image_path)
            motion_score = min(1.0, max(frame_diff, fire_ratio * 25.0))
        else:
            # First frame or metadata-only frame should invoke VLM unless explicitly static.
            frame_diff = 1.0 if last_vlm_timestamp_s is None else 0.25
            motion_score = frame_diff
            fire_ratio = 0.0

        if sampling_mode == SamplingMode.FIXED_INTERVAL:
            interval = max(5.0, min(30.0, float(fixed_interval_s)))
            should_call = elapsed >= interval or last_vlm_timestamp_s is None
            reason = (
                f"Fixed-interval gate passed ({elapsed:.1f}s >= {interval:.0f}s)"
                if should_call
                else f"Fixed-interval skip ({elapsed:.1f}s < {interval:.0f}s)"
            )
            return PerceptionDecision(
                should_call_vlm=should_call,
                motion_score=round(motion_score, 4),
                frame_diff=round(frame_diff, 4),
                fire_color_ratio=round(fire_ratio, 4),
                reason=reason,
                sampling_mode=sampling_mode,
                next_interval_s=interval,
            )

        # Adaptive mode: fast-path on flame signature, high motion, first frame, or heartbeat.
        if last_vlm_timestamp_s is None:
            return PerceptionDecision(
                should_call_vlm=True,
                motion_score=round(motion_score, 4),
                frame_diff=round(frame_diff, 4),
                fire_color_ratio=round(fire_ratio, 4),
                reason="Initial frame bootstrap triggers VLM analysis",
                sampling_mode=sampling_mode,
                next_interval_s=self.min_adaptive_interval_s,
            )

        if fire_ratio >= self.fire_ratio_threshold:
            return PerceptionDecision(
                should_call_vlm=True,
                motion_score=round(motion_score, 4),
                frame_diff=round(frame_diff, 4),
                fire_color_ratio=round(fire_ratio, 4),
                reason=f"Flame/thermal color spike ({fire_ratio:.3%}) triggers priority VLM",
                sampling_mode=sampling_mode,
                next_interval_s=self.min_adaptive_interval_s,
            )

        if motion_score >= self.motion_threshold and elapsed >= self.min_adaptive_interval_s:
            return PerceptionDecision(
                should_call_vlm=True,
                motion_score=round(motion_score, 4),
                frame_diff=round(frame_diff, 4),
                fire_color_ratio=round(fire_ratio, 4),
                reason=f"Motion threshold exceeded ({motion_score:.2f} >= {self.motion_threshold:.2f})",
                sampling_mode=sampling_mode,
                next_interval_s=self.min_adaptive_interval_s,
            )

        if elapsed >= self.max_adaptive_interval_s:
            return PerceptionDecision(
                should_call_vlm=True,
                motion_score=round(motion_score, 4),
                frame_diff=round(frame_diff, 4),
                fire_color_ratio=round(fire_ratio, 4),
                reason=f"Adaptive heartbeat elapsed ({elapsed:.1f}s >= {self.max_adaptive_interval_s:.0f}s)",
                sampling_mode=sampling_mode,
                next_interval_s=self.max_adaptive_interval_s,
            )

        return PerceptionDecision(
            should_call_vlm=False,
            motion_score=round(motion_score, 4),
            frame_diff=round(frame_diff, 4),
            fire_color_ratio=round(fire_ratio, 4),
            reason=f"Static/low-change frame skipped (motion={motion_score:.2f}, Δt={elapsed:.1f}s)",
            sampling_mode=sampling_mode,
            next_interval_s=self.max_adaptive_interval_s,
        )
