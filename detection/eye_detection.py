"""Eye closure detection using the Eye Aspect Ratio (EAR).

EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

The EAR drops towards zero when the eye closes. A closure only counts as a
drowsiness indicator when it lasts longer than a normal blink.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe Face Mesh indices, ordered p1..p6 (corner, top, top, corner, bottom, bottom)
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)   # subject's right eye
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)   # subject's left eye

# Full contours, used only for drawing
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158,
                     159, 160, 161, 246)
LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387,
                    386, 385, 384, 398)


def eye_aspect_ratio(points: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (points[i] for i in idx)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(vertical / (2.0 * horizontal))


@dataclass
class EyeState:
    ear: float = 0.0
    threshold: float = 0.21
    closed: bool = False
    closed_duration: float = 0.0     # current continuous closure (s)
    prolonged: bool = False          # closure > warning threshold
    critical: bool = False           # closure > critical threshold
    blink_count: int = 0
    longest_closure: float = 0.0


class EyeClosureDetector:
    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing      # EMA factor for EAR (0 = none)
        self._ear_smooth: float | None = None
        self._closed_since: float | None = None
        self._open_frames = 0
        self.blink_count = 0
        self.longest_closure = 0.0
        self.baseline: float | None = None

    def reset(self) -> None:
        self._ear_smooth = None
        self._closed_since = None
        self._open_frames = 0

    def threshold(self, settings) -> float:
        if settings.auto_calibrate and self.baseline:
            return float(np.clip(self.baseline * settings.ear_calibration_ratio,
                                 settings.ear_threshold_min, settings.ear_threshold_max))
        return settings.ear_threshold

    def measure(self, points: np.ndarray) -> float:
        ear = (eye_aspect_ratio(points, LEFT_EYE_EAR) +
               eye_aspect_ratio(points, RIGHT_EYE_EAR)) / 2.0
        if self._ear_smooth is None:
            self._ear_smooth = ear
        else:
            self._ear_smooth = self.smoothing * self._ear_smooth + (1 - self.smoothing) * ear
        return self._ear_smooth

    def update(self, points: np.ndarray, now: float, settings) -> EyeState:
        ear = self.measure(points)
        thr = self.threshold(settings)
        # Small hysteresis: eyes must re-open slightly above the threshold.
        if self._closed_since is None:
            closed = ear < thr
        else:
            closed = ear < thr * 1.05

        if closed:
            if self._closed_since is None:
                self._closed_since = now
            self._open_frames = 0
        else:
            self._open_frames += 1
            # Require 2 consecutive open frames to end a closure (debounce).
            if self._closed_since is not None and self._open_frames >= 2:
                duration = now - self._closed_since
                if duration < settings.eye_closed_warning_s:
                    self.blink_count += 1
                self._closed_since = None

        duration = (now - self._closed_since) if self._closed_since is not None else 0.0
        self.longest_closure = max(self.longest_closure, duration)
        return EyeState(
            ear=ear,
            threshold=thr,
            closed=self._closed_since is not None,
            closed_duration=duration,
            prolonged=duration >= settings.eye_closed_warning_s,
            critical=duration >= settings.eye_closed_critical_s,
            blink_count=self.blink_count,
            longest_closure=self.longest_closure,
        )
