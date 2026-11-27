"""Yawning detection using the Mouth Aspect Ratio (MAR).

MAR = mean inner-lip vertical opening / inner-lip width.

Talking produces short, small openings; a yawn is a wide opening sustained
for over a second. Each sustained opening is counted once as a yawn event.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Inner lip landmarks (MediaPipe Face Mesh)
MOUTH_LEFT, MOUTH_RIGHT = 78, 308
MOUTH_VERTICAL_PAIRS = ((81, 178), (13, 14), (311, 402))

OUTER_LIPS_CONTOUR = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
                      270, 269, 267, 0, 37, 39, 40, 185)
INNER_LIPS_CONTOUR = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
                      310, 311, 312, 13, 82, 81, 80, 191)


def mouth_aspect_ratio(points: np.ndarray) -> float:
    width = np.linalg.norm(points[MOUTH_LEFT] - points[MOUTH_RIGHT])
    if width < 1e-6:
        return 0.0
    vertical = sum(np.linalg.norm(points[a] - points[b]) for a, b in MOUTH_VERTICAL_PAIRS)
    return float(vertical / (len(MOUTH_VERTICAL_PAIRS) * width))


@dataclass
class YawnState:
    mar: float = 0.0
    mouth_open: bool = False        # above threshold right now
    open_duration: float = 0.0
    yawning: bool = False           # sustained yawn in progress
    detected: bool = False          # yawning or a yawn ended recently
    new_event: bool = False         # a yawn was counted on this frame
    yawn_count: int = 0
    recent_yawns: int = 0           # yawns inside the frequency window
    frequent: bool = False


class YawnDetector:
    def __init__(self, smoothing: float = 0.4):
        self.smoothing = smoothing
        self._mar_smooth: float | None = None
        self._open_since: float | None = None
        self._counted_current = False
        self._last_yawn_end: float | None = None
        self._closed_frames = 0
        self.yawn_count = 0
        self._yawn_times: deque[float] = deque()

    def reset(self) -> None:
        self._mar_smooth = None
        self._open_since = None
        self._counted_current = False
        self._closed_frames = 0

    def update(self, points: np.ndarray, now: float, settings) -> YawnState:
        mar = mouth_aspect_ratio(points)
        if self._mar_smooth is None:
            self._mar_smooth = mar
        else:
            self._mar_smooth = self.smoothing * self._mar_smooth + (1 - self.smoothing) * mar
        mar = self._mar_smooth

        thr = settings.mar_threshold
        # Hysteresis: start above thr, end below 80% of thr.
        is_open = mar > thr if self._open_since is None else mar > thr * 0.8
        new_event = False
        if is_open:
            self._closed_frames = 0
            if self._open_since is None:
                self._open_since = now
                self._counted_current = False
            if (not self._counted_current
                    and now - self._open_since >= settings.yawn_min_duration_s):
                self._counted_current = True
                self.yawn_count += 1
                self._yawn_times.append(now)
                new_event = True
        else:
            self._closed_frames += 1
            if self._open_since is not None and self._closed_frames >= 3:
                if self._counted_current:
                    self._last_yawn_end = now
                self._open_since = None
                self._counted_current = False

        while self._yawn_times and now - self._yawn_times[0] > settings.yawn_window_s:
            self._yawn_times.popleft()

        open_duration = (now - self._open_since) if self._open_since is not None else 0.0
        yawning = self._counted_current
        recently = (self._last_yawn_end is not None
                    and now - self._last_yawn_end <= settings.yawn_display_hold_s)
        recent = len(self._yawn_times)
        return YawnState(
            mar=mar,
            mouth_open=self._open_since is not None,
            open_duration=open_duration,
            yawning=yawning,
            detected=yawning or recently,
            new_event=new_event,
            yawn_count=self.yawn_count,
            recent_yawns=recent,
            frequent=recent >= settings.yawn_frequent_count,
        )
