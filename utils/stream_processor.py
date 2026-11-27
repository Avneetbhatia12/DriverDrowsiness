"""Bridge between browser WebRTC frames and the detection pipeline.

``streamlit-webrtc`` calls :meth:`StreamProcessor.process_frame` from its own worker
thread for every video frame sent by the visitor's browser. That thread never touches
Streamlit; it only updates state guarded by a lock. The dashboard (Streamlit
thread) reads a consistent copy via :meth:`StreamProcessor.snapshot`.
"""
from __future__ import annotations

import threading
import time
import weakref
from dataclasses import dataclass

import av
import cv2
import numpy as np

from detection.analyzer import DrowsinessAnalyzer, FrameReport
from detection.drowsiness_logic import HIGH, LOW, RISK_ORDER
from utils.alerts import EventLog

MAX_PROCESS_WIDTH = 640       # frames are downscaled to this width before analysis
NEW_STREAM_GAP_S = 3.0        # a gap longer than this means a new camera session
STALL_TIMEOUT_S = 3.0         # no frames for this long while "playing" = stalled


@dataclass
class Snapshot:
    report: FrameReport | None
    fps: float
    frames: int
    last_frame_age: float        # seconds since the last processed frame (inf = never)
    stream_started: float | None  # monotonic time of the current stream's first frame
    alarm_count: int
    peak_risk: str
    error: str | None
    resolution: tuple[int, int] | None
    stream_open: bool             # frames have arrived for the current stream
    process_ms: float             # average analysis time per frame

    @property
    def live(self) -> bool:
        return self.report is not None and self.last_frame_age < STALL_TIMEOUT_S


def _close_analyzer(analyzer: DrowsinessAnalyzer) -> None:
    try:
        analyzer.close()
    except Exception:
        pass


class StreamProcessor:
    """One per browser session; owns the (reused) MediaPipe detector."""

    def __init__(self, settings):
        self.settings = settings              # swapped atomically by the UI thread
        self.events = EventLog()
        self._process_lock = threading.Lock()  # serialises analyzer use
        self._lock = threading.Lock()          # guards the shared state below
        self._analyzer = DrowsinessAnalyzer(settings)   # raises on model/init failure
        weakref.finalize(self, _close_analyzer, self._analyzer)
        self._report: FrameReport | None = None
        self._fps = 0.0
        self._frames = 0
        self._last_frame_t: float | None = None
        self._stream_started: float | None = None
        self._alarm_count = 0
        self._peak_risk = LOW
        self._prev_risk = LOW
        self._error: str | None = None
        self._last_error_log = 0.0
        self._resolution: tuple[int, int] | None = None
        self._recalibrate = False
        self._stream_open = False
        self._process_ms = 0.0

    # ------------------------------------------------------- UI-thread calls
    def update_settings(self, settings) -> None:
        self.settings = settings

    def request_recalibration(self) -> None:
        with self._lock:
            self._recalibrate = True

    def snapshot(self) -> Snapshot:
        with self._lock:
            now = time.monotonic()
            age = (now - self._last_frame_t) if self._last_frame_t is not None else float("inf")
            return Snapshot(report=self._report, fps=self._fps, frames=self._frames,
                            last_frame_age=age, stream_started=self._stream_started,
                            alarm_count=self._alarm_count, peak_risk=self._peak_risk,
                            error=self._error, resolution=self._resolution,
                            stream_open=self._stream_open, process_ms=self._process_ms)

    def mark_stream_ended(self, reason: str) -> None:
        """Called by the dashboard when the browser stream stopped or stalled."""
        with self._lock:
            if not self._stream_open:
                return
            self._stream_open = False
            self._fps = 0.0
            risk = self._report.assessment.risk if self._report else LOW
        self.events.add("Camera", reason, risk)

    # --------------------------------------------------- WebRTC worker thread
    def process_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        # The analyzer is stateful: never let two worker threads use it at once
        # (can briefly happen while the browser restarts a stream).
        with self._process_lock:
            return self._process_frame(frame)

    def _process_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        if w > MAX_PROCESS_WIDTH:
            scale = MAX_PROCESS_WIDTH / w
            img = cv2.resize(img, (MAX_PROCESS_WIDTH, int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        settings = self.settings
        now = time.monotonic()

        with self._lock:
            new_stream = self._last_frame_t is None or now - self._last_frame_t > NEW_STREAM_GAP_S
            recalibrate, self._recalibrate = self._recalibrate, False
            dt = (now - self._last_frame_t) if self._last_frame_t is not None else 0.0
            fps = 0.0 if new_stream else self._fps
            if dt > 0 and not new_stream:
                fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt

        if new_stream:
            self._analyzer.reset()
            self.events.add("Camera", f"Browser stream started ({w}x{h})", LOW)
        elif recalibrate:
            self._analyzer.request_calibration()
            self.events.add("Calibration", "Recalibration requested", LOW)

        t_start = time.perf_counter()
        try:
            annotated_rgb, report = self._analyzer.process(img, settings, fps, now)
        except Exception as exc:  # keep streaming even if one frame fails
            self._on_error(now, f"Frame processing error: {exc}")
            return frame
        out = av.VideoFrame.from_ndarray(np.ascontiguousarray(annotated_rgb), format="rgb24")
        elapsed_ms = (time.perf_counter() - t_start) * 1000

        risk = report.assessment.risk
        for event, status in report.events:
            self.events.add(event, status, risk)
        alarm_started = risk == HIGH and self._prev_risk != HIGH and settings.sound_enabled
        if alarm_started:
            self.events.add("Audio alarm", "Alarm triggered in browser", risk)

        with self._lock:
            if new_stream:
                self._stream_started = now
                self._frames = 0
                self._alarm_count = 0
                self._peak_risk = LOW
                self._error = None
            self._stream_open = True
            self._report = report
            self._fps = fps
            self._frames += 1
            self._last_frame_t = now
            self._resolution = (w, h)
            self._prev_risk = risk
            self._process_ms = (elapsed_ms if new_stream or self._process_ms == 0
                                else 0.9 * self._process_ms + 0.1 * elapsed_ms)
            if alarm_started:
                self._alarm_count += 1
            if RISK_ORDER[risk] > RISK_ORDER[self._peak_risk]:
                self._peak_risk = risk
        return out

    def _on_error(self, now: float, message: str) -> None:
        with self._lock:
            self._error = message
            self._last_frame_t = now      # stream is alive, just this frame failed
            log = now - self._last_error_log > 5.0   # rate-limit the event log
            if log:
                self._last_error_log = now
        if log:
            self.events.add("System error", message, LOW)
