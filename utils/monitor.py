"""Background monitoring engine.

A worker thread owns the webcam and the CV pipeline. The Streamlit script only
reads the latest annotated frame + detection report, so dashboard reruns
(toggles, sliders) never interrupt or reopen the camera.
"""
from __future__ import annotations

import atexit
import threading
import time
import weakref

import numpy as np

from detection.analyzer import DrowsinessAnalyzer, FrameReport
from detection.drowsiness_logic import HIGH, LOW, RISK_ORDER
from utils.alerts import EventLog, get_alarm
from utils.camera import CameraError, CameraStream

STOPPED, STARTING, RUNNING, ERROR = "STOPPED", "STARTING", "RUNNING", "ERROR"

_ENGINES: "weakref.WeakSet[MonitorEngine]" = weakref.WeakSet()


def _stop_all() -> None:
    for eng in list(_ENGINES):
        eng.stop(join=True)


atexit.register(_stop_all)


class MonitorEngine:
    HEARTBEAT_TIMEOUT_S = 15.0   # auto-stop if the browser session goes away
    MAX_READ_FAILURES = 15
    RECONNECT_ATTEMPTS = 3

    def __init__(self, settings):
        self.settings = settings
        self.events = EventLog()
        self.alarm = get_alarm()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._report: FrameReport | None = None
        self.frame_id = 0
        self.fps = 0.0
        self.status = STOPPED
        self.error: str | None = None
        self.camera_backend = ""
        self.started_at: float | None = None
        self.alarm_count = 0
        self.peak_risk = LOW
        self._heartbeat = time.monotonic()
        self._recalibrate = False
        _ENGINES.add(self)

    # ------------------------------------------------------------- control
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        # Only one engine may own the webcam (e.g. after a browser refresh).
        for eng in list(_ENGINES):
            if eng is not self:
                eng.stop(join=True)
        self._stop_evt.clear()
        self.error = None
        self.status = STARTING
        self._heartbeat = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="DriveGuardMonitor",
                                        daemon=True)
        self._thread.start()

    def stop(self, join: bool = True) -> None:
        self._stop_evt.set()
        t = self._thread
        if join and t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)
        self.alarm.stop()

    def heartbeat(self) -> None:
        self._heartbeat = time.monotonic()

    def update_settings(self, settings) -> None:
        self.settings = settings
        if not settings.sound_enabled:
            self.alarm.stop()

    def recalibrate(self) -> None:
        self._recalibrate = True

    def snapshot(self) -> tuple[np.ndarray | None, FrameReport | None, int]:
        with self._lock:
            return self._frame, self._report, self.frame_id

    # --------------------------------------------------------------- worker
    def _log(self, event: str, status: str, risk: str | None = None) -> None:
        risk = risk or (self._report.assessment.risk if self._report else LOW)
        self.events.add(event, status, risk)

    def _run(self) -> None:
        camera = CameraStream(self.settings.camera_index, self.settings.frame_width,
                              self.settings.frame_height)
        analyzer = None
        try:
            try:
                camera.open()
            except CameraError as exc:
                self._fail(str(exc))
                return
            self.camera_backend = camera.backend_name
            try:
                analyzer = DrowsinessAnalyzer(self.settings)
            except Exception as exc:
                self._fail(f"Failed to initialise face landmark model: {exc}")
                return

            self.status = RUNNING
            self.started_at = time.monotonic()
            self._log("System", f"Camera #{camera.index} started ({camera.backend_name})", LOW)
            failures = 0
            last_t = time.monotonic()

            while not self._stop_evt.is_set():
                if time.monotonic() - self._heartbeat > self.HEARTBEAT_TIMEOUT_S:
                    self._log("System", "Dashboard disconnected - camera released")
                    break
                frame = camera.read()
                if frame is None:
                    failures += 1
                    if failures >= self.MAX_READ_FAILURES:
                        if not self._reconnect(camera):
                            self._fail("Camera disconnected or stopped delivering frames. "
                                       "Reconnect it and press Start Camera.")
                            return
                        failures = 0
                    time.sleep(0.03)
                    continue
                failures = 0

                if self._recalibrate:
                    self._recalibrate = False
                    analyzer.request_calibration()
                    self._log("Calibration", "Recalibration requested")

                settings = self.settings
                now = time.monotonic()
                dt = now - last_t
                last_t = now
                if dt > 0:
                    inst = 1.0 / dt
                    self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                try:
                    annotated, report = analyzer.process(frame, settings, self.fps, now)
                except Exception as exc:  # never let one bad frame kill monitoring
                    self._log("System", f"Frame processing error: {exc}")
                    continue

                risk = report.assessment.risk
                for event, status in report.events:
                    self.events.add(event, status, risk)
                if RISK_ORDER[risk] > RISK_ORDER[self.peak_risk]:
                    self.peak_risk = risk

                if risk == HIGH and settings.sound_enabled:
                    if not self.alarm.playing:
                        self.alarm.start()
                        if self.alarm.playing:
                            self.alarm_count += 1
                            self.events.add("Audio alarm", "Alarm ON", risk)
                elif self.alarm.playing:
                    self.alarm.stop()
                    self.events.add("Audio alarm", "Alarm OFF - driver state safe"
                                    if risk != HIGH else "Alarm muted", risk)

                with self._lock:
                    self._frame = annotated
                    self._report = report
                    self.frame_id += 1
        except Exception as exc:
            self._fail(f"Unexpected monitoring error: {exc}")
        finally:
            self.alarm.stop()
            camera.release()
            if analyzer is not None:
                analyzer.close()
            if self.status != ERROR:
                self.status = STOPPED
                self._log("System", "Camera stopped and released", LOW)
            with self._lock:
                self._frame = None
            self.fps = 0.0

    def _reconnect(self, camera: CameraStream) -> bool:
        self._log("System", "Camera not responding - reconnecting")
        for _ in range(self.RECONNECT_ATTEMPTS):
            if self._stop_evt.is_set():
                return False
            try:
                camera.open()
                self._log("System", "Camera reconnected")
                return True
            except CameraError:
                self._stop_evt.wait(1.0)
        return False

    def _fail(self, message: str) -> None:
        self.error = message
        self.status = ERROR
        self.events.add("System error", message.split(". ")[0], LOW)
