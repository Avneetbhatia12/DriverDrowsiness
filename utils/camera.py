"""Webcam access with backend fallbacks, error messages and safe release."""
from __future__ import annotations

import platform
import time

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


def _backends() -> list[int]:
    system = platform.system()
    if system == "Windows":
        # DirectShow opens fastest on most laptops; MSMF as fallback.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    if system == "Darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


CAMERA_HELP = (
    "Make sure a webcam is connected, it is not being used by another application "
    "(Zoom, Teams, browser tabs...), and the operating system allows desktop apps to "
    "use the camera (Windows: Settings > Privacy & security > Camera; macOS: System "
    "Settings > Privacy & Security > Camera, enable your terminal/IDE)."
)


class CameraStream:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index = index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None
        self.backend_name = ""

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        self.release()
        last_err = None
        for backend in _backends():
            cap = None
            try:
                cap = cv2.VideoCapture(self.index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                # Some cameras need a few frames to warm up.
                deadline = time.monotonic() + 3.0
                ok = False
                while time.monotonic() < deadline:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        break
                    time.sleep(0.05)
                if ok:
                    self._cap = cap
                    self.backend_name = cap.getBackendName()
                    return
                cap.release()
            except Exception as exc:  # cv2 can raise on broken drivers
                last_err = exc
                if cap is not None:
                    cap.release()
        detail = f" ({last_err})" if last_err else ""
        raise CameraError(f"Unable to access camera #{self.index}{detail}. {CAMERA_HELP}")

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        try:
            ok, frame = self._cap.read()
        except cv2.error:
            return None
        if not ok or frame is None or frame.size == 0:
            return None
        if frame.shape[1] > self.width * 1.5:  # camera ignored the size request
            scale = self.width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.release()
