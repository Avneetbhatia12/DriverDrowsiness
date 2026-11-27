"""MediaPipe Face Landmarker wrapper (Tasks API, compatible with mediapipe >= 0.10).

The legacy ``mp.solutions.face_mesh`` API was removed from recent MediaPipe
releases, so this uses ``mediapipe.tasks.python.vision.FaceLandmarker`` with the
official pre-trained ``face_landmarker.task`` bundle (478 landmarks).
"""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from config import FACE_MODEL_PATH, FACE_MODEL_URL


@dataclass
class FaceObservation:
    """Landmarks of one face in pixel coordinates."""
    points: np.ndarray               # (478, 2) float32 pixel coords
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class FaceDetectionResult:
    primary: FaceObservation | None
    others: list[FaceObservation] = field(default_factory=list)

    @property
    def face_count(self) -> int:
        return (1 if self.primary is not None else 0) + len(self.others)


def ensure_face_model(path: Path = FACE_MODEL_PATH) -> Path:
    """Make sure the pre-trained landmark bundle exists (downloads once, ~3.7 MB)."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(FACE_MODEL_URL, tmp)
        tmp.replace(path)
    except Exception as exc:  # network errors etc.
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            "The MediaPipe face model is missing and could not be downloaded. "
            f"Download it manually from {FACE_MODEL_URL} and save it as {path}."
        ) from exc
    return path


class FaceLandmarkDetector:
    """Detects facial landmarks frame by frame in VIDEO running mode."""

    def __init__(self, max_faces: int = 2, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        # Imported lazily so the rest of the package imports quickly.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = ensure_face_model()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max(1, int(max_faces)),
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray) -> FaceDetectionResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        # VIDEO mode requires strictly increasing timestamps.
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts

        result = self._landmarker.detect_for_video(image, ts)
        faces: list[FaceObservation] = []
        for lm_list in result.face_landmarks or []:
            pts = np.array([(lm.x * w, lm.y * h) for lm in lm_list], dtype=np.float32)
            x1, y1 = np.floor(pts.min(axis=0)).astype(int)
            x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
            bbox = (max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2))
            faces.append(FaceObservation(points=pts, bbox=bbox))

        if not faces:
            return FaceDetectionResult(primary=None)
        # Primary face = largest (closest to the camera, i.e. the driver).
        faces.sort(key=lambda f: f.area, reverse=True)
        return FaceDetectionResult(primary=faces[0], others=faces[1:])

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass
