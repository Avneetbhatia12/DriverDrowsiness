"""Central configuration for DriveGuard.

All thresholds are rule-based (no trained classifier). Most of them can also be
adjusted live from the dashboard sidebar; the values here are the defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
FACE_MODEL_PATH = ASSETS_DIR / "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
ALARM_PATH = ASSETS_DIR / "alarm.wav"


@dataclass(frozen=True)
class Settings:
    # ---------------- Video ----------------
    # The webcam is captured in the visitor's browser (WebRTC); frames wider
    # than 640 px are downscaled before analysis (utils/stream_processor.py).
    mirror_view: bool = True

    # ---------------- Face landmarker ----------------
    max_faces: int = 2                 # >1 so we can warn about extra faces
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    low_light_enhancement: bool = True  # CLAHE when the frame is dark
    low_light_brightness: float = 85.0  # mean gray level that counts as "dark"

    # ---------------- Calibration ----------------
    auto_calibrate: bool = True
    calibration_seconds: float = 2.0    # neutral pose / open eyes baseline

    # ---------------- Eyes (EAR) ----------------
    ear_threshold: float = 0.21         # used when auto-calibration is off
    ear_calibration_ratio: float = 0.72  # threshold = baseline * ratio
    ear_threshold_min: float = 0.13
    ear_threshold_max: float = 0.30
    eye_closed_warning_s: float = 1.0   # > normal blink (0.1-0.4 s)
    eye_closed_critical_s: float = 2.0  # alone escalates risk to HIGH

    # ---------------- Mouth (MAR) ----------------
    mar_threshold: float = 0.55         # talking is ~0.1-0.4, yawns > 0.6
    yawn_min_duration_s: float = 1.2    # mouth must stay open this long
    yawn_display_hold_s: float = 3.0    # keep "DETECTED" visible after a yawn
    yawn_window_s: float = 120.0        # window for "frequent yawning"
    yawn_frequent_count: int = 3        # yawns in window => indicator

    # ---------------- Head pose (pitch) ----------------
    nod_pitch_threshold_deg: float = 15.0  # downward pitch vs. neutral
    nod_sustained_s: float = 1.2           # head held down this long
    nod_min_dip_s: float = 0.15            # a dip shorter than this is noise
    nod_repeat_count: int = 3              # dips within window => nodding
    nod_repeat_window_s: float = 8.0
    nod_display_hold_s: float = 2.0
    baseline_adapt_rate: float = 0.002     # slow drift correction of neutral pitch

    # ---------------- Risk / alarm ----------------
    high_risk_hold_s: float = 2.0
    moderate_risk_hold_s: float = 1.5
    sound_enabled: bool = True         # alarm plays in the visitor's browser
    show_landmarks: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def updated(self, **changes) -> "Settings":
        return replace(self, **changes)


DEFAULT_SETTINGS = Settings()
