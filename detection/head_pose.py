"""Head pose estimation (solvePnP) and head-nodding detection.

Six facial landmarks are matched to a generic 3D face model, ``cv2.solvePnP``
recovers the head rotation, and the pitch angle is compared against the
driver's calibrated neutral pitch. Nodding = head held down for a sustained
period, or several distinct downward dips within a short window.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# Landmark ids: nose tip, chin, eye outer corners, mouth corners
POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)

# Generic 3D model (mm-ish units) in the OpenCV camera convention:
# x -> right in the image, y -> down, z -> away from the camera.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, 330.0, 65.0),       # chin
    (-225.0, -170.0, 135.0),  # eye outer corner on image-left (subject's right)
    (225.0, -170.0, 135.0),   # eye outer corner on image-right (subject's left)
    (-150.0, 150.0, 125.0),   # mouth corner image-left
    (150.0, 150.0, 125.0),    # mouth corner image-right
], dtype=np.float64)


@dataclass
class PoseAngles:
    pitch: float  # + = looking down
    yaw: float    # + = turning to image-right
    roll: float
    rvec: np.ndarray
    tvec: np.ndarray


@dataclass
class HeadState:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    pitch_delta: float = 0.0     # relative to neutral (+ = down)
    head_down: bool = False
    down_duration: float = 0.0
    recent_dips: int = 0
    nodding: bool = False
    new_event: bool = False
    nod_count: int = 0
    baseline: float | None = None


def camera_matrix(width: int, height: int) -> np.ndarray:
    focal = float(width)
    return np.array([[focal, 0, width / 2.0],
                     [0, focal, height / 2.0],
                     [0, 0, 1]], dtype=np.float64)


def _wrap(angle: float) -> float:
    """Wrap to [-90, 90] so a flipped solution doesn't read as +-180."""
    while angle > 90:
        angle -= 180
    while angle < -90:
        angle += 180
    return angle


class HeadPoseEstimator:
    def __init__(self):
        self._rvec: np.ndarray | None = None
        self._tvec: np.ndarray | None = None
        self._dist = np.zeros((4, 1))

    def reset(self) -> None:
        self._rvec = self._tvec = None

    def estimate(self, points: np.ndarray, width: int, height: int) -> PoseAngles | None:
        image_points = np.array([points[i] for i in POSE_LANDMARKS], dtype=np.float64)
        cam = camera_matrix(width, height)
        use_guess = self._rvec is not None
        try:
            ok, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS, image_points, cam, self._dist,
                rvec=self._rvec.copy() if use_guess else None,
                tvec=self._tvec.copy() if use_guess else None,
                useExtrinsicGuess=use_guess,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            ok = False
        if not ok or tvec[2, 0] <= 0:  # face must be in front of the camera
            self.reset()
            return None
        self._rvec, self._tvec = rvec, tvec
        rmat, _ = cv2.Rodrigues(rvec)
        angles = cv2.RQDecomp3x3(rmat)[0]
        pitch, yaw, roll = (_wrap(float(a)) for a in angles)
        return PoseAngles(pitch=pitch, yaw=yaw, roll=roll, rvec=rvec, tvec=tvec)


class HeadNodDetector:
    def __init__(self, smoothing: float = 0.5, face_loss_grace_s: float = 3.0):
        self.smoothing = smoothing
        self.face_loss_grace_s = face_loss_grace_s
        self.estimator = HeadPoseEstimator()
        self.baseline: float | None = None
        self._pitch_smooth: float | None = None
        self._down_since: float | None = None
        self._dips: deque[float] = deque()
        self._nod_until = float("-inf")
        self._nod_active = False
        self.nod_count = 0
        self._last = HeadState()

    def reset_tracking(self) -> None:
        self._pitch_smooth = None
        self.estimator.reset()

    def _finish(self, state: HeadState, now: float, triggered: bool, settings) -> HeadState:
        if triggered:
            self._nod_until = now + settings.nod_display_hold_s
        nodding = now <= self._nod_until
        state.new_event = nodding and not self._nod_active
        if state.new_event:
            self.nod_count += 1
        self._nod_active = nodding
        state.nodding = nodding
        state.nod_count = self.nod_count
        state.baseline = self.baseline
        self._last = state
        return state

    def _prune_dips(self, now: float, settings) -> None:
        while self._dips and now - self._dips[0] > settings.nod_repeat_window_s:
            self._dips.popleft()

    def update(self, points: np.ndarray, width: int, height: int, now: float,
               settings) -> HeadState | None:
        pose = self.estimator.estimate(points, width, height)
        if pose is None:
            return None
        if self._pitch_smooth is None:
            self._pitch_smooth = pose.pitch
        else:
            self._pitch_smooth = (self.smoothing * self._pitch_smooth
                                  + (1 - self.smoothing) * pose.pitch)
        pitch = self._pitch_smooth
        self.last_pose = pose
        if self.baseline is None:
            # Neutral pitch unknown (calibrating): report the angle, don't judge it.
            self._down_since = None
            return self._finish(HeadState(pitch=pitch, yaw=pose.yaw, roll=pose.roll),
                                now, False, settings)
        baseline = self.baseline
        delta = pitch - baseline
        thr = settings.nod_pitch_threshold_deg

        was_down = self._down_since is not None
        down = delta > (thr * 0.7 if was_down else thr)   # hysteresis
        if down and not was_down:
            self._down_since = now
        elif not down and was_down:
            if now - self._down_since >= settings.nod_min_dip_s:
                self._dips.append(now)
            self._down_since = None
        self._prune_dips(now, settings)

        # Slowly follow posture drift while the head is in a neutral position.
        if abs(delta) < thr * 0.5:
            self.baseline += settings.baseline_adapt_rate * (pitch - self.baseline)

        down_duration = (now - self._down_since) if self._down_since is not None else 0.0
        sustained = down_duration >= settings.nod_sustained_s
        repeated = len(self._dips) >= settings.nod_repeat_count
        if repeated:
            self._dips.clear()   # one repeated-nod event per burst
        state = HeadState(pitch=pitch, yaw=pose.yaw, roll=pose.roll, pitch_delta=delta,
                          head_down=self._down_since is not None,
                          down_duration=down_duration, recent_dips=len(self._dips))
        return self._finish(state, now, sustained or repeated, settings)

    def update_no_face(self, now: float, settings) -> HeadState:
        """Face lost: if the head was already down (deep nod), keep timing it."""
        if self._down_since is not None and now - self._down_since <= (
                settings.nod_sustained_s + self.face_loss_grace_s):
            down_duration = now - self._down_since
            state = HeadState(pitch=self._last.pitch, pitch_delta=self._last.pitch_delta,
                              head_down=True, down_duration=down_duration,
                              recent_dips=len(self._dips))
            return self._finish(state, now, down_duration >= settings.nod_sustained_s,
                                settings)
        self._down_since = None
        self.reset_tracking()
        return self._finish(HeadState(), now, False, settings)
