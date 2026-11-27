"""Per-frame pipeline: landmarks -> eye / yawn / head-pose -> risk -> overlay."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from detection.drowsiness_logic import (DrowsinessAssessor, Assessment, HIGH, MODERATE,
                                        LOW)
from detection.eye_detection import (EyeClosureDetector, EyeState, LEFT_EYE_CONTOUR,
                                     RIGHT_EYE_CONTOUR)
from detection.face_landmarks import FaceLandmarkDetector, FaceDetectionResult
from detection.head_pose import HeadNodDetector, HeadState, camera_matrix
from detection.yawn_detection import (YawnDetector, YawnState, INNER_LIPS_CONTOUR,
                                      OUTER_LIPS_CONTOUR)

# BGR colours
GREEN = (94, 197, 34)
YELLOW = (21, 204, 250)
RED = (68, 68, 239)
CYAN = (248, 189, 56)
GREY = (139, 116, 100)
WHITE = (240, 240, 240)
RISK_COLOR = {LOW: GREEN, MODERATE: YELLOW, HIGH: RED}


@dataclass
class FrameReport:
    face_detected: bool = False
    face_count: int = 0
    calibrating: bool = False
    calibration_progress: float = 0.0
    low_light: bool = False
    brightness: float = 0.0
    eye: EyeState | None = None
    yawn: YawnState | None = None
    head: HeadState | None = None
    assessment: Assessment = field(default_factory=Assessment)
    total_yawns: int = 0
    total_blinks: int = 0
    events: list[tuple[str, str]] = field(default_factory=list)  # (event, status)


def enhance_low_light(frame_bgr: np.ndarray, clahe) -> np.ndarray:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


class DrowsinessAnalyzer:
    def __init__(self, settings):
        self.detector = FaceLandmarkDetector(
            max_faces=settings.max_faces,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.reset()

    def reset(self) -> None:
        """Forget all temporal state (new stream), keeping the loaded landmark model."""
        self.eyes = EyeClosureDetector()
        self.yawn = YawnDetector()
        self.head = HeadNodDetector()
        self.assessor = DrowsinessAssessor()
        self._cal_ear: list[float] = []
        self._cal_pitch: list[float] = []
        self._cal_time = 0.0
        self._cal_last: float | None = None
        self.calibrated = False
        # event-transition memory
        self._face_present = False
        self._face_change_since: float | None = None
        self._multi_reported = False
        self._eye_prolonged = False
        self._eye_peak = 0.0
        self._last_risk = LOW

    # ------------------------------------------------------------------ helpers
    def request_calibration(self) -> None:
        self.calibrated = False
        self._cal_ear.clear()
        self._cal_pitch.clear()
        self._cal_time = 0.0
        self._cal_last = None
        self.eyes.baseline = None
        self.head.baseline = None

    def close(self) -> None:
        self.detector.close()

    def _calibrate(self, now: float, eye: EyeState, head: HeadState | None, settings,
                   events) -> None:
        if self._cal_last is not None:
            self._cal_time += min(now - self._cal_last, 0.2)
        self._cal_last = now
        # Every sample is kept (a fixed "closed" test would reject naturally narrow
        # eyes forever); the 60th percentile is robust to the odd blink.
        self._cal_ear.append(eye.ear)
        if head is not None:
            self._cal_pitch.append(head.pitch)
        # Both baselines need real samples; never fall back to an assumed 0 deg pitch
        # (head pose can be briefly unavailable, e.g. while WebRTC ramps up resolution).
        if (self._cal_time >= settings.calibration_seconds and len(self._cal_ear) >= 10
                and len(self._cal_pitch) >= 10):
            self.eyes.baseline = float(np.percentile(self._cal_ear, 60))
            self.head.baseline = float(np.median(self._cal_pitch))
            self.calibrated = True
            events.append(("Calibration",
                           f"Done: open-eye EAR {self.eyes.baseline:.3f}, "
                           f"EAR threshold {self.eyes.threshold(settings):.3f}, "
                           f"neutral pitch {self.head.baseline:+.1f} deg"))

    # --------------------------------------------------------------- main step
    def process(self, frame_bgr: np.ndarray, settings, fps: float = 0.0,
                now: float | None = None) -> tuple[np.ndarray, FrameReport]:
        now = time.monotonic() if now is None else now
        h, w = frame_bgr.shape[:2]
        report = FrameReport()
        events = report.events

        gray_mean = float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).mean())
        report.brightness = gray_mean
        work = frame_bgr
        if settings.low_light_enhancement and gray_mean < settings.low_light_brightness:
            work = enhance_low_light(frame_bgr, self._clahe)
            report.low_light = True

        faces: FaceDetectionResult = self.detector.detect(work)
        report.face_count = faces.face_count
        face = faces.primary
        report.face_detected = face is not None

        eye = yawn = head = None
        if face is not None:
            pts = face.points
            if not self.calibrated and settings.auto_calibrate:
                # Personal threshold not known yet: measure only, don't judge closure.
                eye = EyeState(ear=self.eyes.measure(pts),
                               threshold=self.eyes.threshold(settings),
                               blink_count=self.eyes.blink_count)
            else:
                eye = self.eyes.update(pts, now, settings)
            yawn = self.yawn.update(pts, now, settings)
            head = self.head.update(pts, w, h, now, settings)
            if not self.calibrated:
                self._calibrate(now, eye, head, settings, events)
        else:
            self.eyes.reset()
            self.yawn.reset()
            head = self.head.update_no_face(now, settings)
            if not head.head_down:
                head = None

        report.calibrating = not self.calibrated
        report.calibration_progress = min(self._cal_time / max(settings.calibration_seconds,
                                                               0.1), 1.0)
        # Head-nod decisions need the neutral pitch, so ignore them while calibrating.
        head_for_risk = head if self.calibrated else None
        assessment = self.assessor.assess(now, face is not None, eye, yawn, head_for_risk,
                                          settings, calibrating=report.calibrating)
        report.eye, report.yawn, report.head = eye, yawn, head_for_risk
        report.assessment = assessment
        report.total_yawns = self.yawn.yawn_count
        report.total_blinks = self.eyes.blink_count
        self._collect_events(now, report, eye, yawn, head_for_risk, assessment)

        annotated = self._draw(frame_bgr, faces, report, settings, fps)
        return annotated, report

    # ----------------------------------------------------------------- events
    def _collect_events(self, now, report, eye, yawn, head, assessment) -> None:
        events = report.events
        present = report.face_detected
        if present != self._face_present:
            if self._face_change_since is None:
                self._face_change_since = now
            elif now - self._face_change_since >= 1.0:  # debounce flicker
                self._face_present = present
                self._face_change_since = None
                events.append(("Face tracking",
                               "Face detected" if present else "No face detected"))
        else:
            self._face_change_since = None

        if report.face_count > 1 and not self._multi_reported:
            self._multi_reported = True
            events.append(("Multiple faces",
                           f"{report.face_count} faces visible - tracking primary (largest)"))
        elif report.face_count <= 1:
            self._multi_reported = False

        prolonged = bool(eye and eye.prolonged)
        if prolonged:
            self._eye_peak = eye.closed_duration
        if prolonged and not self._eye_prolonged:
            events.append(("Eye closure", "Prolonged eye closure started"))
        elif self._eye_prolonged and not prolonged:
            events.append(("Eye closure",
                           f"Eyes reopened after {self._eye_peak:.1f}s" if eye is not None
                           else "Face lost during eye closure"))
        self._eye_prolonged = prolonged

        if yawn and yawn.new_event:
            events.append(("Yawning", f"Yawn #{yawn.yawn_count} detected "
                                      f"(MAR {yawn.mar:.2f})"))
        if head and head.new_event:
            kind = "sustained head drop" if head.down_duration > 0 else "repeated nodding"
            events.append(("Head nodding", f"Nodding detected ({kind}, "
                                           f"{head.pitch_delta:+.0f} deg)"))
        if assessment.risk != self._last_risk:
            events.append(("Risk level", f"{self._last_risk} -> {assessment.risk}"))
            self._last_risk = assessment.risk

    # ---------------------------------------------------------------- overlay
    def _draw(self, frame_bgr, faces: FaceDetectionResult, report: FrameReport, settings,
              fps: float) -> np.ndarray:
        img = frame_bgr.copy()
        h, w = img.shape[:2]
        risk = report.assessment.risk
        face = faces.primary

        for other in faces.others:
            x1, y1, x2, y2 = other.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1, cv2.LINE_AA)

        if face is not None:
            pts = face.points
            col = RISK_COLOR[risk]
            self._corner_box(img, face.bbox, col)
            if settings.show_landmarks:
                # One vectorised write instead of ~160 cv2.circle calls (each call
                # releases/re-acquires the GIL, which is slow next to busy threads).
                xy = np.rint(pts[::3]).astype(np.int32)
                for dx in (0, 1):          # 2x2 px dot per landmark
                    for dy in (0, 1):
                        img[np.clip(xy[:, 1] + dy, 0, h - 1),
                            np.clip(xy[:, 0] + dx, 0, w - 1)] = (150, 125, 85)
            eye_col = RED if (report.eye and report.eye.closed) else GREEN
            for contour in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR):
                poly = pts[list(contour)].astype(np.int32)
                cv2.polylines(img, [poly], True, eye_col, 1, cv2.LINE_AA)
            mouth_col = YELLOW if (report.yawn and report.yawn.mouth_open) else CYAN
            if report.yawn and report.yawn.yawning:
                mouth_col = RED
            for contour in (OUTER_LIPS_CONTOUR, INNER_LIPS_CONTOUR):
                poly = pts[list(contour)].astype(np.int32)
                cv2.polylines(img, [poly], True, mouth_col, 1, cv2.LINE_AA)
            pose = getattr(self.head, "last_pose", None)
            if pose is not None:
                nose_end, _ = cv2.projectPoints(np.array([(0.0, 0.0, -350.0)]), pose.rvec,
                                                pose.tvec, camera_matrix(w, h), np.zeros(4))
                p1 = tuple(int(v) for v in pts[1])
                p2 = tuple(int(v) for v in nose_end.reshape(2))
                head_col = RED if (report.head and report.head.nodding) else YELLOW \
                    if (report.head and report.head.head_down) else CYAN
                cv2.line(img, p1, p2, head_col, 2, cv2.LINE_AA)

        if settings.mirror_view:
            img = cv2.flip(img, 1)
            if face is not None:
                x1, y1, x2, y2 = face.bbox
                label_xy = (w - 1 - x2, max(18, y1 - 8))
        elif face is not None:
            label_xy = (face.bbox[0], max(18, face.bbox[1] - 8))

        if face is not None:
            label = "DRIVER" if not faces.others else "PRIMARY DRIVER"
            cv2.putText(img, label, label_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        RISK_COLOR[risk], 1, cv2.LINE_AA)

        # HUD
        self._chip(img, (10, 10), "LIVE", RED)
        status = "NO FACE DETECTED" if face is None else (
            f"CALIBRATING {int(report.calibration_progress * 100)}%" if report.calibrating
            else "TRACKING")
        self._chip(img, (62, 10), status, YELLOW if face is None or report.calibrating
                   else GREEN)
        if report.face_count > 1:
            self._chip(img, (10, 40), f"{report.face_count} FACES - PRIMARY ONLY", YELLOW)
        if report.low_light:
            self._chip(img, (w - 130, 10), "LOW LIGHT", YELLOW)

        parts = [f"FPS {fps:4.1f}"]
        if report.eye:
            parts.append(f"EAR {report.eye.ear:.2f}/{report.eye.threshold:.2f}")
        if report.yawn:
            parts.append(f"MAR {report.yawn.mar:.2f}")
        if report.head:
            parts.append(f"PITCH {report.head.pitch_delta:+.0f}")
        text = "   ".join(parts)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, h - 30), (w, h), (20, 12, 8), -1)
        img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
        cv2.putText(img, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                    cv2.LINE_AA)

        if risk == HIGH and int(time.monotonic() * 3) % 2 == 0:
            cv2.rectangle(img, (2, 2), (w - 3, h - 3), RED, 6)
            msg = "HIGH DROWSINESS RISK"
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x = (w - tw) // 2
            cv2.rectangle(img, (x - 12, 46), (x + tw + 12, 56 + th + 10), RED, -1)
            cv2.putText(img, msg, (x, 56 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2,
                        cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _corner_box(img, bbox, color, frac: float = 0.2) -> None:
        x1, y1, x2, y2 = bbox
        lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1),
                                 (x2, y2, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * lx, cy), color, 3, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * ly), color, 3, cv2.LINE_AA)

    @staticmethod
    def _chip(img, origin, text, color) -> None:
        x, y = origin
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x, y), (x + tw + 12, y + th + 10), (30, 20, 12), -1)
        cv2.rectangle(img, (x, y), (x + tw + 12, y + th + 10), color, 1)
        cv2.putText(img, text, (x + 6, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color,
                    1, cv2.LINE_AA)
