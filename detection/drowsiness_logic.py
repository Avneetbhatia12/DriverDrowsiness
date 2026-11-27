"""Rule-based fusion of the three drowsiness indicators into a risk level.

LOW       no significant indicator
MODERATE  one indicator (prolonged eye closure, yawning, or head nodding)
HIGH      two or more indicators, or a critically long eye closure

Risk levels are held for a short time after the cause disappears so the
dashboard and alarm don't flicker from frame to frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from detection.eye_detection import EyeState
from detection.head_pose import HeadState
from detection.yawn_detection import YawnState

LOW, MODERATE, HIGH = "LOW", "MODERATE", "HIGH"
RISK_ORDER = {LOW: 0, MODERATE: 1, HIGH: 2}

# Alert severities used by the UI
OK, INFO, WARNING, DANGER = "ok", "info", "warning", "danger"


@dataclass
class Assessment:
    risk: str = LOW
    raw_risk: str = LOW
    indicators: list[str] = field(default_factory=list)
    alerts: list[tuple[str, str]] = field(default_factory=list)  # (severity, text)
    score: float = 0.0  # 0..100, for the risk gauge


class DrowsinessAssessor:
    def __init__(self):
        self._last_high = -1e9
        self._last_moderate = -1e9
        self.risk = LOW

    def reset(self) -> None:
        self._last_high = self._last_moderate = -1e9
        self.risk = LOW

    def assess(self, now: float, face_present: bool, eye: EyeState | None,
               yawn: YawnState | None, head: HeadState | None, settings,
               calibrating: bool = False) -> Assessment:
        indicators: list[str] = []
        alerts: list[tuple[str, str]] = []

        eye_ind = bool(eye and eye.prolonged)
        eye_crit = bool(eye and eye.critical)
        yawn_ind = bool(yawn and (yawn.yawning or yawn.detected or yawn.frequent))
        head_ind = bool(head and head.nodding)

        if eye_ind:
            indicators.append("eyes")
            alerts.append((DANGER if eye_crit else WARNING,
                           f"Prolonged eye closure detected ({eye.closed_duration:.1f}s)"))
        if yawn_ind:
            indicators.append("yawn")
            if yawn.frequent and not (yawn.yawning or yawn.detected):
                alerts.append((WARNING, f"Frequent yawning: {yawn.recent_yawns} yawns "
                                        f"in the last {settings.yawn_window_s:.0f}s"))
            else:
                alerts.append((WARNING, "Yawning detected"))
        if head_ind:
            indicators.append("head")
            alerts.append((WARNING, "Head nodding detected"))

        if eye_crit or len(indicators) >= 2:
            raw = HIGH
        elif indicators:
            raw = MODERATE
        else:
            raw = LOW

        if raw == HIGH:
            self._last_high = now
        if raw in (HIGH, MODERATE):
            self._last_moderate = now

        if now - self._last_high <= settings.high_risk_hold_s:
            risk = HIGH
        elif now - self._last_moderate <= settings.moderate_risk_hold_s:
            risk = MODERATE
        else:
            risk = LOW
        self.risk = risk

        if risk == HIGH:
            alerts.insert(0, (DANGER, "HIGH DROWSINESS RISK: PLEASE TAKE A BREAK!"))
        elif risk == MODERATE and not indicators:
            alerts.append((WARNING, "Drowsiness signs just cleared - stay alert"))
        if not face_present:
            alerts.append((INFO, "No Face Detected - position your face in front of the camera"))
        elif calibrating:
            alerts.append((INFO, "Calibrating - look ahead with eyes open"))
        if not alerts:
            alerts.append((OK, "All systems normal"))

        # Continuous score for the gauge (purely presentational).
        score = 0.0
        if eye:
            score += min(eye.closed_duration / max(settings.eye_closed_critical_s, 0.1), 1.0) * 50
        if yawn_ind:
            score += 20
        if head_ind:
            score += 30
        elif head and head.head_down:
            score += 10
        floor, ceiling = {LOW: (0, 33), MODERATE: (34, 70), HIGH: (75, 100)}[risk]
        score = max(min(score, ceiling), floor)
        return Assessment(risk=risk, raw_risk=raw, indicators=indicators,
                          alerts=alerts, score=score)
