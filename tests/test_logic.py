"""Timeline simulations of the rule-based detection logic (no camera needed).

Run:  python tests/test_logic.py        (or: python -m pytest tests)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import detection.yawn_detection as yd  # noqa: E402
from config import DEFAULT_SETTINGS  # noqa: E402
from detection.drowsiness_logic import HIGH, LOW, MODERATE, DrowsinessAssessor  # noqa: E402
from detection.eye_detection import EyeClosureDetector  # noqa: E402
from detection.head_pose import HeadNodDetector, PoseAngles  # noqa: E402

FPS = 30
DT = 1.0 / FPS
S = DEFAULT_SETTINGS.updated(auto_calibrate=False)
DUMMY = np.zeros((478, 2), dtype=np.float32)


def run_eye(ear_timeline):
    det = EyeClosureDetector(smoothing=0.0)
    det.measure = lambda pts, it=iter(ear_timeline): next(it)
    states = [det.update(DUMMY, i * DT, S) for i in range(len(ear_timeline))]
    return det, states


def frames(seconds, value):
    return [value] * int(round(seconds * FPS))


def test_blink_is_not_drowsiness():
    timeline = frames(1, 0.30) + frames(0.3, 0.08) + frames(1, 0.30)
    det, states = run_eye(timeline)
    assert not any(s.prolonged for s in states)
    assert any(s.closed for s in states)
    assert det.blink_count == 1


def test_prolonged_and_critical_closure():
    timeline = frames(1, 0.30) + frames(2.5, 0.08) + frames(0.5, 0.30)
    _, states = run_eye(timeline)
    assert any(s.prolonged for s in states)
    assert any(s.critical for s in states)
    assert max(s.closed_duration for s in states) >= 2.4
    assert not states[-1].closed


def run_yawn(mar_timeline):
    original = yd.mouth_aspect_ratio
    it = iter(mar_timeline)
    yd.mouth_aspect_ratio = lambda pts: next(it)
    try:
        det = yd.YawnDetector(smoothing=0.0)
        states = [det.update(DUMMY, i * DT, S) for i in range(len(mar_timeline))]
    finally:
        yd.mouth_aspect_ratio = original
    return det, states


def test_talking_is_not_a_yawn():
    talk = []
    for _ in range(10):  # 10 s of syllables: short openings, some wide
        talk += frames(0.3, 0.35) + frames(0.25, 0.7) + frames(0.45, 0.1)
    det, _ = run_yawn(talk)
    assert det.yawn_count == 0


def test_sustained_yawn_counted_once():
    timeline = frames(1, 0.1) + frames(3, 0.8) + frames(1, 0.1) + frames(2, 0.85) + frames(1, 0.1)
    det, states = run_yawn(timeline)
    assert det.yawn_count == 2
    assert sum(s.new_event for s in states) == 2
    assert states[-1].detected  # held for display after the yawn


def run_head(pitch_timeline):
    det = HeadNodDetector(smoothing=0.0)
    det.baseline = 5.0
    it = iter(pitch_timeline)
    det.estimator.estimate = lambda pts, w, h: PoseAngles(next(it), 0.0, 0.0,
                                                          np.zeros(3), np.zeros(3))
    return det, [det.update(DUMMY, 640, 480, i * DT, S) for i in range(len(pitch_timeline))]


def test_small_head_movements_ignored():
    rng = np.random.default_rng(0)
    timeline = list(5 + rng.normal(0, 4, FPS * 10))  # +-4 deg jitter around neutral
    timeline += frames(0.4, 25.0) + frames(2, 5.0)      # one quick glance down
    _, states = run_head(timeline)
    assert not any(s.nodding for s in states)


def test_sustained_head_drop():
    _, states = run_head(frames(1, 5.0) + frames(2, 30.0))
    assert any(s.nodding for s in states)


def test_repeated_nods():
    timeline = frames(1, 5.0)
    for _ in range(3):
        timeline += frames(0.5, 28.0) + frames(0.8, 5.0)
    _, states = run_head(timeline)
    assert any(s.nodding for s in states)


def test_risk_fusion():
    from detection.eye_detection import EyeState
    from detection.head_pose import HeadState
    from detection.yawn_detection import YawnState
    a = DrowsinessAssessor()
    assert a.assess(0, True, EyeState(), YawnState(), HeadState(), S).risk == LOW
    assert a.assess(10, True, EyeState(closed=True, closed_duration=1.2, prolonged=True),
                    YawnState(), HeadState(), S).risk == MODERATE
    a.reset()
    assert a.assess(20, True, EyeState(prolonged=True, critical=True, closed_duration=2.2),
                    YawnState(), HeadState(), S).risk == HIGH
    a.reset()
    r = a.assess(30, True, EyeState(), YawnState(yawning=True, detected=True),
                 HeadState(nodding=True), S)
    assert r.risk == HIGH and r.alerts[0][1].startswith("HIGH DROWSINESS RISK")
    # Held briefly, then back to LOW once the driver is safe.
    assert a.assess(31, True, EyeState(), YawnState(), HeadState(), S).risk == HIGH
    assert a.assess(36, True, EyeState(), YawnState(), HeadState(), S).risk == LOW


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
