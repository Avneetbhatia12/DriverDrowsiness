"""WebRTC frame-callback checks (no camera or browser needed).

Run:  python tests/test_stream_processor.py     (or: python -m pytest tests)
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DEFAULT_SETTINGS  # noqa: E402
from utils.stream_processor import StreamProcessor  # noqa: E402


def _frame(w=1280, h=720, value=90):
    return av.VideoFrame.from_ndarray(np.full((h, w, 3), value, np.uint8), format="bgr24")


def test_callback_returns_annotated_downscaled_frame():
    proc = StreamProcessor(DEFAULT_SETTINGS)
    out = proc.process_frame(_frame())
    assert isinstance(out, av.VideoFrame)
    assert out.width == 640 and out.height == 360       # downscaled for analysis
    snap = proc.snapshot()
    assert snap.live and snap.stream_open and snap.frames == 1
    assert not snap.report.face_detected                 # blank frame: "No Face Detected"
    assert any("No Face" in text for _, text in snap.report.assessment.alerts)


def test_concurrent_snapshots_while_processing():
    proc = StreamProcessor(DEFAULT_SETTINGS)
    errors, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                proc.snapshot()
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    for _ in range(40):
        proc.process_frame(_frame(640, 480))
    stop.set()
    t.join()
    assert not errors and proc.snapshot().frames == 40


def test_stream_end_is_logged_once():
    proc = StreamProcessor(DEFAULT_SETTINGS)
    proc.process_frame(_frame(640, 480))
    proc.mark_stream_ended("Camera stopped")
    proc.mark_stream_ended("Camera stopped")
    stops = [e for e in proc.events.all() if e["Status"] == "Camera stopped"]
    assert len(stops) == 1 and not proc.snapshot().stream_open


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
