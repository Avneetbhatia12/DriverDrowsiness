"""Audible alarm and the in-memory event history."""
from __future__ import annotations

import os
import platform
import threading
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from config import ALARM_PATH

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def generate_alarm_wav(path: Path = ALARM_PATH, sample_rate: int = 44100) -> Path:
    """Create a loopable two-tone warning beep (1 s) as 16-bit mono WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def tone(freq: float, dur: float) -> np.ndarray:
        t = np.arange(int(sample_rate * dur)) / sample_rate
        wave_ = np.sign(np.sin(2 * np.pi * freq * t)) * 0.35 + np.sin(2 * np.pi * freq * t) * 0.35
        env = np.ones_like(t)
        ramp = int(sample_rate * 0.01)
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
        return wave_ * env

    def silence(dur: float) -> np.ndarray:
        return np.zeros(int(sample_rate * dur))

    signal = np.concatenate([tone(880, 0.18), silence(0.04), tone(1320, 0.18), silence(0.1),
                             tone(880, 0.18), silence(0.04), tone(1320, 0.18), silence(0.1)])
    pcm = (np.clip(signal, -1, 1) * 32767 * 0.8).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


class AlarmPlayer:
    """Loops the alarm while active; start()/stop() are idempotent and thread-safe."""

    def __init__(self, path: Path = ALARM_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._backend: str | None = None
        self._sound = None
        self.playing = False
        self.error: str | None = None
        self.activations = 0

    def _init(self) -> bool:
        if self._backend is not None:
            return self._backend != "none"
        if not self.path.exists():
            try:
                generate_alarm_wav(self.path)
            except Exception as exc:
                self.error = f"Could not create alarm sound: {exc}"
                self._backend = "none"
                return False
        try:
            import pygame
            pygame.mixer.init()
            self._sound = pygame.mixer.Sound(str(self.path))
            self._backend = "pygame"
            return True
        except Exception as exc:
            pygame_err = str(exc)
        if platform.system() == "Windows":
            self._backend = "winsound"
            return True
        self.error = f"No audio device available ({pygame_err})"
        self._backend = "none"
        return False

    @property
    def backend(self) -> str:
        with self._lock:
            self._init()
            return self._backend or "none"

    def start(self) -> None:
        with self._lock:
            if self.playing or not self._init():
                return
            try:
                if self._backend == "pygame":
                    self._sound.play(loops=-1)
                else:
                    import winsound
                    winsound.PlaySound(str(self.path), winsound.SND_FILENAME
                                       | winsound.SND_ASYNC | winsound.SND_LOOP)
                self.playing = True
                self.activations += 1
            except Exception as exc:
                self.error = f"Alarm playback failed: {exc}"

    def stop(self) -> None:
        with self._lock:
            if not self.playing:
                return
            try:
                if self._backend == "pygame":
                    self._sound.stop()
                elif self._backend == "winsound":
                    import winsound
                    winsound.PlaySound(None, 0)
            except Exception:
                pass
            self.playing = False

    def test(self) -> bool:
        """Play the alarm once (used by the 'Test alarm' button)."""
        with self._lock:
            if self.playing or not self._init():
                return False
            try:
                if self._backend == "pygame":
                    self._sound.play(loops=0)
                else:
                    import winsound
                    winsound.PlaySound(str(self.path), winsound.SND_FILENAME
                                       | winsound.SND_ASYNC)
                return True
            except Exception as exc:
                self.error = f"Alarm playback failed: {exc}"
                return False


_ALARM: AlarmPlayer | None = None
_ALARM_LOCK = threading.Lock()


def get_alarm() -> AlarmPlayer:
    """Process-wide alarm (the audio mixer is global)."""
    global _ALARM
    with _ALARM_LOCK:
        if _ALARM is None:
            _ALARM = AlarmPlayer()
        return _ALARM


class EventLog:
    def __init__(self, maxlen: int = 300):
        self._events: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.version = 0

    def add(self, event: str, status: str, risk: str) -> None:
        with self._lock:
            self._events.appendleft({
                "Timestamp": datetime.now().strftime("%H:%M:%S"),
                "Event": event,
                "Status": status,
                "Risk": risk,
            })
            self.version += 1

    def latest(self, n: int = 15) -> list[dict]:
        with self._lock:
            return list(self._events)[:n]

    def all(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self.version += 1
