"""Alarm sound (played in the visitor's browser) and the in-memory event history."""
from __future__ import annotations

import base64
import threading
import wave
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import ALARM_PATH

# CSS class of the hidden marker the dashboard renders while the alarm should sound.
ALARM_MARKER_CLASS = "dg-alarm-on"


def generate_alarm_wav(path: Path = ALARM_PATH, sample_rate: int = 22050) -> Path:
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


def alarm_data_uri(path: Path = ALARM_PATH) -> str:
    if not path.exists():
        generate_alarm_wav(path)
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def browser_alarm_html(data_uri: str) -> str:
    """Self-contained player rendered with ``st.components.v1.html``.

    It lives in an iframe that stays mounted across reruns, polls the parent page
    for the alarm marker and loops the sound only while that marker is present.
    Browsers block audio until the user interacts, so the visitor clicks
    "Enable sound" once (this also plays a short test beep).
    """
    return """
<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;font-family:"Segoe UI",system-ui,sans-serif;background:transparent;color:#cbd5e1}
.w{display:flex;flex-direction:column;align-items:flex-start;gap:6px;padding:2px 0}
button{background:#0f182b;color:#e2e8f0;border:1px solid #1c2740;border-radius:10px;
 padding:8px 12px;font-weight:700;font-size:13px;cursor:pointer;white-space:nowrap}
button:hover{border-color:#22c55e;color:#4ade80}
button.on{border-color:rgba(34,197,94,.55);color:#4ade80}
#s{font-size:12px;color:#7b8aa8;line-height:1.35}
#s.err{color:#fca5a5} #s.ring{color:#f87171;font-weight:700}
</style></head><body><div class="w">
<button id="b">🔈 Enable sound</button><span id="s">Click once so your browser may play alerts.</span>
</div><audio id="a" loop preload="auto" src="__SRC__"></audio>
<script>
const a=document.getElementById('a'), b=document.getElementById('b'), s=document.getElementById('s');
let unlocked=false, blocked=false;
function setStatus(t,c){s.textContent=t; s.className=c||'';}
b.onclick=()=>{
  a.loop=false; a.currentTime=0;
  a.play().then(()=>{unlocked=true; blocked=false; b.textContent='🔊 Sound enabled'; b.className='on';
    setStatus('Test beep played. Alerts will sound on HIGH risk.');
    setTimeout(()=>{ if(!wantOn()){a.pause();} a.loop=true; }, 900);
  }).catch(e=>setStatus('Browser blocked audio: '+e.name+'. Check the site sound permission.','err'));
};
function wantOn(){
  try{ return !!window.parent.document.querySelector('.__MARK__'); }
  catch(e){ setStatus('Cannot read dashboard state ('+e.name+').','err'); return false; }
}
setInterval(()=>{
  const on=wantOn();
  if(on && a.paused){
    a.loop=true; a.currentTime=0;
    a.play().then(()=>{blocked=false; setStatus('ALARM: HIGH drowsiness risk','ring');})
     .catch(()=>{ if(!blocked){blocked=true; setStatus('HIGH risk! Click "Enable sound" to hear alerts.','err');} });
  } else if(!on && !a.paused && a.loop){
    a.pause(); a.currentTime=0;
    setStatus(unlocked?'Sound enabled. Alerts will sound on HIGH risk.':'Click once so your browser may play alerts.');
  }
}, 250);
</script></body></html>
""".replace("__SRC__", data_uri).replace("__MARK__", ALARM_MARKER_CLASS)


class EventLog:
    def __init__(self, maxlen: int = 300):
        self._events: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.version = 0

    def add(self, event: str, status: str, risk: str) -> None:
        with self._lock:
            self._events.appendleft({
                "Timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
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
