"""DRIVEGUARD - Real-Time Driver Drowsiness Monitoring dashboard.

Run with:  streamlit run app.py

The webcam is captured in the visitor's browser and streamed to the app over
WebRTC (streamlit-webrtc); each frame is analysed server-side and the annotated
frame is streamed back. Alarm audio plays in the visitor's browser.
"""
from __future__ import annotations

import csv
import io
import os
import sys
import time
from html import escape

# Quieter console: hide OpenCV probe warnings and MediaPipe/TFLite info logs.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# The frame pipeline makes many short OpenCV/MediaPipe calls that release the GIL.
# With the default 5 ms switch interval, every re-acquire can wait behind aiortc's
# network/codec threads ("convoy effect"): measured 15 ms -> 550 ms per frame.
# A 0.2 ms interval restores ~15 ms/frame without slowing the other threads.
sys.setswitchinterval(0.0002)

import streamlit as st  # noqa: E402

import streamlit.components.v1 as components  # noqa: E402
from streamlit_webrtc import WebRtcMode, webrtc_streamer  # noqa: E402

from config import DEFAULT_SETTINGS, Settings  # noqa: E402
from detection.analyzer import FrameReport  # noqa: E402
from detection.drowsiness_logic import HIGH, LOW, MODERATE  # noqa: E402
from detection.face_landmarks import ensure_face_model  # noqa: E402
from utils.alerts import ALARM_MARKER_CLASS, alarm_data_uri, browser_alarm_html  # noqa: E402
from utils.stream_processor import Snapshot, StreamProcessor  # noqa: E402
from utils.webrtc_config import get_rtc_configuration, has_turn_server  # noqa: E402

st.set_page_config(page_title="DriveGuard | Drowsiness Monitor", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- style
CSS = """
<style>
:root{--bg:#060a13;--card:#0c1322;--card2:#0f182b;--border:#1c2740;--muted:#7b8aa8;
--text:#e2e8f0;--green:#22c55e;--yellow:#facc15;--red:#ef4444;--blue:#38bdf8;}
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#0d1a33 0%,var(--bg) 55%) fixed;}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1500px;}
[data-testid="stStatusWidget"]{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
section[data-testid="stSidebar"]{background:#080e1b;border-right:1px solid var(--border);}
.dg-header{display:flex;align-items:center;justify-content:space-between;padding:18px 24px;
 background:linear-gradient(135deg,#0d1628 0%,#0a1120 100%);border:1px solid var(--border);
 border-radius:16px;margin-bottom:18px;box-shadow:0 10px 30px rgba(0,0,0,.35);}
.dg-brand{display:flex;align-items:center;gap:16px;}
.dg-logo{width:48px;height:48px;border-radius:12px;display:flex;align-items:center;
 justify-content:center;background:linear-gradient(135deg,#16a34a,#0ea5e9);font-size:26px;
 box-shadow:0 0 24px rgba(34,197,94,.35);}
.dg-title{font-size:28px;font-weight:800;letter-spacing:6px;color:#f8fafc;line-height:1;}
.dg-sub{color:var(--muted);font-size:13.5px;margin-top:6px;letter-spacing:.3px;}
.dg-pill{display:flex;align-items:center;gap:10px;padding:9px 16px;border-radius:999px;
 border:1px solid var(--border);background:#0a101d;font-size:12.5px;font-weight:700;
 letter-spacing:1.5px;}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block;}
.dot.ok{background:var(--green);box-shadow:0 0 0 0 rgba(34,197,94,.7);animation:pulse 1.6s infinite;}
.dot.warn{background:var(--yellow);}
.dot.danger{background:var(--red);animation:pulseR 1s infinite;}
.dot.idle{background:#475569;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,197,94,.6)}70%{box-shadow:0 0 0 10px rgba(34,197,94,0)}100%{box-shadow:0 0 0 0 rgba(34,197,94,0)}}
@keyframes pulseR{0%{box-shadow:0 0 0 0 rgba(239,68,68,.7)}70%{box-shadow:0 0 0 12px rgba(239,68,68,0)}100%{box-shadow:0 0 0 0 rgba(239,68,68,0)}}
.sec{font-size:12px;font-weight:700;letter-spacing:2px;color:var(--muted);margin:2px 0 10px;
 text-transform:uppercase;display:flex;align-items:center;gap:8px;}
.sec:before{content:"";width:3px;height:13px;background:var(--blue);border-radius:2px;}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--border);
 box-shadow:0 10px 30px rgba(0,0,0,.45);}
.cam-off{height:430px;border-radius:14px;border:1px dashed #26324d;background:
 repeating-linear-gradient(45deg,#0a1120,#0a1120 12px,#0b1324 12px,#0b1324 24px);
 display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--muted);}
.cam-off .big{font-size:46px;margin-bottom:8px;opacity:.7}
.cam-off .t{font-size:17px;color:#cbd5e1;font-weight:600}
.cam-off .s{font-size:13px;margin-top:6px;max-width:460px;text-align:center;line-height:1.5}
.cam-err{border-color:rgba(239,68,68,.55);}
.cam-err .t{color:#fca5a5}
.status-line{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;}
.tag{font-size:12px;padding:5px 11px;border-radius:8px;background:var(--card);
 border:1px solid var(--border);color:#cbd5e1;display:flex;align-items:center;gap:7px;}
.tag b{color:#f1f5f9;font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
.card{background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--border);
 border-radius:14px;padding:14px 16px;position:relative;overflow:hidden;}
.card:after{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:#334155;}
.card.ok:after{background:var(--green)} .card.warn:after{background:var(--yellow)}
.card.danger:after{background:var(--red)}
.card.danger{border-color:rgba(239,68,68,.55);box-shadow:0 0 22px rgba(239,68,68,.18);}
.card .lbl{font-size:11px;letter-spacing:1.6px;color:var(--muted);font-weight:700;}
.card .val{font-size:23px;font-weight:800;margin-top:6px;color:#f8fafc;letter-spacing:.5px;}
.card.ok .val{color:#4ade80} .card.warn .val{color:#fde047} .card.danger .val{color:#f87171}
.card.idle .val{color:#64748b}
.card .sub{font-size:12px;color:var(--muted);margin-top:4px;}
.bar{height:5px;background:#1a2438;border-radius:4px;margin-top:9px;overflow:hidden;}
.bar>i{display:block;height:100%;border-radius:4px;transition:width .15s;}
.risk{grid-column:span 2;padding:16px 18px;}
.risk .val{font-size:34px;letter-spacing:3px;}
.risk .row{display:flex;justify-content:space-between;align-items:flex-end;}
.gauge{height:9px;border-radius:6px;margin-top:12px;position:relative;
 background:linear-gradient(90deg,#16a34a 0%,#22c55e 30%,#facc15 50%,#f97316 72%,#ef4444 100%);}
.gauge .mk{position:absolute;top:-5px;width:4px;height:19px;background:#f8fafc;border-radius:2px;
 box-shadow:0 0 8px rgba(255,255,255,.8);transition:left .2s;}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{font-size:11px;padding:3px 9px;border-radius:999px;border:1px solid var(--border);
 color:#64748b;font-weight:600;letter-spacing:.5px}
.chip.on{color:#fde047;border-color:rgba(250,204,21,.5);background:rgba(250,204,21,.08)}
.alerts{display:flex;flex-direction:column;gap:8px;margin-top:4px;}
.alert{padding:11px 14px;border-radius:11px;font-size:14px;font-weight:600;display:flex;
 align-items:center;gap:10px;border:1px solid;}
.alert.ok{background:rgba(34,197,94,.08);border-color:rgba(34,197,94,.35);color:#86efac}
.alert.info{background:rgba(56,189,248,.08);border-color:rgba(56,189,248,.35);color:#7dd3fc}
.alert.warning{background:rgba(250,204,21,.08);border-color:rgba(250,204,21,.4);color:#fde047}
.alert.danger{background:rgba(239,68,68,.14);border-color:rgba(239,68,68,.6);color:#fecaca;
 font-size:15px;animation:flash 1s infinite;}
@keyframes flash{50%{background:rgba(239,68,68,.30)}}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:12px;}
.stat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:8px 10px;}
.stat .k{font-size:10px;color:var(--muted);letter-spacing:1.2px;font-weight:700}
.stat .v{font-size:15px;color:#e2e8f0;font-weight:700;margin-top:2px}
table.ev{width:100%;border-collapse:separate;border-spacing:0;font-size:13px;background:var(--card);
 border:1px solid var(--border);border-radius:14px;overflow:hidden;}
table.ev th{text-align:left;padding:11px 14px;font-size:11px;letter-spacing:1.5px;color:var(--muted);
 background:#0a1120;border-bottom:1px solid var(--border);}
table.ev td{padding:9px 14px;border-bottom:1px solid #131d31;color:#cbd5e1;}
table.ev tr:last-child td{border-bottom:none}
table.ev td.ts{font-family:ui-monospace,Consolas,monospace;color:#94a3b8;width:110px}
.badge{font-size:11px;font-weight:800;padding:3px 9px;border-radius:6px;letter-spacing:1px}
.badge.LOW{color:#4ade80;background:rgba(34,197,94,.12)}
.badge.MODERATE{color:#fde047;background:rgba(250,204,21,.12)}
.badge.HIGH{color:#fca5a5;background:rgba(239,68,68,.18)}
.empty{padding:22px;text-align:center;color:var(--muted);font-size:13px;background:var(--card);
 border:1px dashed var(--border);border-radius:14px}
div.stButton>button{border-radius:10px;font-weight:700;letter-spacing:.5px;height:42px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup: str) -> str:
    """Flatten HTML so Markdown never treats indented lines as code blocks."""
    return "".join(line.strip() for line in markup.splitlines())


# ------------------------------------------------------------------ session setup
def embed_html(markup: str, height: int) -> None:
    """Same-origin HTML iframe (``st.iframe`` on new Streamlit, components.html before)."""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        components.html(markup, height=height)


@st.cache_resource(show_spinner="Preparing face landmark model...")
def check_model() -> str | None:
    """Verify (or download once) the MediaPipe model. Returns an error message or None."""
    try:
        ensure_face_model()
        return None
    except Exception as exc:
        return f"Missing face landmark model: {exc}"


def get_processor() -> tuple[StreamProcessor | None, str | None]:
    """One processor (and MediaPipe detector) per visitor session, reused across frames."""
    if "processor" in st.session_state:
        return st.session_state.processor, None
    try:
        processor = StreamProcessor(DEFAULT_SETTINGS)
    except Exception as exc:
        return None, f"MediaPipe initialisation failed: {exc}"
    st.session_state.processor = processor
    return processor, None


init_error = check_model()
processor: StreamProcessor | None = None
if init_error is None:
    processor, init_error = get_processor()

# ------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    sound = st.toggle("🔊 Audible alarm", value=True,
                      help="Loops an alarm in your browser while risk is HIGH; stops when safe.")
    if sound:
        embed_html(browser_alarm_html(alarm_data_uri()), height=78)
    show_lm = st.toggle("Show facial landmarks", value=True)
    mirror = st.toggle("Mirror video (selfie view)", value=True)
    low_light = st.toggle("Low-light enhancement", value=True,
                          help="Applies CLAHE contrast enhancement when the image is dark.")
    auto_cal = st.toggle("Auto-calibrate eye threshold", value=True,
                         help="Learns your open-eye EAR during the first seconds.")

    with st.expander("👁️ Eye closure", expanded=False):
        ear_thr = st.slider("EAR threshold (manual)", 0.10, 0.35,
                            DEFAULT_SETTINGS.ear_threshold, 0.01, disabled=auto_cal)
        eye_warn = st.slider("Prolonged closure warning (s)", 0.5, 3.0,
                             DEFAULT_SETTINGS.eye_closed_warning_s, 0.1)
        eye_crit = st.slider("Critical closure → HIGH (s)", 1.0, 5.0,
                             DEFAULT_SETTINGS.eye_closed_critical_s, 0.1)
    with st.expander("🥱 Yawning", expanded=False):
        mar_thr = st.slider("MAR threshold", 0.30, 1.00, DEFAULT_SETTINGS.mar_threshold, 0.01)
        yawn_dur = st.slider("Min. yawn duration (s)", 0.5, 3.0,
                             DEFAULT_SETTINGS.yawn_min_duration_s, 0.1)
        yawn_freq = st.slider("Frequent yawning (count / 2 min)", 2, 6,
                              DEFAULT_SETTINGS.yawn_frequent_count, 1)
    with st.expander("🙇 Head nodding", expanded=False):
        nod_deg = st.slider("Downward pitch threshold (°)", 8.0, 35.0,
                            DEFAULT_SETTINGS.nod_pitch_threshold_deg, 1.0)
        nod_sus = st.slider("Sustained head-down time (s)", 0.5, 3.0,
                            DEFAULT_SETTINGS.nod_sustained_s, 0.1)
        nod_rep = st.slider("Repeated nods within 8 s", 2, 6,
                            DEFAULT_SETTINGS.nod_repeat_count, 1)

    st.divider()
    if processor is not None:
        if st.button("🧹 Clear event log", width="stretch"):
            processor.events.clear()
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["Timestamp", "Event", "Status", "Risk"])
        writer.writeheader()
        writer.writerows(reversed(processor.events.all()))
        st.download_button("⬇️ Download event log (CSV)", buf.getvalue(),
                           file_name="driveguard_events.csv", mime="text/csv",
                           width="stretch")
    st.caption("Video is processed in real time and never stored. "
               + ("TURN relay configured." if has_turn_server() else "Using STUN only."))

settings: Settings = DEFAULT_SETTINGS.updated(
    sound_enabled=sound, show_landmarks=show_lm, mirror_view=mirror,
    low_light_enhancement=low_light, auto_calibrate=auto_cal, ear_threshold=ear_thr,
    eye_closed_warning_s=eye_warn, eye_closed_critical_s=max(eye_crit, eye_warn),
    mar_threshold=mar_thr, yawn_min_duration_s=yawn_dur, yawn_frequent_count=yawn_freq,
    nod_pitch_threshold_deg=nod_deg, nod_sustained_s=nod_sus, nod_repeat_count=nod_rep,
)
if processor is not None:
    processor.update_settings(settings)


# ------------------------------------------------------------------ render helpers
CONNECT_TIMEOUT_S = 20.0


def connection_phase(ctx, snap: Snapshot | None) -> str:
    """One of: error, live, stalled, connecting, failed, stopped."""
    if init_error:
        return "error"
    playing = bool(ctx and ctx.state.playing)
    signalling = bool(ctx and ctx.state.signalling)
    if not (playing or signalling):
        # The browser stopped the stream: never show the last frames as live.
        st.session_state.pop("connect_since", None)
        return "stopped"
    if snap is not None and snap.live:
        st.session_state.pop("connect_since", None)
        return "live"
    if playing and snap is not None and snap.stream_open:
        return "stalled"
    since = st.session_state.setdefault("connect_since", time.monotonic())
    return "failed" if time.monotonic() - since > CONNECT_TIMEOUT_S else "connecting"


def render_header(phase: str) -> str:
    label, dot = {
        "live": ("MONITORING ACTIVE", "ok"),
        "connecting": ("CONNECTING CAMERA", "warn"),
        "stalled": ("VIDEO STREAM LOST", "danger"),
        "failed": ("CONNECTION FAILED", "danger"),
        "error": ("MODEL ERROR", "danger"),
        "stopped": ("STANDBY", "idle"),
    }[phase]
    return html(f"""
    <div class="dg-header">
      <div class="dg-brand"><div class="dg-logo">🛡️</div>
        <div><div class="dg-title">DRIVEGUARD</div>
        <div class="dg-sub">Real-Time Driver Drowsiness Monitoring System</div></div></div>
      <div class="dg-pill"><span class="dot {dot}"></span>SYSTEM: {label}</div>
    </div>""")


def card(label: str, value: str, sub: str, state: str, bar: float | None = None,
         bar_color: str = "#22c55e", extra_cls: str = "") -> str:
    bar_html = ""
    if bar is not None:
        bar_html = (f'<div class="bar"><i style="width:{max(0, min(bar, 1)) * 100:.0f}%;'
                    f'background:{bar_color}"></i></div>')
    return (f'<div class="card {state} {extra_cls}"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div>{bar_html}</div>')


def render_metrics(report: FrameReport | None, live: bool, s: Settings) -> str:
    na = "—"
    if not live or report is None:
        cards = [card("EYE STATUS", na, "Camera off", "idle"),
                 card("EYE CLOSURE DURATION", na, "Camera off", "idle"),
                 card("YAWNING STATUS", na, "Camera off", "idle"),
                 card("TOTAL YAWNS", str(report.total_yawns if report else 0),
                      "Last session", "idle"),
                 card("HEAD POSITION", na, "Camera off", "idle")]
        risk_html = card("DROWSINESS RISK", na, "Start the camera to begin monitoring",
                         "idle", extra_cls="risk")
        return f'<div class="grid">{"".join(cards)}{risk_html}</div>'

    eye, yawn, head, a = report.eye, report.yawn, report.head, report.assessment
    face = report.face_detected
    nf = "NO FACE"
    nf_sub = "No Face Detected"

    if eye and face:
        state = "danger" if eye.prolonged else ("warn" if eye.closed else "ok")
        c_eye = card("EYE STATUS", "CLOSED" if eye.closed else "OPEN",
                     f"EAR {eye.ear:.3f} · threshold {eye.threshold:.3f}", state)
        d = eye.closed_duration
        dstate = "danger" if eye.critical else ("warn" if eye.prolonged else
                                                ("ok" if d == 0 else "warn"))
        color = "#ef4444" if eye.critical else "#facc15" if eye.prolonged else "#22c55e"
        c_dur = card("EYE CLOSURE DURATION", f"{d:.1f} s",
                     f"Warn ≥{s.eye_closed_warning_s:.1f}s · High ≥{s.eye_closed_critical_s:.1f}s"
                     f" · Blinks {eye.blink_count}", dstate,
                     bar=d / max(s.eye_closed_critical_s, 0.1), bar_color=color)
    else:
        c_eye = card("EYE STATUS", nf, nf_sub, "idle")
        c_dur = card("EYE CLOSURE DURATION", na, nf_sub, "idle")

    if yawn and face:
        c_yawn = card("YAWNING STATUS", "DETECTED" if yawn.detected else "NOT DETECTED",
                      f"MAR {yawn.mar:.2f} · threshold {s.mar_threshold:.2f}"
                      + (f" · open {yawn.open_duration:.1f}s" if yawn.mouth_open else ""),
                      "warn" if yawn.detected else "ok",
                      bar=yawn.mar / max(s.mar_threshold * 1.4, 0.1),
                      bar_color="#facc15" if yawn.mouth_open else "#38bdf8")
    else:
        c_yawn = card("YAWNING STATUS", nf if not face else na, nf_sub, "idle")
    recent = yawn.recent_yawns if yawn else 0
    c_count = card("TOTAL YAWNS", str(report.total_yawns),
                   f"{recent} in last {s.yawn_window_s / 60:.0f} min"
                   + (" · FREQUENT" if yawn and yawn.frequent else ""),
                   "warn" if yawn and yawn.frequent else ("ok" if face else "idle"))

    if report.calibrating and face:
        c_head = card("HEAD POSITION", "CALIBRATING",
                      f"Look ahead · {report.calibration_progress * 100:.0f}%", "idle",
                      bar=report.calibration_progress, bar_color="#38bdf8")
    elif head:
        hstate = "danger" if head.nodding else ("warn" if head.head_down else "ok")
        sub = f"Pitch {head.pitch_delta:+.1f}° vs neutral"
        if head.head_down:
            sub += f" · down {head.down_duration:.1f}s"
        if head.recent_dips:
            sub += f" · dips {head.recent_dips}"
        c_head = card("HEAD POSITION", "NODDING" if head.nodding else "NORMAL", sub, hstate,
                      bar=max(head.pitch_delta, 0) / max(s.nod_pitch_threshold_deg * 1.5, 1),
                      bar_color="#ef4444" if head.nodding else "#facc15"
                      if head.head_down else "#22c55e")
    else:
        c_head = card("HEAD POSITION", nf, nf_sub, "idle")

    rstate = {LOW: "ok", MODERATE: "warn", HIGH: "danger"}[a.risk]
    chips = "".join(
        f'<span class="chip {"on" if key in a.indicators else ""}">{name}</span>'
        for key, name in (("eyes", "EYE CLOSURE"), ("yawn", "YAWNING"), ("head", "NODDING")))
    risk_html = html(f"""
    <div class="card risk {rstate}">
      <div class="row"><div><div class="lbl">DROWSINESS RISK</div>
      <div class="val">{a.risk}</div></div><div class="chips">{chips}</div></div>
      <div class="gauge"><div class="mk" style="left:calc({a.score:.0f}% - 2px)"></div></div>
      <div class="sub" style="margin-top:8px">Active indicators: {len(a.indicators)} / 3
      · score {a.score:.0f}</div>
    </div>""")
    return f'<div class="grid">{c_eye}{c_dur}{c_yawn}{c_count}{c_head}{risk_html}</div>'


ICONS = {"ok": "✅", "info": "ℹ️", "warning": "⚠️", "danger": "🚨"}
PHASE_ALERTS = {
    "error": ("danger", "Detection engine unavailable - see the video panel for details"),
    "stopped": ("info", "Monitoring paused - press Start Camera and allow camera access"),
    "connecting": ("info", "Connecting to your camera..."),
    "stalled": ("danger", "Video stream lost - camera disconnected or connection dropped"),
    "failed": ("danger", "WebRTC connection could not be established (see help below)"),
}


def render_alerts(snap: Snapshot | None, phase: str) -> str:
    if phase != "live" or snap is None or snap.report is None:
        items = [PHASE_ALERTS[phase]]
    else:
        items = list(snap.report.assessment.alerts)
        if snap.error and snap.last_frame_age < 1.0:
            items.append(("danger", snap.error))
    rows = "".join(f'<div class="alert {sev}">{ICONS.get(sev, "")} {escape(text)}</div>'
                   for sev, text in items[:5])
    return f'<div class="alerts">{rows}</div>'


def fmt_dur(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render_stats(snap: Snapshot | None, live: bool) -> str:
    report = snap.report if snap else None
    dur = time.monotonic() - snap.stream_started if (live and snap.stream_started) else 0
    blinks = report.total_blinks if report else 0
    items = [("SESSION", fmt_dur(dur) if live else "--:--"),
             ("ALARMS", snap.alarm_count if snap else 0),
             ("BLINKS", blinks), ("PEAK RISK", snap.peak_risk if snap else LOW)]
    return '<div class="stats">' + "".join(
        f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>'
        for k, v in items) + "</div>"


def render_status(snap: Snapshot | None, phase: str, s: Settings) -> str:
    tags = []
    if phase == "live":
        report = snap.report
        tags.append('<span class="dot ok"></span> <b>Processing live</b>')
        tags.append(f"<b>{snap.fps:.1f}</b> FPS · {snap.process_ms:.0f} ms/frame")
        if snap.resolution:
            tags.append(f"Browser camera · {snap.resolution[0]}×{snap.resolution[1]}")
        if not report.face_detected:
            tags.append('<span class="dot warn"></span> <b>No Face Detected</b>')
        elif report.face_count > 1:
            tags.append(f'<span class="dot warn"></span> {report.face_count} faces · '
                        '<b>tracking primary (largest) face only</b>')
        else:
            tags.append('<span class="dot ok"></span> Face locked')
        if report.low_light:
            tags.append("🌙 Low-light enhancement on")
        tags.append("🔊 Alarm armed" if s.sound_enabled else "🔇 Sound off")
        if report.assessment.risk == HIGH and s.sound_enabled:
            tags.append('<span class="dot danger"></span> <b>ALARM SOUNDING</b>')
    elif phase == "connecting":
        tags.append('<span class="dot warn"></span> Waiting for camera permission / '
                    'establishing WebRTC connection...')
    elif phase == "stalled":
        tags.append('<span class="dot danger"></span> <b>No frames received for '
                    f'{snap.last_frame_age:.0f}s</b> - camera disconnected or network dropped. '
                    'Press Stop Camera, then Start Camera.')
    elif phase == "failed":
        tags.append('<span class="dot danger"></span> <b>Connection failed.</b> Your network '
                    'may block peer-to-peer video - a TURN server is required (see README).')
    elif phase == "error":
        tags.append('<span class="dot danger"></span> Detection engine unavailable')
    else:
        tags.append('<span class="dot idle"></span> Camera stopped - no video is being '
                    'processed')
    return '<div class="status-line">' + "".join(
        f'<span class="tag">{t}</span>' for t in tags) + "</div>"


def render_events(proc: StreamProcessor | None) -> str:
    events = proc.events.latest(12) if proc else []
    if not events:
        return '<div class="empty">No events yet - events appear here as they are detected.</div>'
    rows = "".join(
        f'<tr><td class="ts">{e["Timestamp"]}</td><td><b>{escape(e["Event"])}</b></td>'
        f'<td>{escape(e["Status"])}</td>'
        f'<td><span class="badge {e["Risk"]}">{e["Risk"]}</span></td></tr>' for e in events)
    return ('<table class="ev"><thead><tr><th>TIMESTAMP</th><th>EVENT TYPE</th>'
            f'<th>DETECTION STATUS</th><th>RISK LEVEL</th></tr></thead><tbody>{rows}'
            '</tbody></table>')


def error_panel(message: str) -> str:
    return html(f"""<div class="cam-off cam-err"><div class="big">⚠️</div>
        <div class="t">Detection engine unavailable</div>
        <div class="s">{escape(message)}</div></div>""")


# ------------------------------------------------------------------------ layout
TRANSLATIONS = {
    "start": "▶ Start Camera",
    "stop": "■ Stop Camera",
    "select_device": "Select camera",
    "media_api_not_available": "Camera API not available. Open this page over HTTPS "
                               "(or on localhost) in a modern browser.",
    "device_ask_permission": "Please allow camera access in your browser's permission prompt.",
    "device_not_available": "No usable webcam: none is connected, or another app (Zoom, "
                            "Teams, another tab) is using it. Fix that and reload the page.",
    "device_access_denied": "Camera permission denied. Click the camera/lock icon in the "
                            "address bar, allow camera access, then reload the page.",
}
MEDIA_CONSTRAINTS = {
    "video": {"width": {"ideal": 640}, "height": {"ideal": 480},
              "frameRate": {"ideal": 20, "max": 30}},
    "audio": False,
}

header_slot = st.container()
left, right = st.columns([1.5, 1], gap="large")
ctx = None
with left:
    st.markdown('<div class="sec">Live camera feed</div>', unsafe_allow_html=True)
    if processor is None:
        st.markdown(error_panel(init_error or "Unknown error"), unsafe_allow_html=True)
    else:
        ctx = webrtc_streamer(
            key="driveguard",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=get_rtc_configuration(),
            media_stream_constraints=MEDIA_CONSTRAINTS,
            video_frame_callback=processor.process_frame,
            async_processing=True,
            translations=TRANSLATIONS,
            video_html_attrs={"autoPlay": True, "controls": False, "muted": True,
                              "playsInline": True,
                              "style": {"width": "100%", "borderRadius": "14px"}},
        )
        st.button("⟳ Recalibrate", on_click=processor.request_recalibration,
                  disabled=not ctx.state.playing,
                  help="Look straight ahead with eyes open for 2 s after clicking.")
    status_slot = st.container()
    with st.expander("Camera not starting? Troubleshooting"):
        st.markdown(
            "- **Allow camera access** when the browser asks. If you blocked it, click the "
            "camera/lock icon in the address bar, allow the camera and reload.\n"
            "- Close other apps that may be using the webcam (Zoom, Teams, other tabs).\n"
            "- The page must be opened over **HTTPS** (Streamlit Cloud does this) or on "
            "`localhost`.\n"
            "- If it stays on *Connecting* or shows *Connection failed*, your network "
            "blocks direct WebRTC traffic: the app owner must configure a **TURN server** "
            "(see README). Trying another network (e.g. phone hotspot) also helps.")
with right:
    st.markdown('<div class="sec">Detection metrics</div>', unsafe_allow_html=True)
    right_slot = st.container()

st.markdown('<div class="sec" style="margin-top:22px">Event history</div>',
            unsafe_allow_html=True)
events_slot = st.container()

# Reflect a stop that happened in the browser (STOP button / closed stream).
if processor is not None and ctx is not None and not ctx.state.playing:
    processor.mark_stream_ended("Camera stopped")

active = bool(ctx and (ctx.state.playing or ctx.state.signalling))
FAST = 0.3 if active else None    # metric cards; live refresh only while a stream is up
MEDIUM = 0.5 if active else None  # header pill / status line
SLOW = 1.0 if active else None    # event table


def current_snapshot() -> Snapshot | None:
    return processor.snapshot() if processor is not None else None


@st.fragment(run_every=MEDIUM)
def header_fragment() -> None:
    snap = current_snapshot()
    st.markdown(render_header(connection_phase(ctx, snap)), unsafe_allow_html=True)


@st.fragment(run_every=MEDIUM)
def status_fragment() -> None:
    snap = current_snapshot()
    phase = connection_phase(ctx, snap)
    if phase == "stalled" and processor is not None:
        processor.mark_stream_ended("Video stream lost (camera disconnected or network)")
    st.markdown(render_status(snap, phase, settings), unsafe_allow_html=True)


@st.fragment(run_every=FAST)
def panels_fragment() -> None:
    snap = current_snapshot()
    phase = connection_phase(ctx, snap)
    live = phase == "live"
    report = snap.report if snap else None
    st.markdown(render_metrics(report, live, settings), unsafe_allow_html=True)
    st.markdown('<div class="sec" style="margin-top:16px">Alerts</div>',
                unsafe_allow_html=True)
    st.markdown(render_alerts(snap, phase), unsafe_allow_html=True)
    st.markdown(render_stats(snap, live), unsafe_allow_html=True)
    # Hidden marker polled by the browser alarm widget in the sidebar. It is ALWAYS
    # rendered (only its class changes): adding/removing an element inside this
    # fragment was found to restart the WebRTC component and drop the video stream.
    alarm_on = live and settings.sound_enabled and report.assessment.risk == HIGH
    st.markdown(f'<span class="{ALARM_MARKER_CLASS if alarm_on else "dg-alarm-off"}">'
                '&#8203;</span>', unsafe_allow_html=True)


@st.fragment(run_every=SLOW)
def events_fragment() -> None:
    st.markdown(render_events(processor), unsafe_allow_html=True)


with header_slot:
    header_fragment()
with status_slot:
    status_fragment()
with right_slot:
    panels_fragment()
with events_slot:
    events_fragment()
