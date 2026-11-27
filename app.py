"""DRIVEGUARD - Real-Time Driver Drowsiness Monitoring dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import csv
import io
import os
import time
from html import escape

# Quieter console: hide OpenCV probe warnings and MediaPipe/TFLite info logs.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import streamlit as st  # noqa: E402

from config import DEFAULT_SETTINGS, Settings
from detection.analyzer import FrameReport
from detection.drowsiness_logic import HIGH, LOW, MODERATE
from utils.monitor import ERROR, RUNNING, STARTING, STOPPED, MonitorEngine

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


# ------------------------------------------------------------------ engine/session
def get_engine() -> MonitorEngine:
    if "engine" not in st.session_state:
        st.session_state.engine = MonitorEngine(DEFAULT_SETTINGS)
    return st.session_state.engine


engine = get_engine()

# ------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    sound = st.toggle("🔊 Audible alarm", value=True,
                      help="Plays a looping alarm while risk is HIGH; stops when safe.")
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
    c1, c2 = st.columns(2)
    if c1.button("🔔 Test alarm", width="stretch"):
        if not engine.alarm.test():
            st.toast(engine.alarm.error or "Alarm is currently playing", icon="⚠️")
    if c2.button("🧹 Clear log", width="stretch"):
        engine.events.clear()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Timestamp", "Event", "Status", "Risk"])
    writer.writeheader()
    writer.writerows(reversed(engine.events.all()))
    st.download_button("⬇️ Download event log (CSV)", buf.getvalue(),
                       file_name="driveguard_events.csv", mime="text/csv", width="stretch")
    st.caption(f"Audio backend: {engine.alarm.backend}")
    if engine.alarm.error:
        st.caption(f"⚠️ {engine.alarm.error}")

settings: Settings = DEFAULT_SETTINGS.updated(
    sound_enabled=sound, show_landmarks=show_lm, mirror_view=mirror,
    low_light_enhancement=low_light, auto_calibrate=auto_cal, ear_threshold=ear_thr,
    eye_closed_warning_s=eye_warn, eye_closed_critical_s=max(eye_crit, eye_warn),
    mar_threshold=mar_thr, yawn_min_duration_s=yawn_dur, yawn_frequent_count=yawn_freq,
    nod_pitch_threshold_deg=nod_deg, nod_sustained_s=nod_sus, nod_repeat_count=nod_rep,
)
engine.update_settings(settings)


# ------------------------------------------------------------------ render helpers
def render_header() -> str:
    status = engine.status if engine.running or engine.status == ERROR else STOPPED
    label, dot = {
        RUNNING: ("MONITORING ACTIVE", "ok"),
        STARTING: ("INITIALISING CAMERA", "warn"),
        ERROR: ("CAMERA ERROR", "danger"),
        STOPPED: ("STANDBY", "idle"),
    }[status]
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


def render_metrics(report: FrameReport | None, live: bool) -> str:
    s = engine.settings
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
    count = report.total_yawns
    recent = yawn.recent_yawns if yawn else 0
    c_count = card("TOTAL YAWNS", str(count),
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


def render_alerts(report: FrameReport | None, live: bool) -> str:
    if engine.status == ERROR and not engine.running:
        items = [("danger", "Camera error - see the video panel for details")]
    elif not live or report is None:
        items = [("info", "Monitoring paused - press Start Camera")]
    else:
        items = report.assessment.alerts
    rows = "".join(f'<div class="alert {sev}">{ICONS.get(sev, "")} {escape(text)}</div>'
                   for sev, text in items[:5])
    return f'<div class="alerts">{rows}</div>'


def fmt_dur(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render_stats(report: FrameReport | None, live: bool) -> str:
    dur = time.monotonic() - engine.started_at if (live and engine.started_at) else 0
    blinks = report.total_blinks if report else 0
    items = [("SESSION", fmt_dur(dur) if live else "--:--"), ("ALARMS", engine.alarm_count),
             ("BLINKS", blinks), ("PEAK RISK", engine.peak_risk)]
    return '<div class="stats">' + "".join(
        f'<div class="stat"><div class="k">{k}</div><div class="v">{v}</div></div>'
        for k, v in items) + "</div>"


def render_status(report: FrameReport | None) -> str:
    tags = []
    if engine.status == STARTING:
        tags.append('<span class="dot warn"></span> Opening camera...')
    elif engine.running:
        tags.append(f'<span class="dot ok"></span> <b>Processing live</b>')
        tags.append(f"<b>{engine.fps:.1f}</b> FPS")
        if engine.camera_backend:
            tags.append(f"Camera #{engine.settings.camera_index} · {engine.camera_backend}")
        if report is not None:
            if not report.face_detected:
                tags.append('<span class="dot warn"></span> <b>No Face Detected</b>')
            elif report.face_count > 1:
                tags.append(f'<span class="dot warn"></span> {report.face_count} faces · '
                            '<b>tracking primary (largest) face only</b>')
            else:
                tags.append('<span class="dot ok"></span> Face locked')
            if report.low_light:
                tags.append("🌙 Low-light enhancement on")
        tags.append("🔊 Alarm armed" if engine.settings.sound_enabled else "🔇 Sound off")
        if engine.alarm.playing:
            tags.append('<span class="dot danger"></span> <b>ALARM SOUNDING</b>')
    else:
        tags.append('<span class="dot idle"></span> Camera stopped')
    return '<div class="status-line">' + "".join(
        f'<span class="tag">{t}</span>' for t in tags) + "</div>"


def render_events() -> str:
    events = engine.events.latest(12)
    if not events:
        return '<div class="empty">No events yet - events appear here as they are detected.</div>'
    rows = "".join(
        f'<tr><td class="ts">{e["Timestamp"]}</td><td><b>{escape(e["Event"])}</b></td>'
        f'<td>{escape(e["Status"])}</td>'
        f'<td><span class="badge {e["Risk"]}">{e["Risk"]}</span></td></tr>' for e in events)
    return ('<table class="ev"><thead><tr><th>TIMESTAMP</th><th>EVENT TYPE</th>'
            f'<th>DETECTION STATUS</th><th>RISK LEVEL</th></tr></thead><tbody>{rows}'
            '</tbody></table>')


def camera_off_panel() -> str:
    if engine.status == ERROR and engine.error:
        return html(f"""<div class="cam-off cam-err"><div class="big">📷</div>
            <div class="t">Camera unavailable</div><div class="s">{escape(engine.error)}</div>
            </div>""")
    return html("""<div class="cam-off"><div class="big">📷</div>
        <div class="t">Camera is off</div>
        <div class="s">Press <b>Start Camera</b> to begin real-time monitoring.
        Sit facing the camera and look ahead for ~2 seconds while DriveGuard calibrates.</div>
        </div>""")


# ------------------------------------------------------------------------ layout
header_ph = st.empty()
header_ph.markdown(render_header(), unsafe_allow_html=True)

left, right = st.columns([1.5, 1], gap="large")
with left:
    st.markdown('<div class="sec">Live camera feed</div>', unsafe_allow_html=True)
    b1, b2, b3, _ = st.columns([1, 1, 1, 1.4])
    b1.button("▶ Start Camera", type="primary", width="stretch",
              disabled=engine.running, on_click=engine.start)
    b2.button("■ Stop Camera", width="stretch", disabled=not engine.running,
              on_click=engine.stop)
    b3.button("⟳ Recalibrate", width="stretch", disabled=not engine.running,
              on_click=engine.recalibrate)
    video_ph = st.empty()
    status_ph = st.empty()
with right:
    st.markdown('<div class="sec">Detection metrics</div>', unsafe_allow_html=True)
    metrics_ph = st.empty()
    st.markdown('<div class="sec" style="margin-top:16px">Alerts</div>', unsafe_allow_html=True)
    alerts_ph = st.empty()
    stats_ph = st.empty()

st.markdown('<div class="sec" style="margin-top:22px">Event history</div>',
            unsafe_allow_html=True)
events_ph = st.empty()


def paint_panels(report: FrameReport | None, live: bool) -> None:
    header_ph.markdown(render_header(), unsafe_allow_html=True)
    metrics_ph.markdown(render_metrics(report, live), unsafe_allow_html=True)
    alerts_ph.markdown(render_alerts(report, live), unsafe_allow_html=True)
    stats_ph.markdown(render_stats(report, live), unsafe_allow_html=True)
    status_ph.markdown(render_status(report), unsafe_allow_html=True)


if engine.running:
    # Live loop: pull the newest processed frame + report from the worker thread.
    last_frame_id, last_panel_t, last_events_v = -1, 0.0, -1
    showing_placeholder = False
    while engine.running:
        engine.heartbeat()
        frame, report, fid = engine.snapshot()
        if frame is not None and fid != last_frame_id:
            video_ph.image(frame, channels="RGB", width="stretch", output_format="JPEG")
            last_frame_id = fid
            showing_placeholder = False
        elif frame is None and not showing_placeholder:
            video_ph.markdown(html("""<div class="cam-off"><div class="big">⏳</div>
                <div class="t">Starting camera...</div>
                <div class="s">Loading the face landmark model and opening the webcam.</div>
                </div>"""), unsafe_allow_html=True)
            showing_placeholder = True
        now = time.monotonic()
        if now - last_panel_t >= 0.12:
            paint_panels(report, live=report is not None)
            last_panel_t = now
        if engine.events.version != last_events_v:
            events_ph.markdown(render_events(), unsafe_allow_html=True)
            last_events_v = engine.events.version
        time.sleep(0.025)
    # Worker stopped on its own (error / disconnect): redraw in the stopped state.
    st.rerun()
else:
    _, last_report, _ = engine.snapshot()
    video_ph.markdown(camera_off_panel(), unsafe_allow_html=True)
    paint_panels(last_report, live=False)
    events_ph.markdown(render_events(), unsafe_allow_html=True)
