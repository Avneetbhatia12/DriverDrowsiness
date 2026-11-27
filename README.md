# DRIVEGUARD — Real-Time Driver Drowsiness Monitoring System

A real-time webcam dashboard that monitors a driver's face and estimates drowsiness from
three signals:

| Signal | Method | Shown as |
|---|---|---|
| Eye closure | Eye Aspect Ratio (EAR) from 12 eye landmarks, timed against blink length | OPEN / CLOSED + closure duration |
| Yawning | Mouth Aspect Ratio (MAR) from inner-lip landmarks, sustained-opening rule | DETECTED / NOT DETECTED + yawn count |
| Head nodding | Head pose from `cv2.solvePnP` (6 landmarks) → pitch vs. calibrated neutral | NORMAL / NODDING |

The three indicators are combined by a rule-based engine into **LOW / MODERATE / HIGH**
risk. An audible alarm loops while risk is HIGH and stops when you return to a safe state.

No model training and no datasets. Landmarks come from MediaPipe's pre-trained Face
Landmarker (478 points); everything else is geometry and timing rules.

---

## Quick start (Windows, macOS, Linux)

Requires **Python 3.9 – 3.12** (MediaPipe does not support newer Python versions yet).

```bash
cd driver-drowsiness-detection

# 1. Create and activate a virtual environment
python -m venv .venv                 # Windows with several Pythons: py -3.12 -m venv .venv
.venv\Scripts\activate               # Windows
# source .venv/bin/activate          # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard (opens http://localhost:8501 in your browser)
streamlit run app.py
```

Then:

1. Click **▶ Start Camera**. The webcam turns on within 1–3 seconds.
2. Sit facing the camera, look ahead with your eyes open for about 2 seconds
   while DriveGuard calibrates (it learns your open-eye EAR and neutral head pitch).
3. Monitoring is now live. To try it out: close your eyes for over 2 s, yawn, or let your
   head drop forward.
4. Click **■ Stop Camera** to stop. The webcam is released right away.

> **On this machine** a ready-to-use environment was already created at `.venv`
> (Python 3.12), so you can run `.venv\Scripts\streamlit run app.py` directly.

The face model `assets/face_landmarker.task` (3.7 MB, official MediaPipe file) is already
in the project. If it is ever deleted, it is downloaded automatically on first start.
`assets/alarm.wav` is regenerated automatically if it is missing.

---

## Dashboard

- **Header:** DRIVEGUARD branding and a live system status pill (Standby / Initialising /
  Monitoring Active / Camera Error).
- **Live camera feed:** the real annotated webcam stream, showing the face box (coloured
  by risk), landmarks, eye contours (green open / red closed), lip contours (yellow when
  open, red while yawning), a nose-direction line for head pose, and live EAR, MAR, pitch
  and FPS readouts. Below it is a status line with FPS, camera backend, face lock and alarm state.
- **Detection metrics:** Eye Status, Eye Closure Duration, Yawning Status, Total Yawns,
  Head Position, and Drowsiness Risk (with a gauge and active-indicator chips).
- **Alerts:** colour-coded messages: *All systems normal*, *Prolonged eye closure
  detected*, *Yawning detected*, *Head nodding detected*, *HIGH DROWSINESS RISK: PLEASE
  TAKE A BREAK!*, *No Face Detected*.
- **Session stats:** session time, number of alarms, blinks, peak risk.
- **Event history:** a table of the latest events (timestamp, event type, detection status,
  risk level). The sidebar can export the full log to CSV.
- **Sidebar:** sound on/off, landmark overlay, mirror view, low-light enhancement,
  auto-calibration, live-tunable thresholds, and a **Test alarm** button.

---

## Detection logic

All thresholds live in [config.py](config.py) and most can also be changed live in the sidebar.

**Eyes:** EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|), averaged over both eyes and lightly smoothed.
- The closed threshold is personal: 72% of your calibrated open-eye EAR, clamped to
  0.13–0.30. Turn auto-calibration off to use a fixed threshold (default 0.21).
- A closure under **1.0 s** counts as a normal blink and is never treated as drowsiness.
- A closure of **≥ 1.0 s** is a *prolonged closure* indicator (MODERATE).
- A closure of **≥ 2.0 s** escalates to **HIGH** on its own.

**Yawning:** MAR = mean of three inner-lip vertical gaps / mouth width.
- A yawn needs MAR **> 0.55** held for **≥ 1.2 s**. Talking and short openings are ignored.
- Hysteresis (it ends below 80% of the threshold) makes sure each yawn is counted once.
- 3 or more yawns within 2 minutes count as *frequent yawning*, which is an indicator on its own.

**Head nodding:** `solvePnP` against a generic 3D face gives pitch. The pitch is compared
with your calibrated neutral, which also slowly follows gradual posture drift.
- *Sustained:* head **≥ 15°** below neutral for **≥ 1.2 s**.
- *Repeated:* 3 distinct downward dips within 8 s.
- Quick glances down and small natural movements are ignored.
- If a deep nod makes the face drop out of view, the head-down timer keeps running.

**Risk fusion**
- **HIGH:** 2 or more indicators at once, or eye closure ≥ 2.0 s.
- **MODERATE:** 1 indicator.
- **LOW:** no indicators.

Each level is held briefly after its cause clears (HIGH for 2 s, MODERATE for 1.5 s), so
the display and the alarm don't flicker.

**Alarm:** starts once when risk enters HIGH and loops (it is not re-triggered every frame).
It stops as soon as risk leaves HIGH, or when sound is switched off. It uses pygame, with
Windows `winsound` as a fallback.

---

## Robustness

- **Camera:** tries several backends (DirectShow → MSMF on Windows, AVFoundation on macOS,
  V4L2 on Linux). Permission or busy-camera errors show up as a clear message in the video panel.
- **Disconnects:** if the camera stops delivering frames, DriveGuard tries to reconnect 3
  times, then stops cleanly with an error instead of crashing.
- **Threading:** a background thread owns the camera, so changing a setting never reopens
  the webcam.
- **Cleanup:** the camera is always released on Stop, on errors, on app exit, and after
  15 s if the browser tab is closed. Refreshing the page hands the camera to the new session.
- **Multiple faces:** the largest face (the driver) is tracked. The video and status line
  show "N faces – tracking primary only".
- **Low light:** CLAHE contrast enhancement is applied automatically to dark frames before
  landmark detection.

---

## Project structure

```
driver-drowsiness-detection/
├── app.py                     # Streamlit dashboard (UI + live render loop)
├── config.py                  # All thresholds / defaults
├── detection/
│   ├── face_landmarks.py      # MediaPipe Face Landmarker (Tasks API) wrapper
│   ├── eye_detection.py       # EAR + closure timing
│   ├── yawn_detection.py      # MAR + sustained-yawn events
│   ├── head_pose.py           # solvePnP head pose + nodding detection
│   ├── drowsiness_logic.py    # rule-based risk fusion + alert messages
│   └── analyzer.py            # per-frame pipeline, calibration, events, overlay
├── utils/
│   ├── camera.py              # webcam access, backend fallback, safe release
│   ├── alerts.py              # alarm player, alarm.wav generator, event log
│   └── monitor.py             # background monitoring engine (thread)
├── assets/
│   ├── face_landmarker.task   # pre-trained MediaPipe landmark model
│   └── alarm.wav              # generated two-tone alarm
├── tests/test_logic.py        # timeline simulations of the detection rules
├── .streamlit/config.toml     # dark theme
└── requirements.txt
```

Run the logic tests with `python tests/test_logic.py`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Unable to access camera" | Close other apps using the webcam. On Windows, go to Settings → Privacy & security → Camera and turn on *Let desktop apps access your camera*. To use a different webcam, change `camera_index` in [config.py](config.py) (0 = default). |
| `pip install mediapipe` fails | Your Python is too new. Use Python 3.12 (`py -3.12 -m venv .venv`). |
| No sound | Click **Test alarm** in the sidebar and check the system volume. The sidebar shows the audio backend in use. The sound plays on the computer running `streamlit`. |
| Eyes flagged closed while open | Click **⟳ Recalibrate** while looking ahead with your eyes open, or lower the manual EAR threshold. |
| Nodding triggers too easily | Raise the *Downward pitch threshold* or the *Sustained head-down time* in the sidebar. |

> DriveGuard is a demonstration and driver-assistance aid, not a certified safety system.
> Never rely on it instead of proper rest.
