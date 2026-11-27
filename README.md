# DRIVEGUARD — Real-Time Driver Drowsiness Monitoring System

A real-time web dashboard that watches a driver's face through **their own webcam, in
the browser**, and estimates drowsiness from three signals:

| Signal | Method | Shown as |
|---|---|---|
| Eye closure | Eye Aspect Ratio (EAR) from 12 eye landmarks, timed against blink length | OPEN / CLOSED + closure duration |
| Yawning | Mouth Aspect Ratio (MAR) from inner-lip landmarks, sustained-opening rule | DETECTED / NOT DETECTED + yawn count |
| Head nodding | Head pose from `cv2.solvePnP` (6 landmarks) → pitch vs. calibrated neutral | NORMAL / NODDING |

A rule-based engine combines the three indicators into **LOW / MODERATE / HIGH** risk.
While risk is HIGH, an alarm sound loops **in the visitor's browser**.

No model training and no datasets. Landmarks come from MediaPipe's pre-trained Face
Landmarker (`assets/face_landmarker.task`); everything else is geometry and timing rules.

---

## How it works

```
Visitor's browser                                  Streamlit server
─────────────────                                  ────────────────
webcam ──getUserMedia──► WebRTC (streamlit-webrtc) ──► video_frame_callback (worker thread)
                                                       │  MediaPipe landmarks → EAR / MAR / pitch
                                                       │  → risk logic → annotated frame
annotated video ◄──────────── WebRTC ◄─────────────────┘
dashboard cards ◄── st.fragment refresh (0.3 s) ◄── lock-protected snapshot
alarm.wav (plays locally) ◄── hidden marker while risk is HIGH
```

- The server **never opens a camera**. The browser captures the webcam and streams it over
  WebRTC. Each frame is analysed and the annotated frame is streamed back.
- The video callback never calls Streamlit. It updates shared state under a
  `threading.Lock`. Small dashboard fragments read a snapshot every 0.3 s while a stream is
  active, so there are no full-page reruns and no busy waiting.
- Each visitor session gets one MediaPipe detector, reused for every frame.
- Video frames are processed in memory and never stored.

---

## Run locally

Requires **Python 3.9 – 3.12** (MediaPipe has no wheels for newer Pythons). 3.12 is recommended.

```bash
cd driver-drowsiness-detection

python -m venv .venv          # Windows with several Pythons: py -3.12 -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

Browsers only allow camera access on **HTTPS or `localhost`**, so open the `localhost` URL,
not the "Network URL", when testing on your own machine.

### Test webcam access

1. Click **▶ Start Camera** (inside the video panel). The browser asks for camera permission;
   click **Allow**.
2. The header changes to **SYSTEM: MONITORING ACTIVE** and the annotated video appears. The
   status line under the video shows FPS, the processing time per frame, and "Face locked".
3. Look ahead with your eyes open for about 2 seconds while it calibrates.
4. In the sidebar, click **🔈 Enable sound** once. You should hear a short test beep.
   Browsers block sound until you interact with the page.
5. Close your eyes for more than 2 s. Risk goes to **HIGH**, the alarm plays, and it stops
   about 2 s after you open your eyes. Yawning and letting your head drop also register.
6. Click **■ Stop Camera**. The header returns to **STANDBY** and processing stops.

### Run the tests

```bash
python tests/test_logic.py              # detection timing rules (blink vs closure, talk vs yawn, nods, risk)
python tests/test_stream_processor.py   # WebRTC frame callback, thread safety, stream end
```

---

## Push to GitHub

`.gitignore` already keeps `.venv/`, `__pycache__/`, logs and `.streamlit/secrets.toml` out
of the repository. `assets/face_landmarker.task` and `assets/alarm.wav` **are** committed,
because the app needs them.

```bash
git add -A
git status                      # check: no .venv, no secrets.toml
git commit -m "Deploy-ready WebRTC version"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git   # first time only
git push -u origin main
```

---

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (see above).
2. Go to <https://share.streamlit.io>, sign in with GitHub, and click **Create app** →
   **Deploy a public app from GitHub**.
3. Select your repository and branch `main`.
4. Set **Main file path** to `app.py`. If the project is in a subfolder of the repo, use
   `driver-drowsiness-detection/app.py`.
5. Open **Advanced settings** → **Python version** → choose **3.12**.
6. Optional: paste TURN credentials into **Secrets** (see the next section).
7. Click **Deploy**. The first build takes a few minutes. `requirements.txt` installs the
   Python packages, and `packages.txt` installs the `libgl1` / `libglib2.0-0` system
   libraries that OpenCV needs on Linux.
8. Open the `https://<your-app>.streamlit.app` URL and test as described above. Streamlit
   Cloud serves over HTTPS, so browsers allow camera access.

Files Streamlit Cloud uses:

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies (Streamlit, streamlit-webrtc, MediaPipe, OpenCV, NumPy, PyAV) |
| `packages.txt` | Debian system libraries needed by OpenCV |
| `.streamlit/config.toml` | Dark theme |
| `assets/face_landmarker.task` | Pre-trained MediaPipe face model, loaded by relative path |

---

## STUN / TURN configuration

WebRTC needs to find a network path between the visitor's browser and the server.

- **STUN (default, already configured):** `stun:stun.l.google.com:19302`. This is enough on
  most home and office networks.
- **TURN (only if needed):** behind strict firewalls or NATs (corporate, university, some
  mobile networks), a direct path is impossible. The app then stays on *Connecting* and
  after about 20 s shows **Connection failed**. A TURN server relays the video in that case.

To add TURN, get credentials from a TURN provider (for example Twilio Network Traversal,
Cloudflare Calls TURN, Metered, or your own coturn server). Then add them as secrets. Never
commit them.

- **On Streamlit Cloud:** App → **Settings** → **Secrets**.
- **Locally:** create `.streamlit/secrets.toml` (git-ignored). See
  [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example).

```toml
[[ice_servers]]
urls = ["turn:YOUR_TURN_HOST:3478", "turns:YOUR_TURN_HOST:443?transport=tcp"]
username = "YOUR_USERNAME"
credential = "YOUR_PASSWORD"
```

You can add several `[[ice_servers]]` blocks. The sidebar footer shows whether a TURN relay
is configured.

---

## Dashboard

- **Header:** DRIVEGUARD branding and a live status pill: Standby, Connecting camera,
  Monitoring active, Video stream lost, Connection failed, or Model error.
- **Live camera feed:** the annotated stream from your webcam. It shows the face box
  (coloured by risk), landmarks, eye contours (green when open, red when closed), lip
  contours (yellow when open, red during a yawn), and a head-direction line. A HUD overlay
  shows EAR, MAR, pitch and FPS. The Start/Stop Camera buttons and camera selector are
  below the video.
- **Detection metrics:** Eye Status, Eye Closure Duration, Yawning Status, Total Yawns,
  Head Position, and Drowsiness Risk. The risk card has a gauge and active-indicator chips.
- **Alerts:** colour-coded messages, for example *All systems normal*, *Prolonged eye
  closure detected*, *Yawning detected*, *Head nodding detected*, *HIGH DROWSINESS RISK:
  PLEASE TAKE A BREAK!*, and *No Face Detected*.
- **Session stats:** session time, number of alarms, blinks, and peak risk.
- **Event history:** the latest events (timestamp in UTC, event type, detection status,
  risk level). You can export the log as CSV from the sidebar.
- **Sidebar:** alarm on/off with the **Enable sound** button, overlay options, auto-
  calibration, and live-tunable thresholds.

---

## Detection logic

All thresholds live in [config.py](config.py). Most can also be changed live in the sidebar.

**Eyes**
- EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|), averaged over both eyes.
- The closed threshold is personal: 72% of your calibrated open-eye EAR, clamped to
  0.13–0.30. With auto-calibration off, a fixed 0.21 is used.
- A closure under **1.0 s** counts as a blink. **≥ 1.0 s** is a *prolonged closure* indicator.
  **≥ 2.0 s** escalates to **HIGH** on its own.

**Yawning**
- MAR = mean of three inner-lip vertical gaps / mouth width.
- A yawn needs MAR **> 0.55** held for **≥ 1.2 s**, so talking and short openings are ignored.
- Each yawn is counted once. **3 yawns within 2 minutes** counts as *frequent yawning*,
  which is an indicator on its own.

**Head nodding**
- `solvePnP` gives the head pitch, which is compared with your calibrated neutral pitch.
  The neutral pitch slowly follows gradual posture drift.
- *Sustained:* the head **≥ 15°** below neutral for **≥ 1.2 s**.
- *Repeated:* 3 distinct dips within 8 s.
- Quick glances down are ignored.

**Risk**
- **HIGH:** 2 or more indicators at once, or an eye closure of ≥ 2.0 s.
- **MODERATE:** 1 indicator.
- **LOW:** no indicators.
- Levels are held briefly after their cause clears (HIGH 2 s, MODERATE 1.5 s), so nothing
  flickers.

**Alarm:** it starts once when risk enters HIGH and loops (it isn't re-triggered every frame),
and it stops when risk leaves HIGH or sound is switched off. It plays through the browser's
audio element, so the sound comes out of the visitor's device.

---

## Project structure

```
driver-drowsiness-detection/
├── app.py                      # Streamlit dashboard + webrtc_streamer + live fragments
├── config.py                   # all thresholds / defaults
├── detection/
│   ├── face_landmarks.py       # MediaPipe Face Landmarker (Tasks API) wrapper
│   ├── eye_detection.py        # EAR + closure timing
│   ├── yawn_detection.py       # MAR + sustained-yawn events
│   ├── head_pose.py            # solvePnP head pose + nodding detection
│   ├── drowsiness_logic.py     # rule-based risk fusion + alert messages
│   └── analyzer.py             # per-frame pipeline, calibration, events, overlay
├── utils/
│   ├── stream_processor.py     # WebRTC frame callback ↔ dashboard (thread-safe)
│   ├── webrtc_config.py        # STUN default + TURN from secrets
│   └── alerts.py               # browser alarm widget, alarm.wav, event log
├── assets/
│   ├── face_landmarker.task    # pre-trained MediaPipe model (required)
│   └── alarm.wav               # alarm sound
├── tests/
│   ├── test_logic.py
│   └── test_stream_processor.py
├── .streamlit/config.toml      # dark theme
├── .streamlit/secrets.toml.example
├── requirements.txt
└── packages.txt                # system libs for Streamlit Cloud
```

---

## Troubleshooting

**Camera**

| Problem | Fix |
|---|---|
| "Camera permission denied" | Click the camera or lock icon in the address bar, allow the camera, and reload the page. |
| "No usable webcam" | Connect a webcam. If one is connected, close other apps or tabs using it (Zoom, Teams, …) and reload. |
| "Camera API not available" | Open the page over HTTPS, or on `http://localhost`, not on a LAN IP over plain HTTP. |
| Stays on *Connecting* → *Connection failed* | Your network blocks direct WebRTC traffic. Configure a TURN server (above), or try another network such as a phone hotspot. |
| *Video stream lost* | The camera was unplugged or the network dropped. Press Stop Camera, then Start Camera. |
| "No Face Detected" | Face the camera, improve the lighting, and stay roughly 40–80 cm away. |
| No sound | Click **Enable sound** in the sidebar (you should hear a beep). Check the tab isn't muted and the site's sound permission is allowed. |
| Eyes flagged closed while open | Click **⟳ Recalibrate** while looking ahead, or turn auto-calibration off and lower the EAR threshold. |

**Deployment**

| Problem | Fix |
|---|---|
| Build fails on `mediapipe` | Set the app's Python version to 3.12 (Advanced settings; to change it later, delete and redeploy the app). |
| `ImportError: libGL.so.1` | Make sure `packages.txt` is in the same folder as `requirements.txt` and contains `libgl1` and `libglib2.0-0`. |
| "Missing face landmark model" | Make sure `assets/face_landmarker.task` (~3.7 MB) was committed and pushed. |
| Low FPS / high ms per frame | Free Streamlit Cloud has limited CPU. Fewer simultaneous visitors helps. Video is already limited to 640×480 at ≤ 20 fps. |

> DriveGuard is a demonstration and driver-assistance aid, not a certified safety system.
> Never rely on it instead of proper rest.
