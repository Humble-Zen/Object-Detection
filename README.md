# Real-Time Object Detection & Tracking

AI video analytics with **YOLO11**, **ByteTrack** and **OpenCV**. The system detects objects in live or recorded
video, gives each object a persistent ID, counts virtual-line crossings by direction, monitors zones (entries, exits,
occupancy, dwell time), flags stationary objects, and reports everything in a web dashboard with CSV exports.

Traffic counting is the first demo use case. The pipeline is generic: pick any of the 80 COCO classes.

Everything runs **on your own computer**: no cloud service, no uploads to anyone, no account. It uses the GPU when one
is available and falls back to the CPU otherwise.

| | |
|---|---|
| **Web app** | Opens in your browser: analyse a video or your webcam, draw lines and zones, watch the analytics, download reports |
| **CLI** | Real-time OpenCV window for a webcam, video file or RTSP/CCTV stream |

## How it works

```
video ──► OpenCV decode/resize ──► YOLO11n (ONNX Runtime) ──► ByteTrack ──► analytics engine ──► annotated video
          (webcam / file / RTSP)    boxes, classes, scores     persistent IDs   lines, zones,        dashboard, CSV,
                                                               trajectories     dwell, stationary    SQLite history
```

**Detection and tracking are different jobs.** The detector looks at one frame at a time and has no idea that the car
in frame 10 is the same car as in frame 11. The tracker connects detections over time:

1. A **Kalman filter** predicts where each existing track should be in the new frame (constant-velocity model on box
   centre, aspect ratio and height).
2. **High-confidence** detections are matched to predicted tracks by IoU with the Hungarian algorithm.
3. **ByteTrack's idea:** the *low-confidence* detections (often partly occluded objects) are matched to the tracks
   left over, instead of being thrown away. This keeps IDs alive through partial occlusion.
4. Unmatched tracks are kept as *lost* for `track_buffer_seconds`, so an object that briefly disappears can get its
   old ID back. After that the track is dropped.

ByteTrack is implemented from scratch in [odt/tracker.py](odt/tracker.py) (about 300 lines) rather than imported, so
the algorithm is visible. NMS, letterboxing and IoU are in [odt/detector.py](odt/detector.py).

### Analytics definitions

- **Anchor point:** the bottom-centre of the box (where the object touches the ground) by default, or the box centre.
- **Line crossing:** counted when the anchor moves from one side of the line to the other, within the segment's extent.
  The arrow drawn on the line points to the **in** side; the opposite direction is **out**. A hysteresis band around
  the line plus a 0.5 s per-track cooldown stop a jittering box from being counted repeatedly.
- **Zones:** entry and exit events with timestamps, current occupancy by class, and dwell time (exit time minus entry
  time). A track that disappears inside a zone is closed with an exit at its last-seen time.
- **Direction:** the 8-way compass heading of the anchor over the last 0.5 s (in image space: up, down-left, …).
- **Stationary:** the anchor stayed within `stationary_tolerance` × box diagonal for `stationary_seconds`.
- **Speed (km/h):** reported **only** when a camera calibration is supplied (see below). Pixel displacement alone is
  not a real-world speed, because of perspective and distance to the camera.

### Number plates (ANPR)

Tick **Read number plates** before processing. For every car, motorcycle, bus and truck the app:

1. finds the plate (a YOLOv9 plate detector) in the **full-resolution** frame, even when the video is analysed at
   1280 px;
2. reads it with a fast-plate-ocr model, decoded with **Indian plate rules**: valid state code, district number,
   series letters (never I or O) and a number, plus the BH series. Because the model gives a probability for every
   character position, a misread such as `MHI2A8...` becomes `MH12AB...`. Two-line plates are also read row by row;
3. reads the same vehicle in several frames, keeps the **sharpest, largest shot**, and votes the readings character
   by character. A vehicle is re-read only when it has come closer, so the cost stays low;
4. stores the **original crop and an enhanced copy** (upscaled, denoised, local contrast, mild sharpening) under
   `data/plates/<session>/`, with the reading, confidence and alternative readings. The same plate seen on two
   tracks a few seconds apart is merged into one record.

Plates appear in the session report (click one to jump to it in the video), in `plates.csv`, as `plate` events,
and in a search box on the History page that searches every session. **Camera view** chooses where plates are
searched: on detected vehicles (road and wide views), or on the whole frame with plates tracked on their own
(close-up gate or parking cameras, where the vehicle fills the frame and is often not detected as one).
**Blur plates** pixelates them in the annotated video.

What to expect: plate characters need to be about 15–20 px tall, which means a camera within roughly 3–15 m of the
lane, zoomed in, with a fast shutter. Enhancement only uses classical filters: it makes plates easier for people to
read but cannot recover characters the camera never captured (unlike AI super-resolution, it cannot invent them
either). On 25 labelled Indian plate photos, single-image reading got 60% of plates exactly right and 87% of
characters; most failures are hand-painted, blurred or tiny plates, and the model sometimes drops the last digit of
widely spaced plates. Fine-tuning the OCR model on Indian plates is the main way to improve this. Plate numbers are
personal data under India's DPDP Act 2023: record only with a lawful purpose, tell people, keep plates no longer
than needed, and delete sessions you no longer need.

## Quick start

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/); on Windows tick *Add python.exe to
PATH*). Then download this repository (**Code → Download ZIP**, or `git clone`) and run:

| Windows | macOS / Linux |
|---|---|
| double-click **`start.bat`** | `./start.sh` |

The first run creates a virtual environment and installs the dependencies (a few minutes; about 630 MB on disk,
no PyTorch).
After that it starts in seconds and opens **http://127.0.0.1:8000** in your browser. Close the window or press
`Ctrl+C` to stop. Options: `start.bat --port 9000`, `start.bat --no-browser`.

<details><summary>Manual setup instead of the launcher</summary>

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m odt                      # starts the app and opens the browser
```
</details>

### GPU acceleration

| Platform | What happens |
|---|---|
| Windows | `onnxruntime-directml` is installed automatically and runs the model on any DirectX 12 GPU (NVIDIA, AMD, Intel). The status pill at top right shows **GPU (DirectML)** or **CPU** |
| Linux + NVIDIA | `pip uninstall onnxruntime && pip install onnxruntime-gpu` (needs CUDA/cuDNN) → **GPU (CUDA)** |
| macOS | Runs on the CPU (Apple Silicon is fast enough for real time at 416–640 px) |

If the GPU can't be initialised the app falls back to the CPU on its own. Set `ODT_DEVICE=cpu` to force the CPU.

### Real-time CLI

An OpenCV window, handy for CCTV/RTSP streams (press `q` to quit). Use the venv's Python
(`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere):

```bash
python -m odt.cli --source 0                                            # webcam
python -m odt.cli --source traffic.mp4 --line 0,0.6,1,0.6 --save out.mp4
python -m odt.cli --source traffic.mp4 --zone "0.1,0.5;0.5,0.5;0.5,0.9;0.1,0.9" --record   # --record: add to web history
python -m odt.cli --source rtsp://user:pass@camera-ip/stream
python -m odt.cli --source gate.mp4 --plates --plate-source frame --record   # read number plates
```

Coordinates are normalised (0–1, origin top-left), so the same line works at any resolution.

### Settings (environment variables, all optional)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/yolo11n.onnx` | ONNX model (export others with `scripts/export_model.py`) |
| `ODT_DEVICE` | `auto` | `cpu` forces CPU inference |
| `ORT_THREADS` | auto | CPU threads for ONNX Runtime |
| `DATA_DIR` | `./data` | Session history (SQLite) and annotated videos |
| `MAX_UPLOAD_MB` / `MAX_VIDEO_SECONDS` / `MAX_LIVE_SECONDS` | `0` (no limit) | Optional limits |
| `KEEP_SESSIONS` | `0` (keep all) | Delete the oldest sessions beyond this number |
| `PLATE_DETECTOR_PATH` / `PLATE_OCR_PATH` | `models/yolo-v9-s-608-…onnx` / `models/cct_xs_v2_global.onnx` | Plate models (the OCR config is the `.json` next to it) |

Your history lives in `data/`; delete that folder to start fresh.

**Other devices on your network:** `start.bat --host 0.0.0.0` makes the app reachable at `http://<this-pc-ip>:8000`.
Video analysis works from there, but browsers only allow the **webcam** on `localhost` or HTTPS pages.

## Development

```bash
pip install -r requirements-dev.txt    # adds Ultralytics/PyTorch (model export), pytest, benchmark tools
pytest                                 # unit + API tests
uvicorn odt.api.main:app --reload      # auto-reload while editing
python scripts/export_model.py --model yolo11s.pt   # export a bigger model to ONNX
```

The tests cover NMS, letterboxing, tracker ID persistence through occlusion, low-score association, line-crossing
direction and jitter, zones, dwell time, stationary detection, speed calibration, Indian plate decoding (look-alike
characters, two-line and BH plates), reading votes, duplicate merging, both plate camera modes, and the full API
(upload → job → video/CSV/plates, live WebSocket) using stand-in models.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | Liveness and model status |
| GET | `/api/meta` | Classes, default config, limits |
| POST | `/api/sessions/video` | Multipart `file` + `config` (JSON) → queued job |
| GET | `/api/sessions` · `/api/sessions/{id}` | History, status, progress, live stats, summary |
| GET | `/api/sessions/{id}/video` | Annotated H.264 MP4 (`?download=true`) |
| GET | `/api/sessions/{id}/export/{detections,events,tracks,summary,plates}.csv` | Reports |
| GET | `/api/sessions/{id}/plates` · `/api/sessions/{id}/plates/{track}/image?enhanced=true` | Plate readings and images |
| GET | `/api/plates?q=MH12` | Search plates across all sessions |
| POST | `/api/sessions/{id}/cancel` · DELETE `/api/sessions/{id}` | |
| WS | `/api/ws/live` | Send `{"type":"start","width","height","config"}`, then JPEG frames as binary messages; each reply has tracks, events and stats |

Interactive docs: http://127.0.0.1:8000/docs.

**Speed calibration example.** Map four image points (normalised) to ground-plane metres, for example the corners of a
lane section of known size:

```bash
curl -F file=@road.mp4 -F 'config={"lines":[{"id":"L1","p1":[0,0.6],"p2":[1,0.6]}],
  "calibration":{"image_points":[[0.42,0.40],[0.58,0.40],[0.80,0.95],[0.20,0.95]],
                 "world_points":[[0,0],[7,0],[7,40],[0,40]]}}' http://127.0.0.1:8000/api/sessions/video
```

## Performance

Run `python scripts/benchmark.py --video your_clip.mp4`. It writes `docs/benchmarks.md` with median and p95 inference
latency and pipeline FPS for each input size (warm-up excluded).

Measured on a laptop with an Intel i7-14650HX and an RTX 5050 Laptop GPU (YOLO11n, 1280×720 frames):

| Device | Input | Inference |
|---|---|---|
| GPU (DirectML) | 320 / 416 / 640 px | ~3 / ~3.3 / ~5 ms |
| CPU, 8 threads | 320 / 416 / 640 px | ~3 / ~4.5 / ~10–12 ms |

End to end on the GPU: a 4K traffic clip (decoded, analysed at 640 px, annotated H.264 video written) runs at about
**40 FPS**, and the live webcam path handles about **84 FPS** of 640×360 frames, well above a webcam's 30 FPS.
On the CPU the same clip runs at about 31 FPS. On Windows laptops, set the power mode to **Best performance** before benchmarking on the CPU: in balanced
mode, Windows can park the work on efficiency cores and latency jumps about 10× mid-run. The GPU path doesn't have
this problem.

Reading number plates costs about 15–20 ms per plate read on the GPU. On the 4K clip above it lowered the speed from
about 43 to 29 FPS; close-up mode runs the plate detector on every frame and is slower (about 35 FPS on a 1080p clip).

## Known limitations

- **ID switches.** Long occlusions, look-alike objects, crowds and camera cuts can give one object several IDs. A
  switch right at a counting line can cause a missed or double count.
- **Small objects.** Distant vehicles and people are often missed at 640 px by the nano model. Use a larger input
  size or a bigger model (`yolo11s`), at a cost in speed.
- **Moving cameras.** Lines and zones are fixed in image coordinates, so they assume a static camera.
- **Speed** is an estimate that depends entirely on calibration quality and on objects moving on the calibrated
  ground plane.
- **Hardware-dependent speed.** On an older CPU without a usable GPU, lower the input size (416 or 320 px) or the
  analysed frames per second.
- **Number plates** are read reliably only when they are large and sharp in the frame (see above); expect misses on
  dirty, hand-painted, decorated or two-line plates.

## Project structure

```
odt/
  config.py      configuration models (pydantic), COCO classes, env settings
  detector.py    ONNX Runtime YOLO + Ultralytics backend, letterbox, NMS, device selection
  plates.py      plate detector + OCR models, Indian plate decoding, two-line plates, enhancement
  anpr.py        per-track plate reading: best shot, voting, merging, close-up mode
  tracker.py     ByteTrack: Kalman filter, two-stage association
  analytics.py   lines, zones, dwell, direction, stationary, speed, time series
  annotator.py   drawing boxes, IDs, trails, lines, zones
  pipeline.py    detect → track → analyse, FPS/latency stats
  session.py     runs a session and persists records/events
  storage.py     SQLite
  reports.py     CSV exports
  __main__.py    `python -m odt`: starts the app and opens the browser
  cli.py         real-time OpenCV runner
  api/main.py    FastAPI app (REST + WebSocket + static website)
  api/jobs.py    background video processing, H.264 output
web/             browser UI (vanilla JS + Plotly, no build step)
start.bat/.sh    one-command setup and launch
scripts/         model export, benchmark
tests/           pytest suite
```

## Licence note

YOLO11 and its weights are © Ultralytics under **AGPL-3.0**, so a project that distributes them should be AGPL-3.0
licensed too, which an open GitHub repository satisfies. Commercial closed-source use needs an Ultralytics Enterprise
licence.

The number-plate models come from [open-image-models](https://github.com/ankandrew/open-image-models) (plate
detector) and [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (OCR), both MIT-licensed.
