"""FastAPI app: video analysis jobs, live webcam over WebSocket, history and exports.

Start it with `python -m odt` (opens the browser), or `uvicorn odt.api.main:app --reload` while developing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .. import __version__
from ..config import CATEGORY_GROUPS, DEFAULT_CLASSES, PipelineConfig, Settings
from ..detector import load_detector
from ..plates import load_plate_reader
from ..reports import GENERATORS, REPORTS
from ..session import SessionRecorder, new_session_id, plates_dir
from ..storage import Storage
from .jobs import JobManager, probe_video, save_upload_stream

log = logging.getLogger("odt.api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
LIVE_EVENT_TYPES = {"line_cross", "zone_enter", "zone_exit", "stationary", "plate"}
MAX_LIVE_WIDTH = 1280


def create_app(settings: Optional[Settings] = None, detector=None, plate_reader=None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {"detector": detector, "plates": plate_reader, "live": set()}
    lock = threading.Lock()

    def get_detector():
        with lock:
            if state["detector"] is None:
                log.info("loading model %s", settings.model_path)
                state["detector"] = load_detector(settings.model_path, threads=settings.ort_threads)
            return state["detector"]

    plate_lock = threading.Lock()

    def plates_available() -> bool:
        if state["plates"] is not None:
            return True
        paths = (settings.plate_detector_path, settings.plate_ocr_path)
        return all(p is not None and Path(p).exists() for p in paths) and \
            Path(settings.plate_ocr_path).with_suffix(".json").exists()

    def get_plate_reader():
        """Plate models load on first use: most sessions never need them."""
        with plate_lock:
            if state["plates"] is None:
                log.info("loading plate models %s, %s", settings.plate_detector_path, settings.plate_ocr_path)
                state["plates"] = load_plate_reader(settings.plate_detector_path, settings.plate_ocr_path,
                                                    threads=settings.ort_threads)
            return state["plates"]

    def check_plates(cfg: PipelineConfig) -> None:
        if cfg.plates and not plates_available():
            raise HTTPException(422, "Number-plate reading needs the plate models in the models folder")

    storage = Storage(settings.data_dir / "odt.sqlite3")
    jobs = JobManager(settings, storage, get_detector, get_plate_reader)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        storage.mark_interrupted()
        jobs.start()
        # Load the model in the background so the port opens quickly on Render.
        threading.Thread(target=get_detector, daemon=True).start()
        yield
        jobs.stop()

    app = FastAPI(title="Real-Time Object Detection & Tracking API", version=__version__, lifespan=lifespan)
    if settings.allowed_origins:  # only needed if the website is served from another origin
        app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["*"],
                           allow_headers=["*"])
    app.state.storage, app.state.jobs, app.state.settings = storage, jobs, settings

    def session_or_404(sid: str) -> dict:
        s = storage.get_session(sid)
        if not s:
            raise HTTPException(404, "Session not found")
        return s

    # ------------------------------------------------------------------ meta
    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_loaded": state["detector"] is not None, "version": __version__}

    @app.get("/api/meta")
    def meta():
        det = get_detector()
        return {
            "version": __version__,
            "model": getattr(det, "model_name", "?"),
            "providers": list(getattr(det, "providers", [])),
            "classes": det.names,
            "default_classes": DEFAULT_CLASSES,
            "category_groups": {k: sorted(v) for k, v in CATEGORY_GROUPS.items()},
            "default_config": PipelineConfig().model_dump(),
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_video_seconds": settings.max_video_seconds,
                       "max_live_seconds": settings.max_live_seconds, "max_live_sessions": settings.max_live_sessions},
            "reports": REPORTS,
            "queue_length": jobs.queue.qsize(),
            "plates_available": plates_available(),
        }

    # ------------------------------------------------------------------ sessions
    @app.post("/api/sessions/video", status_code=201)
    def upload_video(file: UploadFile = File(...), config: str = Form("{}")):
        try:
            cfg = PipelineConfig.model_validate_json(config or "{}")
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False))
        check_plates(cfg)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(415, f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(VIDEO_EXTS))}")
        sid = new_session_id()
        dest = jobs.uploads_dir / f"{sid}{ext}"
        try:
            save_upload_stream(file.file, dest, settings.max_upload_mb * 1_000_000)
            info = probe_video(dest)
        except ValueError as e:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, str(e))
        storage.create_session(sid, "video", Path(file.filename or "video").name, cfg.model_dump())
        jobs.submit(sid)
        truncated = 0 < settings.max_video_seconds < info["duration_s"]
        return {"id": sid, "video": info, "truncated": truncated,
                "note": f"Only the first {settings.max_video_seconds:.0f} s will be processed" if truncated else None}

    @app.get("/api/sessions")
    def list_sessions(limit: int = 50):
        return storage.list_sessions(limit=min(limit, 500))

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        s = session_or_404(sid)
        s["live"] = jobs.live.get(sid)
        s["queue_position"] = jobs.queue_position(sid)
        s["has_video"] = bool(s.get("video_path")) and Path(s["video_path"]).exists()
        s["counts"] = {"detections": storage.count("track_records", sid), "events": storage.count("events", sid),
                       "plates": storage.count("plates", sid)}
        return s

    @app.post("/api/sessions/{sid}/cancel")
    def cancel(sid: str):
        s = session_or_404(sid)
        if s["status"] in ("queued", "processing"):
            jobs.cancelled.add(sid)
        return {"ok": True}

    @app.delete("/api/sessions/{sid}")
    def delete(sid: str):
        s = session_or_404(sid)
        if s["status"] in ("queued", "processing", "live"):
            raise HTTPException(409, "Session is still running; cancel it first")
        jobs.delete(sid)
        return {"ok": True}

    @app.get("/api/sessions/{sid}/video")
    def video(sid: str, download: bool = False):
        s = session_or_404(sid)
        path = Path(s.get("video_path") or "")
        if not s.get("video_path") or not path.exists():
            raise HTTPException(404, "No annotated video for this session")
        name = f"{Path(s['source_name'] or sid).stem}_annotated.mp4"
        return FileResponse(path, media_type="video/mp4", filename=name if download else None)

    @app.get("/api/sessions/{sid}/export/{kind}.csv")
    def export(sid: str, kind: str):
        s = session_or_404(sid)
        if kind not in GENERATORS:
            raise HTTPException(404, f"Unknown report; choose one of {list(GENERATORS)}")
        name = f"{Path(s['source_name'] or sid).stem}_{sid}_{kind}.csv"
        return StreamingResponse(GENERATORS[kind](storage, sid), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ------------------------------------------------------------------ number plates
    @app.get("/api/sessions/{sid}/plates")
    def session_plates(sid: str):
        session_or_404(sid)
        return storage.list_plates(sid)

    @app.get("/api/sessions/{sid}/plates/{track_id}/image")
    def plate_image(sid: str, track_id: int, enhanced: bool = False):
        plate = storage.get_plate(sid, track_id)
        name = plate and plate["image_enhanced" if enhanced else "image"]
        path = plates_dir(settings.data_dir, sid) / name if name else None
        if not path or not path.exists():
            raise HTTPException(404, "No image for this plate")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/plates")
    def search_plates(q: str = "", limit: int = 200):
        if not any(c.isalnum() for c in q):
            raise HTTPException(400, "Enter part of a plate number")
        return storage.search_plates(q, limit=min(limit, 1000))

    # ------------------------------------------------------------------ live webcam
    @app.websocket("/api/ws/live")
    async def live(ws: WebSocket):
        await ws.accept()
        if len(state["live"]) >= settings.max_live_sessions:
            await ws.send_json({"type": "error", "message": "The server is busy with other live sessions. Try again shortly."})
            await ws.close()
            return
        try:
            start = json.loads(await ws.receive_text())
            cfg = PipelineConfig(**(start.get("config") or {}))
            w, h = int(start["width"]), int(start["height"])
            check_plates(cfg)
        except HTTPException as e:
            await ws.send_json({"type": "error", "message": e.detail})
            await ws.close()
            return
        except (ValidationError, KeyError, ValueError, TypeError) as e:
            await ws.send_json({"type": "error", "message": f"Invalid start message: {e}"})
            await ws.close()
            return

        sid = new_session_id()
        state["live"].add(sid)
        detector = await asyncio.to_thread(get_detector)
        plate_reader = await asyncio.to_thread(get_plate_reader) if cfg.plates else None
        storage.create_session(sid, "webcam", start.get("name") or "Webcam", cfg.model_dump(), status="live",
                               model=getattr(detector, "model_name", ""))
        storage.update_session(sid, width=w, height=h)
        rec = SessionRecorder(storage, sid, detector, cfg, (w, h), fps=10.0, plate_reader=plate_reader,
                              data_dir=settings.data_dir)
        await ws.send_json({"type": "started", "session_id": sid, "max_seconds": settings.max_live_seconds})
        t0 = time.monotonic()
        reason = "stopped"
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    reason = "disconnected"
                    break
                if msg.get("text"):
                    if json.loads(msg["text"]).get("type") == "stop":
                        break
                    continue
                data = msg.get("bytes")
                if not data:
                    continue
                t = time.monotonic() - t0
                if settings.max_live_seconds and t > settings.max_live_seconds:
                    reason = "time limit reached"
                    break
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                res = await asyncio.to_thread(rec.process, frame, t)
                await ws.send_json(_live_payload(rec, res))
        except WebSocketDisconnect:
            reason = "disconnected"
        except Exception as exc:  # noqa: BLE001
            log.exception("live session %s failed", sid)
            reason = f"error: {exc}"
        finally:
            state["live"].discard(sid)
            summary = await asyncio.to_thread(rec.finish)
            storage.update_session(sid, status="completed" if rec.frames else "failed", progress=1.0,
                                   summary_json=summary, perf_json=rec.pipeline.perf.to_dict(),
                                   frames_processed=rec.frames, duration_s=round(time.monotonic() - t0, 2),
                                   fps=round(rec.pipeline.perf.fps, 2),
                                   error=None if rec.frames else "No frames received")
            try:
                await ws.send_json({"type": "ended", "session_id": sid, "reason": reason})
                await ws.close()
            except Exception:  # noqa: BLE001 - client already gone
                pass
            jobs.prune()

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def _live_payload(rec: SessionRecorder, res) -> dict:
    eng = rec.pipeline.engine
    objs = []
    for o in res.objects:
        info = eng.tracks.get(o.track_id)
        trail = []
        if info:
            trail = [[round(x, 1), round(y, 1)] for (t, x, y) in info.trajectory
                     if info.last_t - t <= eng.cfg.trail_seconds][-40:]
        objs.append({
            "id": o.track_id, "cls": info.class_name if info else rec.names[o.class_id], "class_id": o.class_id,
            "conf": round(o.confidence, 3), "box": [round(float(v), 1) for v in o.xyxy], "trail": trail,
            "dir": info.direction if info else "", "still": bool(info and info.stationary),
            "speed": info.speed_kmh if info else None,
            "plate": rec.pipeline.plates.current(o.track_id)[0] if rec.pipeline.plates and not eng.cfg.blur_plates else "",
        })
    plates = []
    if rec.pipeline.plates and not eng.cfg.blur_plates:  # close-up mode: plates tracked on their own
        plates = [{"box": [round(float(v), 1) for v in box], "text": text}
                  for box, text, _, vehicle in rec.pipeline.plates.overlays(res.objects, res.t)
                  if vehicle is None and box is not None]
    return {
        "type": "result", "frame": res.frame_idx, "t": round(res.t, 2), "objects": objs, "plates": plates,
        "events": [e.to_dict() for e in res.events if e.type in LIVE_EVENT_TYPES],
        "stats": rec.live_stats(),
    }


app = create_app()
