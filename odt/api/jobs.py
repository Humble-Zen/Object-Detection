"""Background processing of uploaded videos (one job at a time)."""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import PipelineConfig, Settings
from ..session import SessionRecorder, delete_plate_images
from ..storage import Storage

log = logging.getLogger("odt.jobs")

MAX_PROCESS_WIDTH = 1280  # larger frames are downscaled: saves CPU and output size


def probe_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the video (unsupported format or corrupt file)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok or w == 0 or h == 0:
            raise ValueError("The video contains no readable frames")
        fps = fps if 1 <= fps <= 240 else 30.0
        return {"fps": fps, "frames": frames, "width": w, "height": h,
                "duration_s": frames / fps if frames > 0 else 0.0}
    finally:
        cap.release()


def processing_size(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, MAX_PROCESS_WIDTH / w)
    # H.264 with yuv420p needs even dimensions
    return int(w * s) // 2 * 2, int(h * s) // 2 * 2


class VideoWriter:
    """Writes browser-playable H.264 MP4 via the ffmpeg binary bundled with imageio-ffmpeg."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float):
        import imageio_ffmpeg

        self._gen = imageio_ffmpeg.write_frames(
            str(path), size, fps=max(fps, 1.0), codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
            macro_block_size=2, quality=None,
            output_params=["-preset", "veryfast", "-crf", "26", "-movflags", "+faststart"])
        self._gen.send(None)

    def write(self, frame: np.ndarray) -> None:
        self._gen.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        self._gen.close()


class JobManager:
    def __init__(self, settings: Settings, storage: Storage, get_detector, get_plate_reader=None):
        self.settings = settings
        self.storage = storage
        self.get_detector = get_detector
        self.get_plate_reader = get_plate_reader
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.live: dict[str, dict] = {}      # session id -> live stats while processing
        self.cancelled: set[str] = set()
        self._thread = threading.Thread(target=self._run, name="video-worker", daemon=True)
        self._stop = threading.Event()

    @property
    def videos_dir(self) -> Path:
        return self.settings.data_dir / "videos"

    @property
    def uploads_dir(self) -> Path:
        return self.settings.data_dir / "uploads"

    def start(self) -> None:
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.queue.put("")

    def submit(self, session_id: str) -> None:
        self.queue.put(session_id)

    def queue_position(self, session_id: str) -> int:
        return list(self.queue.queue).index(session_id) + 1 if session_id in self.queue.queue else 0

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        while not self._stop.is_set():
            sid = self.queue.get()
            if not sid:
                continue
            try:
                self._process(sid)
            except Exception as exc:  # noqa: BLE001 - record any failure on the session
                log.exception("job %s failed", sid)
                self.storage.update_session(sid, status="failed", error=str(exc)[:500])
            finally:
                self.live.pop(sid, None)
                self.cancelled.discard(sid)
                self._cleanup_upload(sid)
                self.prune()

    def _cleanup_upload(self, sid: str) -> None:
        for p in self.uploads_dir.glob(f"{sid}.*"):
            p.unlink(missing_ok=True)

    def _process(self, sid: str) -> None:
        sess = self.storage.get_session(sid)
        if not sess or sid in self.cancelled:
            if sess:
                self.storage.update_session(sid, status="cancelled")
            return
        cfg = PipelineConfig(**sess["config"])
        upload = next(self.uploads_dir.glob(f"{sid}.*"))
        info = probe_video(upload)
        src_fps = info["fps"]
        stride = max(1, int(round(src_fps / cfg.target_fps))) if cfg.target_fps > 0 else 1
        eff_fps = src_fps / stride
        w, h = processing_size(info["width"], info["height"])
        limit = self.settings.max_video_seconds
        max_frames = int(limit * src_fps) if limit > 0 else 2**62
        total = min(info["frames"], max_frames) if info["frames"] > 0 else 0

        detector = self.get_detector()
        plate_reader = self.get_plate_reader() if cfg.plates and self.get_plate_reader else None
        rec = SessionRecorder(self.storage, sid, detector, cfg, (w, h), eff_fps,
                              plate_reader=plate_reader, data_dir=self.settings.data_dir)
        out_path = self.videos_dir / f"{sid}.mp4"
        self.storage.update_session(sid, status="processing", width=w, height=h, fps=round(eff_fps, 3),
                                    model=getattr(detector, "model_name", ""))
        writer = VideoWriter(out_path, (w, h), eff_fps)
        cap = cv2.VideoCapture(str(upload))
        idx, last_update, t = -1, 0.0, 0.0
        try:
            while True:
                if sid in self.cancelled or self._stop.is_set():
                    raise InterruptedError
                if stride > 1 and idx >= 0:
                    for _ in range(stride - 1):  # grab() skips decoding-to-BGR of unused frames
                        if not cap.grab():
                            break
                        idx += 1
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                if idx >= max_frames:
                    break
                hires = None
                if frame.shape[1] != w or frame.shape[0] != h:
                    # Plates need every pixel: keep the full-resolution frame for plate crops.
                    hires = frame if cfg.plates else None
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                t = idx / src_fps
                res = rec.process(frame, t, hires)
                writer.write(rec.pipeline.annotate(frame, res))
                now = time.monotonic()
                if now - last_update > 1.0:
                    last_update = now
                    progress = min(0.99, (idx + 1) / total) if total else 0
                    self.live[sid] = {**rec.live_stats(), "progress": progress}
                    self.storage.update_session(sid, progress=round(progress, 4), frames_processed=rec.frames,
                                                duration_s=round(t, 2))
        except InterruptedError:
            writer.close()
            cap.release()
            rec.flush()
            out_path.unlink(missing_ok=True)
            self.storage.update_session(sid, status="cancelled", error="Cancelled")
            return
        writer.close()
        cap.release()
        if rec.frames == 0:
            raise ValueError("No frames could be decoded")
        summary = rec.finish()
        self.storage.update_session(
            sid, status="completed", progress=1.0, summary_json=summary, perf_json=rec.pipeline.perf.to_dict(),
            frames_processed=rec.frames, duration_s=round(t, 2), video_path=str(out_path))

    # ------------------------------------------------------------------ retention
    def prune(self) -> None:
        """Optionally bound disk usage: delete the oldest sessions beyond KEEP_SESSIONS (0 = keep all)."""
        if self.settings.keep_sessions <= 0:
            return
        sessions = self.storage.list_sessions(limit=10_000)
        finished = [s for s in sessions if s["status"] not in ("queued", "processing", "live")]
        for s in finished[self.settings.keep_sessions:]:
            self.delete(s["id"])

    def delete(self, sid: str) -> None:
        (self.videos_dir / f"{sid}.mp4").unlink(missing_ok=True)
        delete_plate_images(self.settings.data_dir, sid)
        self._cleanup_upload(sid)
        self.storage.delete_session(sid)

    def disk_usage_mb(self) -> float:
        total = sum(p.stat().st_size for p in self.settings.data_dir.rglob("*") if p.is_file())
        return round(total / 1e6, 1)


def save_upload_stream(src, dest: Path, max_bytes: int) -> int:
    """Copy an upload to disk, enforcing the size limit (0 = none) while streaming."""
    written = 0
    max_bytes = max_bytes if max_bytes > 0 else 2**62
    with dest.open("wb") as f:
        while chunk := src.read(1 << 20):
            written += len(chunk)
            if written > max_bytes:
                f.close()
                dest.unlink(missing_ok=True)
                raise ValueError(f"File exceeds the {max_bytes // 1_000_000} MB limit")
            f.write(chunk)
    return written
