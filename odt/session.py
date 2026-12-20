"""A processing session: runs the pipeline and persists records, events, plates and summary."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .anpr import PlateResult
from .config import PipelineConfig
from .pipeline import FrameResult, Pipeline
from .plates import enhance
from .storage import Storage


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def plates_dir(data_dir: Path, session_id: str) -> Path:
    return Path(data_dir) / "plates" / session_id


def delete_plate_images(data_dir: Path, session_id: str) -> None:
    shutil.rmtree(plates_dir(data_dir, session_id), ignore_errors=True)


class SessionRecorder:
    FLUSH_EVERY = 100  # frames

    def __init__(self, storage: Optional[Storage], session_id: str, detector, config: PipelineConfig,
                 frame_size: tuple[int, int], fps: float, record_tracks: bool = True,
                 plate_reader=None, data_dir: Optional[Path] = None):
        self.storage = storage
        self.id = session_id
        self.pipeline = Pipeline(detector, config, frame_size, fps, plate_reader=plate_reader)
        self.record_tracks = record_tracks
        self.plate_dir = plates_dir(data_dir, session_id) if data_dir is not None else None
        self._records: list[tuple] = []
        self._events: list[tuple] = []
        self._plates: list[tuple] = []
        self.recent_plates: list[dict] = []  # newest first, for live views
        self.frames = 0
        self.last_result: Optional[FrameResult] = None

    @property
    def names(self) -> list[str]:
        return self.pipeline.detector.names

    def process(self, frame: np.ndarray, t: float, hires: Optional[np.ndarray] = None) -> FrameResult:
        res = self.pipeline.process(frame, t, hires)
        self.frames += 1
        self.last_result = res
        if self.record_tracks:
            for o in res.objects:
                info = self.pipeline.engine.tracks.get(o.track_id)
                name = info.class_name if info else self.names[o.class_id]
                x1, y1, x2, y2 = (round(float(v), 1) for v in o.xyxy)
                self._records.append((self.id, res.frame_idx, round(t, 3), o.track_id, name,
                                      round(o.confidence, 3), x1, y1, x2, y2))
        self._add_events(res.events)
        self._add_plates(res.plates)
        if self.frames % self.FLUSH_EVERY == 0:
            self.flush()
        return res

    def _add_events(self, events) -> None:
        for e in events:
            self._events.append((self.id, round(e.t, 3), e.frame_idx, e.type, e.track_id, e.class_name,
                                 e.ref_id, e.direction, e.value))

    def _add_plates(self, plates: list[PlateResult]) -> None:
        for r in plates:
            image = enhanced = None
            if self.plate_dir is not None and r.crop is not None:
                self.plate_dir.mkdir(parents=True, exist_ok=True)
                image, enhanced = f"{r.track_id}.jpg", f"{r.track_id}_enhanced.jpg"
                cv2.imwrite(str(self.plate_dir / image), r.crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(self.plate_dir / enhanced), enhance(r.crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
            self._plates.append((self.id, r.track_id, r.class_name, r.text, r.confidence, r.reads, r.agreeing,
                                 r.lines, round(r.first_t, 3), round(r.last_t, 3), round(r.best_t, 3), r.best_frame,
                                 json.dumps(r.candidates), image, enhanced))
            if r.text and not r.merged:
                self.recent_plates.insert(0, {"track_id": r.track_id, "class_name": r.class_name, "text": r.text,
                                              "confidence": r.confidence, "t": round(r.best_t, 2)})
                del self.recent_plates[20:]

    def flush(self) -> None:
        if self.storage:
            self.storage.add_records(self._records)
            self.storage.add_events(self._events)
            self.storage.add_plates(self._plates)
        self._records.clear()
        self._events.clear()
        self._plates.clear()

    def live_stats(self) -> dict:
        objs = self.last_result.objects if self.last_result else []
        stats = {**self.pipeline.engine.snapshot(objs), "perf": self.pipeline.perf.to_dict()}
        if self.pipeline.plates:
            stats["plates"] = {**self.pipeline.plates.stats(), "recent": self.recent_plates[:10]}
        return stats

    def finish(self) -> dict:
        """Close open tracks, flush everything and return the session summary."""
        events, plates = self.pipeline.close()
        self._add_events(events)
        self._add_plates(plates)
        self.flush()
        summary = self.pipeline.engine.summary()
        if self.pipeline.plates:
            summary["plates"] = self.pipeline.plates.stats()
        return summary
