"""A processing session: runs the pipeline and persists records, events and summary."""
from __future__ import annotations

import uuid
from typing import Optional

import numpy as np

from .config import PipelineConfig
from .pipeline import FrameResult, Pipeline
from .storage import Storage


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


class SessionRecorder:
    FLUSH_EVERY = 100  # frames

    def __init__(self, storage: Optional[Storage], session_id: str, detector, config: PipelineConfig,
                 frame_size: tuple[int, int], fps: float, record_tracks: bool = True):
        self.storage = storage
        self.id = session_id
        self.pipeline = Pipeline(detector, config, frame_size, fps)
        self.record_tracks = record_tracks
        self._records: list[tuple] = []
        self._events: list[tuple] = []
        self.frames = 0
        self.last_result: Optional[FrameResult] = None

    @property
    def names(self) -> list[str]:
        return self.pipeline.detector.names

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        res = self.pipeline.process(frame, t)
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
        if self.frames % self.FLUSH_EVERY == 0:
            self.flush()
        return res

    def _add_events(self, events) -> None:
        for e in events:
            self._events.append((self.id, round(e.t, 3), e.frame_idx, e.type, e.track_id, e.class_name,
                                 e.ref_id, e.direction, e.value))

    def flush(self) -> None:
        if self.storage:
            self.storage.add_records(self._records)
            self.storage.add_events(self._events)
        self._records.clear()
        self._events.clear()

    def live_stats(self) -> dict:
        objs = self.last_result.objects if self.last_result else []
        return {**self.pipeline.engine.snapshot(objs), "perf": self.pipeline.perf.to_dict()}

    def finish(self) -> dict:
        """Close open tracks, flush everything and return the session summary."""
        self._add_events(self.pipeline.close())
        self.flush()
        summary = self.pipeline.engine.summary()
        return summary
