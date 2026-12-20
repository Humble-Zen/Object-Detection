"""Frame pipeline: detection -> tracking -> analytics, with performance metrics."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .analytics import AnalyticsEngine, Event
from .annotator import annotate
from .anpr import PlateRecognizer, PlateResult
from .config import PipelineConfig
from .tracker import ByteTracker, TrackedObject


@dataclass
class FrameResult:
    frame_idx: int
    t: float
    objects: list[TrackedObject]
    events: list[Event]
    inference_ms: float
    total_ms: float
    num_detections: int = 0
    plates: list[PlateResult] = field(default_factory=list)  # plates of vehicles whose track ended


@dataclass
class PerfStats:
    window: deque = field(default_factory=lambda: deque(maxlen=60))  # (wall time, inference ms, total ms)
    frames: int = 0
    inference_sum: float = 0.0
    total_sum: float = 0.0

    def add(self, inf_ms: float, total_ms: float) -> None:
        self.window.append((time.perf_counter(), inf_ms, total_ms))
        self.frames += 1
        self.inference_sum += inf_ms
        self.total_sum += total_ms

    @property
    def fps(self) -> float:
        """Throughput over the recent window (includes decoding and I/O)."""
        if len(self.window) < 2:
            return 0.0
        dt = self.window[-1][0] - self.window[0][0]
        return (len(self.window) - 1) / dt if dt > 0 else 0.0

    @property
    def latency_ms(self) -> float:
        return float(np.mean([w[1] for w in self.window])) if self.window else 0.0

    @property
    def pipeline_ms(self) -> float:
        return float(np.mean([w[2] for w in self.window])) if self.window else 0.0

    def to_dict(self) -> dict:
        n = max(self.frames, 1)
        return {
            "fps": round(self.fps, 2),
            "inference_ms": round(self.latency_ms, 1),
            "pipeline_ms": round(self.pipeline_ms, 1),
            "avg_inference_ms": round(self.inference_sum / n, 1),
            "avg_pipeline_ms": round(self.total_sum / n, 1),
            "frames": self.frames,
        }


def plate_event(r: PlateResult) -> Event:
    return Event(r.best_t, r.best_frame, "plate", r.track_id, r.class_name, ref_id=r.text, value=r.confidence)


class Pipeline:
    def __init__(self, detector, config: PipelineConfig, frame_size: tuple[int, int], fps: float = 30.0,
                 plate_reader=None):
        self.detector = detector
        self.cfg = config
        self.class_ids = detector.class_ids(config.classes)
        self.tracker = ByteTracker(
            track_high_thresh=config.conf_threshold,
            track_low_thresh=min(config.track_low_thresh, config.conf_threshold),
            new_track_thresh=config.conf_threshold,
            match_thresh=config.match_thresh,
            track_buffer=max(1, int(round(config.track_buffer_seconds * fps))),
        )
        self.engine = AnalyticsEngine(config, frame_size, detector.names)
        self.perf = PerfStats()
        self.frame_idx = -1
        self.plates: PlateRecognizer | None = None
        if config.plates:
            if plate_reader is None:
                raise ValueError("Number-plate reading was requested but the plate models are not available")
            self.plates = PlateRecognizer(plate_reader, detector.names, region=config.plate_region,
                                          source=config.plate_source, fps=fps)

    def process(self, frame: np.ndarray, t: float, hires: np.ndarray | None = None) -> FrameResult:
        """Run one frame. ``hires`` is the same frame at full resolution, used for plate crops."""
        t0 = time.perf_counter()
        self.frame_idx += 1
        # Detect at the *low* threshold: ByteTrack uses low-score boxes for association.
        dets = self.detector.detect(frame, conf=self.tracker.track_low_thresh, iou=self.cfg.iou_threshold,
                                    imgsz=self.cfg.imgsz, class_ids=self.class_ids)
        objects = self.tracker.update(dets)
        events = self.engine.update(objects, t, self.frame_idx)
        plates: list[PlateResult] = []
        if self.plates:
            names = {tid: info.class_name for tid, info in self.engine.tracks.items()}
            plates = self.plates.update(objects, frame, t, self.frame_idx, hires, names)
            events += [plate_event(r) for r in plates if r.text and not r.merged]
        total_ms = (time.perf_counter() - t0) * 1000
        self.perf.add(dets.inference_ms, total_ms)
        return FrameResult(self.frame_idx, t, objects, events, dets.inference_ms, total_ms, len(dets), plates)

    def annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        return annotate(frame, result.objects, self.engine, fps=self.perf.fps, latency_ms=self.perf.latency_ms,
                        plates=self.plates, t=result.t, blur_plates=self.cfg.blur_plates)

    def close(self) -> tuple[list[Event], list[PlateResult]]:
        """Finish open tracks: returns their events and plate results."""
        events = self.engine.close()
        plates = self.plates.close() if self.plates else []
        return events + [plate_event(r) for r in plates if r.text and not r.merged], plates
