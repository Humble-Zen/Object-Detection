"""Per-vehicle number-plate recognition on top of the tracker.

A single frame is often blurred, small or at an angle. Because every vehicle keeps one
track ID, each one is read in several frames:

* **best shot**: the plate crop with the best size x sharpness x detector score is kept
  (from the full-resolution frame) as the stored image;
* **voting**: confident readings are combined character by character, weighted by
  confidence and plate size, which is more reliable than any single read;
* a vehicle whose plate several readings already agree on is not read again, which
  keeps the cost down in busy scenes.

A result is produced when the vehicle's track ends (or at the end of the session).
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .detector import Detections
from .plates import PlateReader, crop_box, is_valid_plate
from .tracker import ByteTracker, TrackedObject

PLATE_VEHICLES = frozenset({"car", "motorcycle", "bus", "truck"})  # bicycles carry no plate


@dataclass
class PlateResult:
    track_id: int
    class_name: str
    text: str              # "" when a plate was found but never read confidently
    confidence: float      # 0-1: reading confidence x agreement between readings
    reads: int             # confident readings collected
    agreeing: int          # readings identical to the final text
    lines: int
    first_t: float
    last_t: float
    best_t: float
    best_frame: int
    candidates: dict       # text -> number of readings
    crop: Optional[np.ndarray] = field(default=None, repr=False)
    quality: float = 0.0   # best-shot score of ``crop``
    merged: bool = False   # True: this updates an earlier result with the same text


@dataclass
class _Read:
    text: str
    conf: float
    weight: float
    lines: int


@dataclass
class _Track:
    track_id: int
    class_name: str
    first_t: float
    last_t: float
    reads: list = field(default_factory=list)
    attempts: int = 0
    last_attempt: int = -1
    last_attempt_h: float = 0.0   # vehicle height at the last attempt
    done: bool = False
    best_quality: float = 0.0
    best_crop: Optional[np.ndarray] = None
    best_t: float = 0.0
    best_frame: int = 0
    plate_rel: Optional[np.ndarray] = None  # last plate box, relative to the vehicle box (0-1)
    plate_rel_t: float = -1e9


def _sharpness(crop: np.ndarray) -> float:
    """0-1 focus measure: variance of the Laplacian at a fixed size."""
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (max(8, round(g.shape[1] * 40 / g.shape[0])), 40), interpolation=cv2.INTER_AREA)
    v = float(cv2.Laplacian(g, cv2.CV_32F).var())
    return v / (v + 150.0)


def fuse_reads(reads: list[_Read], region: str = "IN") -> tuple[str, float, int, int, dict]:
    """Combine readings: weighted per-character vote among readings of the most supported
    length; falls back to the best whole reading if the fused text is not a valid plate.

    Returns ``(text, confidence, agreeing, lines, candidate counts)``.
    """
    if not reads:
        return "", 0.0, 0, 1, {}
    by_len: dict[int, float] = defaultdict(float)
    by_text: dict[str, float] = defaultdict(float)
    for r in reads:
        by_len[len(r.text)] += r.weight
        by_text[r.text] += r.weight
    length = max(by_len, key=by_len.get)
    group = [r for r in reads if len(r.text) == length]
    chars = []
    for i in range(length):
        votes: dict[str, float] = defaultdict(float)
        for r in group:
            votes[r.text[i]] += r.weight
        chars.append(max(votes, key=votes.get))
    text = "".join(chars)
    if not is_valid_plate(text, region):
        text = max(by_text, key=by_text.get)
    total = sum(r.weight for r in reads)
    agree = [r for r in reads if r.text == text]
    share = sum(r.weight for r in agree) / total if total else 0.0
    mean_conf = float(np.mean([r.conf for r in agree])) if agree else float(np.mean([r.conf for r in group]))
    lines = Counter(r.lines for r in agree or group).most_common(1)[0][0]
    return text, round(mean_conf * share if agree else mean_conf * 0.5, 3), len(agree), lines, \
        dict(Counter(r.text for r in reads).most_common(5))


class PlateRecognizer:
    """Reads plates per track. ``source`` decides where plates are searched:

    * ``"vehicles"`` (road / wide views): inside each detected vehicle, read per vehicle track;
    * ``"frame"`` (close-up gate or parking cameras, where the vehicle fills the frame and is
      often not detected as one): on the whole frame, with the plates tracked as objects of
      their own. A plate inside a detected vehicle takes that vehicle's class.
    """

    LOST_TIMEOUT_S = 2.0   # same as the analytics engine: a track unseen this long has ended
    MERGE_GAP_S = 5.0      # the same text read on another track this soon is the same vehicle

    def __init__(self, reader: PlateReader, names: list[str], min_vehicle_height: int = 40,
                 max_per_frame: int = 4, min_read_conf: float = 0.5, done_after: int = 3,
                 detect_conf: float = 0.3, region: str = "IN", retry_frames: int = 6,
                 max_attempts: int = 25, source: str = "vehicles", fps: float = 15.0,
                 min_plate_height: int = 10):
        self.reader, self.names, self.region, self.source = reader, names, region, source
        self.retry_frames = retry_frames
        self.max_attempts = max_attempts
        self.min_vehicle_height = min_vehicle_height
        self.min_plate_height = min_plate_height
        self.max_per_frame = max_per_frame
        self.min_read_conf = min_read_conf
        self.done_after = done_after
        self.detect_conf = detect_conf
        self.tracks: dict[int, _Track] = {}
        self.finished: list[PlateResult] = []
        self._by_text: dict[str, PlateResult] = {}
        self._visible: dict[int, np.ndarray] = {}   # frame mode: plate boxes seen this frame
        self.reads_total = 0
        self.ms_total = 0.0
        self.plate_tracker: Optional[ByteTracker] = None
        if source == "frame":
            self.plate_tracker = ByteTracker(track_high_thresh=0.35, track_low_thresh=0.15, new_track_thresh=0.35,
                                             match_thresh=0.8, track_buffer=max(1, int(round(fps))))

    def update(self, objects: list[TrackedObject], frame: np.ndarray, t: float, frame_idx: int,
               hires: Optional[np.ndarray] = None, class_names: Optional[dict[int, str]] = None) -> list[PlateResult]:
        """Read plates for this frame. ``hires`` is the same frame at a higher resolution
        (boxes are in ``frame`` pixels). Returns the results of tracks that ended."""
        t0 = time.perf_counter()
        src = hires if hires is not None else frame
        scale = src.shape[1] / frame.shape[1]
        vehicles = []
        for o in objects:
            name = (class_names or {}).get(o.track_id) or self.names[o.class_id]
            if name in PLATE_VEHICLES:
                vehicles.append((o, name))
        if self.plate_tracker is not None:
            self._update_frame(vehicles, src, scale, t, frame_idx)
        else:
            self._update_vehicles(vehicles, src, scale, t, frame_idx)
        ended = self._expire(t)
        self.ms_total += (time.perf_counter() - t0) * 1000
        return ended

    def _update_vehicles(self, vehicles, src, scale, t, frame_idx) -> None:
        candidates = []
        for o, name in vehicles:
            st = self.tracks.get(o.track_id)
            if st is None:
                st = self.tracks[o.track_id] = _Track(o.track_id, name, t, t)
            st.last_t, st.class_name = t, name
            x1, y1, x2, y2 = o.xyxy
            if o.matched and self._due(st, float(y2 - y1) * scale, frame_idx, self.min_vehicle_height):
                candidates.append((st.last_attempt, -(x2 - x1) * (y2 - y1), o, st))
        # Fair share in busy scenes: vehicles read least recently first, then the largest.
        candidates.sort(key=lambda c: (c[0], c[1]))
        for _, _, o, st in candidates[:self.max_per_frame]:
            self._attempt(st, frame_idx, float(o.xyxy[3] - o.xyxy[1]) * scale)
            vx1, vy1, vx2, vy2 = (o.xyxy * scale).tolist()
            vw, vh = vx2 - vx1, vy2 - vy1
            search = (vx1 - 0.04 * vw, vy1 - 0.04 * vh, vx2 + 0.04 * vw, vy2 + 0.04 * vh)
            boxes, scores = self.reader.detect(src, search, conf=self.detect_conf)
            if len(boxes) == 0:
                continue
            k = int(np.argmax(scores))
            pb = boxes[k]
            if self._ingest(st, src, pb, float(scores[k]), t, frame_idx):
                st.plate_rel = np.array([(pb[0] - vx1) / vw, (pb[1] - vy1) / vh,
                                         (pb[2] - vx1) / vw, (pb[3] - vy1) / vh])
                st.plate_rel_t = t

    def _update_frame(self, vehicles, src, scale, t, frame_idx) -> None:
        boxes, scores = self.reader.detect(src, None, conf=0.15)
        dets = Detections((boxes / scale).astype(np.float32), scores.astype(np.float32),
                          np.zeros(len(boxes), np.int32))
        self._visible = {}
        candidates = []
        for p in self.plate_tracker.update(dets):
            st = self.tracks.get(p.track_id)
            if st is None:
                st = self.tracks[p.track_id] = _Track(p.track_id, "vehicle", t, t)
            st.last_t = t
            if not p.matched:
                continue
            self._visible[p.track_id] = p.xyxy.copy()
            cx, cy = (p.xyxy[0] + p.xyxy[2]) / 2, (p.xyxy[1] + p.xyxy[3]) / 2
            for o, name in vehicles:  # the vehicle carrying this plate, if one was detected
                if o.xyxy[0] <= cx <= o.xyxy[2] and o.xyxy[1] <= cy <= o.xyxy[3]:
                    st.class_name = name
                    break
            height = float(p.xyxy[3] - p.xyxy[1]) * scale
            if self._due(st, height, frame_idx, self.min_plate_height):
                candidates.append((st.last_attempt, -height, p, st))
        candidates.sort(key=lambda c: (c[0], c[1]))
        for _, height, p, st in candidates[:self.max_per_frame]:
            self._attempt(st, frame_idx, -height)
            self._ingest(st, src, p.xyxy * scale, float(p.confidence), t, frame_idx)

    def _due(self, st: _Track, height: float, frame_idx: int, min_height: float) -> bool:
        """Read again only when it is worth it: the first few frames, when the vehicle has
        come noticeably closer, or every ``retry_frames`` frames."""
        if st.done or st.attempts >= self.max_attempts or height < min_height:
            return False
        return (st.attempts < 3 or height >= 1.15 * st.last_attempt_h
                or frame_idx - st.last_attempt >= self.retry_frames)

    @staticmethod
    def _attempt(st: _Track, frame_idx: int, height: float) -> None:
        st.attempts += 1
        st.last_attempt, st.last_attempt_h = frame_idx, height

    def _ingest(self, st: _Track, src: np.ndarray, pb: np.ndarray, score: float, t: float, frame_idx: int) -> bool:
        """Keep the best shot and read one plate box (``src`` pixels). False if too small."""
        crop = crop_box(src, pb, 0.06)
        if crop.shape[0] < 6 or crop.shape[1] < 12:
            return False
        plate_h = float(pb[3] - pb[1])
        quality = score * min(plate_h, 80.0) * (0.3 + _sharpness(crop))
        if quality > st.best_quality:
            st.best_quality, st.best_crop, st.best_t, st.best_frame = quality, crop.copy(), t, frame_idx
        read = self.reader.read_crop(crop, region=self.region)
        self.reads_total += 1
        if read.valid and read.text and read.confidence >= self.min_read_conf:
            st.reads.append(_Read(read.text, read.confidence, read.confidence * min(1.0, plate_h / 24.0), read.lines))
            agree = sum(1 for r in st.reads if r.text == read.text and r.conf >= 0.85)
            st.done = agree >= self.done_after
        return True

    # ------------------------------------------------------------------ results
    def _result(self, st: _Track) -> Optional[PlateResult]:
        if st.best_crop is None:
            return None  # no plate was ever found on this track
        text, conf, agreeing, lines, cands = fuse_reads(st.reads, self.region)
        return PlateResult(st.track_id, st.class_name, text, conf, len(st.reads), agreeing, lines,
                           st.first_t, st.last_t, st.best_t, st.best_frame, cands, st.best_crop,
                           quality=st.best_quality)

    def _finalize(self, res: PlateResult) -> PlateResult:
        """Record a result, merging it into an earlier one with the same text: one vehicle
        can get several tracks (occlusion, or two overlapping boxes such as bus and truck)."""
        prev = self._by_text.get(res.text) if res.text else None
        if prev is not None and res.first_t - prev.last_t <= self.MERGE_GAP_S:
            merged = _merge(prev, res)
            self.finished[next(i for i, r in enumerate(self.finished) if r is prev)] = merged
            self._by_text[res.text] = merged
            return merged
        if res.text:
            self._by_text[res.text] = res
        self.finished.append(res)
        return res

    def _expire(self, t: float) -> list[PlateResult]:
        ended = [self.tracks.pop(k) for k, v in list(self.tracks.items()) if t - v.last_t > self.LOST_TIMEOUT_S]
        return [self._finalize(r) for r in (self._result(st) for st in ended) if r]

    def close(self) -> list[PlateResult]:
        ended = list(self.tracks.values())
        self.tracks.clear()
        return [self._finalize(r) for r in (self._result(st) for st in ended) if r]

    # ------------------------------------------------------------------ display
    def current(self, track_id: int) -> tuple[str, float]:
        """Best reading so far for a live track (for labels)."""
        st = self.tracks.get(track_id)
        if not st or not st.reads:
            return "", 0.0
        text, conf, *_ = fuse_reads(st.reads, self.region)
        return text, conf

    def plate_box(self, o: TrackedObject, t: float, max_age: float = 1.5) -> Optional[np.ndarray]:
        """Where a vehicle's plate is now (frame pixels), from its last detection relative to the vehicle."""
        st = self.tracks.get(o.track_id)
        if not st or st.plate_rel is None or t - st.plate_rel_t > max_age:
            return None
        x1, y1, x2, y2 = o.xyxy
        w, h = x2 - x1, y2 - y1
        r = st.plate_rel
        return np.array([x1 + r[0] * w, y1 + r[1] * h, x1 + r[2] * w, y1 + r[3] * h])

    def overlays(self, objects: list[TrackedObject], t: float) -> list[tuple]:
        """What to draw (or blur) this frame: ``(plate box or None, text, confidence,
        vehicle box or None)`` in frame pixels. A vehicle box means the label belongs under
        the vehicle; otherwise it goes on the plate."""
        if self.plate_tracker is not None:
            return [(box, *self.current(tid), None) for tid, box in self._visible.items()]
        return [(self.plate_box(o, t), *self.current(o.track_id), o.xyxy)
                for o in objects if o.track_id in self.tracks]

    def stats(self) -> dict:
        return {"plates_read": sum(1 for r in self.finished if r.text),
                "plates_seen": len(self.finished),
                "plate_reads": self.reads_total,
                "plate_ms_total": round(self.ms_total, 1)}


def _merge(a: PlateResult, b: PlateResult) -> PlateResult:
    """Combine two results for the same plate, keeping ``a``'s track ID and the better image."""
    best = a if a.quality >= b.quality else b
    reads = a.reads + b.reads
    conf = (a.confidence * a.reads + b.confidence * b.reads) / reads if reads else max(a.confidence, b.confidence)
    cands = Counter(a.candidates) + Counter(b.candidates)
    return PlateResult(a.track_id, a.class_name if a.class_name != "vehicle" else b.class_name, a.text,
                       round(conf, 3), reads, a.agreeing + b.agreeing, a.lines, min(a.first_t, b.first_t),
                       max(a.last_t, b.last_t), best.best_t, best.best_frame, dict(cands.most_common(5)),
                       best.crop, quality=best.quality, merged=True)
