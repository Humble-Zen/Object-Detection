"""ByteTrack multi-object tracker.

A compact re-implementation of ByteTrack (Zhang et al., 2022,
https://github.com/ifzhang/ByteTrack) for this project:

1. A constant-velocity Kalman filter predicts where every track should be.
2. High-confidence detections are matched to tracks by IoU (Hungarian algorithm).
3. *Low*-confidence detections are then matched to the tracks left over. This
   is ByteTrack's key idea: partly occluded objects often get low scores, and
   using those detections keeps their identity instead of dropping them.
4. Unmatched tracks are kept as "lost" for ``track_buffer`` frames so they can
   be re-identified after short occlusions; then they are removed.

Identity is not guaranteed indefinitely: long occlusions, look-alike objects,
camera cuts and crowded scenes can still cause ID switches.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from .detector import Detections, box_iou


# --------------------------------------------------------------------------- Kalman filter

class KalmanFilterXYAH:
    """Constant-velocity Kalman filter on (cx, cy, aspect ratio, height)."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[measurement, np.zeros_like(measurement)]
        h = measurement[3]
        std = [2 * self._std_weight_position * h, 2 * self._std_weight_position * h, 1e-2,
               2 * self._std_weight_position * h, 10 * self._std_weight_velocity * h,
               10 * self._std_weight_velocity * h, 1e-5, 10 * self._std_weight_velocity * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std_pos = [self._std_weight_position * h, self._std_weight_position * h, 1e-2, self._std_weight_position * h]
        std_vel = [self._std_weight_velocity * h, self._std_weight_velocity * h, 1e-5, self._std_weight_velocity * h]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        cov = self._motion_mat @ cov @ self._motion_mat.T + motion_cov
        return mean, cov

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [self._std_weight_position * h, self._std_weight_position * h, 1e-1, self._std_weight_position * h]
        innovation_cov = np.diag(np.square(std))
        proj_mean = self._update_mat @ mean
        proj_cov = self._update_mat @ cov @ self._update_mat.T + innovation_cov
        chol, lower = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve((chol, lower), (cov @ self._update_mat.T).T, check_finite=False).T
        new_mean = mean + (measurement - proj_mean) @ gain.T
        new_cov = cov - gain @ proj_cov @ gain.T
        return new_mean, new_cov


# --------------------------------------------------------------------------- tracks

class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


class STrack:
    def __init__(self, xyxy: np.ndarray, score: float, cls: int, det_index: int):
        self._xyxy = np.asarray(xyxy, dtype=np.float64)
        self.score = float(score)
        self.det_index = det_index
        self.class_votes: dict[int, float] = defaultdict(float)
        self.class_votes[int(cls)] += float(score)
        self.mean: np.ndarray | None = None
        self.cov: np.ndarray | None = None
        self.state = TrackState.NEW
        self.is_activated = False
        self.track_id = 0
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0

    # -- geometry
    @property
    def xyxy(self) -> np.ndarray:
        if self.mean is None:
            return self._xyxy.copy()
        cx, cy, a, h = self.mean[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    @property
    def cls(self) -> int:
        """Class by score-weighted vote: stops labels flickering (e.g. car/truck)."""
        return max(self.class_votes, key=self.class_votes.get)

    @property
    def end_frame(self) -> int:
        return self.frame_id

    # -- lifecycle
    def predict(self, kf: KalmanFilterXYAH) -> None:
        mean = self.mean.copy()
        if self.state != TrackState.TRACKED:
            mean[7] = 0  # lost tracks: don't extrapolate height velocity
        self.mean, self.cov = kf.predict(mean, self.cov)

    def activate(self, kf: KalmanFilterXYAH, frame_id: int, new_id) -> None:
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(self._xyxy))
        self.tracklet_len = 0
        self.state = TrackState.TRACKED
        self.frame_id = self.start_frame = frame_id
        if frame_id == 1:  # first frame: confirm immediately
            self.is_activated = True
            self.track_id = new_id()

    def update(self, det: "STrack", kf: KalmanFilterXYAH, frame_id: int, new_id) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(det._xyxy))
        self.state = TrackState.TRACKED
        if not self.is_activated:  # confirmed on its second matched frame
            self.is_activated = True
            self.track_id = new_id()
        self.score = det.score
        self.det_index = det.det_index
        for c, s in det.class_votes.items():
            self.class_votes[c] += s

    def re_activate(self, det: "STrack", kf: KalmanFilterXYAH, frame_id: int) -> None:
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(det._xyxy))
        self.tracklet_len = 0
        self.state = TrackState.TRACKED
        self.is_activated = True
        self.frame_id = frame_id
        self.score = det.score
        self.det_index = det.det_index
        for c, s in det.class_votes.items():
            self.class_votes[c] += s


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    confidence: float
    xyxy: np.ndarray  # float32 (4,)
    matched: bool     # False if the box is a Kalman prediction for this frame


# --------------------------------------------------------------------------- association

def iou_distance(tracks: list[STrack], dets: list[STrack]) -> np.ndarray:
    if not tracks or not dets:
        return np.zeros((len(tracks), len(dets)))
    a = np.array([t.xyxy for t in tracks])
    b = np.array([d.xyxy for d in dets])
    return 1.0 - box_iou(a, b)


def fuse_score(cost: np.ndarray, dets: list[STrack]) -> np.ndarray:
    """Blend IoU similarity with detection confidence."""
    if cost.size == 0:
        return cost
    sim = (1 - cost) * np.array([d.score for d in dets])[None, :]
    return 1 - sim


def linear_assignment(cost: np.ndarray, thresh: float):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return (matches, [r for r in range(cost.shape[0]) if r not in mr],
            [c for c in range(cost.shape[1]) if c not in mc])


# --------------------------------------------------------------------------- tracker

class ByteTracker:
    def __init__(self, track_high_thresh: float = 0.35, track_low_thresh: float = 0.1,
                 new_track_thresh: float = 0.4, match_thresh: float = 0.8, track_buffer: int = 30):
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max(1, int(track_buffer))
        self.kf = KalmanFilterXYAH()
        self.tracked: list[STrack] = []
        self.lost: list[STrack] = []
        self.frame_id = 0
        self._next_id = 0

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def update(self, dets: Detections) -> list[TrackedObject]:
        self.frame_id += 1
        fid = self.frame_id
        activated, refound, lost, removed = [], [], [], []

        scores = dets.confidence
        high = scores >= self.track_high_thresh
        low = (scores > self.track_low_thresh) & ~high
        dets_high = [STrack(dets.xyxy[i], scores[i], dets.class_id[i], i) for i in np.where(high)[0]]
        dets_low = [STrack(dets.xyxy[i], scores[i], dets.class_id[i], i) for i in np.where(low)[0]]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        pool = confirmed + [t for t in self.lost if t not in confirmed]
        for t in pool:
            t.det_index = -1
            t.predict(self.kf)

        # 1) high-score detections vs all confirmed + lost tracks
        cost = fuse_score(iou_distance(pool, dets_high), dets_high)
        matches, u_track, u_det = linear_assignment(cost, self.match_thresh)
        for ti, di in matches:
            t = pool[ti]
            if t.state == TrackState.TRACKED:
                t.update(dets_high[di], self.kf, fid, self._new_id)
                activated.append(t)
            else:
                t.re_activate(dets_high[di], self.kf, fid)
                refound.append(t)

        # 2) low-score detections vs the remaining *tracked* tracks
        remain = [pool[i] for i in u_track if pool[i].state == TrackState.TRACKED]
        cost = iou_distance(remain, dets_low)
        matches, u_remain, _ = linear_assignment(cost, 0.5)
        for ti, di in matches:
            remain[ti].update(dets_low[di], self.kf, fid, self._new_id)
            activated.append(remain[ti])
        for ti in u_remain:
            t = remain[ti]
            if t.state != TrackState.LOST:
                t.state = TrackState.LOST
                lost.append(t)

        # 3) unconfirmed (one-frame-old) tracks vs leftover high detections
        leftover = [dets_high[i] for i in u_det]
        cost = fuse_score(iou_distance(unconfirmed, leftover), leftover)
        matches, u_unconf, u_det = linear_assignment(cost, 0.7)
        for ti, di in matches:
            unconfirmed[ti].update(leftover[di], self.kf, fid, self._new_id)
            activated.append(unconfirmed[ti])
        for ti in u_unconf:
            unconfirmed[ti].state = TrackState.REMOVED
            removed.append(unconfirmed[ti])

        # 4) start new tracks from confident unmatched detections
        for di in u_det:
            t = leftover[di]
            if t.score >= self.new_track_thresh:
                t.activate(self.kf, fid, self._new_id)
                activated.append(t)

        # 5) forget tracks lost for too long
        for t in self.lost:
            if fid - t.end_frame > self.max_time_lost:
                t.state = TrackState.REMOVED
                removed.append(t)

        ids = lambda ts: {id(t) for t in ts}
        self.tracked = [t for t in self.tracked if t.state == TrackState.TRACKED]
        seen = ids(self.tracked)
        for t in activated + refound:
            if id(t) not in seen:
                self.tracked.append(t)
                seen.add(id(t))
        gone = ids(self.tracked) | ids(removed)
        self.lost = [t for t in self.lost + lost if id(t) not in gone and t.state == TrackState.LOST]
        self._remove_duplicates()

        return [TrackedObject(t.track_id, t.cls, t.score, t.xyxy.astype(np.float32), t.det_index >= 0)
                for t in self.tracked if t.is_activated]

    def _remove_duplicates(self) -> None:
        """Drop a lost track that overlaps a tracked one almost perfectly (keep the older)."""
        if not self.tracked or not self.lost:
            return
        cost = iou_distance(self.tracked, self.lost)
        drop_t, drop_l = set(), set()
        for p, q in zip(*np.where(cost < 0.15)):
            age_t = self.tracked[p].frame_id - self.tracked[p].start_frame
            age_l = self.lost[q].frame_id - self.lost[q].start_frame
            (drop_l if age_t > age_l else drop_t).add(q if age_t > age_l else p)
        self.tracked = [t for i, t in enumerate(self.tracked) if i not in drop_t]
        self.lost = [t for i, t in enumerate(self.lost) if i not in drop_l]
