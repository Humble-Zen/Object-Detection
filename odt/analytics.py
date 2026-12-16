"""Analytics engine: trajectories, line crossing, region monitoring and movement.

Timestamps (``t``) are seconds since the session started: video time for
recorded files, wall-clock time for live streams.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .config import CATEGORY_GROUPS, PipelineConfig
from .tracker import TrackedObject

COMPASS = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]


@dataclass
class Event:
    t: float
    frame_idx: int
    type: str                 # line_cross | zone_enter | zone_exit | stationary | track_start | track_end
    track_id: int
    class_name: str
    ref_id: str = ""          # line or zone id
    direction: str = ""       # in / out for line crossings
    value: Optional[float] = None  # dwell seconds, track duration, ...

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class TrackInfo:
    track_id: int
    class_name: str
    first_t: float
    last_t: float
    last_frame: int = 0
    trajectory: deque = field(default_factory=lambda: deque(maxlen=600))  # (t, x, y)
    line_side: dict = field(default_factory=dict)       # line id -> -1 / +1
    line_last_cross_t: dict = field(default_factory=dict)
    zones_inside: dict = field(default_factory=dict)    # zone id -> entered at t
    stationary: bool = False
    box_diag: float = 1.0
    direction: str = ""
    speed_kmh: Optional[float] = None
    distance_px: float = 0.0


def point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


class AnalyticsEngine:
    LOST_TIMEOUT_S = 2.0      # a track unseen this long is considered gone
    CROSS_COOLDOWN_S = 0.5    # per track and line: ignore a second crossing this soon
    TIMESERIES_STEP_S = 1.0

    def __init__(self, config: PipelineConfig, frame_size: tuple[int, int], names: list[str]):
        self.cfg = config
        self.w, self.h = frame_size
        self.names = names
        diag = math.hypot(self.w, self.h)
        self.line_band = max(2.0, 0.006 * diag)  # hysteresis band around lines (px)

        self.lines = [(l.id, l.name, np.array([l.p1[0] * self.w, l.p1[1] * self.h]),
                       np.array([l.p2[0] * self.w, l.p2[1] * self.h])) for l in config.lines]
        self.zones = [(z.id, z.name, np.array([[x * self.w, y * self.h] for x, y in z.points], np.float32))
                      for z in config.zones]
        self.homography = None
        if config.calibration:
            src = np.array([[x * self.w, y * self.h] for x, y in config.calibration.image_points], np.float32)
            dst = np.array(config.calibration.world_points, np.float32)
            self.homography = cv2.getPerspectiveTransform(src, dst)

        self.tracks: dict[int, TrackInfo] = {}
        self.unique: dict[str, set[int]] = defaultdict(set)
        self.line_counts = {lid: {"in": Counter(), "out": Counter()} for lid, *_ in self.lines}
        self.zone_entries = {zid: Counter() for zid, *_ in self.zones}
        self.zone_exits = {zid: Counter() for zid, *_ in self.zones}
        self.zone_dwell: dict[str, list[float]] = {zid: [] for zid, *_ in self.zones}
        self.stationary_events = 0
        self.timeseries: list[dict] = []
        self._next_ts = 0.0
        self.last_t = 0.0
        self.durations: list[float] = []
        self.speeds: list[float] = []

    # ------------------------------------------------------------------ helpers
    def _anchor(self, b: np.ndarray) -> tuple[float, float]:
        if self.cfg.anchor == "center":
            return float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)
        return float((b[0] + b[2]) / 2), float(b[3])

    def _to_world(self, x: float, y: float) -> tuple[float, float]:
        p = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), self.homography)[0, 0]
        return float(p[0]), float(p[1])

    @staticmethod
    def _signed_distance(p, a, b) -> tuple[float, float]:
        """Signed distance of p from line a->b (+ = right-hand side on screen), and
        projection parameter along the segment (0 at a, 1 at b)."""
        d = b - a
        L = float(np.hypot(*d)) or 1e-9
        rel = np.asarray(p) - a
        cross = d[0] * rel[1] - d[1] * rel[0]
        return float(cross / L), float(np.dot(rel, d) / (L * L))

    # ------------------------------------------------------------------ main update
    def update(self, objects: list[TrackedObject], t: float, frame_idx: int) -> list[Event]:
        events: list[Event] = []
        self.last_t = t
        for obj in objects:
            name = self.names[obj.class_id] if obj.class_id < len(self.names) else str(obj.class_id)
            info = self.tracks.get(obj.track_id)
            if info is None:
                info = TrackInfo(obj.track_id, name, t, t)
                self.tracks[obj.track_id] = info
                events.append(Event(t, frame_idx, "track_start", obj.track_id, name))
            info.class_name = name
            info.last_t, info.last_frame = t, frame_idx
            self.unique[name].add(obj.track_id)
            b = obj.xyxy
            info.box_diag = float(math.hypot(b[2] - b[0], b[3] - b[1])) or 1.0
            x, y = self._anchor(b)
            if info.trajectory:
                _, px, py = info.trajectory[-1]
                info.distance_px += math.hypot(x - px, y - py)
            info.trajectory.append((t, x, y))

            events += self._lines(info, (x, y), t, frame_idx)
            events += self._zones(info, (x, y), t, frame_idx)
            events += self._movement(info, t, frame_idx)

        events += self._expire(t, frame_idx)
        self._sample_timeseries(t, objects)
        return events

    def _lines(self, info: TrackInfo, p, t, fi) -> list[Event]:
        out = []
        for lid, _, a, b in self.lines:
            dist, proj = self._signed_distance(p, a, b)
            if abs(dist) < self.line_band:
                continue  # inside the hysteresis band: keep the previous side
            side = 1 if dist > 0 else -1
            prev = info.line_side.get(lid)
            info.line_side[lid] = side
            if prev is None or prev == side or not (-0.05 <= proj <= 1.05):
                continue
            last = info.line_last_cross_t.get(lid)
            if last is not None and t - last < self.CROSS_COOLDOWN_S:
                continue
            info.line_last_cross_t[lid] = t
            direction = "in" if prev > 0 else "out"
            self.line_counts[lid][direction][info.class_name] += 1
            out.append(Event(t, fi, "line_cross", info.track_id, info.class_name, lid, direction))
        return out

    def _zones(self, info: TrackInfo, p, t, fi) -> list[Event]:
        out = []
        for zid, _, poly in self.zones:
            inside = point_in_polygon(p, poly)
            was = zid in info.zones_inside
            if inside and not was:
                info.zones_inside[zid] = t
                self.zone_entries[zid][info.class_name] += 1
                out.append(Event(t, fi, "zone_enter", info.track_id, info.class_name, zid))
            elif not inside and was:
                out.append(self._exit_zone(info, zid, t, fi))
        return out

    def _exit_zone(self, info: TrackInfo, zid: str, t: float, fi: int) -> Event:
        dwell = t - info.zones_inside.pop(zid)
        self.zone_exits[zid][info.class_name] += 1
        self.zone_dwell[zid].append(dwell)
        return Event(t, fi, "zone_exit", info.track_id, info.class_name, zid, value=round(dwell, 3))

    def _movement(self, info: TrackInfo, t, fi) -> list[Event]:
        out = []
        traj = info.trajectory
        # direction over the last ~0.5 s
        recent = [p for p in traj if t - p[0] <= 0.5]
        if len(recent) >= 2:
            dx, dy = recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2]
            if math.hypot(dx, dy) > 0.05 * info.box_diag:
                ang = math.degrees(math.atan2(dy, dx)) % 360
                info.direction = COMPASS[int(((ang + 22.5) % 360) // 45)]
            else:
                info.direction = "still"
            if self.homography is not None and recent[-1][0] > recent[0][0]:
                wx0, wy0 = self._to_world(recent[0][1], recent[0][2])
                wx1, wy1 = self._to_world(recent[-1][1], recent[-1][2])
                mps = math.hypot(wx1 - wx0, wy1 - wy0) / (recent[-1][0] - recent[0][0])
                info.speed_kmh = round(mps * 3.6, 1)

        # stationary: has barely moved for `stationary_seconds`
        win = self.cfg.stationary_seconds
        if t - info.first_t >= win:
            pts = np.array([(x, y) for (pt, x, y) in traj if t - pt <= win])
            spread = float(np.max(np.hypot(*(pts - pts[-1]).T))) if len(pts) else 0.0
            is_still = spread < self.cfg.stationary_tolerance * info.box_diag
            if is_still and not info.stationary:
                self.stationary_events += 1
                out.append(Event(t, fi, "stationary", info.track_id, info.class_name, value=win))
            info.stationary = is_still
        return out

    def _finish_track(self, info: TrackInfo, t: float, fi: int) -> list[Event]:
        out = [self._exit_zone(info, zid, t, fi) for zid in list(info.zones_inside)]
        dur = info.last_t - info.first_t
        self.durations.append(dur)
        if info.speed_kmh is not None:
            self.speeds.append(info.speed_kmh)
        out.append(Event(t, fi, "track_end", info.track_id, info.class_name, value=round(dur, 3)))
        return out

    def _expire(self, t: float, fi: int) -> list[Event]:
        out = []
        for tid in [k for k, v in self.tracks.items() if t - v.last_t > self.LOST_TIMEOUT_S]:
            info = self.tracks.pop(tid)
            out += self._finish_track(info, info.last_t, info.last_frame)
        return out

    def close(self) -> list[Event]:
        """Finish every open track (end of session)."""
        out = []
        for info in list(self.tracks.values()):
            out += self._finish_track(info, info.last_t, info.last_frame)
        self.tracks.clear()
        return out

    # ------------------------------------------------------------------ reporting
    def active_ids(self, t: Optional[float] = None) -> list[int]:
        t = self.last_t if t is None else t
        return [k for k, v in self.tracks.items() if v.last_t >= t - 1e-6]

    def _sample_timeseries(self, t: float, objects: list[TrackedObject]) -> None:
        if t < self._next_ts:
            return
        self._next_ts = t + self.TIMESERIES_STEP_S
        active = Counter(self.tracks[o.track_id].class_name for o in objects if o.track_id in self.tracks)
        self.timeseries.append({
            "t": round(t, 2),
            "active": dict(active),
            "unique": sum(len(v) for v in self.unique.values()),
            "in": sum(sum(c["in"].values()) for c in self.line_counts.values()),
            "out": sum(sum(c["out"].values()) for c in self.line_counts.values()),
        })
        if len(self.timeseries) > 3600:  # keep long sessions bounded: halve resolution
            self.timeseries = self.timeseries[::2]
            self.TIMESERIES_STEP_S *= 2

    def occupancy(self) -> dict[str, dict[str, int]]:
        occ = {zid: Counter() for zid, *_ in self.zones}
        for info in self.tracks.values():
            for zid in info.zones_inside:
                occ[zid][info.class_name] += 1
        return {k: dict(v) for k, v in occ.items()}

    def snapshot(self, objects: list[TrackedObject]) -> dict:
        """Live statistics for the dashboard."""
        unique_by_class = {k: len(v) for k, v in self.unique.items()}
        active = Counter(self.tracks[o.track_id].class_name for o in objects if o.track_id in self.tracks)
        groups = {g: sum(unique_by_class.get(c, 0) for c in members) for g, members in CATEGORY_GROUPS.items()}
        return {
            "t": round(self.last_t, 2),
            "unique_total": sum(unique_by_class.values()),
            "unique_by_class": unique_by_class,
            "active_total": len(objects),
            "active_by_class": dict(active),
            "groups": groups,
            "lines": [{"id": lid, "name": name,
                       "in": dict(self.line_counts[lid]["in"]), "out": dict(self.line_counts[lid]["out"]),
                       "in_total": sum(self.line_counts[lid]["in"].values()),
                       "out_total": sum(self.line_counts[lid]["out"].values())}
                      for lid, name, *_ in self.lines],
            "zones": [{"id": zid, "name": name,
                       "occupancy": self.occupancy()[zid],
                       "entries": dict(self.zone_entries[zid]), "exits": dict(self.zone_exits[zid]),
                       "avg_dwell_s": round(float(np.mean(self.zone_dwell[zid])), 2) if self.zone_dwell[zid] else None}
                      for zid, name, *_ in self.zones],
            "stationary_now": sum(1 for o in objects if o.track_id in self.tracks and self.tracks[o.track_id].stationary),
            "stationary_events": self.stationary_events,
        }

    def summary(self) -> dict:
        snap = self.snapshot([])
        snap.pop("active_total"); snap.pop("active_by_class"); snap.pop("stationary_now")
        for z in snap["zones"]:
            z.pop("occupancy")
        snap["entries_total"] = sum(sum(c.values()) for c in self.zone_entries.values())
        snap["exits_total"] = sum(sum(c.values()) for c in self.zone_exits.values())
        snap["avg_track_duration_s"] = round(float(np.mean(self.durations)), 2) if self.durations else None
        snap["avg_speed_kmh"] = round(float(np.mean(self.speeds)), 1) if self.speeds else None
        snap["speed_calibrated"] = self.homography is not None
        snap["timeseries"] = self.timeseries
        return snap
