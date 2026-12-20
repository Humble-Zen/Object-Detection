"""Draws detections, track IDs, trajectories, lines and zones onto frames."""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

from .analytics import AnalyticsEngine
from .tracker import TrackedObject


def class_color(class_id: int) -> tuple[int, int, int]:
    h = (class_id * 0.137) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _label(img, text, org, color, scale=0.5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(max(org[1], th + base + 2))
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)


def _blur_box(img: np.ndarray, box: np.ndarray) -> None:
    """Pixelate a plate (with a margin) so it cannot be read."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.25
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    small = cv2.resize(img[y1:y2, x1:x2], (6, 2), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)


def annotate(frame: np.ndarray, objects: list[TrackedObject], engine: AnalyticsEngine,
             fps: float | None = None, latency_ms: float | None = None, plates=None,
             t: float | None = None, blur_plates: bool = False) -> np.ndarray:
    img = frame
    scale = max(0.4, min(img.shape[1] / 1280, 1.2)) * 0.55

    # number plates: blur first, so nothing is drawn over a blurred area
    overlays = plates.overlays(objects, t) if plates is not None and t is not None else []
    if blur_plates:
        for box, *_ in overlays:
            if box is not None:
                _blur_box(img, box)

    # zones (semi-transparent)
    if engine.zones:
        overlay = img.copy()
        occ = engine.occupancy()
        for zid, name, poly in engine.zones:
            cv2.fillPoly(overlay, [poly.astype(np.int32)], (255, 160, 60))
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
        for zid, name, poly in engine.zones:
            cv2.polylines(img, [poly.astype(np.int32)], True, (255, 160, 60), 2, cv2.LINE_AA)
            _label(img, f"{name}: {sum(occ[zid].values())} inside", poly[0], (255, 200, 120), scale)

    # counting lines with an arrow showing the "in" direction
    for lid, name, a, b in engine.lines:
        pa, pb = tuple(a.astype(int)), tuple(b.astype(int))
        cv2.line(img, pa, pb, (60, 220, 255), 2, cv2.LINE_AA)
        mid = (a + b) / 2
        d = b - a
        n = np.array([d[1], -d[0]]) / (np.hypot(*d) or 1)  # left-hand normal = "in"
        cv2.arrowedLine(img, tuple(mid.astype(int)), tuple((mid + n * 30).astype(int)),
                        (60, 220, 255), 2, cv2.LINE_AA, tipLength=0.35)
        c = engine.line_counts[lid]
        _label(img, f"{name}  in {sum(c['in'].values())}  out {sum(c['out'].values())}",
               (pa[0], pa[1] - 6), (60, 220, 255), scale)

    # tracks: trail + box + label
    for o in objects:
        color = class_color(o.class_id)
        info = engine.tracks.get(o.track_id)
        if info and engine.cfg.trail_seconds > 0:
            pts = [(int(x), int(y)) for (t, x, y) in info.trajectory if info.last_t - t <= engine.cfg.trail_seconds]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = o.xyxy.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        name = info.class_name if info else str(o.class_id)
        extra = ""
        if info and info.stationary:
            extra = " still"
        elif info and info.speed_kmh is not None:
            extra = f" {info.speed_kmh:.0f}km/h"
        _label(img, f"#{o.track_id} {name} {o.confidence:.2f}{extra}", (x1, y1 - 2), color, scale)

    if not blur_plates:  # plate boxes and readings (hidden when plates are blurred)
        for box, text, conf, vehicle in overlays:
            if box is not None:
                cv2.rectangle(img, tuple(box[:2].astype(int)), tuple(box[2:].astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
            if text:
                at = (vehicle[0], vehicle[3] + 2 + 22 * scale) if vehicle is not None else \
                    (box[0], box[1] - 2) if box is not None else None
                if at is not None:
                    _label(img, f"{text} {conf:.2f}", at, (255, 255, 255), scale)

    if fps is not None:
        txt = f"{fps:5.1f} FPS" + (f" | {latency_ms:.0f} ms" if latency_ms is not None else "")
        txt += f" | active {len(objects)} | unique {sum(len(v) for v in engine.unique.values())}"
        _label(img, txt, (8, 24), (240, 240, 240), scale * 1.1)
    return img
