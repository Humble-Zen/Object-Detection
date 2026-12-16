import numpy as np

from odt.analytics import AnalyticsEngine
from odt.config import COCO_CLASSES, LineConfig, PipelineConfig, ZoneConfig
from odt.detector import Detections, batched_nms, box_iou, letterbox
from odt.tracker import ByteTracker, TrackedObject


def dets(boxes, scores=None, cls=2):
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    scores = np.full(len(boxes), 0.9, np.float32) if scores is None else np.array(scores, np.float32)
    return Detections(boxes, scores, np.full(len(boxes), cls, np.int32))


# ------------------------------------------------------------------ detector maths
def test_box_iou_and_nms():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-5)
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], np.float32)
    keep = batched_nms(boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]  # same-class overlap suppressed, other class kept


def test_letterbox_keeps_aspect_ratio():
    img = np.zeros((720, 1280, 3), np.uint8)
    out, r, (px, py) = letterbox(img, 640)
    assert out.shape[:2] == (384, 640) and r == 0.5 and px == 0 and py == 12


# ------------------------------------------------------------------ tracker
def test_ids_persist_and_survive_short_occlusion():
    tr = ByteTracker(track_buffer=10)
    ids = []
    for i in range(30):
        x = 10 + 4 * i
        boxes = [[x, 50, x + 20, 90], [200 - 3 * i, 120, 220 - 3 * i, 160]]
        if 12 <= i < 16:  # first object hidden for 4 frames
            boxes = boxes[1:]
        out = tr.update(dets(boxes))
        ids.append({o.track_id for o in out})
    assert ids[0] == {1, 2}
    assert ids[-1] == {1, 2}, "object should be re-identified after a short occlusion"


def test_low_score_detections_keep_tracks_alive():
    tr = ByteTracker(track_high_thresh=0.5, track_low_thresh=0.1, track_buffer=1)
    for i in range(5):
        tr.update(dets([[10 + 2 * i, 10, 40 + 2 * i, 40]]))
    # confidence drops (partial occlusion): ByteTrack's second association keeps the ID
    for i in range(5, 10):
        out = tr.update(dets([[10 + 2 * i, 10, 40 + 2 * i, 40]], scores=[0.2]))
        assert [o.track_id for o in out] == [1]


# ------------------------------------------------------------------ analytics
def obj(tid, cx, cy, size=20, cls=2):
    return TrackedObject(tid, cls, 0.9, np.array([cx - size / 2, cy - size, cx + size / 2, cy], np.float32), True)


def engine(**kw):
    cfg = PipelineConfig(lines=[LineConfig(id="L1", name="Mid", p1=(0, 0.5), p2=(1, 0.5))],
                         zones=[ZoneConfig(id="Z1", name="Box", points=[(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)])],
                         **kw)
    return AnalyticsEngine(cfg, (200, 200), COCO_CLASSES)


def test_line_crossing_direction_and_no_double_count_on_jitter():
    eng = engine()
    # moving up across y=100: right-hand side of p1->p2 (below) to left-hand side => "in"
    ys = [130, 120, 110, 104, 101, 99, 101, 99, 96, 90, 80, 70]  # jitter around the line
    for i, y in enumerate(ys):
        eng.update([obj(1, 50, y)], t=i * 0.1, frame_idx=i)
    assert eng.line_counts["L1"]["in"]["car"] == 1
    assert sum(eng.line_counts["L1"]["out"].values()) == 0
    # moving down => "out"
    for i, y in enumerate(range(70, 140, 10)):
        eng.update([obj(2, 150, y)], t=2 + i * 0.1, frame_idx=20 + i)
    assert eng.line_counts["L1"]["out"]["car"] == 1


def test_zone_entry_exit_dwell_and_lost_track():
    eng = engine()
    path = [(20, 20), (150, 150), (150, 160), (150, 170), (20, 20)]
    events = []
    for i, (x, y) in enumerate(path):
        events += eng.update([obj(1, x, y)], t=float(i), frame_idx=i)
    types = [e.type for e in events if e.type.startswith("zone")]
    assert types == ["zone_enter", "zone_exit"]
    assert [e.value for e in events if e.type == "zone_exit"] == [3.0]
    # a track that disappears inside the zone is closed with an exit after the timeout
    eng.update([obj(2, 150, 150)], t=10, frame_idx=10)
    ev = eng.update([], t=13, frame_idx=13)
    assert {e.type for e in ev} >= {"zone_exit", "track_end"}


def test_stationary_detection():
    eng = engine(stationary_seconds=2)
    flagged = []
    for i in range(40):
        ev = eng.update([obj(1, 40 + (i % 2) * 0.5, 40)], t=i * 0.1, frame_idx=i)
        flagged += [e for e in ev if e.type == "stationary"]
    assert len(flagged) == 1 and eng.tracks[1].stationary


def test_speed_requires_calibration():
    from odt.config import CalibrationConfig
    eng = engine()
    for i in range(10):
        eng.update([obj(1, 20 + 10 * i, 50)], t=i * 0.1, frame_idx=i)
    assert eng.tracks[1].speed_kmh is None
    cal = CalibrationConfig(image_points=[(0, 0), (1, 0), (1, 1), (0, 1)], world_points=[(0, 0), (20, 0), (20, 20), (0, 20)])
    eng = engine(calibration=cal)
    for i in range(10):
        eng.update([obj(1, 20 + 10 * i, 50)], t=i * 0.1, frame_idx=i)
    # 10 px per 0.1 s at 0.1 m/px => 10 m/s => 36 km/h
    assert abs(eng.tracks[1].speed_kmh - 36.0) < 0.5
