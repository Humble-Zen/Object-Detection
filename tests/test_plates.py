import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from odt.anpr import PlateRecognizer, _Read, fuse_reads
from odt.api.main import create_app
from odt.config import PipelineConfig, Settings
from odt.plates import PlateRead, decode_greedy, decode_indian, decode_indian_rows, is_valid_plate
from odt.session import SessionRecorder
from odt.storage import Storage

from .conftest import moving_box_frames

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
PAD = "_"


def slot_probs(slots: list[dict[str, float]], n_slots: int = 10) -> np.ndarray:
    """Probability matrix from per-slot {char: prob}; unspecified slots are padding."""
    p = np.full((n_slots, len(ALPHABET)), 1e-4, np.float32)
    for i in range(n_slots):
        dist = slots[i] if i < len(slots) else {PAD: 1.0}
        for ch, v in dist.items():
            p[i, ALPHABET.index(ch)] = v
    return p / p.sum(1, keepdims=True)


def sure(text: str) -> list[dict[str, float]]:
    return [{c: 0.97} for c in text]


def test_indian_rules_fix_lookalike_characters():
    slots = sure("MH12AB1234")
    slots[2] = {"I": 0.6, "1": 0.4}   # district digit read as I
    slots[5] = {"8": 0.6, "B": 0.4}   # series letter read as 8
    slots[8] = {"O": 0.55, "3": 0.45}  # number digit read as O
    probs = slot_probs(slots)
    assert decode_greedy(probs, ALPHABET, PAD)[0] == "MHI2A812O4"
    text, _, char_p = decode_indian(probs, ALPHABET, PAD)
    assert text == "MH12AB1234" and len(char_p) == 10


def test_indian_rules_keep_valid_short_and_bharat_plates():
    for plate in ["KL498262", "DL3CD1210", "22BH1234AA", "MP04PA0434"]:
        text, *_ = decode_indian(slot_probs(sure(plate)), ALPHABET, PAD)
        assert text == plate


def test_plate_format_validation():
    for ok in ["MH12AB1234", "KL498262", "DL3CD1210", "22BH1234AA", "TN58D5353"]:
        assert is_valid_plate(ok), ok
    for bad in ["XX12AB1234", "MH12AI1234", "1234", "", "MH12AB12345"]:
        assert not is_valid_plate(bad), bad
    assert is_valid_plate("ANYTHING1", region="ANY")


def test_two_line_plate_decoding():
    top = slot_probs(sure("MH18"))
    bottom = slot_probs([{"A": 0.97}, {"4": 0.6, "A": 0.4}] + sure("1002"))  # "A41002" cannot be a plate
    text, *_ = decode_indian_rows(top, bottom, ALPHABET, PAD)
    assert text == "MH18AA1002"


def test_fusing_reads_votes_per_character():
    reads = [_Read("MH12AB1284", 0.9, 0.9, 1), _Read("MH12AB1734", 0.9, 0.9, 1), _Read("MH12AB1234", 0.8, 0.8, 1)]
    text, conf, agreeing, lines, cands = fuse_reads(reads)
    assert text == "MH12AB1234" and agreeing == 1 and lines == 1 and 0 < conf < 1
    assert fuse_reads([]) == ("", 0.0, 0, 1, {})


class FakePlateReader:
    """Finds a plate at the bottom of the searched region and reads a scripted text."""

    region = "IN"

    def __init__(self, texts=("MH12AB1234",), conf=0.95):
        self.texts, self.conf, self.calls = list(texts), conf, 0

    def detect(self, frame, region_box=None, conf=0.3):
        x1, y1, x2, y2 = region_box if region_box is not None else (0, 0, frame.shape[1], frame.shape[0])
        w, h = x2 - x1, y2 - y1
        box = np.array([[x1 + 0.3 * w, y1 + 0.7 * h, x1 + 0.7 * w, y1 + 0.85 * h]], np.float32)
        return box, np.array([0.9], np.float32)

    def read_crop(self, crop, two_line=True, region=None):
        text = self.texts[self.calls % len(self.texts)]
        self.calls += 1
        return PlateRead(text, self.conf, self.conf, 1, True)


def test_recognizer_reads_each_vehicle_and_stores_plates(tmp_path, fake_detector):
    storage = Storage(tmp_path / "db.sqlite3")
    reader = FakePlateReader(texts=["MH12AB1234", "MH12AB1284", "MH12AB1234"])
    cfg = PipelineConfig(classes=["car"], plates=True)
    storage.create_session("s1", "video", "test", cfg.model_dump())
    rec = SessionRecorder(storage, "s1", fake_detector, cfg, (320, 240), 10.0, plate_reader=reader, data_dir=tmp_path)
    for i, f in enumerate(moving_box_frames(n=30, box=60, start=(40, 170))):  # tall enough to read
        rec.process(f, i / 10)
    summary = rec.finish()

    assert summary["plates"]["plates_read"] == 1
    assert 3 <= reader.calls <= 25  # re-read only when due, not on every frame
    [plate] = storage.list_plates("s1")
    assert plate["text"] == "MH12AB1234" and plate["class_name"] == "car" and plate["reads"] == reader.calls
    assert (tmp_path / "plates" / "s1" / plate["image"]).exists()
    assert (tmp_path / "plates" / "s1" / plate["image_enhanced"]).exists()
    events = list(storage.iter_query("SELECT type, ref_id FROM events WHERE session_id='s1' AND type='plate'"))
    assert [tuple(e) for e in events] == [("plate", "MH12AB1234")]
    assert storage.search_plates("12ab")[0]["text"] == "MH12AB1234"  # case-insensitive, partial
    assert storage.search_plates("12BA") == []


def test_recognizer_needs_plate_models(fake_detector):
    with pytest.raises(ValueError):
        SessionRecorder(None, "x", fake_detector, PipelineConfig(plates=True), (320, 240), 10.0)


@pytest.fixture
def car_video(tmp_path):
    import cv2
    path = tmp_path / "car.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for f in moving_box_frames(n=40, box=60, start=(40, 170)):
        vw.write(f)
    vw.release()
    return path


def test_plate_api_end_to_end(tmp_path, fake_detector, car_video):
    settings = Settings(data_dir=tmp_path / "data", model_path=Path("unused.onnx"), ort_threads=1, max_upload_mb=20,
                        max_video_seconds=60, max_live_sessions=1, keep_sessions=10, allowed_origins=[])
    with TestClient(create_app(settings, detector=fake_detector, plate_reader=FakePlateReader())) as client:
        assert client.get("/api/meta").json()["plates_available"] is True
        cfg = {"classes": ["car"], "target_fps": 0, "plates": True, "blur_plates": True}
        with open(car_video, "rb") as f:
            r = client.post("/api/sessions/video", files={"file": ("car.mp4", f, "video/mp4")},
                            data={"config": json.dumps(cfg)})
        assert r.status_code == 201, r.text
        sid = r.json()["id"]
        for _ in range(300):
            s = client.get(f"/api/sessions/{sid}").json()
            if s["status"] not in ("queued", "processing"):
                break
            time.sleep(0.1)
        assert s["status"] == "completed", s.get("error")
        assert s["counts"]["plates"] == 1 and s["summary"]["plates"]["plates_read"] == 1

        [plate] = client.get(f"/api/sessions/{sid}/plates").json()
        assert plate["text"] == "MH12AB1234"
        for enhanced in ("false", "true"):
            img = client.get(f"/api/sessions/{sid}/plates/{plate['track_id']}/image?enhanced={enhanced}")
            assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"  # JPEG
        assert client.get(f"/api/sessions/{sid}/plates/999/image").status_code == 404

        found = client.get("/api/plates", params={"q": "mh 12"}).json()
        assert [p["session_id"] for p in found] == [sid] and found[0]["source_name"] == "car.mp4"
        assert client.get("/api/plates", params={"q": "%"}).status_code == 400
        assert client.get("/api/plates", params={"q": "ZZ99"}).json() == []

        rows = list(csv.reader(io.StringIO(client.get(f"/api/sessions/{sid}/export/plates.csv").text)))
        assert rows[0][:3] == ["track_id", "class_name", "plate"] and rows[1][2] == "MH12AB1234"

        assert client.delete(f"/api/sessions/{sid}").status_code == 200
        assert not (tmp_path / "data" / "plates" / sid).exists()
        assert client.get("/api/plates", params={"q": "MH12"}).json() == []


def test_plates_rejected_without_models(tmp_path, fake_detector, synthetic_video):
    settings = Settings(data_dir=tmp_path / "data", model_path=Path("unused.onnx"), ort_threads=1, max_upload_mb=20,
                        max_video_seconds=60, max_live_sessions=1, keep_sessions=10, allowed_origins=[],
                        plate_detector_path=tmp_path / "missing.onnx", plate_ocr_path=tmp_path / "missing2.onnx")
    with TestClient(create_app(settings, detector=fake_detector)) as client:
        assert client.get("/api/meta").json()["plates_available"] is False
        with open(synthetic_video, "rb") as f:
            r = client.post("/api/sessions/video", files={"file": ("moving.mp4", f, "video/mp4")},
                            data={"config": json.dumps({"plates": True})})
        assert r.status_code == 422


class FakeFramePlateReader(FakePlateReader):
    """Whole-frame search: the plate is the bottom strip of the bright 'vehicle'."""

    def detect(self, frame, region_box=None, conf=0.3):
        if region_box is not None:
            return super().detect(frame, region_box, conf)
        ys, xs = np.nonzero(frame[..., 0] > 200)
        if not len(xs):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        return super().detect(frame, (xs.min(), ys.min(), xs.max(), ys.max()), conf)


def test_close_up_mode_tracks_plates_on_the_whole_frame(tmp_path, fake_detector):
    storage = Storage(tmp_path / "db.sqlite3")
    reader = FakeFramePlateReader()
    cfg = PipelineConfig(classes=["car"], plates=True, plate_source="frame")
    rec = SessionRecorder(storage, "s1", fake_detector, cfg, (320, 240), 10.0, plate_reader=reader, data_dir=tmp_path)
    for i, f in enumerate(moving_box_frames(n=30, box=80, start=(40, 150))):  # plate 12 px tall: readable
        res = rec.process(f, i / 10)
        if i == 10:
            assert [o[1] for o in rec.pipeline.plates.overlays(res.objects, res.t)] == ["MH12AB1234"]
    summary = rec.finish()
    [plate] = storage.list_plates("s1")
    assert plate["text"] == "MH12AB1234" and plate["class_name"] == "car"  # linked to the vehicle around it
    assert summary["plates"]["plates_read"] == 1 and 3 <= reader.calls <= 25


def test_close_up_plate_without_a_detected_vehicle(tmp_path):
    class NoVehicles:  # the vehicle fills the frame and is not detected as one
        names, model_name, providers = ["person", "bicycle", "car"], "none", ["test"]

        def class_ids(self, wanted):
            return np.array([0])

        def detect(self, frame, **kw):
            from odt.detector import Detections
            return Detections(inference_ms=1.0)

    cfg = PipelineConfig(classes=["person"], plates=True, plate_source="frame")
    rec = SessionRecorder(None, "s1", NoVehicles(), cfg, (320, 240), 10.0, plate_reader=FakeFramePlateReader())
    for i, f in enumerate(moving_box_frames(n=30, box=80, start=(40, 150))):
        rec.process(f, i / 10)
    rec.finish()
    [plate] = rec.pipeline.plates.finished
    assert plate.text == "MH12AB1234" and plate.class_name == "vehicle"


def test_same_plate_on_two_tracks_is_merged():
    from odt.anpr import PlateResult
    rec = PlateRecognizer(FakePlateReader(), ["car"])
    crop = np.zeros((10, 30, 3), np.uint8)
    a = PlateResult(1, "car", "MH12AB1234", 0.9, 3, 3, 1, 0.0, 2.0, 1.0, 10, {"MH12AB1234": 3}, crop, quality=5.0)
    b = PlateResult(7, "truck", "MH12AB1234", 0.6, 2, 1, 1, 1.5, 4.0, 3.0, 30, {"MH12AB1234": 1, "MH12AB1284": 1},
                    crop, quality=9.0)
    c = PlateResult(9, "car", "MH12AB1234", 0.9, 3, 3, 1, 30.0, 32.0, 31.0, 300, {"MH12AB1234": 3}, crop, quality=5.0)
    assert rec._finalize(a) is a and not a.merged
    m = rec._finalize(b)
    assert m.merged and m.track_id == 1 and m.reads == 5 and m.agreeing == 4 and m.best_t == 3.0  # b's better shot
    assert m.first_t == 0.0 and m.last_t == 4.0 and m.candidates == {"MH12AB1234": 4, "MH12AB1284": 1}
    assert rec._finalize(c) is c and not c.merged  # 26 s later: another visit, kept separate
    assert len(rec.finished) == 2 and rec.stats()["plates_read"] == 2
