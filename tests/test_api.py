import csv
import io
import json
import time
from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

from odt.api.main import create_app
from odt.config import Settings

from .conftest import moving_box_frames

LINE = {"id": "L1", "name": "Mid", "p1": [0, 0.5], "p2": [1, 0.5]}
ZONE = {"id": "Z1", "name": "Top", "points": [[0, 0], [1, 0], [1, 0.3], [0, 0.3]]}


@pytest.fixture
def client(tmp_path, fake_detector):
    settings = Settings(data_dir=tmp_path / "data", model_path=Path("unused.onnx"), ort_threads=1, max_upload_mb=20,
                        max_video_seconds=60, max_live_sessions=1, keep_sessions=10, allowed_origins=["*"])
    with TestClient(create_app(settings, detector=fake_detector)) as c:
        yield c


def wait_done(client, sid, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get(f"/api/sessions/{sid}").json()
        if s["status"] not in ("queued", "processing"):
            return s
        time.sleep(0.2)
    raise TimeoutError(sid)


def test_meta_and_health(client):
    assert client.get("/api/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert "person" in meta["classes"] and meta["default_config"]["imgsz"] == 640


def test_video_job_end_to_end(client, synthetic_video):
    cfg = {"classes": ["car"], "lines": [LINE], "zones": [ZONE], "target_fps": 0}
    with open(synthetic_video, "rb") as f:
        r = client.post("/api/sessions/video", files={"file": ("moving.mp4", f, "video/mp4")},
                        data={"config": json.dumps(cfg)})
    assert r.status_code == 201, r.text
    s = wait_done(client, r.json()["id"])
    assert s["status"] == "completed", s.get("error")
    summ = s["summary"]
    assert summ["unique_total"] == 1
    assert summ["lines"][0]["in_total"] == 1 and summ["lines"][0]["out_total"] == 0
    assert summ["zones"][0]["entries"] == {"car": 1}
    assert s["has_video"] and s["perf"]["frames"] == 40

    video = client.get(f"/api/sessions/{s['id']}/video")
    assert video.status_code == 200 and video.content[4:8] == b"ftyp"  # MP4 container

    rows = list(csv.DictReader(io.StringIO(client.get(f"/api/sessions/{s['id']}/export/events.csv").text)))
    assert [r["type"] for r in rows if r["type"] == "line_cross"] == ["line_cross"]
    tracks = list(csv.DictReader(io.StringIO(client.get(f"/api/sessions/{s['id']}/export/tracks.csv").text)))
    assert len(tracks) == 1 and tracks[0]["class_name"] == "car" and tracks[0]["line_crossings_in"] == "1"
    for kind in ("detections", "summary"):
        assert client.get(f"/api/sessions/{s['id']}/export/{kind}.csv").status_code == 200

    assert any(x["id"] == s["id"] for x in client.get("/api/sessions").json())
    assert client.delete(f"/api/sessions/{s['id']}").status_code == 200
    assert client.get(f"/api/sessions/{s['id']}").status_code == 404


def test_rejects_bad_uploads(client):
    r = client.post("/api/sessions/video", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    r = client.post("/api/sessions/video", files={"file": ("broken.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 400
    r = client.post("/api/sessions/video", files={"file": ("x.mp4", b"x", "video/mp4")},
                    data={"config": json.dumps({"conf_threshold": 5})})
    assert r.status_code == 422


def test_live_websocket(client):
    with client.websocket_connect("/api/ws/live") as ws:
        ws.send_text(json.dumps({"type": "start", "width": 320, "height": 240,
                                 "config": {"classes": ["car"], "lines": [LINE]}}))
        started = ws.receive_json()
        assert started["type"] == "started"
        results = []
        for f in moving_box_frames(n=30):
            ws.send_bytes(cv2.imencode(".jpg", f)[1].tobytes())
            results.append(ws.receive_json())
        ws.send_text(json.dumps({"type": "stop"}))
        ended = ws.receive_json()
    assert ended["type"] == "ended"
    assert results[-1]["objects"][0]["id"] == 1 and results[-1]["objects"][0]["cls"] == "car"
    assert results[-1]["stats"]["lines"][0]["in_total"] == 1
    s = client.get(f"/api/sessions/{started['session_id']}").json()
    assert s["status"] == "completed" and s["source_type"] == "webcam" and s["summary"]["unique_total"] == 1
