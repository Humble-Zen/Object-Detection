import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odt.config import COCO_CLASSES  # noqa: E402
from odt.detector import Detections  # noqa: E402


class FakeDetector:
    """Detects bright rectangles as 'car' (class 2): lets tests run without a model."""

    names = list(COCO_CLASSES)
    model_name = "fake"
    providers = ["test"]

    def class_ids(self, wanted):
        return np.array([self.names.index(c) for c in wanted if c in self.names])

    def detect(self, frame, conf=0.35, iou=0.5, imgsz=640, class_ids=None, max_det=300):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours((gray > 200).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50]
        if not boxes:
            return Detections(inference_ms=1.0)
        xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in boxes], np.float32)
        return Detections(xyxy, np.full(len(boxes), 0.9, np.float32), np.full(len(boxes), 2, np.int32), 1.0)


def moving_box_frames(n=40, size=(320, 240), box=30, start=(20, 150), step=(0, -3)):
    """A white square moving upward over a black background."""
    w, h = size
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        x, y = start[0] + step[0] * i, start[1] + step[1] * i
        cv2.rectangle(f, (int(x), int(y)), (int(x) + box, int(y) + box), (255, 255, 255), -1)
        yield f


@pytest.fixture
def fake_detector():
    return FakeDetector()


@pytest.fixture
def synthetic_video(tmp_path):
    path = tmp_path / "moving.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for f in moving_box_frames(n=40):
        vw.write(f)
    vw.release()
    return path
