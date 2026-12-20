"""Configuration models shared by the pipeline, the API and the CLI.

All geometry (lines, zones, calibration points) is stored in *normalised*
image coordinates (0..1) so one configuration works for any resolution.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# Classes enabled by default: people, vehicles, two-wheelers and (optional) animals.
DEFAULT_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

# Category groups used by the dashboard (a class may belong to several groups).
CATEGORY_GROUPS: dict[str, set[str]] = {
    "people": {"person"},
    "vehicles": {"car", "motorcycle", "bus", "truck"},
    "two_wheelers": {"motorcycle", "bicycle"},
    "animals": {"dog", "cat"},
}

Point = tuple[float, float]


class LineConfig(BaseModel):
    """A virtual counting line from p1 to p2.

    Crossing from the right-hand side to the left-hand side of the vector
    p1 -> p2 (as seen on screen) counts as ``in``; the opposite is ``out``.
    """

    id: str
    name: str = "Line"
    p1: Point
    p2: Point


class ZoneConfig(BaseModel):
    id: str
    name: str = "Zone"
    points: list[Point] = Field(min_length=3)


class CalibrationConfig(BaseModel):
    """Maps four image points to four ground-plane points in metres.

    Speed is only estimated when this is supplied: pixel displacement alone
    does not give a real-world speed.
    """

    image_points: list[Point] = Field(min_length=4, max_length=4)
    world_points: list[Point] = Field(min_length=4, max_length=4)


class PipelineConfig(BaseModel):
    conf_threshold: float = Field(0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(0.5, ge=0.1, le=0.95)
    classes: list[str] = Field(default_factory=lambda: list(DEFAULT_CLASSES))
    imgsz: int = Field(640, ge=160, le=1280)

    lines: list[LineConfig] = Field(default_factory=list)
    zones: list[ZoneConfig] = Field(default_factory=list)
    anchor: Literal["bottom_center", "center"] = "bottom_center"

    # Analytics
    stationary_seconds: float = Field(5.0, ge=0.5, le=600)
    stationary_tolerance: float = Field(0.25, ge=0.01, le=2.0)  # fraction of box diagonal
    trail_seconds: float = Field(2.0, ge=0.0, le=30)
    calibration: Optional[CalibrationConfig] = None

    # Tracker (ByteTrack)
    track_low_thresh: float = Field(0.1, ge=0.01, le=0.9)
    track_buffer_seconds: float = Field(1.5, ge=0.1, le=30)
    match_thresh: float = Field(0.8, ge=0.1, le=1.0)

    # Uploaded videos: frames per second actually analysed (0 = every frame)
    target_fps: float = Field(15.0, ge=0, le=60)

    # Number plates (ANPR): read plates on cars, motorcycles, buses and trucks
    plates: bool = False
    plate_region: Literal["IN", "ANY"] = "IN"   # IN: decode with Indian plate rules
    # vehicles: search plates on detected vehicles (road / wide views);
    # frame: search the whole frame and track plates directly (close-up gate / parking cameras)
    plate_source: Literal["vehicles", "frame"] = "vehicles"
    blur_plates: bool = False                   # blur plates in the annotated video

    @field_validator("imgsz")
    @classmethod
    def _stride_multiple(cls, v: int) -> int:
        return max(160, int(round(v / 32)) * 32)

    @field_validator("classes")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("select at least one class")
        return v


class Settings(BaseModel):
    """Process-wide settings, read from environment variables.

    The app runs on the user's own machine, so limits default to 0 (= unlimited).
    """

    data_dir: Path
    model_path: Path
    ort_threads: int
    max_upload_mb: int       # 0 = unlimited
    max_video_seconds: float  # 0 = process the whole video
    max_live_sessions: int
    keep_sessions: int       # 0 = keep every session
    allowed_origins: list[str]
    max_live_seconds: float = 0  # 0 = unlimited
    plate_detector_path: Optional[Path] = None
    plate_ocr_path: Optional[Path] = None

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(__file__).resolve().parent.parent
        origins = os.getenv("ALLOWED_ORIGINS", "")
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", root / "data")),
            model_path=Path(os.getenv("MODEL_PATH", root / "models" / "yolo11n.onnx")),
            plate_detector_path=Path(os.getenv("PLATE_DETECTOR_PATH",
                                               root / "models" / "yolo-v9-s-608-license-plates-end2end.onnx")),
            plate_ocr_path=Path(os.getenv("PLATE_OCR_PATH", root / "models" / "cct_xs_v2_global.onnx")),
            ort_threads=int(os.getenv("ORT_THREADS", "0")),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "0")),
            max_video_seconds=float(os.getenv("MAX_VIDEO_SECONDS", "0")),
            max_live_sessions=int(os.getenv("MAX_LIVE_SESSIONS", "4")),
            keep_sessions=int(os.getenv("KEEP_SESSIONS", "0")),
            allowed_origins=[o.strip() for o in origins.split(",") if o.strip()],
            max_live_seconds=float(os.getenv("MAX_LIVE_SECONDS", "0")),
        )
