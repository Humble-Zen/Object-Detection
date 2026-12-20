"""Object detectors.

``OnnxYoloDetector`` runs a YOLO (v8/11) model exported to ONNX with ONNX
Runtime. It needs no PyTorch, which keeps the deployed server small.
``UltralyticsDetector`` wraps the Ultralytics/PyTorch model for local use
(for example on a GPU). Both return the same ``Detections`` structure.
"""
from __future__ import annotations

import ast
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Protocol

import cv2
import numpy as np

from .config import COCO_CLASSES


@dataclass
class Detections:
    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    confidence: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    class_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    inference_ms: float = 0.0

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.xyxy[mask], self.confidence[mask], self.class_id[mask], self.inference_ms)


class Detector(Protocol):
    names: list[str]

    def detect(self, frame: np.ndarray, conf: float, iou: float, imgsz: int,
               class_ids: Optional[Iterable[int]] = None) -> Detections: ...


# --------------------------------------------------------------------------- utils

def letterbox(img: np.ndarray, new_size: int, stride: int = 32, auto: bool = True,
              color=(114, 114, 114)) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to a multiple of ``stride``.

    Returns the padded image, the scale ratio and the (left, top) padding, which
    are needed to map boxes back to the original image.
    """
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if auto:  # minimal rectangle: pad only up to the next stride multiple
        tw, th = int(np.ceil(nw / stride) * stride), int(np.ceil(nh / stride) * stride)
    else:
        tw = th = new_size
    dw, dh = (tw - nw) / 2, (th - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes -> (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns indices of kept boxes."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return np.array(keep, dtype=np.int64)


def batched_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Class-aware NMS: offset each class so boxes of different classes never overlap."""
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    offset = classes[:, None].astype(np.float32) * (boxes.max() + 1)
    return nms(boxes + offset, scores, iou_thresh)


def _class_ids(names: list[str], wanted: Optional[Iterable[str]]) -> Optional[np.ndarray]:
    if wanted is None:
        return None
    lookup = {n: i for i, n in enumerate(names)}
    return np.array(sorted(lookup[c] for c in wanted if c in lookup), dtype=np.int32)


# --------------------------------------------------------------------------- ONNX

def default_threads() -> int:
    """A sensible ONNX Runtime thread count.

    Letting ORT use every logical core is erratic on hybrid (P/E-core) CPUs, and
    in containers it over-subscribes: Render's free plan exposes the host's cores
    but grants only a fraction of one. Honour a cgroup CPU quota when present.
    """
    cpus = os.cpu_count() or 2
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            cpus = min(cpus, max(1, int(-(-int(quota) // int(period)))))
    except (OSError, ValueError):
        pass
    return max(1, min(8, cpus // 2 if cpus > 4 else cpus))


# onnxruntime-directml (seen with 1.24) crashes a running DirectML session with an access
# violation when another DirectML session in the same process is destroyed. DirectML
# sessions are therefore kept alive for the life of the process.
_DML_KEEPALIVE: list = []


def create_session(model_path: str | Path, probe, threads: int = 0,
                   providers: Optional[list] = None):
    """Open an ONNX Runtime session on the best available device.

    Tries the GPU first when this onnxruntime build has one: CUDA (onnxruntime-gpu) or
    DirectML (onnxruntime-directml: any DirectX 12 GPU on Windows), then the CPU.
    ``ODT_DEVICE=cpu`` forces the CPU. ``probe(session)`` must return an input feed: it
    is run once, because GPU initialisation errors only surface on the first run.

    Returns ``(session, new_session)``, where ``new_session()`` opens another session
    with the same device and options.
    """
    import onnxruntime as ort

    threads = threads if threads > 0 else default_threads()
    cpu = "CPUExecutionProvider"
    if providers is not None:
        candidates = [providers]
    else:
        available = ort.get_available_providers()
        gpu = os.getenv("ODT_DEVICE", "auto").lower() != "cpu"
        candidates = []
        if gpu and "CUDAExecutionProvider" in available:
            candidates.append(["CUDAExecutionProvider", cpu])
        if gpu and "DmlExecutionProvider" in available:
            # Laptops often have an integrated GPU too, and "device 0" may be either one
            # (about 10x slower on the iGPU here). Ask DirectML for the high-performance GPU.
            candidates.append([("DmlExecutionProvider", {"performance_preference": "high_performance"}), cpu])
            candidates.append(["DmlExecutionProvider", cpu])  # older builds without that option
        candidates.append([cpu])
    last_error: Exception | None = None
    for cand in candidates:
        names = [p[0] if isinstance(p, tuple) else p for p in cand]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        if "DmlExecutionProvider" in names:  # required settings for DirectML
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        dml = "DmlExecutionProvider" in names

        def new_session(c=cand, o=opts, dml=dml):
            sess = ort.InferenceSession(str(model_path), sess_options=o, providers=c)
            if dml:
                _DML_KEEPALIVE.append(sess)
            return sess

        try:
            session = new_session()
            session.run(None, probe(session))
            return session, new_session
        except Exception as e:  # noqa: BLE001 - try the next option, ending with the CPU
            last_error = e
    raise RuntimeError(f"Could not load {model_path}: {last_error}")


class OnnxYoloDetector:
    """YOLOv8/YOLO11 ONNX model (output shape ``(1, 4 + num_classes, N)``)."""

    def __init__(self, model_path: str | Path, threads: int = 0, providers: Optional[list[str]] = None):
        self.threads = threads if threads > 0 else default_threads()

        def probe(session):
            inp = session.get_inputs()[0]
            hw = tuple(d if isinstance(d, int) else s for d, s in zip(inp.shape[2:4], (384, 640)))
            return {inp.name: np.zeros((1, 3, *hw), np.float32)}

        self.session, self._new_session = create_session(model_path, probe, self.threads, providers)
        self.providers = self.session.get_providers()
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        hw = tuple(d if isinstance(d, int) else s for d, s in zip(inp.shape[2:4], (384, 640)))
        h, w = inp.shape[2], inp.shape[3]
        self.fixed_size: Optional[int] = h if isinstance(h, int) and isinstance(w, int) else None
        self.names = self._read_names()
        self.model_name = Path(model_path).name
        # DirectML is fast only for the input shape a session first ran with: a different shape
        # (another video aspect ratio or model input size) runs ~10x slower. Keep one session per shape.
        self._per_shape = "DmlExecutionProvider" in self.providers and self.fixed_size is None
        self._sessions: dict[tuple, object] = {hw: self.session}
        self._lock = threading.Lock()

    def _session_for(self, blob: np.ndarray):
        if not self._per_shape:
            return self.session
        key = tuple(blob.shape[2:4])
        with self._lock:
            sess = self._sessions.get(key)
            if sess is None:
                if len(self._sessions) >= 8:
                    # Bound GPU memory. Sessions cannot be evicted (see _DML_KEEPALIVE), so
                    # further shapes share the first session: correct, just slower.
                    return self.session
                sess = self._new_session()
                sess.run(None, {self.input_name: blob})  # untimed warm-up for this shape
                self._sessions[key] = sess
            return sess

    def _read_names(self) -> list[str]:
        meta = self.session.get_modelmeta().custom_metadata_map
        if "names" in meta:
            try:
                d = ast.literal_eval(meta["names"])
                return [d[i] for i in sorted(d)]
            except (ValueError, SyntaxError):
                pass
        return list(COCO_CLASSES)

    def class_ids(self, wanted: Optional[Iterable[str]]) -> Optional[np.ndarray]:
        return _class_ids(self.names, wanted)

    def detect(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.5, imgsz: int = 640,
               class_ids: Optional[Iterable[int]] = None, max_det: int = 300) -> Detections:
        size = self.fixed_size or imgsz
        img, ratio, (padx, pady) = letterbox(frame, size, auto=self.fixed_size is None)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # (1,3,H,W) float32 RGB

        session = self._session_for(blob)
        t0 = time.perf_counter()
        out = session.run(None, {self.input_name: blob})[0]
        inference_ms = (time.perf_counter() - t0) * 1000

        pred = out[0].T  # (N, 4 + nc)
        scores_all = pred[:, 4:]
        cls = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(cls)), cls]
        mask = scores >= conf
        if class_ids is not None:
            mask &= np.isin(cls, np.asarray(list(class_ids)))
        pred, scores, cls = pred[mask], scores[mask], cls[mask]
        if len(pred) == 0:
            return Detections(inference_ms=inference_ms)

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        keep = batched_nms(boxes, scores, cls, iou)[:max_det]
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]

        # undo letterbox
        boxes[:, [0, 2]] -= padx
        boxes[:, [1, 3]] -= pady
        boxes /= ratio
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return Detections(boxes.astype(np.float32), scores.astype(np.float32), cls.astype(np.int32), inference_ms)


# --------------------------------------------------------------------------- Ultralytics

class UltralyticsDetector:
    """Ultralytics/PyTorch backend for local runs (uses the GPU when available)."""

    def __init__(self, model_path: str | Path, device: Optional[str] = None):
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.device = device
        names = self.model.names
        self.names = [names[i] for i in sorted(names)]
        self.model_name = Path(model_path).name
        self.providers = [f"torch:{device or 'auto'}"]

    def class_ids(self, wanted: Optional[Iterable[str]]) -> Optional[np.ndarray]:
        return _class_ids(self.names, wanted)

    def detect(self, frame: np.ndarray, conf: float = 0.35, iou: float = 0.5, imgsz: int = 640,
               class_ids: Optional[Iterable[int]] = None, max_det: int = 300) -> Detections:
        t0 = time.perf_counter()
        res = self.model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                                 classes=None if class_ids is None else list(map(int, class_ids)),
                                 device=self.device, verbose=False)[0]
        inference_ms = (time.perf_counter() - t0) * 1000
        b = res.boxes
        return Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                          b.cls.cpu().numpy().astype(np.int32), inference_ms)


def load_detector(model_path: str | Path, threads: int = 0, device: Optional[str] = None):
    path = Path(model_path)
    if path.suffix == ".onnx":
        return OnnxYoloDetector(path, threads=threads or int(os.getenv("ORT_THREADS", "0")))
    return UltralyticsDetector(path, device=device)
