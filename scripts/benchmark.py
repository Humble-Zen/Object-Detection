"""Benchmark inference latency and end-to-end pipeline FPS.

    python scripts/benchmark.py --video samples/traffic.mp4
    python scripts/benchmark.py --video samples/traffic.mp4 --backends onnx,torch --device 0

Writes a Markdown table to docs/benchmarks.md. Warm-up frames are excluded.
Latency = model forward pass only; pipeline = decode-independent detection +
tracking + analytics for one frame.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from odt.config import LineConfig, PipelineConfig  # noqa: E402
from odt.detector import OnnxYoloDetector, UltralyticsDetector  # noqa: E402
from odt.pipeline import Pipeline  # noqa: E402


def load_frames(path: str, n: int, width: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        h = int(f.shape[0] * width / f.shape[1]) // 2 * 2
        frames.append(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA))
    if not frames:
        raise SystemExit(f"could not read {path}")
    return frames


def run(detector, frames, imgsz: int, warmup: int = 10) -> dict:
    cfg = PipelineConfig(imgsz=imgsz, lines=[LineConfig(id="L", p1=(0, 0.55), p2=(1, 0.55))])
    h, w = frames[0].shape[:2]
    pipe = Pipeline(detector, cfg, (w, h), fps=25)
    for f in frames[:warmup]:
        detector.detect(f, imgsz=imgsz)
    inf, tot = [], []
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        r = pipe.process(f, i / 25)
        tot.append((time.perf_counter() - t0) * 1000)
        inf.append(r.inference_ms)
    inf, tot = np.array(inf), np.array(tot)
    return {"inf_med": np.median(inf), "inf_p95": np.percentile(inf, 95), "pipe_med": np.median(tot),
            "fps": 1000 / np.mean(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--sizes", default="320,416,640")
    ap.add_argument("--backends", default="onnx")
    ap.add_argument("--threads", default="1,0", help="ONNX Runtime thread counts to test (0 = auto)")
    ap.add_argument("--device", default=None, help="torch device for the torch backend")
    ap.add_argument("--out", default=str(ROOT / "docs" / "benchmarks.md"))
    a = ap.parse_args()

    frames = load_frames(a.video, a.frames, a.width)
    sizes = [int(s) for s in a.sizes.split(",")]
    rows = []
    for backend in a.backends.split(","):
        if backend == "onnx":
            for th in [int(t) for t in a.threads.split(",")]:
                det = OnnxYoloDetector(ROOT / "models" / "yolo11n.onnx", threads=th)
                for s in sizes:
                    rows.append((f"ONNX Runtime CPU, {det.threads} thread(s)", s, run(det, frames, s)))
                    print(rows[-1][0], s, {k: round(float(v), 1) for k, v in rows[-1][2].items()})
        elif backend == "torch":
            det = UltralyticsDetector(ROOT / "models" / "yolo11n.pt", device=a.device)
            for s in sizes:
                rows.append((f"PyTorch ({a.device or 'auto'})", s, run(det, frames, s)))
                print(rows[-1][0], s, {k: round(float(v), 1) for k, v in rows[-1][2].items()})

    h, w = frames[0].shape[:2]
    lines = [
        "# Benchmarks", "",
        f"- Model: YOLO11n (COCO), video `{Path(a.video).name}` resized to {w}x{h}, {len(frames)} frames, 10 warm-up frames excluded",
        f"- Machine: {platform.processor() or platform.machine()} · {platform.system()} {platform.release()} · Python {platform.python_version()}",
        "- *Inference* = model forward pass; *pipeline* = preprocessing + inference + NMS + ByteTrack + analytics (video decoding excluded)",
        "", "| Backend | Input size | Inference median (ms) | Inference p95 (ms) | Pipeline median (ms) | Pipeline FPS |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {b} | {s} | {r['inf_med']:.1f} | {r['inf_p95']:.1f} | {r['pipe_med']:.1f} | {r['fps']:.1f} |" for b, s, r in rows]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
