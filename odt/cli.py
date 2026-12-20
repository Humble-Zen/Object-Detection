"""Local real-time runner with an OpenCV window.

Examples:
    python -m odt.cli --source 0                                   # webcam
    python -m odt.cli --source samples/traffic.mp4 --line 0,0.6,1,0.6 --save out.mp4
    python -m odt.cli --source rtsp://user:pass@camera/stream --zone "0.1,0.5;0.5,0.5;0.5,0.9;0.1,0.9"
    python -m odt.cli --source 0 --model models/yolo11n.pt --device 0   # PyTorch on GPU
    python -m odt.cli --source gate.mp4 --plates --record              # read number plates
Press q (or Esc) in the window to stop.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from .config import DEFAULT_CLASSES, LineConfig, PipelineConfig, Settings, ZoneConfig
from .detector import load_detector
from .session import SessionRecorder, new_session_id
from .storage import Storage


def _floats(s: str) -> list[float]:
    return [float(v) for v in s.replace(";", ",").split(",") if v.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Real-time object detection and tracking")
    p.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    p.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "models" / "yolo11n.onnx"))
    p.add_argument("--device", default=None, help="PyTorch device for .pt models, e.g. 0 or cpu")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--classes", default=",".join(DEFAULT_CLASSES), help="comma-separated class names, or 'all'")
    p.add_argument("--line", action="append", default=[], help="x1,y1,x2,y2 normalised (repeatable)")
    p.add_argument("--zone", action="append", default=[], help="x,y;x,y;x,y... normalised (repeatable)")
    p.add_argument("--stationary", type=float, default=5.0, help="seconds before an object counts as stationary")
    p.add_argument("--max-width", type=int, default=1280, help="downscale wider frames")
    p.add_argument("--save", default=None, help="write annotated video to this path")
    p.add_argument("--record", action="store_true", help="store the session in the SQLite history")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--plates", action="store_true", help="read number plates (cars, motorcycles, buses, trucks)")
    p.add_argument("--plate-region", default="IN", choices=["IN", "ANY"], help="IN: Indian plate rules")
    p.add_argument("--blur-plates", action="store_true", help="blur plates in the shown/saved video")
    p.add_argument("--plate-source", default="vehicles", choices=["vehicles", "frame"],
                   help="vehicles: plates on detected vehicles (road views); frame: whole frame (close-up gate cameras)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    detector = load_detector(a.model, device=a.device)
    classes = detector.names if a.classes == "all" else [c.strip() for c in a.classes.split(",")]
    lines = []
    for i, s in enumerate(a.line):
        v = _floats(s)
        lines.append(LineConfig(id=f"L{i + 1}", name=f"Line {i + 1}", p1=(v[0], v[1]), p2=(v[2], v[3])))
    zones = []
    for i, s in enumerate(a.zone):
        v = _floats(s)
        zones.append(ZoneConfig(id=f"Z{i + 1}", name=f"Zone {i + 1}", points=list(zip(v[0::2], v[1::2]))))
    cfg = PipelineConfig(conf_threshold=a.conf, imgsz=a.imgsz, classes=classes, lines=lines, zones=zones,
                         stationary_seconds=a.stationary, target_fps=0, plates=a.plates,
                         plate_region=a.plate_region, blur_plates=a.blur_plates, plate_source=a.plate_source)
    settings = Settings.from_env()
    plate_reader = None
    if a.plates:
        from .plates import load_plate_reader
        plate_reader = load_plate_reader(settings.plate_detector_path, settings.plate_ocr_path)

    is_cam = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if is_cam else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {a.source!r}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 <= src_fps <= 240 else 30.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, a.max_width / w0) if w0 else 1.0
    w, h = int(w0 * s) // 2 * 2, int(h0 * s) // 2 * 2

    storage = Storage(settings.data_dir / "odt.sqlite3") if a.record else None
    sid = new_session_id()
    if storage:
        storage.create_session(sid, "webcam" if is_cam else "video", a.source, cfg.model_dump(), status="live",
                               model=getattr(detector, "model_name", ""))
        storage.update_session(sid, width=w, height=h, fps=src_fps)
    rec = SessionRecorder(storage, sid, detector, cfg, (w, h), src_fps, record_tracks=bool(storage),
                          plate_reader=plate_reader, data_dir=settings.data_dir if storage else None)

    writer = None
    if a.save:
        from .api.jobs import VideoWriter
        writer = VideoWriter(Path(a.save), (w, h), src_fps)

    print(f"model={getattr(detector, 'model_name', a.model)} providers={getattr(detector, 'providers', '?')} "
          f"source={a.source} {w0}x{h0}->{w}x{h} @ {src_fps:.1f} fps")
    t_start = time.monotonic()
    t = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            hires = None
            if (frame.shape[1], frame.shape[0]) != (w, h):
                hires = frame if a.plates else None  # plate crops come from the full-resolution frame
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            t = (time.monotonic() - t_start) if is_cam else rec.frames / src_fps
            res = rec.process(frame, t, hires)
            for r in res.plates:
                print(f"[{r.best_t:7.2f}s] plate      #{r.track_id:<4} {r.class_name:<10} "
                      f"{r.text or '(unreadable)'}  conf={r.confidence:.2f} reads={r.reads}")
            for e in res.events:
                if e.type in ("line_cross", "zone_enter", "zone_exit", "stationary"):
                    print(f"[{e.t:7.2f}s] {e.type:<10} #{e.track_id:<4} {e.class_name:<10} {e.ref_id} {e.direction}"
                          + (f" dwell={e.value:.1f}s" if e.type == "zone_exit" else ""))
            vis = rec.pipeline.annotate(frame, res)
            if writer:
                writer.write(vis)
            if not a.no_show:
                cv2.imshow("Object detection & tracking (q to quit)", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if a.max_frames and rec.frames >= a.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.close()
        cv2.destroyAllWindows()

    plates_before = len(rec.pipeline.plates.finished) if rec.pipeline.plates else 0
    summary = rec.finish()
    if rec.pipeline.plates:
        for r in rec.pipeline.plates.finished[plates_before:]:
            print(f"[{r.best_t:7.2f}s] plate      #{r.track_id:<4} {r.class_name:<10} "
                  f"{r.text or '(unreadable)'}  conf={r.confidence:.2f} reads={r.reads}")
    perf = rec.pipeline.perf.to_dict()
    perf["wall_fps"] = round(rec.frames / max(time.monotonic() - t_start, 1e-6), 2)
    if storage:
        storage.update_session(sid, status="completed", progress=1.0, summary_json=summary, perf_json=perf,
                               frames_processed=rec.frames, duration_s=round(t, 2),
                               video_path=str(Path(a.save).resolve()) if a.save else None)
    summary.pop("timeseries", None)
    print(json.dumps({"session": sid if storage else None, "performance": perf, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
