"""Export a YOLO model to ONNX for the server.

    python scripts/export_model.py                 # yolo11n (default, ~10 MB)
    python scripts/export_model.py --model yolo11s.pt

Needs requirements-dev.txt (Ultralytics + PyTorch). The exported model has a
dynamic input size, so the app can run it at 320-1280 px.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

MODELS = Path(__file__).resolve().parents[1] / "models"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    out = Path(YOLO(a.model).export(format="onnx", dynamic=True, simplify=True, opset=a.opset))
    dest = MODELS / out.name
    if out.resolve() != dest.resolve():
        shutil.move(str(out), dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
