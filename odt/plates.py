"""Number-plate reading (ANPR).

Two small ONNX models, both MIT-licensed:

* a YOLOv9 plate detector from open-image-models (end-to-end export with NMS built in,
  output rows ``[batch, x1, y1, x2, y2, class, score]``), and
* a fast-plate-ocr model that predicts a fixed number of character slots in one pass:
  output ``(N, slots, alphabet)`` probabilities, with a pad character for unused slots.

Because the OCR model gives a probability for every character in every slot, the text
is decoded with Indian plate rules instead of taking the top character per slot: the
result is the most probable string that is a valid plate (state code, district number,
series letters, number, or the BH series). That fixes O/0, B/8, D/0 style mistakes by
position. Two-line plates (bikes, autos, trucks) are also read with their rows placed
side by side, and the more confident reading wins.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .detector import create_session, default_threads

# State and union-territory codes used on Indian registration plates, including
# legacy ones still seen on older vehicles (OR, UA, DD, DN).
INDIAN_STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY "
    "RJ SK TN TR TS UK UA UP WB".split())
# I and O are not issued in series letters, to avoid confusion with 1 and 0.
SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

_IN_STANDARD = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{1,4})$")
_IN_BHARAT = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


def is_valid_plate(text: str, region: str = "IN") -> bool:
    """Whether ``text`` is a well-formed plate (Indian rules for ``region="IN"``)."""
    if region.upper() != "IN":
        return bool(text)
    m = _IN_STANDARD.match(text)
    if m:
        return m.group(1) in INDIAN_STATE_CODES and all(c in SERIES_LETTERS for c in m.group(3))
    return bool(_IN_BHARAT.match(text))


@dataclass
class PlateRead:
    text: str
    confidence: float      # geometric mean of the character probabilities
    min_char_conf: float
    lines: int             # 1, or 2 for a plate read as two rows
    valid: bool            # matches the plate format the reader was asked for


# --------------------------------------------------------------------------- models

class PlateDetector:
    """Licence-plate detector (open-image-models YOLOv9, end-to-end ONNX export)."""

    def __init__(self, model_path: str | Path, threads: int = 0):
        def probe(session):
            inp = session.get_inputs()[0]
            return {inp.name: np.zeros(inp.shape, np.float32)}

        self.session, _ = create_session(model_path, probe, threads or default_threads())
        inp = self.session.get_inputs()[0]
        self.input_name, self.size = inp.name, int(inp.shape[2])
        self.providers = self.session.get_providers()

    def detect(self, bgr: np.ndarray, conf: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(boxes xyxy, scores)`` in ``bgr`` pixel coordinates."""
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (self.size - nw) / 2, (self.size - nh) / 2
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        img = cv2.copyMakeBorder(img, top, self.size - nh - top, left, self.size - nw - left,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        out = np.asarray(self.session.run(None, {self.input_name: blob})[0]).reshape(-1, 7)
        out = out[out[:, 6] >= conf]
        boxes = out[:, 1:5].astype(np.float32)
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / r).clip(0, w)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / r).clip(0, h)
        return boxes, out[:, 6].astype(np.float32)


class PlateOCR:
    """fast-plate-ocr model: one forward pass predicts every character slot."""

    def __init__(self, model_path: str | Path, config_path: str | Path | None = None, threads: int = 0):
        model_path = Path(model_path)
        cfg = json.loads(Path(config_path or model_path.with_suffix(".json")).read_text())
        self.alphabet: str = cfg["alphabet"]
        self.pad_char: str = cfg["pad_char"]
        self.slots: int = cfg["max_plate_slots"]
        self.width, self.height = cfg["img_width"], cfg["img_height"]
        self.rgb = cfg.get("image_color_mode", "grayscale") == "rgb"
        channels = 3 if self.rgb else 1

        def probe(session):
            return {"input": np.zeros((1, self.height, self.width, channels), np.uint8)}

        # Tiny model with many short calls: the CPU is as fast as a GPU round trip.
        self.session, _ = create_session(model_path, probe, min(4, threads or default_threads()),
                                         providers=["CPUExecutionProvider"])
        outputs = [o.name for o in self.session.get_outputs()]
        self._plate_output = "plate" if "plate" in outputs else outputs[0]

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB if self.rgb else cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return img if img.ndim == 3 else img[..., None]

    def probabilities(self, crops: list[np.ndarray]) -> np.ndarray:
        """``(N, slots, len(alphabet))`` character probabilities for N plate crops."""
        batch = np.stack([self._prep(c) for c in crops]).astype(np.uint8)
        out = self.session.run([self._plate_output], {"input": batch})[0]
        return np.asarray(out, np.float32).reshape(len(crops), self.slots, len(self.alphabet))


# --------------------------------------------------------------------------- decoding

def decode_greedy(probs: np.ndarray, alphabet: str, pad_char: str) -> tuple[str, np.ndarray]:
    """Top character per slot, trailing pads removed. Returns text and per-char probabilities."""
    idx = probs.argmax(-1)
    text = "".join(alphabet[i] for i in idx)
    keep = len(text.rstrip(pad_char))
    return text[:keep].replace(pad_char, ""), probs.max(-1)[:keep]


@lru_cache(maxsize=8)
def _indian_templates(slots: int) -> tuple[tuple[str, ...], ...]:
    """Plate layouts as slot types: S state code, D digit, L series letter, B/H literal.

    Standard: SS + 1-2 district digits + 0-3 series letters + 1-4 digits (MH12AB1234,
    DL3CD1210, KL498262). Bharat series: YY BH NNNN + 1-2 letters (22BH1234AA).
    """
    out = []
    for d in (1, 2):
        for s in range(4):
            for n in range(1, 5):
                t = ("S", "S") + ("D",) * d + ("L",) * s + ("D",) * n
                if len(t) <= slots:
                    out.append(t)
    for s in (1, 2):
        t = ("D", "D", "B", "H", "D", "D", "D", "D") + ("L",) * s
        if len(t) <= slots:
            out.append(t)
    return tuple(out)


SHORT_NUMBER_PENALTY = math.log(0.2)


def _tail_digits(template: tuple[str, ...]) -> int:
    n = 0
    for kind in reversed(template):
        if kind != "D":
            break
        n += 1
    return n


def _layout_scores(probs: np.ndarray, alphabet: str, pad_char: str, templates):
    """Score each template on one slot-probability matrix.

    Yields ``(template, log-probability over all slots, chosen alphabet indices)``: every
    slot takes its most probable character of the allowed kind, and slots after the
    template must be padding.
    """
    lp = np.log(np.clip(probs, 1e-9, 1.0))
    index = {c: i for i, c in enumerate(alphabet)}
    digits = np.array([index[c] for c in "0123456789" if c in index])
    letters = np.array([index[c] for c in SERIES_LETTERS if c in index])
    best_digit = digits[lp[:, digits].argmax(1)]
    best_letter = letters[lp[:, letters].argmax(1)]
    pad_tail = np.concatenate([np.cumsum(lp[::-1, index[pad_char]])[::-1], [0.0]])
    states = [(index[a], index[b]) for a, b in sorted(INDIAN_STATE_CODES) if a in index and b in index]
    state = states[int(np.argmax([lp[0, a] + lp[1, b] for a, b in states]))]
    for template in templates:
        if len(template) > len(probs):
            continue
        chosen = []
        for i, kind in enumerate(template):
            if kind == "S":
                chosen.append(state[i])
            elif kind == "D":
                chosen.append(int(best_digit[i]))
            elif kind == "L":
                chosen.append(int(best_letter[i]))
            else:  # literal B / H
                chosen.append(index[kind])
        yield template, float(lp[np.arange(len(chosen)), chosen].sum() + pad_tail[len(chosen)]), chosen


def decode_indian(probs: np.ndarray, alphabet: str, pad_char: str) -> tuple[str, float, np.ndarray]:
    """Most probable valid Indian plate under the model's per-slot probabilities.

    Returns ``(text, total log-probability over all slots, per-character probabilities)``.
    Registration numbers are almost always written with four digits (0434), so layouts
    with a shorter final number pay ``SHORT_NUMBER_PENALTY``.
    """
    best = (-math.inf, [])
    for template, score, chosen in _layout_scores(probs, alphabet, pad_char, _indian_templates(len(probs))):
        if template[0] == "S" and _tail_digits(template) < 4:
            score += SHORT_NUMBER_PENALTY
        if score > best[0]:
            best = (score, chosen)
    score, chosen = best
    return "".join(alphabet[i] for i in chosen), score, probs[np.arange(len(chosen)), chosen]


_TOP_ROWS = tuple(("S", "S") + ("D",) * d + ("L",) * s for d in (1, 2) for s in range(4))
_BOTTOM_ROWS = tuple(("L",) * s + ("D",) * n for s in range(4) for n in range(1, 5))


def decode_indian_rows(top: np.ndarray, bottom: np.ndarray, alphabet: str,
                       pad_char: str) -> tuple[str, float, np.ndarray]:
    """Decode a two-line plate read row by row: state + district (+ letters) on top,
    (letters +) number below, with at most three series letters in all."""
    tops = list(_layout_scores(top, alphabet, pad_char, _TOP_ROWS))
    bottoms = list(_layout_scores(bottom, alphabet, pad_char, _BOTTOM_ROWS))
    best = (-math.inf, None, None)
    for t_tpl, t_score, t_chosen in tops:
        t_letters = t_tpl.count("L")
        for b_tpl, b_score, b_chosen in bottoms:
            if t_letters + b_tpl.count("L") > 3:
                continue
            score = t_score + b_score + (SHORT_NUMBER_PENALTY if _tail_digits(b_tpl) < 4 else 0.0)
            if score > best[0]:
                best = (score, t_chosen, b_chosen)
    score, t_chosen, b_chosen = best
    text = "".join(alphabet[i] for i in t_chosen + b_chosen)
    char_p = np.concatenate([top[np.arange(len(t_chosen)), t_chosen], bottom[np.arange(len(b_chosen)), b_chosen]])
    return text, score, char_p


# --------------------------------------------------------------------------- image helpers

def crop_box(img: np.ndarray, box, pad: float = 0.06) -> np.ndarray:
    """Crop ``box`` (xyxy) with a small margin, clipped to the image."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    H, W = img.shape[:2]
    x1, x2 = int(max(0, x1 - pad * w)), int(min(W, x2 + pad * w))
    y1, y2 = int(max(0, y1 - pad * h)), int(min(H, y2 + pad * h))
    return img[y1:y2, x1:x2]


def split_rows(crop: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Split a two-line plate at the quietest row between 30% and 70% of its height."""
    h, w = crop.shape[:2]
    if h < 12 or w < 12:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    energy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).sum(1)  # text has strong vertical edges
    energy = np.convolve(energy, np.ones(5) / 5, mode="same")
    lo, hi = int(h * 0.3), int(h * 0.7)
    cut = lo + int(np.argmin(energy[lo:hi]))
    m = max(1, int(h * 0.03))
    return crop[:cut + m], crop[cut - m:]


def enhance(crop: np.ndarray, height: int = 120) -> np.ndarray:
    """A clearer plate image for people: upscale, local contrast, mild sharpening.

    Only classical filters: they cannot invent characters the camera did not capture,
    unlike AI super-resolution. Always keep the original crop next to this one.
    """
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return crop
    scale = max(1.0, height / h)
    img = cv2.resize(crop, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21) if min(h, w) >= 16 else img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


# --------------------------------------------------------------------------- reader

# Single-line plates are about 4-5x wider than tall; two-line ones about 1.5-2x.
TWO_LINE_MAX_ASPECT = 3.2


def _make_read(text: str, char_p: np.ndarray, lines: int, valid: bool) -> PlateRead:
    if len(char_p) == 0:
        return PlateRead(text, 0.0, 0.0, lines, False)
    conf = float(np.exp(np.log(np.clip(char_p, 1e-9, 1)).mean()))
    return PlateRead(text, conf, float(char_p.min()), lines, valid)


class PlateReader:
    """Find and read plates. ``region="IN"`` decodes with Indian plate rules."""

    def __init__(self, detector: PlateDetector, ocr: PlateOCR, region: str = "IN"):
        self.detector, self.ocr, self.region = detector, ocr, region.upper()

    def candidates(self, plate: np.ndarray, two_line: bool = True, region: Optional[str] = None) -> list[PlateRead]:
        """Readings of one plate crop: as a single line, and (if it may be a two-line
        plate) row by row. ``region`` overrides the reader's default."""
        region = (region or self.region).upper()
        rows = split_rows(plate) if two_line and plate.shape[1] < TWO_LINE_MAX_ASPECT * plate.shape[0] else None
        crops = [plate] + (list(rows) if rows else [])
        probs = self.ocr.probabilities(crops)
        a, pad = self.ocr.alphabet, self.ocr.pad_char
        out = []
        if region == "IN":
            text, _, char_p = decode_indian(probs[0], a, pad)
            out.append(_make_read(text, char_p, 1, True))
            if rows:
                text, _, char_p = decode_indian_rows(probs[1], probs[2], a, pad)
                out.append(_make_read(text, char_p, 2, True))
        else:
            text, char_p = decode_greedy(probs[0], a, pad)
            out.append(_make_read(text, char_p, 1, bool(text)))
            if rows:
                (t1, p1), (t2, p2) = (decode_greedy(p, a, pad) for p in probs[1:])
                out.append(_make_read(t1 + t2, np.concatenate([p1, p2]), 2, bool(t1 and t2)))
        return out

    def read_crop(self, plate: np.ndarray, two_line: bool = True, region: Optional[str] = None) -> PlateRead:
        """The most confident reading of one plate crop."""
        return max(self.candidates(plate, two_line, region), key=lambda r: r.confidence)

    def detect(self, frame: np.ndarray, region_box=None, conf: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        """Plate boxes in frame coordinates, searching only ``region_box`` (xyxy) when given."""
        if region_box is None:
            return self.detector.detect(frame, conf)
        x1, y1, x2, y2 = (int(v) for v in region_box)
        x1, y1 = max(0, x1), max(0, y1)
        sub = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        boxes, scores = self.detector.detect(sub, conf)
        boxes[:, [0, 2]] += x1
        boxes[:, [1, 3]] += y1
        return boxes, scores


def load_plate_reader(detector_path: str | Path, ocr_path: str | Path, threads: int = 0) -> PlateReader:
    """Load both plate models; the OCR config is the JSON file next to the OCR model."""
    for path in (Path(detector_path), Path(ocr_path), Path(ocr_path).with_suffix(".json")):
        if not path.exists():
            raise FileNotFoundError(f"Plate model file not found: {path}")
    return PlateReader(PlateDetector(detector_path, threads), PlateOCR(ocr_path, threads=threads))
