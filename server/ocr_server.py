from __future__ import annotations

import functools
import logging
import os
import platform
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlparse
from importlib import metadata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import certifi
import cv2
import numpy as np
import requests
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

from batched_ocr import DEFAULT_OCR_BATCH_SIZE, BatchedMangaPageOcr
from onnx_detector import build_onnx_detector
from comic_text_detector.inference import TextDetector
from mokuro.cache import cache
from mokuro.manga_page_ocr import InvalidImage
from mokuro.utils import imread
import torch


HOST = "127.0.0.1"
# userscripts target port 8766
PORT = int(os.environ.get("PORT", "8766"))

# both models read a printed ellipsis as separate dots (usually full-width
# periods), and each dot then costs a full em in the vertical overlay
_DOT_WEIGHTS = {".": 1, "．": 1, "・": 1, "·": 1, "•": 1, "‧": 1, "‥": 2, "…": 3, "⋯": 3}
_DOT_RUN = re.compile(f"[{re.escape(''.join(_DOT_WEIGHTS))}]{{2,}}")

# a merged chapter strip is many pages tall, but the detector only ever sees a
# 1024px square, so a tall image is recognised one page-sized band at a time
TALL_IMAGE_ASPECT = 2.2
BAND_ASPECT = 1.5
# fraction of a band searched either side of a cut for a blank row
BAND_SEAM_SEARCH = 0.2
BAND_OVERLAP = 0.06
# a row this flat is a page separator, so bands need no overlap there
SEAM_ROW_INK = 4.0
# strips are far past PIL's decompression-bomb limit; the bytes are local
Image.MAX_IMAGE_PIXELS = None

# set FORCE_CPU=1 to disable GPU OCR
FORCE_CPU = os.environ.get("FORCE_CPU", "0") == "1"
OCR_BATCH_SIZE = DEFAULT_OCR_BATCH_SIZE
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BABERU_MODEL_DIR = Path(os.environ.get("BABERU_MODEL_DIR", PROJECT_ROOT / ".models/baberu-ocr"))
# optional local fine-tune in the same format (onnx/ + tokenizer/); offered as "baberu-ft" only if present
BABERU_FT_DIR = Path(os.environ.get("BABERU_FT_DIR", PROJECT_ROOT / ".models/baberu-ft"))
# optional local experimental model (reader.py + weights); offered as "na" only if present. One unversioned
# name: a new version replaces the folder's contents (its SOURCE.txt says which), clients and settings stay put
NA_DIR = Path(os.environ.get("NA_DIR", PROJECT_ROOT / ".models/na"))
# the same reader.py format, offered as their own options so they can be compared with na (2026-11-04)
LATEST_MID_DIR = Path(os.environ.get("LATEST_MID_DIR", PROJECT_ROOT / ".models/latest-mid"))
LATEST_SMALL_DIR = Path(os.environ.get("LATEST_SMALL_DIR", PROJECT_ROOT / ".models/latest-small"))
NA_MODELS = {"na": (NA_DIR, "na (experimental)"), "latest-mid": (LATEST_MID_DIR, "Latest Mid"),
             "latest-small": (LATEST_SMALL_DIR, "Latest Small")}
# optional second page detector, "db" (a DB line detector, one quad per text line); offered only if its file is
# here. Checked once at startup, so no client needs to keep polling for it. The default stays comic-text-detector ("ctd").
CROPPER_DIR = Path(os.environ.get("CROPPER_DIR", PROJECT_ROOT / ".models/cropper"))
CROPPER_MODEL = CROPPER_DIR / "manga_det_ft.onnx"
CROPPER_PRESENT = CROPPER_MODEL.is_file()
CROPPER_LONG_SIDE = 2048  # the model was trained on crops cut at 2048 and reads best there
DETECTORS = ("ctd", "db")
# its lines are tight and often skip the furigana beside a column, so two columns of one balloon can sit more than
# a glyph apart: a wider gap than line_groups' default when putting them back into balloons (2026-11-09)
CROPPER_GAP_GLYPHS = float(os.environ.get("CROPPER_GAP_GLYPHS", "1.0"))
# extra grouping rules, off: in testing each traded split balloons for joined ones about 1:1 or worse vs CTD's
# blocks (none: 40 split / 45 joined; touch 47/39, slant 45/46, border 56/35, all three 66/30), 2026-11-09
CROPPER_RULES = set(filter(None, os.environ.get("CROPPER_RULES", "").split(",")))
# its lines are cut tight to the ink, so a line's thickness is under the glyph size: the overlay's font came out at
# 0.893x CTD's (median of 526 matched items, quartiles 0.82-1.00; 2026-11-09)
CROPPER_FONT_SCALE = float(os.environ.get("CROPPER_FONT_SCALE", str(round(1 / 0.893, 3))))
# fp16 is the default encoder: on DirectML it is BOTH more accurate than int4
# (0.0867 vs 0.0893 nCER upstream) and faster (5.7 vs 7.3 ms/crop measured here),
# because int4 dequantisation costs more than the wider weights save. The 173 MB
# download is irrelevant next to the detector's 80 MB. int4 remains for tiny disks.
BABERU_VISION_MODEL = os.environ.get("BABERU_VISION_MODEL", "vision_fp16.onnx")
BABERU_PROVIDER = os.environ.get("BABERU_PROVIDER", "auto").lower()
# auto = ONNX/GPU when ONNX Runtime has a GPU provider, else torch; or force "onnx"/"torch"
DETECTOR_BACKEND = os.environ.get("DETECTOR_BACKEND", "auto").lower()
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "baberu-ocr")


class OcrBackendUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class OcrLine:
    text: str
    x: int
    y: int
    w: int
    h: int
    vertical: bool
    font_size: int
    line_height: float | None


app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
)


class _HideHealthPolls(logging.Filter):
    """The userscripts poll /health every few seconds; keep those out of the access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        return '"GET /health ' not in record.getMessage()


logging.getLogger("werkzeug").addFilter(_HideHealthPolls())
_dml_note_logged = False

# models load only when selected
_page_ocr: BatchedMangaPageOcr | None = None
_text_detector: TextDetector | None = None
_baberu_detector_force_cpu = False
_detector_backend = "unloaded"
_baberu_ocr: Any | None = None
_baberu_ft_ocr: Any | None = None
_na_readers: dict[str, Any] = {}
_baberu_install_lock = threading.Lock()
_baberu_install: dict[str, Any] = {"status": "idle", "error": None, "runtime": None}

def detector_device() -> str:
    return "cuda" if torch.cuda.is_available() and not FORCE_CPU and not _baberu_detector_force_cpu else "cpu"


def get_page_ocr() -> BatchedMangaPageOcr:
    global _page_ocr
    if _page_ocr is None:
        logging.info("Loading mokuro/manga-ocr models...")
        _page_ocr = BatchedMangaPageOcr(force_cpu=FORCE_CPU, ocr_batch_size=OCR_BATCH_SIZE)
        logging.info(
            "BatchedMangaPageOcr ready (device=%s, force_cpu=%s, ocr_batch_size=%d).",
            _page_ocr.device, FORCE_CPU, OCR_BATCH_SIZE,
        )
    return _page_ocr


def get_text_detector() -> TextDetector:
    """The shared text detector, preferring the ROCm-free ONNX path.

    The ONNX export and the .pt are the same weights from the same upstream release,
    and produce the same blocks (verified 110/110 at IoU>0.7), but the ONNX one runs
    on any DX12 driver through DirectML instead of needing the ROCm stack. torch stays
    the fallback for CPU-only machines, where a proper MKL build beats ORT's CPU
    provider. DETECTOR_BACKEND=torch forces the old path.
    """
    global _text_detector, _detector_backend
    if _text_detector is not None:
        return _text_detector

    wants_onnx = DETECTOR_BACKEND in ("auto", "onnx") and not FORCE_CPU and not _baberu_detector_force_cpu
    if wants_onnx:
        try:
            detector, provider = build_onnx_detector(input_size=1024)
            if detector is not None:
                logging.info("Loaded the ONNX text detector on %s (no ROCm required).", provider)
                _text_detector, _detector_backend = detector, f"onnx:{provider}"
                return _text_detector
            logging.info("ONNX Runtime offers no GPU provider; using the torch detector.")
        except Exception:
            logging.exception("Could not load the ONNX text detector; using the torch detector.")
        if DETECTOR_BACKEND == "onnx":
            raise RuntimeError("DETECTOR_BACKEND=onnx was requested but the ONNX detector is unavailable.")

    device = detector_device()
    logging.info("Loading the torch text detector (device=%s)...", device)
    _text_detector = TextDetector(
        model_path=cache.comic_text_detector,
        input_size=1024,
        device=device,
        act="leaky",
    )
    _detector_backend = f"torch:{device}"
    return _text_detector


def detect_baberu_blocks(image: Any) -> list[Any]:
    """Run the shared detector, with a one-time CPU fallback for GPU driver errors."""
    global _text_detector, _baberu_detector_force_cpu
    try:
        _mask, _refined, blocks = get_text_detector()(image, refine_mode=1, keep_undetected_mask=True)
        return blocks
    except RuntimeError as exc:
        if detector_device() != "cuda":
            raise
        logging.warning("GPU text detection failed for Baberu (%s); retrying its detector on CPU.", exc)
        _baberu_detector_force_cpu = True
        _text_detector = None
        _mask, _refined, blocks = get_text_detector()(image, refine_mode=1, keep_undetected_mask=True)
        return blocks


_cropper_session: Any = None
_CROPPER_THRESH, _CROPPER_BOX_THRESH, _CROPPER_UNCLIP = .15, .25, 1.4


def _cropper_box_score(pred: Any, pts: Any) -> float:
    h, w = pred.shape
    b = pts.astype(np.int32).copy()
    x0, x1 = int(np.clip(b[:, 0].min(), 0, w - 1)), int(np.clip(b[:, 0].max(), 0, w - 1))
    y0, y1 = int(np.clip(b[:, 1].min(), 0, h - 1)), int(np.clip(b[:, 1].max(), 0, h - 1))
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    b[:, 0] -= x0
    b[:, 1] -= y0
    cv2.fillPoly(m, [b.reshape(-1, 2)], 1)
    return cv2.mean(pred[y0:y1 + 1, x0:x1 + 1], m)[0]


def _cropper_unclip(pts: Any, ratio: float) -> Any:
    import pyclipper
    x, y = pts[:, 0], pts[:, 1]
    a = .5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    per = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum()
    if a <= 0 or per <= 0:
        return None
    o = pyclipper.PyclipperOffset()
    o.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    p = o.Execute(a * ratio / per)
    return np.asarray(p[0], np.float32) if len(p) == 1 else None


def detect_cropper_blocks(image: Any) -> list[Any]:
    """The DB cropper (CROPPER_MODEL): BGR page -> one comic_text_detector TextBlock per detected line, so the rest of
    baberu_page_ocr runs unchanged. The same pre / post-processing the model was benchmarked with: ImageNet norm,
    sides rounded to 32, thresh .15, box score .25, unclip 1.4, minAreaRect. CPU (about 0.4 s a page at 2048 on a
    desktop CPU)."""
    global _cropper_session
    from comic_text_detector.utils.textblock import TextBlock
    if _cropper_session is None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        _cropper_session = ort.InferenceSession(str(CROPPER_MODEL), options, providers=["CPUExecutionProvider"])
        logging.info("Loaded the DB cropper from %s (CPU).", CROPPER_MODEL)
    H, W = image.shape[:2]
    side = float(CROPPER_LONG_SIDE)
    r = min(1., (.75 * side ** 2 / (H * W)) ** .5) if max(H, W) / min(H, W) > 2 else side / max(H, W)
    r = min(r, 2.0)  # a small image blown up past ~2x splits its lines and finds specks (a 225 px crop at 9x did)
    rh, rw = max(int(round(H * r / 32) * 32), 32), max(int(round(W * r / 32) * 32), 32)
    x = cv2.resize(image, (rw, rh)).astype(np.float32) / 255.
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    session = _cropper_session
    pred = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    contours, _ = cv2.findContours(((pred > _CROPPER_THRESH) * 255).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[Any, bool]] = []  # (quad, vertical)
    for contour in contours:
        pts = contour.squeeze(1)
        if pts.ndim != 2 or len(pts) < 4 or _cropper_box_score(pred, pts) < _CROPPER_BOX_THRESH:
            continue
        pts = _cropper_unclip(pts, _CROPPER_UNCLIP)
        if pts is None or not len(pts):
            continue
        rect = cv2.minAreaRect(pts.astype(np.float32))
        if min(rect[1]) < 3:
            continue
        q = cv2.boxPoints(rect).astype(np.float32)
        q[:, 0] = np.clip(np.round(q[:, 0] / rw * W), 0, W)
        q[:, 1] = np.clip(np.round(q[:, 1] / rh * H), 0, H)
        # TextBlock's corner order: top-left, top-right, bottom-right, bottom-left
        s, d = q.sum(1), q[:, 1] - q[:, 0]
        q = q[[int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]]
        w, h = (q.max(0) - q.min(0)).tolist()
        if min(w, h) < 3:  # specks in page pixels
            continue
        found.append((q.astype(np.int64), bool(h > w), max(w, h) < 1.5 * min(w, h)))
    # a line about as long as it is thick (one glyph, often one kana of furigana) has no direction of its own: it
    # takes the nearest clear line's, so it can join that line's balloon (else it was a block of its own)
    clear = [(q.mean(0), v) for q, v, square in found if not square]
    found = [(q, min(clear, key=lambda c: float(np.linalg.norm(c[0] - q.mean(0))))[1] if square and clear else v)
             for q, v, square in found]
    # The cropper finds lines, not balloons: put the lines of one balloon back into one block (line_groups, the
    # overlay's own rule: side by side, overlapping >= 30% along the line, gap under one glyph, same direction), so
    # the overlay draws one box per balloon as with CTD and furigana_flags can see a thin line next to a bigger one.
    ink = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image) < 128
    blocks = []
    for vertical in (True, False):
        quads = [q for q, v in found if v == vertical]
        # (the gap in the thinner line's glyphs, to keep a big SFX out of a balloon, cut furigana off their
        # balloons instead: CTD bubbles split 73 -> 223 in testing, 2026-11-09)
        for group in line_groups(quads, vertical, CROPPER_GAP_GLYPHS, thin_bridge=False, rules=CROPPER_RULES, ink=ink):
            lines = [quads[k] for k in group]  # reading order: columns right to left, rows top to bottom
            pts = np.concatenate(lines)
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            sizes = [_quad_axes(q)[2] for q in lines]
            font = float(np.median([t for t in sizes if t >= 0.7 * max(sizes)]))  # furigana left out
            blocks.append(TextBlock([int(x0), int(y0), int(x1), int(y1)], lines=[q.tolist() for q in lines],
                                    language="ja", vertical=vertical, font_size=font))
    return blocks


def text_region(block: Any, lines: Any, box: list[int], width: int, height: int) -> list[int]:
    """The part of a block's box its text is in: the overlay box, and the crop of a one-line block."""
    x1, y1, x2, y2 = box
    font_size = float(block.font_size or 0)
    margin = max(2, round(0.12 * font_size))
    points = lines.reshape(-1, 2)
    lx1, ly1 = (int(v) - margin for v in points.min(0))
    lx2, ly2 = (int(v) + margin for v in points.max(0))
    region = box
    if len(lines) > 1:
        region = [lx1, ly1, lx2, ly2]
    elif font_size > 0:
        # a one-line box with room for another column beside the line has taken in a neighbour's text;
        # the box's length along the line is kept for the dashes and dots the line detector misses
        if block.vertical and (x2 - x1) - (lx2 - lx1) >= 0.8 * font_size:
            region = [lx1, y1, lx2, y2]
        elif not block.vertical and (y2 - y1) - (ly2 - ly1) >= 0.8 * font_size:
            region = [x1, ly1, x2, ly2]
    region = [max(0, region[0]), max(0, region[1]), min(width, region[2]), min(height, region[3])]
    return region if region[2] > region[0] and region[3] > region[1] else box


# Overlay layout (2026-11-07). The detector often makes one block of several balloons or columns, and the overlay
# used to lay a block's lines out as evenly spaced columns from the block's top: far from where they are printed,
# with furigana as extra tiny columns. "lines" (the default) sends one overlay item per detected line, at that
# line's own place and glyph size; OVERLAY_LAYOUT=block brings the old layout back. The rules below are the ones
# a page-level benchmark on Manga109 checked (dedupe_blocks / merge_lines: +14 fixed / -4 broken; furigana_lines
# with kana only: +0 / -4).
OVERLAY_LAYOUT = os.environ.get("OVERLAY_LAYOUT", "group").strip().lower()
OVERLAY_PER_LINE = OVERLAY_LAYOUT != "block"
_KANA = set(chr(c) for c in range(0x3041, 0x3097)) | set(chr(c) for c in range(0x30A1, 0x30FB)) | {"ー"}
_KANJI = re.compile(r"[㐀-䶿一-鿿々]")


def _overlap_area(a: Any, b: Any) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a: Any) -> float:
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def _quad_box(quad: Any) -> list[float]:
    p = np.asarray(quad, np.float64)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def _quad_axes(quad: Any) -> tuple[Any, float, float]:
    """A line quad [tl, tr, br, bl] -> (unit vector along the line, its length, its thickness)."""
    p = np.asarray(quad, np.float64)
    m = (p[[1, 2, 3, 0]] + p) / 2
    v, h = m[2] - m[0], m[1] - m[3]
    lv, lh = float(np.linalg.norm(v)), float(np.linalg.norm(h))
    return (v / max(lv, 1e-6), lv, lh) if lv >= lh else (h / max(lh, 1e-6), lh, lv)


def drop_nested_blocks(blocks: list[Any]) -> list[Any]:
    """A block mostly (>= 70%) inside a bigger one whose lines cover it too is the same text detected twice: the
    smaller one goes. When the two are about the same box (>= 70% of the bigger one too) and the smaller one has more
    lines, the bigger one goes instead: it has read two columns as one line."""
    boxes = [[float(v) for v in b.xyxy] for b in blocks]
    dropped: set[int] = set()
    for i, block in enumerate(blocks):
        a = max(_area(boxes[i]), 1.0)
        for j, other in enumerate(blocks):
            if j == i or j in dropped or _area(boxes[j]) <= a:
                continue
            overlap = _overlap_area(boxes[i], boxes[j])
            if overlap < 0.7 * a or sum(_overlap_area(boxes[i], _quad_box(line)) for line in other.lines) < 0.5 * a:
                continue
            if len(block.lines) > len(other.lines) and overlap >= 0.7 * _area(boxes[j]):
                dropped.add(j)
            else:
                dropped.add(i)
                break
    return [block for i, block in enumerate(blocks) if i not in dropped]


def merge_column_lines(lines: Any) -> list[Any]:
    """Lines overlapping by more than half the smaller one, in the same column / row, are one line the detector
    split in two (read twice before): merged into one axis-aligned quad."""
    boxes = [_quad_box(line) for line in lines]
    axes = [_quad_axes(line) for line in lines]
    centres = [np.asarray(line, np.float64).mean(0) for line in lines]

    def same_column(i: int, j: int) -> bool:
        u = axes[i][0]
        d = centres[j] - centres[i]
        return abs(d[0] * -u[1] + d[1] * u[0]) < 0.5 * max(axes[i][2], axes[j][2])

    used: set[int] = set()
    out = []
    for i in range(len(lines)):
        if i in used:
            continue
        bx = boxes[i]
        for j in range(i + 1, len(lines)):
            if (j not in used and _overlap_area(bx, boxes[j]) > 0.5 * min(_area(bx), _area(boxes[j]))
                    and same_column(i, j)):
                union = [min(bx[0], boxes[j][0]), min(bx[1], boxes[j][1]), max(bx[2], boxes[j][2]), max(bx[3], boxes[j][3])]
                # one column detected twice keeps its thickness; a thinner column beside it would make the box fat
                thin, thick = sorted((axes[i][2], axes[j][2]))
                if thin < 0.5 * thick or min(union[2] - union[0], union[3] - union[1]) > 1.25 * thick:
                    continue
                bx = union
                used.add(j)
        out.append(lines[i] if bx == boxes[i] else
                   np.array([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]], np.float64))
    return out


def split_wide_line(image: Any, quad: Any, vertical: bool, font_size: float) -> list[Any]:
    """A line box 1.25x or more as thick as its block's font is the detector taking in a neighbouring column (or
    row), read as one line ("置物を元に" + "戻そうとしたと" -> "置物を元に戻そうとした"). Cut it where its ink has a
    clean gap across the line; each piece trimmed to its own ink. No clean gap (touching columns, a busy background):
    the box is left as it was."""
    axes = _quad_axes(quad)
    if font_size <= 0 or axes[2] < 1.25 * font_size or axes[1] < 1.5 * axes[2]:
        return [quad]
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in _quad_box(quad))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return [quad]
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = ink.sum(axis=0 if vertical else 1).astype(np.float64)  # ink per position across the line
    if profile.max() <= 0:
        return [quad]
    empty = profile <= 0.02 * profile.max()
    pieces, start = [], None
    for i, gap in enumerate(list(empty) + [True]):
        if not gap and start is None:
            start = i
        elif gap and start is not None:
            if i - start >= 0.25 * font_size:  # thinner is a stray mark; furigana (~0.5 font) is kept
                pieces.append((start, i))
            start = None
    # two or more real columns: each at least half as wide as the widest piece (furigana is ~a third) and 0.4 font
    widest = max((b - a for a, b in pieces), default=0)
    if sum(1 for a, b in pieces if b - a >= max(0.5 * widest, 0.4 * font_size)) < 2:
        return [quad]
    out = []
    for a, b in pieces:
        along = ink[:, a:b].sum(axis=1) if vertical else ink[a:b, :].sum(axis=0)
        rows = np.flatnonzero(along)
        if rows.size == 0:
            continue
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        bx = [x1 + a, y1 + lo, x1 + b, y1 + hi] if vertical else [x1 + lo, y1 + a, x1 + hi, y1 + b]
        out.append(np.array([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]], np.float64))
    return out or [quad]


def furigana_flags(lines: Any, texts: Any = None) -> list[bool]:
    """Per line: a furigana candidate, i.e. beside a longer line and
      - under half as thick as it, or (with the lines' texts) under 0.65x as thick with small glyphs along the line too
        (length per character < 0.85x the other line's thickness): the DB cropper cuts lines tight to the ink, so furigana
        come out at 0.5-0.65x a column of kanji (あやつ beside 姉竜); a column of narrow kana (りり) is as thin but its
        glyphs are a full em apart;
      - and (with texts) where furigana go: right of a column / above a row, under 0.4x its thickness away (-0.25x
        overlap allowed), and the line has kanji. Without these, normal kana beside a bigger SFX or a bold column went
        too (はあっ, フ, ひゅるるる, なのは, ネムさん; 2026-11-14: kept furigana 0.00-0.29x away, all on the right;
        the wrong ones left of it, 0.5x+ away, or beside kana only)."""
    axes = [_quad_axes(line) for line in lines]
    centres = [np.asarray(line, np.float64).mean(0) for line in lines]
    boxes = [_quad_box(line) for line in lines]

    def thin(i: int, j: int) -> bool:
        t, other = axes[i][2], axes[j][2]
        if t < 0.5 * other:
            return True
        n = len(texts[i].strip()) if texts is not None else 0
        return n > 0 and t < 0.65 * other and axes[i][1] / n < 0.85 * other

    def placed(i: int, j: int) -> bool:
        if texts is None:
            return True
        a, b, t = boxes[i], boxes[j], axes[j][2]
        if axes[j][0][1] ** 2 > axes[j][0][0] ** 2:  # j is a column: furigana on its right
            gap, side = a[0] - b[2], (a[0] + a[2]) > (b[0] + b[2])
        else:  # a row: furigana above it
            gap, side = b[1] - a[3], (a[1] + a[3]) < (b[1] + b[3])
        return side and -0.25 * t < gap < 0.4 * t and bool(_KANJI.search(texts[j]))

    return [
        any(thin(i, j) and axes[i][1] < axes[j][1]
            and np.linalg.norm(centres[i] - centres[j]) < 1.2 * axes[j][2] + axes[j][1] / 2
            and abs(np.dot(centres[i] - centres[j], axes[j][0])) < axes[j][1] / 2
            and placed(i, j)
            for j in range(len(lines)) if j != i)
        for i in range(len(lines))
    ]


def drop_stray_furigana(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Kana-only lines that are furigana to a line of ANOTHER block (furigana_flags over every line on the page) go;
    a block left with no lines goes too. split_block_lines only sees furigana inside a block, and the DB cropper often
    puts a furigana, or a piece of one, in a block of its own or in a neighbouring balloon's (じ over 無事 as a 6 px
    block read ご; しゃりょう over 慰謝料 grouped with 貴様ら; 2026-11-14)."""
    owner = [(n, k) for n, block in enumerate(blocks) for k in range(len(block["lines_coords"]))]
    if len(owner) < 2:
        return blocks
    texts = [blocks[n]["lines"][k] for n, k in owner]
    flags = furigana_flags([blocks[n]["lines_coords"][k] for n, k in owner], texts)
    # furigana to a line of their own block are left to split_block_lines, which also makes room for them in the layout
    own = {n: furigana_flags(block["lines_coords"], block["lines"]) for n, block in enumerate(blocks)
           if len(block["lines_coords"]) > 1}
    drop: dict[int, set[int]] = {}
    for (n, k), text, flag in zip(owner, texts, flags):
        text = text.strip()
        if flag and text and all(ch in _KANA for ch in text) and not (n in own and own[n][k]):
            drop.setdefault(n, set()).add(k)
    out = []
    for n, block in enumerate(blocks):
        gone = drop.get(n, set())
        if not gone:
            out.append(block)
        elif len(gone) < len(block["lines_coords"]):
            keep = [k for k in range(len(block["lines_coords"])) if k not in gone]
            out.append({**block, "lines": [block["lines"][k] for k in keep],
                        "lines_coords": [block["lines_coords"][k] for k in keep]})
    return out


def _border_between(ink: Any, a: list[float], b: list[float], vertical: bool) -> bool:
    """A balloon border in the gap between two side-by-side line boxes: some line across the gap (a column for
    vertical text, a row for horizontal) is dark, within 1 px either side, along >= 80% of the lines' overlap."""
    if not vertical:  # rows: swap x and y
        ink, a, b = ink.T, [a[1], a[0], a[3], a[2]], [b[1], b[0], b[3], b[2]]
    first, second = (a, b) if a[0] <= b[0] else (b, a)
    x0, x1 = int(np.ceil(first[2])), int(np.floor(second[0]))
    y0, y1 = int(np.ceil(max(a[1], b[1]))), int(np.floor(min(a[3], b[3])))
    if x1 - x0 < 2 or y1 - y0 < 4:
        return False
    strip = ink[y0:y1, max(0, x0 - 1):x1 + 1]
    return any(strip[:, x - 1:x + 2].any(1).mean() >= 0.8 for x in range(1, strip.shape[1] - 1))


def line_groups(quads: list[Any], vertical: bool, gap_glyphs: float = 1.0, thin_bridge: bool = True,
                rules: Any = (), ink: Any = None) -> list[list[int]]:
    """The lines of one balloon: two lines belong together when they sit side by side (along the reading direction
    they overlap by >= 30% of the shorter one) with a gap under one glyph between them. A block that spans two
    balloons splits where a line sits above another one (vertical text) or the gap is a balloon's border.
    thin_bridge=False: a thin line (furigana-sized beside a bigger one) joins only its nearest big line, and two big
    lines it touches join only when they overlap >= 30% themselves (within two glyphs): the overlap is measured on
    the shorter line, so a short furigana sits "beside" columns of two balloons that touch (the DB cropper finds
    furigana as lines of their own; a furigana ねんれい joined two balloons, 2026-11-09)."""
    boxes = [_quad_box(q) for q in quads]
    axes = [_quad_axes(q) for q in quads]
    thick = [t for _, _, t in axes]
    # a line clearly longer than thick and tilted > 20 deg off the reading axis (an SFX): its upright box is far bigger
    # than its ink and reached into two balloons (スタスタ)
    slanted = [length > 1.5 * t and abs(v[1] if vertical else v[0]) < 0.94 for v, length, t in axes]
    parent = list(range(len(quads)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        parent[root(j)] = root(i)

    def measure(i: int, j: int) -> tuple[float, float, float]:
        """(overlap along the line / the shorter line, gap across, length of i - length of j)"""
        a, b = boxes[i], boxes[j]
        if vertical:  # columns: overlap in y, gap in x
            along = min(a[3], b[3]) - max(a[1], b[1])
            short = min(a[3] - a[1], b[3] - b[1])
            gap = max(a[0], b[0]) - min(a[2], b[2])
            longer = (a[3] - a[1]) - (b[3] - b[1])
        else:  # rows: overlap in x, gap in y
            along = min(a[2], b[2]) - max(a[0], b[0])
            short = min(a[2] - a[0], b[2] - b[0])
            gap = max(a[1], b[1]) - min(a[3], b[3])
            longer = (a[2] - a[0]) - (b[2] - b[0])
        return along / max(short, 1), gap, longer

    beside: dict[int, list[tuple[float, int]]] = {i: [] for i in range(len(quads))}  # i -> [(gap, j)]
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            overlap, gap, _ = measure(i, j)
            if overlap >= 0.3 and gap < gap_glyphs * max(thick[i], thick[j]):
                if "slant" in rules and (slanted[i] or slanted[j]):
                    continue
                if "border" in rules and ink is not None and _border_between(ink, boxes[i], boxes[j], vertical):
                    continue
                beside[i].append((gap, j))
                beside[j].append((gap, i))
    if thin_bridge:
        for i, near in beside.items():
            for _, j in near:
                join(i, j)
    else:
        thin = [any(thick[i] < 0.7 * thick[j] and measure(i, j)[2] < 0 for _, j in beside[i])
                for i in range(len(quads))]
        for i, near in beside.items():
            for _, j in near:
                if not thin[i] and not thin[j]:
                    join(i, j)
        for t in (i for i in range(len(quads)) if thin[i]):
            mains = sorted((g, j) for g, j in beside[t] if not thin[j]
                           and ("touch" not in rules or g <= 0.35 * thick[j]))
            if not mains:
                for _, j in beside[t]:
                    if thin[j] or "touch" not in rules:
                        join(t, j)
                continue
            best = mains[0][1]
            join(best, t)
            for _, m in mains[1:]:
                overlap, gap, _ = measure(best, m)
                if overlap >= 0.3 and gap < 2 * gap_glyphs * max(thick[best], thick[m]):
                    join(best, m)
    groups: dict[int, list[int]] = {}
    for i in range(len(quads)):
        groups.setdefault(root(i), []).append(i)
    # reading order inside a group: columns right to left, rows top to bottom
    key = (lambda i: -(boxes[i][0] + boxes[i][2])) if vertical else (lambda i: boxes[i][1] + boxes[i][3])
    return [sorted(g, key=key) for g in groups.values()]


def evenly_spaced(group: list[int], quads: list[Any], vertical: bool) -> bool:
    """True when the userscript's multi-line layout (lines spread evenly across the group's box, columns right to
    left / rows top to bottom, each starting at the box's top / left edge) draws every line within 3/4 of a glyph of
    its print across the line and within two glyphs of where the print starts.
    The glyph is the group's thickest line: a tight cut of a kana-only or narrow column is thinner than the font, and
    a column often starts below a leading 「 or small kana. With each line's own thickness and 1/2 / 1 glyph, the DB
    cropper's balloons fell to single lines 99 times in 726 (now 32; CTD's 15 in 644 -> 5), 2026-11-09."""
    if len(group) < 2:
        return True
    boxes = [_quad_box(quads[k]) for k in group]
    lo = min(b[0] if vertical else b[1] for b in boxes)
    hi = max(b[2] if vertical else b[3] for b in boxes)
    start = min(b[1] if vertical else b[0] for b in boxes)
    pitch = (hi - lo) / len(group)
    glyph = max(_quad_axes(quads[k])[2] for k in group)
    for n, b in enumerate(boxes):
        centre = (b[0] + b[2]) / 2 if vertical else (b[1] + b[3]) / 2
        expected = hi - (n + 0.5) * pitch if vertical else lo + (n + 0.5) * pitch
        if abs(centre - expected) > 0.75 * glyph or (b[1] if vertical else b[0]) - start > 2 * glyph:
            return False
    return True


def even_parts(group: list[int], quads: list[Any], thick: list[float], vertical: bool) -> list[list[int]]:
    """A group the userscript can draw as one item, else its lines of the balloon's own size as one item and the
    rest (an SFX pulled in beside it: ヒュー, もぞ next to balloons) one by one, else every line on its own."""
    if evenly_spaced(group, quads, vertical):
        return [group]
    med = float(np.median([thick[k] for k in group]))
    main = [k for k in group if 0.67 * med <= thick[k] <= 1.5 * med]
    if 2 <= len(main) < len(group) and evenly_spaced(main, quads, vertical):
        return [main] + [[k] for k in group if k not in main]
    return [[k] for k in group]


def split_block_lines(block: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """A multi-line block -> one overlay block per balloon ("group": its lines kept together, so a word that wraps
    to the next column is still one hover item) or per line ("lines"), each at its own lines' box and glyph size;
    furigana (a thin kana-only line beside a bigger one) left out."""
    coords = block["lines_coords"]
    if len(coords) < 2:
        return [block]
    furigana = furigana_flags(coords, block["lines"])
    # a line read as nothing (a speck, a tiny furigana) is left out too: kept, it was a blank column that threw off
    # the balloon's spacing (most of the DB cropper's balloons were drawn line by line, 2026-11-09)
    kept = [i for i, text in enumerate(block["lines"])
            if text.strip() and not (furigana[i] and all(ch in _KANA for ch in text.strip()))]
    if not kept:
        return []
    # A dropped furigana line widens the line it sits beside, for layout only: CTD's line boxes already take in the
    # furigana, and without it a balloon's columns are no longer evenly spaced, so evenly_spaced broke it into
    # single lines (the DB cropper finds furigana as lines of their own: 100 of 733 balloons, 2026-11-09).
    # Glyph size (thickness) still comes from the line itself.
    quads = [np.asarray(coords[i], np.float64) for i in kept]
    own_thick = [_quad_axes(q)[2] for q in quads]
    for d in sorted(set(range(len(coords))) - set(kept)):
        if not furigana[d]:  # a blank speck: nothing to make room for
            continue
        fq = np.asarray(coords[d], np.float64)
        centre = fq.mean(0)
        k = min(range(len(quads)), key=lambda n: float(np.linalg.norm(quads[n].mean(0) - centre)))
        x0, y0 = np.minimum(quads[k].min(0), fq.min(0))
        x1, y1 = np.maximum(quads[k].max(0), fq.max(0))
        quads[k] = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    texts = [block["lines"][i].strip() for i in kept]
    groups = [[k] for k in range(len(quads))] if OVERLAY_LAYOUT == "lines" else line_groups(quads, block["vertical"])
    # the userscript spreads a multi-line item's lines evenly over its box: a group whose lines are not printed that
    # way (a column split in two, a stray fragment) is drawn line by line instead, so nothing lands off its print
    groups = [part for group in groups for part in even_parts(group, quads, own_thick, block["vertical"])]
    out = []
    for group in groups:
        thickness = float(np.median([own_thick[k] for k in group])) * block.get("font_scale", 1.0)
        margin = max(2, round(0.12 * thickness))
        boxes = [_quad_box(quads[k]) for k in group]
        box = [max(0, int(min(b[0] for b in boxes)) - margin), max(0, int(min(b[1] for b in boxes)) - margin),
               min(width, int(round(max(b[2] for b in boxes))) + margin),
               min(height, int(round(max(b[3] for b in boxes))) + margin)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        out.append({
            "box": box,
            "vertical": block["vertical"],
            "font_size": thickness,
            "lines": [texts[k] for k in group],
            "lines_coords": [quads[k].tolist() for k in group],
        })
    return out


def installed_runtime_package() -> str | None:
    for package in ("onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-migraphx", "onnxruntime"):
        try:
            metadata.version(package)
            return package
        except metadata.PackageNotFoundError:
            continue
    return None


def runtime_already_installed(spec: str) -> bool:
    """Is the wanted ONNX Runtime already in place, so the install can be skipped?

    desired_baberu_runtime() returns pip specs, some pinned ("onnxruntime==1.22.0"),
    while installed_runtime_package() reports bare distribution names. Comparing the
    two directly never matches a pinned spec, which is how this started re-running pip
    on every start. A pin still has to be honoured, so check the version when there is one.
    """
    name, _, wanted_version = spec.partition("==")
    if installed_runtime_package() != name:
        return False
    if not wanted_version:
        return True
    try:
        return metadata.version(name) == wanted_version
    except metadata.PackageNotFoundError:
        return False


# vendors whose Windows driver ships a DX12 device DirectML can run on
_DX12_VENDORS = ("amd", "radeon", "nvidia", "geforce", "intel", "arc", "iris")


@functools.lru_cache(maxsize=1)
def dx12_gpu_adapter() -> str | None:
    """Name a DirectML-capable adapter without asking torch (so no ROCm/CUDA needed)."""
    if platform.system() != "Windows":
        return None
    try:
        import winreg

        display_class = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display_class) as adapters:
            for index in range(winreg.QueryInfoKey(adapters)[0]):
                name = winreg.EnumKey(adapters, index)
                if not name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(adapters, name) as adapter:
                        description = str(winreg.QueryValueEx(adapter, "DriverDesc")[0])
                except OSError:
                    continue
                if any(vendor in description.lower() for vendor in _DX12_VENDORS):
                    return description
    except Exception:
        logging.debug("Could not read the display adapter list.", exc_info=True)
    return None


def desired_baberu_runtime() -> tuple[str, str]:
    """Pick the portable runtime package before the first Baberu download."""
    forced = {
        "cpu": ("onnxruntime==1.22.0", "CPUExecutionProvider"),
        "cuda": ("onnxruntime-gpu==1.22.0", "CUDAExecutionProvider"),
        "directml": ("onnxruntime-directml", "DmlExecutionProvider"),
        "migraphx": ("onnxruntime-migraphx", "MIGraphXExecutionProvider"),
        "rocm": ("onnxruntime-rocm", "ROCMExecutionProvider"),
    }
    if BABERU_PROVIDER in forced:
        return forced[BABERU_PROVIDER]
    try:
        import torch

        if torch.cuda.is_available() and getattr(torch.version, "cuda", None):
            return "onnxruntime-gpu==1.22.0", "CUDAExecutionProvider"
        if torch.cuda.is_available() and getattr(torch.version, "hip", None):
            if platform.system() == "Windows":
                return "onnxruntime-directml", "DmlExecutionProvider"
            # onnxruntime-migraphx/-rocm are Linux-only wheels; unreachable on Windows
            return "onnxruntime-migraphx", "MIGraphXExecutionProvider"
    except Exception:
        logging.debug("Could not inspect the GPU while selecting Baberu Runtime.", exc_info=True)

    # DirectML needs only a DX12 driver, so a CPU-torch env still gets the GPU
    adapter = dx12_gpu_adapter()
    if adapter:
        global _dml_note_logged
        if not _dml_note_logged:  # /health asks this on every poll until Baberu loads: say it once
            logging.info("Torch sees no GPU, but %s can run Baberu through DirectML.", adapter)
            _dml_note_logged = True
        return "onnxruntime-directml", "DmlExecutionProvider"
    return "onnxruntime==1.22.0", "CPUExecutionProvider"


def baberu_files_present(model_dir: Path) -> bool:
    required = (
        model_dir / "onnx" / BABERU_VISION_MODEL,
        model_dir / "onnx" / "decoder_prefill_int8.onnx",
        model_dir / "onnx" / "decoder_step_int8.onnx",
        model_dir / "tokenizer" / "vocab.json",
    )
    return all(path.is_file() for path in required)


def baberu_ft_available() -> bool:
    """A local fine-tune placed in BABERU_FT_DIR by hand (never downloaded)."""
    return baberu_files_present(BABERU_FT_DIR) and installed_runtime_package() is not None


def baberu_available() -> tuple[bool, str | None]:
    if not baberu_files_present(BABERU_MODEL_DIR):
        return False, "Baberu OCR has not been downloaded yet."
    if installed_runtime_package() is None:
        return False, "Baberu's ONNX Runtime has not been installed yet."
    return True, None


def baberu_provider_label() -> str:
    """The provider actually bound, or the one the next install would pick."""
    if _baberu_ocr is not None:
        return str(_baberu_ocr.providers[0])
    return str(_baberu_install.get("provider") or desired_baberu_runtime()[1])


def baberu_install_status() -> dict[str, Any]:
    available, reason = baberu_available()
    return {
        **_baberu_install,
        "available": available,
        "reason": reason,
        "model_dir": str(BABERU_MODEL_DIR),
    }


def install_baberu() -> None:
    global _baberu_install
    package, provider = desired_baberu_runtime()
    _baberu_install = {"status": "installing", "error": None, "runtime": package}
    try:
        # This now runs automatically at first start, whether or not a user asks for
        # Baberu, so it must not churn a runtime that is already correct: run.bat
        # installs onnxruntime-directml up front, and re-doing that would mean an
        # uninstall/reinstall cycle inside the running server on every fresh install.
        if runtime_already_installed(package):
            logging.info("%s is already installed; only fetching the model.", package)
        else:
            package, provider = install_baberu_runtime(package, provider)
        download_baberu_model()
        prepare_baberu_batching()
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
        active_provider = provider if provider in available_providers else "CPUExecutionProvider"
        _baberu_install = {
            "status": "ready",
            "error": None,
            "runtime": package,
            "provider": active_provider,
        }
        logging.info("Baberu OCR is ready (runtime=%s, provider=%s).", package, active_provider)
    except Exception as exc:
        logging.exception("Baberu OCR installation failed")
        _baberu_install = {"status": "failed", "error": str(exc), "runtime": package, "provider": provider}


def download_baberu_model() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="genshiai-daichi/baberu-ocr",
        local_dir=str(BABERU_MODEL_DIR),
        allow_patterns=[
            f"onnx/{BABERU_VISION_MODEL}",
            "onnx/decoder_prefill_int8.onnx",
            "onnx/decoder_step_int8.onnx",
            "tokenizer/vocab.json",
        ],
    )


def prepare_baberu_batching(model_dir: Path = BABERU_MODEL_DIR) -> None:
    """Write batch-capable copies of Baberu's graphs next to the download, once (see baberu_batching.py)."""
    import baberu_batching

    onnx_dir = model_dir / "onnx"
    if (os.environ.get("BABERU_BATCHED", "1") == "0" or baberu_batching.is_prepared(onnx_dir, BABERU_VISION_MODEL)
            or baberu_batching.failed_before(onnx_dir, BABERU_VISION_MODEL)):
        return
    try:
        logging.info("Preparing Baberu's batched graphs, once (a few seconds)...")
        baberu_batching.prepare(onnx_dir, BABERU_VISION_MODEL)
    except Exception:
        logging.exception("Could not prepare Baberu's batched graphs; it will read one line at a time.")


def install_baberu_runtime(package: str, provider: str) -> tuple[str, str]:
    """Install the ONNX Runtime build Baberu needs, returning what was actually installed.

    The fallback can DOWNGRADE the choice to CPU, so the caller has to hear about it --
    otherwise /health would advertise a GPU provider that was never installed.
    """
    # the ORT packages are mutually exclusive alternatives
    subprocess.run(
        [
            sys.executable, "-m", "pip", "uninstall", "-y",
            "onnxruntime", "onnxruntime-gpu", "onnxruntime-directml",
            "onnxruntime-migraphx", "onnxruntime-rocm",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    def install_runtime(candidate: str) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade", candidate],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "pip install failed")

    try:
        install_runtime(package)
    except RuntimeError:
        if package == "onnxruntime==1.22.0":
            raise
        logging.warning("Could not install %s; falling back to CPU ONNX Runtime.", package)
        package, provider = "onnxruntime==1.22.0", "CPUExecutionProvider"
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-migraphx", "onnxruntime-rocm"],
            check=False,
            capture_output=True,
            text=True,
        )
        install_runtime(package)
    return package, provider


@app.post("/models/baberu/install")
def install_baberu_endpoint() -> Any:
    global _baberu_install
    with _baberu_install_lock:
        if _baberu_install["status"] == "installing":
            return jsonify({"ok": True, **baberu_install_status()}), 202
        available, _reason = baberu_available()
        if available:
            _baberu_install = {"status": "ready", "error": None, "runtime": installed_runtime_package()}
            return jsonify({"ok": True, **baberu_install_status()})
        _baberu_install = {"status": "installing", "error": None, "runtime": None}
        threading.Thread(target=install_baberu, name="baberu-install", daemon=True).start()
    return jsonify({"ok": True, **baberu_install_status()}), 202


def load_baberu(model_dir: Path) -> Any:
    from baberu_ocr import BaberuOnnxOcr

    prepare_baberu_batching(model_dir)
    logging.info("Loading Baberu OCR from %s...", model_dir)
    try:
        recognizer = BaberuOnnxOcr(model_dir, BABERU_VISION_MODEL, BABERU_PROVIDER)
    except Exception as exc:
        if BABERU_PROVIDER == "cpu":
            raise
        # a DX12 adapter can still refuse the session (old driver, no device)
        logging.warning("Baberu could not start on the %s runtime (%s); using CPU.", BABERU_PROVIDER, exc)
        recognizer = BaberuOnnxOcr(model_dir, BABERU_VISION_MODEL, "cpu")
    logging.info("Baberu OCR ready (provider=%s, %s).", recognizer.providers[0],
                 "batched" if recognizer.batched else "one line at a time")
    # Creating an ONNX Runtime session turns off flush-to-zero for denormal floats on this
    # thread, and the torch text detector then runs ~30x slower on the CPU (1 s -> 33 s a
    # page). Turn it back on.
    import torch
    torch.set_flush_denormal(True)
    return recognizer


def get_baberu_ocr() -> Any:
    global _baberu_ocr
    available, reason = baberu_available()
    if not available:
        raise OcrBackendUnavailable(reason)
    if _baberu_ocr is None:
        _baberu_ocr = load_baberu(BABERU_MODEL_DIR)
    return _baberu_ocr


def get_baberu_ft_ocr() -> Any:
    global _baberu_ft_ocr
    if not baberu_ft_available():
        raise OcrBackendUnavailable(f"No fine-tuned Baberu in {BABERU_FT_DIR}.")
    if _baberu_ft_ocr is None:
        _baberu_ft_ocr = load_baberu(BABERU_FT_DIR)
    return _baberu_ft_ocr


def na_available(model: str = "na") -> bool:
    return (NA_MODELS[model][0] / "reader.py").is_file()


def get_na_ocr(model: str = "na") -> Any:
    model_dir = NA_MODELS[model][0]
    if not na_available(model):
        raise OcrBackendUnavailable(f"No {model} model in {model_dir}.")
    if model not in _na_readers:
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"{model.replace('-', '_')}_reader", model_dir / "reader.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        logging.info("Loading %s from %s...", model, model_dir)
        _na_readers[model] = module.load(model_dir)
    return _na_readers[model]


def baberu_page_ocr(path: str, get_recognizer: Any = get_baberu_ocr, detector: str = "ctd") -> dict[str, Any]:
    """Reuse mokuro detection (or the DB cropper: detector "db"), then recognize each detected text block."""
    image = imread(path)
    if image is None:
        raise InvalidImage()
    height, width, *_ = image.shape
    detected_blocks = detect_cropper_blocks(image) if detector == "db" else detect_baberu_blocks(image)
    if OVERLAY_PER_LINE:
        detected_blocks = drop_nested_blocks(detected_blocks)
    recognizer = get_recognizer()
    blocks: list[dict[str, Any]] = []
    # every line crop on the page, read together below: (block index, line index, crop)
    crops: list[tuple[int, int, Image.Image]] = []
    for block in detected_blocks:
        if OVERLAY_PER_LINE:
            font = float(block.font_size or 0)
            split = [piece for line in block.lines for piece in split_wide_line(image, line, block.vertical, font)]
            if len(split) > 1:
                block.lines = merge_column_lines(split)
        detected_lines = block.lines_array()
        if len(detected_lines) == 0:
            continue
        x1, y1, x2, y2 = (int(round(float(value))) for value in block.xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        rx1, ry1, rx2, ry2 = text_region(block, detected_lines, [x1, y1, x2, y2], width, height)

        # baberu returns one continuous string per block, so recognize the
        # detector's line regions separately to keep their boundaries
        if len(detected_lines) > 1:
            regions = []
            for line_index in range(len(detected_lines)):
                crop = block.get_transformed_region(image, line_index, 64)
                if block.vertical:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                regions.append((line_index, crop))
        else:
            regions = [(0, image[ry1:ry2, rx1:rx2])]
        for line_index, crop in regions:
            if crop.size == 0:
                continue
            if crop.ndim == 3 and crop.shape[2] == 3:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append((len(blocks), line_index, Image.fromarray(crop)))

        font_scale = CROPPER_FONT_SCALE if detector == "db" else 1.0
        blocks.append({
            "box": [rx1, ry1, rx2, ry2],
            "vertical": bool(block.vertical),
            "font_size": block.font_size * font_scale,
            "font_scale": font_scale,  # split_block_lines sizes each overlay item's glyphs from its lines too
            "lines": [""] * len(detected_lines),
            "lines_coords": [line.tolist() for line in detected_lines],
        })

    texts = recognizer.read_lines([crop for _, _, crop in crops])
    for (block_index, line_index, _), text in zip(crops, texts):
        blocks[block_index]["lines"][line_index] = text.strip()
    if OVERLAY_PER_LINE:
        blocks = drop_stray_furigana(blocks)
        blocks = [line for block in blocks for line in split_block_lines(block, width, height)]
    return {"img_width": width, "img_height": height, "blocks": blocks}


def collapse_dot_runs(text: str) -> str:
    """Rewrite a run of dots as the ellipses it was printed as ("．．．" -> "…")."""
    def collapse(match: re.Match[str]) -> str:
        dots = sum(_DOT_WEIGHTS[char] for char in match.group())
        return "…" * max(1, round(dots / 3))

    return _DOT_RUN.sub(collapse, text)


def band_bounds(image: Any) -> list[tuple[int, int]]:
    """Cut a tall strip into page-sized bands, preferring blank rows."""
    height, width = image.shape[:2]
    band = max(1, int(round(width * BAND_ASPECT)))
    if height <= band * 1.35:
        return [(0, height)]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    row_ink = gray.std(axis=1)
    search = max(1, int(band * BAND_SEAM_SEARCH))
    overlap = max(1, int(band * BAND_OVERLAP))

    bounds: list[tuple[int, int]] = []
    start = 0
    while True:
        end = start + band
        # a short tail belongs to the band before it
        if height - end < band * 0.35:
            bounds.append((start, height))
            return bounds
        low, high = max(start + 1, end - search), min(height - 1, end + search)
        cut = low + int(row_ink[low:high].argmin()) if high > low else end
        bounds.append((start, cut))
        # only a real page separator can be trusted not to split a line
        start = cut if row_ink[cut] <= SEAM_ROW_INK else max(start + 1, cut - overlap)


def box_area(box: list[int]) -> int:
    return max(1, (box[2] - box[0]) * (box[3] - box[1]))


def box_overlap(first: list[int], second: list[int]) -> float:
    """Intersection over the smaller box, so a truncated copy still scores high."""
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    return (right - left) * (bottom - top) / min(box_area(first), box_area(second))


def offset_block(block: dict[str, Any], top: int) -> None:
    x1, y1, x2, y2 = (int(value) for value in block["box"])
    block["box"] = [x1, y1 + top, x2, y2 + top]
    block["lines_coords"] = [
        [[point[0], point[1] + top] for point in line]
        for line in block.get("lines_coords", [])
    ]


def ocr_in_bands(image: Any, bounds: list[tuple[int, int]], runner: Any) -> dict[str, Any]:
    """OCR each band on its own and lift its blocks back into strip coordinates."""
    height, width = image.shape[:2]
    blocks: list[dict[str, Any]] = []
    previous = (0, 0)
    for index, (top, bottom) in enumerate(bounds):
        fd, band_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(band_path, image[top:bottom])
            logging.info("Band %d/%d: rows %d-%d", index + 1, len(bounds), top, bottom)
            band_blocks = runner(band_path).get("blocks", [])
        finally:
            try:
                os.remove(band_path)
            except OSError:
                pass

        band_start = len(blocks)
        for block in band_blocks:
            offset_block(block, top)
            # only the seam shared with the band above can hold a block twice
            twin = next(
                (i for i in range(*previous) if box_overlap(block["box"], blocks[i]["box"]) > 0.35),
                None,
            )
            if twin is None:
                blocks.append(block)
            elif box_area(block["box"]) > box_area(blocks[twin]["box"]):
                blocks[twin] = block
        previous = (band_start, len(blocks))

    return {"img_width": width, "img_height": height, "blocks": blocks}


# Some manga CDNs send only their leaf certificate and leave out the
# intermediate. A browser repairs that silently by fetching the issuer named in
# the certificate's Authority Information Access extension, which is why such an
# image displays on the page but cannot be fetched by anything that does not
# chase AIA - Tampermonkey's GM_xmlhttpRequest included.
# id-ad-caIssuers (1.3.6.1.5.5.7.48.2), DER-encoded
CA_ISSUERS_OID = bytes.fromhex("06082b06010505073002")
# a DER certificate starts with a SEQUENCE tag; a PEM one starts with "-"
DER_SEQUENCE_TAG = bytes([0x30])
IMAGE_FETCH_TIMEOUT = 30
MAX_IMAGE_BYTES = 64 * 1024 * 1024
IMAGE_FETCH_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MangaOCR-Overlay"


def ca_issuer_url(der: bytes) -> str | None:
    """The URL of the certificate that signed this one, from its AIA extension."""
    at = der.find(CA_ISSUERS_OID)
    if at < 0:
        return None
    at += len(CA_ISSUERS_OID)
    # accessLocation is [6] IMPLICIT IA5String: context tag, length, the URI
    if at + 1 >= len(der) or der[at] != 0x86:
        return None
    end = at + 2 + der[at + 1]
    try:
        return der[at + 2:end].decode("ascii")
    except UnicodeDecodeError:
        return None


@functools.lru_cache(maxsize=8)
def repaired_ca_bundle(host: str, port: int) -> str | None:
    """certifi's roots plus the intermediate this host failed to send.

    Only reached after normal verification has already failed. Hostname, expiry
    and signature checks all still apply to the retry; what is given up is that
    the intermediate arrives over plain HTTP (as it does for a browser), so it is
    trusted on the strength of that fetch rather than of a chain to a root.
    """
    try:
        with socket.create_connection((host, port), timeout=IMAGE_FETCH_TIMEOUT) as raw:
            with ssl._create_unverified_context().wrap_socket(raw, server_hostname=host) as tls:
                der = tls.getpeercert(binary_form=True)
        url = ca_issuer_url(der)
        if not url or not url.lower().startswith(("http://", "https://")):
            return None
        issuer = requests.get(url, timeout=IMAGE_FETCH_TIMEOUT).content
        pem = ssl.DER_cert_to_PEM_cert(issuer) if issuer[:1] == DER_SEQUENCE_TAG else issuer.decode("ascii")
        # certifi's bundle ends with a newline, so the two concatenate cleanly
        roots = Path(certifi.where()).read_text(encoding="ascii")
        fd, path = tempfile.mkstemp(suffix=".pem")
        with os.fdopen(fd, "w", encoding="ascii") as bundle:
            bundle.write(roots + pem)
        logging.info("Rebuilt the certificate chain for %s from %s", host, url)
        return path
    except Exception as exc:
        logging.warning("Could not rebuild the certificate chain for %s: %s", host, exc)
        return None


def fetch_image_url(url: str, referer: str = "") -> bytes:
    """Download a page image the browser could not hand us directly."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http(s) image URLs can be fetched")

    headers = {"User-Agent": IMAGE_FETCH_UA}
    if referer:
        headers["Referer"] = referer

    def get(**kwargs: Any) -> Any:
        return requests.get(url, headers=headers, timeout=IMAGE_FETCH_TIMEOUT, stream=True, **kwargs)

    try:
        response = get()
    except requests.exceptions.SSLError:
        bundle = repaired_ca_bundle(parsed.hostname or "", parsed.port or (443 if parsed.scheme == "https" else 80))
        if not bundle:
            raise
        response = get(verify=bundle)

    response.raise_for_status()
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(1 << 16):
        total += len(chunk)
        if total > MAX_IMAGE_BYTES:
            raise ValueError(f"image is larger than the {MAX_IMAGE_BYTES // (1024 * 1024)} MB fetch limit")
        chunks.append(chunk)
    return b"".join(chunks)


def flatten_for_opencv(path: str, fmt: str | None) -> None:
    """Rewrite an upload OpenCV cannot decode as a plain PNG it can.

    Pillow reads formats cv2.imread rejects outright - animated GIF above all,
    which is what a page full of loading spinners sends us - so keep the first
    frame and drop everything else about the container.
    """
    logging.info("OpenCV could not decode this %s upload; re-encoding it.", fmt or "unknown")
    with Image.open(path) as image:
        frame = image.convert("RGB")
    frame.save(path, format="PNG")


def ocr_image_bytes(raw: bytes, model: str, detector: str = "ctd") -> dict[str, Any]:
    if model == "manga-ocr":  # mokuro's own pipeline: its own detector, whatever `detector` says
        runner = lambda path: get_page_ocr()(path)
    elif model == "baberu-ocr":
        runner = lambda path: baberu_page_ocr(path, detector=detector)
    elif model == "baberu-ft":
        runner = lambda path: baberu_page_ocr(path, get_baberu_ft_ocr, detector)
    elif model in NA_MODELS:
        runner = lambda path: baberu_page_ocr(path, lambda: get_na_ocr(model), detector)
    else:
        raise ValueError(f"Unknown OCR model: {model}")

    # mokuro reads from a path
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        with open(path, "wb") as f:
            f.write(raw)
        with Image.open(path) as probe:
            fmt, (width, height) = probe.format, probe.size
        if height <= width * TALL_IMAGE_ASPECT:
            try:
                return runner(path)
            except InvalidImage:
                flatten_for_opencv(path, fmt)
                return runner(path)

        image = imread(path)
        if image is None:
            flatten_for_opencv(path, fmt)
            image = imread(path)
        if image is None:
            raise InvalidImage()
        bounds = band_bounds(image)
        logging.info("Tall image %dx%d: OCR in %d band(s)", width, height, len(bounds))
        return ocr_in_bands(image, bounds, runner)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.get("/health")
def health() -> Any:
    baberu_ok, baberu_reason = baberu_available()
    return jsonify({
        "ok": True,
        "service": "jp-manga-ocr-server",
        "host": HOST,
        "port": PORT,
        "device": detector_device(),          # "cpu" / "cuda..." (also AMD via ROCm)
        "detector": _detector_backend,        # "onnx:DmlExecutionProvider" / "torch:cpu" / ...
        "ocr_batch_size": OCR_BATCH_SIZE,
        "models": {
            "manga-ocr": {"available": True},
            "baberu-ocr": {
                "available": baberu_ok,
                "reason": baberu_reason,
                "install": baberu_install_status(),
                "runtime": installed_runtime_package(),
                "provider": BABERU_PROVIDER,          # what BABERU_PROVIDER asked for
                "active_provider": baberu_provider_label(),  # what it actually runs on
            },
            # only listed when a local fine-tune is present, so clients show it only then
            **({"baberu-ft": {"available": True, "label": "Baberu OCR (fine-tune)", "model_dir": str(BABERU_FT_DIR)}}
               if baberu_ft_available() else {}),
            **{name: {"available": True, "label": label, "model_dir": str(model_dir)}
               for name, (model_dir, label) in NA_MODELS.items() if na_available(name)},
        },
        # page detectors for the /ocr "detector" field; "db" only listed when its file was there at startup
        "detectors": {
            "ctd": {"available": True, "label": "comic-text-detector (public)"},
            **({"db": {"available": True, "label": "DB cropper", "model": str(CROPPER_MODEL)}}
               if CROPPER_PRESENT else {}),
        },
    })


@app.post("/ocr")
def ocr() -> Any:
    image_url = request.form.get("image_url", "").strip()
    if "image" in request.files:
        raw = request.files["image"].read()
    elif image_url:
        try:
            raw = fetch_image_url(image_url, request.form.get("referer", ""))
            logging.info("Fetched %d bytes from %s", len(raw), image_url)
        except Exception as exc:
            logging.warning("Could not fetch %s: %s", image_url, exc)
            return jsonify({"ok": False, "error": f"Server could not fetch the image: {exc}"}), 502
    else:
        logging.warning("OCR request rejected: missing image field")
        return jsonify({"ok": False, "error": "Missing multipart file field: image (or form field image_url)"}), 400

    # Baberu is the default: better than manga-ocr on every Manga109-v2026 metric,
    # and reading a page's lines in one batch it is faster too. A client that
    # wants the old recognizer has to ask for it by name.
    model = request.form.get("model", DEFAULT_MODEL)
    if model not in {"manga-ocr", "baberu-ocr", "baberu-ft", *NA_MODELS}:
        return jsonify({"ok": False, "error": f"Unknown OCR model: {model}"}), 400
    if model == "baberu-ft" and not baberu_ft_available():
        return jsonify({"ok": False, "error": f"No fine-tuned Baberu in {BABERU_FT_DIR}."}), 503
    if model in NA_MODELS and not na_available(model):
        return jsonify({"ok": False, "error": f"No {model} model in {NA_MODELS[model][0]}."}), 503
    if model == "baberu-ocr":
        available, reason = baberu_available()
        if not available:
            return jsonify({"ok": False, "error": reason}), 503
    detector = request.form.get("detector", "ctd")
    if detector not in DETECTORS:
        return jsonify({"ok": False, "error": f"Unknown detector: {detector}"}), 400
    if detector == "db" and not CROPPER_PRESENT:
        return jsonify({"ok": False, "error": f"No cropper model at {CROPPER_MODEL}."}), 503
    logging.info("OCR request received: %d bytes (model=%s, detector=%s)", len(raw), model, detector)

    try:
        result = ocr_image_bytes(raw, model, detector)
        width = int(result["img_width"])
        height = int(result["img_height"])
        logging.info("Image %dx%d, %d block(s) detected", width, height, len(result["blocks"]))

        lines: list[OcrLine] = []
        for blk in result["blocks"]:
            recognised_lines = [
                (index, text)
                for index, raw_text in enumerate(blk.get("lines", []))
                if raw_text is not None and (text := collapse_dot_runs(str(raw_text).strip()))
            ]
            raw_lines = [text for _index, text in recognised_lines]
            text = "\n".join(raw_lines)
            if not text:
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in blk["box"])
            block_width = max(1, x2 - x1)
            block_height = max(1, y2 - y1)
            vertical = bool(blk.get("vertical", True))
            font_size = int(round(float(blk.get("font_size", 0) or 0)))

            line_height = None
            if vertical and len(raw_lines) > 1 and font_size > 0:
                # in vertical writing, line-height is the column gap; match the
                # detector's block width, clamped against bad detection boxes
                line_height = max(1.0, min(1.4, block_width / (font_size * len(raw_lines))))
            line = OcrLine(
                text=text,
                x=x1,
                y=y1,
                w=block_width,
                h=block_height,
                vertical=vertical,
                font_size=font_size,
                line_height=line_height,
            )
            logging.info("  block: %r  x=%d y=%d w=%d h=%d vert=%s fs=%d",
                         line.text, line.x, line.y, line.w, line.h, line.vertical, line.font_size)
            lines.append(line)

        logging.info("OCR complete: %d line(s)", len(lines))
        client_debug = request.form.get("debug_source", "") if request.form.get("debug_capture") == "mangafire" else ""
        if client_debug:
            # logged only; never written to disk
            logging.info("MangaFire client decode: %s", client_debug.replace("\n", " | "))

        return jsonify({
            "ok": True,
            "source_width": width,
            "source_height": height,
            "ocr_width": width,
            "ocr_height": height,
            "client_debug": client_debug.split("\n")[-1] if client_debug else "",
            "items": [
                {
                    "text": line.text,
                    # no calibrated per-block confidence from mokuro/manga-ocr
                    "confidence": None,
                    "x": line.x,
                    "y": line.y,
                    "w": line.w,
                    "h": line.h,
                    "vertical": line.vertical,
                    "font_size": line.font_size,
                    "line_height": line.line_height,
                }
                for line in lines
            ],
        })

    except OcrBackendUnavailable as exc:
        logging.warning("OCR backend unavailable: %s", exc)
        return jsonify({"ok": False, "error": str(exc)}), 503
    except (InvalidImage, UnidentifiedImageError):
        logging.warning("OCR request rejected: %d bytes that no decoder could read", len(raw))
        return jsonify({"ok": False, "error": "Unreadable image - not a decodable picture"}), 415
    except Exception:
        logging.exception("OCR failed")
        return jsonify({"ok": False, "error": "Internal server error. Check server logs."}), 500


if __name__ == "__main__":
    # Baberu is the DEFAULT recognizer, so its weights come down at first start the way
    # manga-ocr's always have. It used to be opt-in behind a panel confirmation, which
    # would otherwise sit in front of every fresh install before any OCR could happen.
    if not baberu_available()[0] and _baberu_install["status"] == "idle":
        _baberu_install = {"status": "installing", "error": None, "runtime": None}
        threading.Thread(target=install_baberu, name="baberu-install", daemon=True).start()
    app.run(host=HOST, port=PORT, debug=False, threaded=False)
