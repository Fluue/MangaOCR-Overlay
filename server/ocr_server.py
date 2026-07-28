from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import tempfile
import threading
from importlib import metadata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from flask import Flask, jsonify, request
from PIL import Image

from batched_ocr import DEFAULT_OCR_BATCH_SIZE, BatchedMangaPageOcr
from comic_text_detector.inference import TextDetector
from mokuro.cache import cache
from mokuro.manga_page_ocr import InvalidImage
from mokuro.utils import imread
import torch


HOST = "127.0.0.1"
# userscripts target port 8766
PORT = int(os.environ.get("PORT", "8766"))

# set FORCE_CPU=1 to disable GPU OCR
FORCE_CPU = os.environ.get("FORCE_CPU", "0") == "1"
OCR_BATCH_SIZE = DEFAULT_OCR_BATCH_SIZE
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BABERU_MODEL_DIR = Path(os.environ.get("BABERU_MODEL_DIR", PROJECT_ROOT / ".models/baberu-ocr"))
BABERU_VISION_MODEL = os.environ.get("BABERU_VISION_MODEL", "vision_int4.onnx")
BABERU_PROVIDER = os.environ.get("BABERU_PROVIDER", "auto").lower()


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

# Models load only when selected. This keeps the Baberu path independent from
# manga-ocr's Hugging Face cache and lets its first-use installer start quickly.
_page_ocr: BatchedMangaPageOcr | None = None
_text_detector: TextDetector | None = None
_baberu_detector_force_cpu = False
_baberu_ocr: Any | None = None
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
    global _text_detector
    if _text_detector is None:
        device = detector_device()
        logging.info("Loading mokuro text detector for Baberu OCR (device=%s)...", device)
        _text_detector = TextDetector(
            model_path=cache.comic_text_detector,
            input_size=1024,
            device=device,
            act="leaky",
        )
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


def installed_runtime_package() -> str | None:
    for package in ("onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-migraphx", "onnxruntime"):
        try:
            metadata.version(package)
            return package
        except metadata.PackageNotFoundError:
            continue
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
            return "onnxruntime-migraphx", "MIGraphXExecutionProvider"
    except Exception:
        logging.debug("Could not inspect the GPU while selecting Baberu Runtime.", exc_info=True)
    return "onnxruntime==1.22.0", "CPUExecutionProvider"


def baberu_available() -> tuple[bool, str | None]:
    required = (
        BABERU_MODEL_DIR / "onnx" / BABERU_VISION_MODEL,
        BABERU_MODEL_DIR / "onnx" / "decoder_prefill_int8.onnx",
        BABERU_MODEL_DIR / "onnx" / "decoder_step_int8.onnx",
        BABERU_MODEL_DIR / "tokenizer" / "vocab.json",
    )
    if any(not path.is_file() for path in required):
        return False, "Baberu OCR has not been downloaded yet."
    if installed_runtime_package() is None:
        return False, "Baberu's ONNX Runtime has not been installed yet."
    return True, None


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
        # ORT packages are alternatives, not add-ons. Do this before importing
        # onnxruntime in this process so the newly installed provider is loaded.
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


def get_baberu_ocr() -> Any:
    global _baberu_ocr
    available, reason = baberu_available()
    if not available:
        raise OcrBackendUnavailable(reason)
    if _baberu_ocr is None:
        from baberu_ocr import BaberuOnnxOcr

        logging.info("Loading Baberu OCR from %s...", BABERU_MODEL_DIR)
        _baberu_ocr = BaberuOnnxOcr(BABERU_MODEL_DIR, BABERU_VISION_MODEL, BABERU_PROVIDER)
    return _baberu_ocr


def baberu_page_ocr(path: str) -> dict[str, Any]:
    """Reuse mokuro detection, then recognize each detected text block with Baberu."""
    image = imread(path)
    if image is None:
        raise InvalidImage()
    height, width, *_ = image.shape
    detected_blocks = detect_baberu_blocks(image)
    recognizer = get_baberu_ocr()
    blocks: list[dict[str, Any]] = []
    for block in detected_blocks:
        detected_lines = block.lines_array()
        if len(detected_lines) == 0:
            continue
        x1, y1, x2, y2 = (int(round(float(value))) for value in block.xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        # Baberu returns a continuous string for a whole multi-column block.
        # The detector already knows its true line regions, so recognize them
        # separately and preserve those boundaries for the browser overlay.
        lines: list[str] = [""] * len(detected_lines)
        if len(detected_lines) > 1:
            for line_index in range(len(detected_lines)):
                crop = block.get_transformed_region(image, line_index, 64)
                if block.vertical:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                if crop.size == 0:
                    continue
                if crop.ndim == 3 and crop.shape[2] == 3:
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                text = recognizer(Image.fromarray(crop)).strip()
                if text:
                    lines[line_index] = text
        else:
            # Preserve the previous whole-block path for single-line text.
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if crop.ndim == 3 and crop.shape[2] == 3:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            text = recognizer(Image.fromarray(crop)).strip()
            if text:
                lines[0] = text

        blocks.append({
            "box": [x1, y1, x2, y2],
            "vertical": bool(block.vertical),
            "font_size": block.font_size,
            "lines": lines,
            "lines_coords": [line.tolist() for line in detected_lines],
        })
    return {"img_width": width, "img_height": height, "blocks": blocks}


def ocr_image_bytes(raw: bytes, model: str) -> dict[str, Any]:
    # mokuro reads from a path
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        with open(path, "wb") as f:
            f.write(raw)
        if model == "manga-ocr":
            return get_page_ocr()(path)
        if model == "baberu-ocr":
            return baberu_page_ocr(path)
        raise ValueError(f"Unknown OCR model: {model}")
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
        "ocr_batch_size": OCR_BATCH_SIZE,
        "models": {
            "manga-ocr": {"available": True},
            "baberu-ocr": {
                "available": baberu_ok,
                "reason": baberu_reason,
                "install": baberu_install_status(),
                "runtime": installed_runtime_package(),
                "provider": BABERU_PROVIDER,
            },
        },
    })


@app.post("/ocr")
def ocr() -> Any:
    if "image" not in request.files:
        logging.warning("OCR request rejected: missing image field")
        return jsonify({"ok": False, "error": "Missing multipart file field: image"}), 400

    raw = request.files["image"].read()
    model = request.form.get("model", "manga-ocr")
    if model not in {"manga-ocr", "baberu-ocr"}:
        return jsonify({"ok": False, "error": f"Unknown OCR model: {model}"}), 400
    if model == "baberu-ocr":
        available, reason = baberu_available()
        if not available:
            return jsonify({"ok": False, "error": reason}), 503
    logging.info("OCR request received: %d bytes (model=%s)", len(raw), model)

    try:
        result = ocr_image_bytes(raw, model)
        width = int(result["img_width"])
        height = int(result["img_height"])
        logging.info("Image %dx%d, %d block(s) detected", width, height, len(result["blocks"]))

        lines: list[OcrLine] = []
        for blk in result["blocks"]:
            recognised_lines = [
                (index, text)
                for index, raw_text in enumerate(blk.get("lines", []))
                if raw_text is not None and (text := str(raw_text).strip())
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
                # In vertical writing, line-height controls the gap between
                # columns. Match the detector's measured block width, while
                # avoiding extreme values from imperfect detection boxes.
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
            # Keep the Firefox/Tampermonkey boundary diagnostic in the normal
            # server log. It is deliberately not written to disk.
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
    except Exception:
        logging.exception("OCR failed")
        return jsonify({"ok": False, "error": "Internal server error — check server logs"}), 500


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False, threaded=False)
