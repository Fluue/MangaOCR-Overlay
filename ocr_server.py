from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any

from flask import Flask, jsonify, request

from batched_ocr import DEFAULT_OCR_BATCH_SIZE, BatchedMangaPageOcr


HOST = "127.0.0.1"
# Default 8766 (what both userscripts target). Override with env PORT to run a
# second instance side by side, e.g. to test a new build against a running one.
PORT = int(os.environ.get("PORT", "8766"))

# Run manga-ocr on GPU if available. Set FORCE_CPU=1 to force CPU.
FORCE_CPU = os.environ.get("FORCE_CPU", "0") == "1"
# How many text-line crops to OCR per batched generate() call (see batched_ocr).
OCR_BATCH_SIZE = DEFAULT_OCR_BATCH_SIZE


@dataclass(frozen=True)
class OcrLine:
    text: str
    x: int
    y: int
    w: int
    h: int
    vertical: bool
    font_size: int


app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
)

# Models download on first start. batched_ocr.py keeps mokuro's detector and
# batches OCR crops. PyTorch exposes ROCm through its CUDA API.
logging.info("Loading mokuro models (first run downloads weights)...")
_page_ocr = BatchedMangaPageOcr(force_cpu=FORCE_CPU, ocr_batch_size=OCR_BATCH_SIZE)
logging.info(
    "BatchedMangaPageOcr ready (device=%s, force_cpu=%s, ocr_batch_size=%d).",
    _page_ocr.device, FORCE_CPU, OCR_BATCH_SIZE,
)


def ocr_image_bytes(raw: bytes) -> dict[str, Any]:
    """Write the upload to a temp file (mokuro reads from a path) and OCR it."""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        with open(path, "wb") as f:
            f.write(raw)
        return _page_ocr(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.get("/health")
def health() -> Any:
    return jsonify({
        "ok": True,
        "service": "jp-manga-ocr-server",
        "host": HOST,
        "port": PORT,
        "device": _page_ocr.device,          # "cpu" / "cuda..." (also AMD via ROCm)
        "ocr_batch_size": OCR_BATCH_SIZE,
    })


@app.post("/ocr")
def ocr() -> Any:
    if "image" not in request.files:
        logging.warning("OCR request rejected: missing image field")
        return jsonify({"ok": False, "error": "Missing multipart file field: image"}), 400

    raw = request.files["image"].read()
    logging.info("OCR request received: %d bytes", len(raw))

    try:
        result = ocr_image_bytes(raw)
        width = int(result["img_width"])
        height = int(result["img_height"])
        logging.info("Image %dx%d, %d block(s) detected", width, height, len(result["blocks"]))

        lines: list[OcrLine] = []
        for blk in result["blocks"]:
            # Preserve line breaks for the overlay.
            raw_lines = [ln for ln in (s.strip() for s in blk.get("lines", [])) if ln]
            text = "\n".join(raw_lines)
            if not text:
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in blk["box"])
            line = OcrLine(
                text=text,
                x=x1,
                y=y1,
                w=max(1, x2 - x1),
                h=max(1, y2 - y1),
                vertical=bool(blk.get("vertical", True)),
                font_size=int(round(float(blk.get("font_size", 0) or 0))),
            )
            logging.info("  block: %r  x=%d y=%d w=%d h=%d vert=%s fs=%d",
                         line.text, line.x, line.y, line.w, line.h, line.vertical, line.font_size)
            lines.append(line)

        logging.info("OCR complete: %d line(s)", len(lines))

        return jsonify({
            "ok": True,
            "source_width": width,
            "source_height": height,
            "ocr_width": width,
            "ocr_height": height,
            "items": [
                {
                    "text": line.text,
                    "confidence": 99.0,
                    "x": line.x,
                    "y": line.y,
                    "w": line.w,
                    "h": line.h,
                    "vertical": line.vertical,
                    "font_size": line.font_size,
                }
                for line in lines
            ],
        })

    except Exception:
        logging.exception("OCR failed")
        return jsonify({"ok": False, "error": "Internal server error — check server logs"}), 500


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False, threaded=False)
