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

# models load only when selected
_page_ocr: BatchedMangaPageOcr | None = None
_text_detector: TextDetector | None = None
_baberu_detector_force_cpu = False
_detector_backend = "unloaded"
_baberu_ocr: Any | None = None
_baberu_ft_ocr: Any | None = None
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
        logging.info("Torch sees no GPU, but %s can run Baberu through DirectML.", adapter)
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


def baberu_page_ocr(path: str, get_recognizer: Any = get_baberu_ocr) -> dict[str, Any]:
    """Reuse mokuro detection, then recognize each detected text block with Baberu."""
    image = imread(path)
    if image is None:
        raise InvalidImage()
    height, width, *_ = image.shape
    detected_blocks = detect_baberu_blocks(image)
    recognizer = get_recognizer()
    blocks: list[dict[str, Any]] = []
    # every line crop on the page, read together below: (block index, line index, crop)
    crops: list[tuple[int, int, Image.Image]] = []
    for block in detected_blocks:
        detected_lines = block.lines_array()
        if len(detected_lines) == 0:
            continue
        x1, y1, x2, y2 = (int(round(float(value))) for value in block.xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue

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
            regions = [(0, image[y1:y2, x1:x2])]
        for line_index, crop in regions:
            if crop.size == 0:
                continue
            if crop.ndim == 3 and crop.shape[2] == 3:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append((len(blocks), line_index, Image.fromarray(crop)))

        blocks.append({
            "box": [x1, y1, x2, y2],
            "vertical": bool(block.vertical),
            "font_size": block.font_size,
            "lines": [""] * len(detected_lines),
            "lines_coords": [line.tolist() for line in detected_lines],
        })

    texts = recognizer.read_lines([crop for _, _, crop in crops])
    for (block_index, line_index, _), text in zip(crops, texts):
        blocks[block_index]["lines"][line_index] = text.strip()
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


def ocr_image_bytes(raw: bytes, model: str) -> dict[str, Any]:
    if model == "manga-ocr":
        runner = lambda path: get_page_ocr()(path)
    elif model == "baberu-ocr":
        runner = baberu_page_ocr
    elif model == "baberu-ft":
        runner = lambda path: baberu_page_ocr(path, get_baberu_ft_ocr)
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
    if model not in {"manga-ocr", "baberu-ocr", "baberu-ft"}:
        return jsonify({"ok": False, "error": f"Unknown OCR model: {model}"}), 400
    if model == "baberu-ft" and not baberu_ft_available():
        return jsonify({"ok": False, "error": f"No fine-tuned Baberu in {BABERU_FT_DIR}."}), 503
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
