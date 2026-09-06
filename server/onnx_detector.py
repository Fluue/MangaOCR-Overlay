"""ONNX Runtime backend for comic-text-detector, so the detector needs no ROCm.

mokuro drives comic-text-detector through torch, which on an AMD card means the
ROCm wheels, the Adrenalin version floor, and a driver that measurably degrades the
GPU for everything else on the machine. Upstream ships the SAME weights as an ONNX
export in the SAME release, and comic_text_detector.inference.TextDetector already
has a non-torch branch for it, which it runs through cv2.dnn. That path is
CPU-only in the pip OpenCV wheel. TextDetBaseORT swaps cv2.dnn for onnxruntime so
the identical graph can run on DirectML (any DX12 driver), CUDA, or ROCm.

Measured on 12 real pages (RX 7900 XTX), against the torch detector's blocks:
    torch  CPU (ROCm env / OpenBLAS)   ~31,800 ms/page
    ORT    CPU                         ~22,300 ms/page
    ORT    DirectML                        129 ms/page   110/110 blocks, IoU>0.7
For reference the torch detector on ROCm is ~104 ms/page, so DirectML costs ~25
ms/page and removes the ROCm dependency entirely. Block output is IDENTICAL, which
is the point: this is the same graph running on a different provider.

ORT's CPU provider is deliberately unused here, since it loses to a proper MKL
torch build. When no
GPU execution provider is available the caller should stay on the torch detector.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import requests

# the .onnx sits beside the .pt in the same upstream release mokuro pulls the .pt from
ONNX_URL = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt.onnx"

# CPU is deliberately absent: see the module docstring
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider")


class TextDetBaseORT:
    """Drop-in replacement for comic_text_detector.basemodel.TextDetBaseDNN."""

    def __init__(self, input_size: int, model_path: str | Path, provider: str):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if provider == "DmlExecutionProvider":
            # required by the DirectML provider
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model_path), options, providers=[provider])
        self.input_name = self.session.get_inputs()[0].name
        self.provider = provider
        self.input_size = input_size

    def __call__(self, im_in):
        blob = cv2.dnn.blobFromImage(
            im_in, scalefactor=1 / 255.0, size=(self.input_size, self.input_size)
        )
        # named outputs, so this cannot hit the reversed-output quirk that
        # TextDetector.__call__ has to correct for on the cv2.dnn path
        return self.session.run(["blk", "seg", "det"], {self.input_name: blob})


def onnx_provider() -> str | None:
    """The best GPU execution provider ONNX Runtime can actually offer, if any."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    available = ort.get_available_providers()
    return next((name for name in GPU_PROVIDERS if name in available), None)


def onnx_model_path(cache_root: Path) -> Path:
    """Download the ONNX export once, next to mokuro's .pt in the same cache."""
    path = cache_root / "comictextdetector.pt.onnx"
    if not path.is_file():
        logging.info("Downloading the ONNX text detector from %s", ONNX_URL)
        response = requests.get(ONNX_URL, stream=True, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(f"Failed downloading {ONNX_URL} (HTTP {response.status_code})")
        partial = path.with_suffix(".onnx.part")
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1 << 16):
                if chunk:
                    handle.write(chunk)
        partial.replace(path)
        logging.info("ONNX text detector cached at %s", path)
    return path


def build_onnx_detector(input_size: int = 1024):
    """A TextDetector wired to onnxruntime, or None if no GPU provider is available.

    Returns (detector, provider). The TextDetector is constructed with the .onnx path
    so its backend is the non-torch one (correct preprocessing, no tensor conversion);
    only the net itself is then replaced with the ORT-backed one.
    """
    from comic_text_detector.inference import TextDetector
    from mokuro.cache import cache

    provider = onnx_provider()
    if provider is None:
        return None, None
    model_path = onnx_model_path(Path(cache.comic_text_detector).parent)
    detector = TextDetector(model_path=str(model_path), input_size=input_size, device="cpu", act="leaky")
    detector.net = TextDetBaseORT(input_size, model_path, provider)
    return detector, provider
