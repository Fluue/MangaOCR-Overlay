"""Local ONNX recognizer for Baberu OCR."""
from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_PAST = [f"past_k{i}" for i in range(6)] + [f"past_v{i}" for i in range(6)]
_MAX_ASPECT = 12


def _preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((224, 224), Image.BICUBIC)
    pixels = (np.asarray(image, np.float32) / 255.0 - _MEAN) / _STD
    return pixels.transpose(2, 0, 1)[None]


def _split(image: Image.Image) -> list[Image.Image]:
    # A newspaper column is around 28:1, and squashed into the 224x224 square
    # the model does not misread it, it hallucinates a fluent replacement
    # sentence. Cutting it into pieces the square can hold takes that page from
    # 0.641 CER to 0.051. Ordinary bubbles top out near 9:1 and are untouched.
    long_side, short_side = max(image.size), min(image.size)
    count = -(-int(long_side / short_side) // _MAX_ASPECT)
    if count < 2:
        return [image]
    step = long_side / count
    bounds = [(int(i * step), int(min(long_side, (i + 1) * step))) for i in range(count)]
    if image.height >= image.width:
        return [image.crop((0, top, image.width, bottom)) for top, bottom in bounds]
    return [image.crop((left, 0, right, image.height)) for left, right in bounds]


class _Vocab:
    def __init__(self, vocab_path: Path):
        charset = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.id_to_character = {0: "", 1: "", 2: "", 3: ""}
        self.id_to_character.update({index + 4: char for index, char in enumerate(charset)})
        self.bos = 1
        self.eos = 2
        self.content_ids = {
            index + 4
            for index, char in enumerate(charset)
            if len(char) == 1 and char not in "ーｰ〜~" and unicodedata.category(char)[0] in "LN"
        }

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.id_to_character.get(token, "") for token in tokens if token >= 4)


class BaberuOnnxOcr:
    """Run Baberu's published vision, prefill, and decode-step ONNX graphs."""
    def __init__(
        self,
        model_dir: str | Path,
        vision_name: str = "vision_fp16.onnx",
        provider: str = "auto",
    ):
        root = Path(model_dir)
        onnx_dir = root / "onnx"
        vocab_path = root / "tokenizer" / "vocab.json"
        required = [
            onnx_dir / vision_name,
            onnx_dir / "decoder_prefill_int8.onnx",
            onnx_dir / "decoder_step_int8.onnx",
            vocab_path,
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Baberu OCR model files are missing: " + ", ".join(missing))

        available = ort.get_available_providers()
        preferred = {
            "auto": [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "MIGraphXExecutionProvider",
                "ROCMExecutionProvider",
                "CPUExecutionProvider",
            ],
            "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "migraphx": ["MIGraphXExecutionProvider", "CPUExecutionProvider"],
            "rocm": ["ROCMExecutionProvider", "CPUExecutionProvider"],
            "cpu": ["CPUExecutionProvider"],
        }
        if provider not in preferred:
            raise ValueError(f"Unknown Baberu execution provider: {provider}")
        self.providers = [name for name in preferred[provider] if name in available]
        if not self.providers:
            raise RuntimeError(f"No usable ONNX Runtime provider is installed (available: {available}).")
        if self.providers[0] == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
            # finds the CUDA DLLs without a full CUDA toolkit installed
            ort.preload_dlls()

        def create_session(path: Path, providers: list[str]) -> ort.InferenceSession:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if providers[0] == "DmlExecutionProvider":
                # required by the DirectML provider
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return ort.InferenceSession(str(path), options, providers=providers)

        # THE DECODE STEP STAYS ON THE CPU EVEN WHEN THE REST IS ON THE GPU.
        # One token of this 6-layer decoder is too little arithmetic to cover the
        # per-op dispatch an accelerator charges for it: 8.06 ms/token on DirectML
        # against 2.84 on the CPU provider, measured over 309 real line crops
        # (RX 7900 XTX). It is dispatch, not the KV cache crossing the bus, since
        # pinning the cache on the device with IOBinding changes nothing (8.12).
        # Only batching would amortise it, and all three graphs are batch-1.
        # BABERU_STEP_PROVIDER=gpu runs it on the accelerator anyway.
        self.step_providers = self.providers
        if os.environ.get("BABERU_STEP_PROVIDER", "cpu").lower() == "cpu":
            self.step_providers = ["CPUExecutionProvider"]

        self.vision = create_session(onnx_dir / vision_name, self.providers)
        self.prefill = create_session(onnx_dir / "decoder_prefill_int8.onnx", self.providers)
        self.step = create_session(onnx_dir / "decoder_step_int8.onnx", self.step_providers)
        self.vocab = _Vocab(vocab_path)

    def __call__(self, image: Image.Image, max_new_tokens: int = 128) -> str:
        return "".join(self._read(part, max_new_tokens) for part in _split(image))

    def _read(self, image: Image.Image, max_new_tokens: int) -> str:
        vocab = self.vocab
        vision_embeds = self.vision.run(
            ["vision_embeds"], {"pixel_values": _preprocess(image)}
        )[0]
        output = self.prefill.run(
            None,
            {"vision_embeds": vision_embeds, "input_ids": np.array([[vocab.bos]], np.int64)},
        )
        logits, present = output[0][0, -1].astype(np.float64), output[1:]
        sequence, tokens = [vocab.bos], []
        position = vision_embeds.shape[1] + 1

        for _ in range(max_new_tokens):
            # the model author's published greedy-decoding settings
            for token in set(sequence):
                score = logits[token]
                logits[token] = score * 1.2 if score < 0 else score / 1.2
            if tokens and tokens[-1] in vocab.content_ids:
                repeated = 0
                for token in reversed(tokens):
                    if token != tokens[-1]:
                        break
                    repeated += 1
                if repeated >= 12:
                    logits[tokens[-1]] = -np.inf

            next_token = int(np.argmax(logits))
            if next_token == vocab.eos:
                break
            tokens.append(next_token)
            sequence.append(next_token)
            if len(tokens) >= max_new_tokens:
                break

            output = self.step.run(
                None,
                {
                    "input_ids": np.array([[next_token]], np.int64),
                    "position_ids": np.array([[position]], np.int64),
                    **{name: tensor for name, tensor in zip(_PAST, present)},
                },
            )
            logits, present = output[0][0, -1].astype(np.float64), output[1:]
            position += 1

        return vocab.decode(tokens)
