"""Local ONNX recognizer for Baberu OCR."""
from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

import baberu_batching


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_PAST = [f"past_k{i}" for i in range(6)] + [f"past_v{i}" for i in range(6)]
_MAX_ASPECT = 12
# line crops per GPU call; a page is usually 15-40 lines
_BATCH = int(os.environ.get("BABERU_BATCH", "64"))
# where IO binding can keep the KV cache between decode steps
_DEVICES = {"DmlExecutionProvider": "dml", "CUDAExecutionProvider": "cuda"}


def _preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((224, 224), Image.BICUBIC)
    pixels = (np.asarray(image, np.float32) / 255.0 - _MEAN) / _STD
    return pixels.transpose(2, 0, 1)[None]


def _split(image: Image.Image) -> list[Image.Image]:
    # A newspaper column is around 28:1, and squashed into the 224x224 square
    # the model does not misread it, it hallucinates a fluent replacement
    # sentence. Cutting it into pieces the square can hold takes that page from
    # 0.641 CER to 0.051. Ordinary bubbles top out near 9:1 and are untouched.
    # Each cut moves to the emptiest spot near its even position, so it falls
    # between two characters instead of through one.
    long_side, short_side = max(image.size), min(image.size)
    count = -(-int(long_side / short_side) // _MAX_ASPECT)
    if count < 2:
        return [image]
    gray = np.asarray(image.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (ink > 0).mean() > 0.5:
        ink = 255 - ink
    vertical = image.height >= image.width
    profile = (ink > 0).sum(axis=1 if vertical else 0).astype(np.float32)
    profile = np.convolve(profile, np.ones(3) / 3, mode="same")
    step, window = long_side / count, int(0.6 * short_side)
    cuts = [0]
    for i in range(1, count):
        target = int(i * step)
        low, high = max(cuts[-1] + 1, target - window), min(long_side - 1, target + window)
        segment = profile[low:high + 1]
        emptiest = np.flatnonzero(segment == segment.min()) + low
        cuts.append(int(emptiest[np.argmin(abs(emptiest - target))]))
    cuts.append(long_side)
    if vertical:
        return [image.crop((0, top, image.width, bottom)) for top, bottom in zip(cuts, cuts[1:])]
    return [image.crop((left, 0, right, image.height)) for left, right in zip(cuts, cuts[1:])]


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

        def create_session(path: Path, providers: list[str], batch: int = 0) -> ort.InferenceSession:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if providers[0] == "DmlExecutionProvider":
                # required by the DirectML provider
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            if batch:
                options.add_free_dimension_override_by_name("batch", batch)
            return ort.InferenceSession(str(path), options, providers=providers)

        # Batched (the default when onnx/batched/ has been prepared, see baberu_batching.py): a page's line
        # crops go through the GPU together, one call per token for all of them, which amortises the per-op
        # dispatch that makes one-crop-at-a-time decoding slower on a GPU than on the CPU.
        batched_dir = baberu_batching.batched_dir(onnx_dir)
        self.batched = (os.environ.get("BABERU_BATCHED", "1") != "0"
                        and baberu_batching.is_prepared(onnx_dir, vision_name))
        if self.batched:
            self.step_providers = self.providers
            if os.environ.get("BABERU_STEP_PROVIDER", "gpu").lower() == "cpu":
                self.step_providers = ["CPUExecutionProvider"]
            self.vision = create_session(batched_dir / vision_name, self.providers)
            self.prefill = create_session(batched_dir / "decoder_prefill.onnx", self.providers)
            # On DirectML the step runs at one fixed batch, a page's lines padded up to it. With the batch left
            # free, a session that has run one batch size is several times slower at the next (36 ms a step
            # at 16 lines after running 1), while a pinned batch runs 16 or 64 lines in 6-8 ms, less than
            # one line took unpinned: padding rows is nearly free, re-planning for a new shape is not.
            self.step_batch = _BATCH if self.step_providers[0] == "DmlExecutionProvider" else 0
            self.step = create_session(batched_dir / "decoder_step.onnx", self.step_providers, self.step_batch)
        else:
            self.step_batch = 0
            # ONE CROP AT A TIME, THE DECODE STEP STAYS ON THE CPU EVEN WHEN THE REST IS ON THE GPU.
            # One token of this 6-layer decoder is too little arithmetic to cover the
            # per-op dispatch an accelerator charges for it: 8.06 ms/token on DirectML
            # against 2.84 on the CPU provider, measured over 309 real line crops
            # (RX 7900 XTX). It is dispatch, not the KV cache crossing the bus, since
            # pinning the cache on the device with IOBinding changes nothing (8.12).
            # BABERU_STEP_PROVIDER=gpu runs it on the accelerator anyway.
            self.step_providers = self.providers
            if os.environ.get("BABERU_STEP_PROVIDER", "cpu").lower() == "cpu":
                self.step_providers = ["CPUExecutionProvider"]
            self.vision = create_session(onnx_dir / vision_name, self.providers)
            self.prefill = create_session(onnx_dir / "decoder_prefill_int8.onnx", self.providers)
            self.step = create_session(onnx_dir / "decoder_step_int8.onnx", self.step_providers)
        self.device = _DEVICES.get(self.step_providers[0])
        self.vocab = _Vocab(vocab_path)

    def __call__(self, image: Image.Image, max_new_tokens: int = 128) -> str:
        if self.batched:
            return self.read_lines([image], max_new_tokens)[0]
        return "".join(self._read(part, max_new_tokens) for part in _split(image))

    def read_lines(self, images: list[Image.Image], max_new_tokens: int = 128) -> list[str]:
        """Read many line crops; with the batched graphs, _BATCH of them per GPU call."""
        if not self.batched:
            return [self(image, max_new_tokens) for image in images]
        parts, owners = [], []
        for index, image in enumerate(images):
            for part in _split(image.convert("RGB")):
                parts.append(part)
                owners.append(index)
        # similar shapes finish decoding at about the same step, so a batch wastes fewer steps
        order = sorted(range(len(parts)), key=lambda k: parts[k].width / max(1, parts[k].height))
        texts = [""] * len(parts)
        for start in range(0, len(order), _BATCH):
            chunk = order[start:start + _BATCH]
            for k, text in zip(chunk, self._read_batch([parts[k] for k in chunk], max_new_tokens)):
                texts[k] = text
        out = [""] * len(images)
        for k, text in enumerate(texts):
            out[owners[k]] += text
        return out

    def _read_batch(self, images: list[Image.Image], max_new_tokens: int) -> list[str]:
        vocab = self.vocab
        count = len(images)
        pixels = np.concatenate([_preprocess(image) for image in images])
        vision_embeds = self.vision.run(["vision_embeds"], {"pixel_values": pixels})[0]
        output = self.prefill.run(
            None, {"vision_embeds": vision_embeds, "input_ids": np.full((count, 1), vocab.bos, np.int64)})
        logits, present = output[0][:, -1], output[1:]
        padding = self.step_batch - count if self.step_batch else 0
        if padding:
            present = [np.concatenate([tensor, np.zeros((padding, *tensor.shape[1:]), tensor.dtype)])
                       for tensor in present]
        if self.device:
            present = [ort.OrtValue.ortvalue_from_numpy(tensor, self.device, 0) for tensor in present]
        position = vision_embeds.shape[1] + 1
        pad_ids = np.full(padding, vocab.eos, np.int64)

        rows = np.arange(count)
        seen = np.zeros(logits.shape, bool)
        seen[:, vocab.bos] = True
        content = np.zeros(logits.shape[1], bool)
        content[list(vocab.content_ids)] = True
        last = np.full(count, -1, np.int64)
        run = np.zeros(count, np.int64)
        done = np.zeros(count, bool)
        tokens: list[np.ndarray] = []

        for _ in range(max_new_tokens):
            # the same greedy settings as _read, for every row at once
            logits = np.where(seen, np.where(logits < 0, logits * 1.2, logits / 1.2), logits)
            capped = (last >= 0) & content[np.maximum(last, 0)] & (run >= 12)
            logits[rows[capped], last[capped]] = -np.inf
            next_tokens = logits.argmax(1)
            next_tokens[done] = vocab.eos
            tokens.append(next_tokens)
            done |= next_tokens == vocab.eos
            if done.all() or len(tokens) >= max_new_tokens:
                break
            live = ~done
            seen[rows[live], next_tokens[live]] = True
            run = np.where(next_tokens == last, run + 1, 1)
            last = next_tokens

            ids = np.concatenate([next_tokens, pad_ids])[:, None].astype(np.int64)
            positions = np.full((count + padding, 1), position, np.int64)
            if self.device:
                binding = self.step.io_binding()
                binding.bind_cpu_input("input_ids", ids)
                binding.bind_cpu_input("position_ids", positions)
                for name, tensor in zip(_PAST, present):
                    binding.bind_ortvalue_input(name, tensor)
                binding.bind_output("logits", "cpu")
                for name in _PAST:
                    binding.bind_output(name.replace("past_", "present_"), self.device, 0)
                self.step.run_with_iobinding(binding)
                result = binding.get_outputs()
                logits, present = result[0].numpy()[:count, -1], result[1:]
            else:
                result = self.step.run(
                    None, {"input_ids": ids, "position_ids": positions, **dict(zip(_PAST, present))})
                logits, present = result[0][:count, -1], result[1:]
            position += 1

        texts = []
        for row in np.stack(tokens, 1):
            end = np.flatnonzero(row == vocab.eos)
            texts.append(vocab.decode(row[: end[0] if end.size else len(row)].tolist()))
        return texts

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
