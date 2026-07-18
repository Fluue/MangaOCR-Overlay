"""Batch mokuro line crops while preserving its detector and output format."""
from __future__ import annotations

import os

import cv2
import torch
from PIL import Image

from manga_ocr.ocr import post_process
from mokuro import __version__
from mokuro.manga_page_ocr import InvalidImage, MangaPageOcr
from mokuro.utils import imread


# Line crops per generate() call. Override with OCR_BATCH_SIZE.
DEFAULT_OCR_BATCH_SIZE = int(os.environ.get("OCR_BATCH_SIZE", "16"))


class BatchedMangaPageOcr(MangaPageOcr):
    def __init__(self, *args, ocr_batch_size: int = DEFAULT_OCR_BATCH_SIZE, **kwargs):
        super().__init__(*args, **kwargs)
        self.ocr_batch_size = max(1, int(ocr_batch_size))

    @property
    def device(self):
        """The torch device the OCR model lives on (cpu / cuda / privateuseone)."""
        if self.disable_ocr:
            return "cpu (detector/ocr disabled)"
        return str(self.mocr.model.device)

    def __call__(self, img_path):
        img = imread(img_path)
        if img is None:
            raise InvalidImage()
        H, W, *_ = img.shape
        result = {"version": __version__, "img_width": W, "img_height": H, "blocks": []}

        if self.disable_ocr:
            return result

        mask, mask_refined, blk_list = self.text_detector(
            img, refine_mode=1, keep_undetected_mask=True
        )

        # Build blocks and remember each crop's target line.
        crops: list[Image.Image] = []
        owners: list[tuple[int, int]] = []  # (block index, line index) per crop
        blocks: list[dict] = []

        for blk in blk_list:
            result_blk = {
                "box": list(blk.xyxy),
                "vertical": blk.vertical,
                "font_size": blk.font_size,
                "lines_coords": [],
                "lines": [],
            }
            max_ratio = self.max_ratio_vert if blk.vertical else self.max_ratio_hor
            blk_idx = len(blocks)

            for line_idx, line in enumerate(blk.lines_array()):
                line_crops, _cut_points = self.split_into_chunks(
                    img,
                    mask_refined,
                    blk,
                    line_idx,
                    textheight=self.text_height,
                    max_ratio=max_ratio,
                    anchor_window=self.anchor_window,
                )
                for line_crop in line_crops:
                    if blk.vertical:
                        line_crop = cv2.rotate(line_crop, cv2.ROTATE_90_CLOCKWISE)
                    crops.append(Image.fromarray(line_crop))
                    owners.append((blk_idx, line_idx))

                result_blk["lines_coords"].append(line.tolist())
                result_blk["lines"].append("")  # filled in phase 3

            blocks.append(result_blk)

        texts = self._ocr_batch(crops)

        # Reassemble chunks in their original line order.
        for (blk_idx, line_idx), text in zip(owners, texts):
            blocks[blk_idx]["lines"][line_idx] += text

        result["blocks"] = blocks
        return result

    @torch.no_grad()
    def _ocr_batch(self, images: list[Image.Image]) -> list[str]:
        """Run manga-ocr over a list of crops, micro-batched, results in original
        order. Crops are grouped by width before batching: a batched generate()
        runs until the LONGEST sequence in the batch emits EOS, so mixing a long
        line with short ones makes the short ones wait. Wider crop ~ more text ~
        longer output, so width-bucketing keeps each batch's lengths similar and
        cuts that padding waste. Bucketing is purely an ordering optimization —
        every crop is still decoded independently, so output is unchanged."""
        if not images:
            return []

        mocr = self.mocr
        model = mocr.model
        out: list[str | None] = [None] * len(images)

        # Similar-width crops usually decode to similar lengths.
        order = sorted(range(len(images)), key=lambda i: images[i].width, reverse=True)

        for start in range(0, len(order), self.ocr_batch_size):
            idxs = order[start : start + self.ocr_batch_size]
            rgb = [images[i].convert("L").convert("RGB") for i in idxs]
            pixel_values = mocr.processor(rgb, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(model.device)
            generated = model.generate(pixel_values, max_length=300)
            for i, seq in zip(idxs, generated):
                out[i] = post_process(mocr.tokenizer.decode(seq, skip_special_tokens=True))

        return out  # type: ignore[return-value]
