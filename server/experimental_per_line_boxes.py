"""Inactive experiment: emit one OCR overlay item for each horizontal CTD line.

This was tested with ``big text.png``. CTD exposes a four-point polygon for
each detected line in ``block["lines_coords"]``. The live server currently
uses one block box instead, because that gave more consistently pleasing
horizontal overlays. This file preserves the implementation for later work.

To retry it, import ``line_box_from_coords`` in ``ocr_server.py`` and replace
the normal block-item creation for non-vertical blocks with
``horizontal_line_items`` below.
"""

from __future__ import annotations

from typing import Any


def line_box_from_coords(
    coords: Any, fallback: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Convert CTD's four-point polygon to an axis-aligned pixel box."""
    try:
        points = [(float(point[0]), float(point[1])) for point in coords]
        if len(points) < 2:
            return fallback
        xs, ys = zip(*points)
        x1, y1 = int(round(min(xs))), int(round(min(ys)))
        x2, y2 = int(round(max(xs))), int(round(max(ys)))
        if x2 <= x1 or y2 <= y1:
            return fallback
        return x1, y1, x2, y2
    except (TypeError, ValueError, IndexError):
        return fallback


def horizontal_line_items(block: dict[str, Any]) -> list[dict[str, Any]]:
    """Return response-style items for every recognized horizontal CTD line.

    ``lines`` and ``lines_coords`` deliberately retain matching indexes. A
    blank recognized line is skipped without shifting later polygon indexes.
    """
    x1, y1, x2, y2 = (int(round(float(value))) for value in block["box"])
    fallback = (x1, y1, x2, y2)
    font_size = int(round(float(block.get("font_size", 0) or 0)))
    coords_by_line = block.get("lines_coords", [])
    items: list[dict[str, Any]] = []

    for index, raw_text in enumerate(block.get("lines", [])):
        text = str(raw_text or "").strip()
        if not text:
            continue
        coords = coords_by_line[index] if index < len(coords_by_line) else None
        line_x1, line_y1, line_x2, line_y2 = line_box_from_coords(coords, fallback)
        items.append({
            "text": text,
            "x": line_x1,
            "y": line_y1,
            "w": max(1, line_x2 - line_x1),
            "h": max(1, line_y2 - line_y1),
            "vertical": False,
            "font_size": font_size,
            "line_height": None,
        })
    return items
