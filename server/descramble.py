"""
Descramble a mangafire.to page image.

MangaFire serves tile-scrambled page images. Each page entry from the reader API
looks like [url, ?, offset]; when offset > 0 the downloaded file is shuffled in a
200px grid and must be unshuffled. This reproduces the exact algorithm the
Tachiyomi/Mihon MangaFire extension (and the site itself) uses.

Usage:
    python server/descramble.py scrambled.jpg 5 clean.jpg
                          ^input        ^offset ^output (optional)

You get the offset from the userscript's on-page inspector panel (the "off=" value
next to each captured page URL), or from the reader API response.
If offset is 0 the image is not scrambled and is just re-saved.
"""

from __future__ import annotations

import sys
from PIL import Image

PIECE_SIZE = 200
MIN_SPLIT_COUNT = 5


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def descramble(img: Image.Image, offset: int) -> Image.Image:
    img = img.convert("RGB")
    width, height = img.size

    if offset <= 0:
        return img

    piece_w = min(PIECE_SIZE, ceil_div(width, MIN_SPLIT_COUNT))
    piece_h = min(PIECE_SIZE, ceil_div(height, MIN_SPLIT_COUNT))
    x_max = ceil_div(width, piece_w) - 1
    y_max = ceil_div(height, piece_h) - 1

    out = Image.new("RGB", (width, height))

    for y in range(y_max + 1):
        for x in range(x_max + 1):
            x_dst = piece_w * x
            y_dst = piece_h * y
            w = min(piece_w, width - x_dst)
            h = min(piece_h, height - y_dst)

            x_src = piece_w * (x if x == x_max else (x_max - x + offset) % x_max)
            y_src = piece_h * (y if y == y_max else (y_max - y + offset) % y_max)

            tile = img.crop((x_src, y_src, x_src + w, y_src + h))
            out.paste(tile, (x_dst, y_dst))

    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src = sys.argv[1]
    offset = int(sys.argv[2])
    dst = sys.argv[3] if len(sys.argv) > 3 else "descrambled.jpg"

    img = Image.open(src)
    result = descramble(img, offset)
    result.save(dst, quality=92)
    print(f"Wrote {dst}  ({result.width}x{result.height}, offset={offset})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
