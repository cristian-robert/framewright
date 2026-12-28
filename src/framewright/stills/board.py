"""Contact sheets: all pictures of a job on one, set by set, to judge them together."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .draw import Raster, Style, block
from .palette import INK

Row = tuple[str, list[np.ndarray], bool]


def board(rows: list[Row], path: Path | None = None, width: int = 2400, tall: int = 460, flat: int = 270) -> np.ndarray:
    """Blocks of pictures, laid out like words on a page. joined: the pictures of a panorama touch, as in the store."""
    from PIL import Image

    gap, pad, label = 16, 28, 30
    parts: list[tuple[str, np.ndarray]] = []
    for name, pics, joined in rows:
        high = tall if pics[0].shape[0] > pics[0].shape[1] else flat
        ims = [cv2.resize(p[..., :3], (max(1, round(p.shape[1] * high / p.shape[0])), high), interpolation=cv2.INTER_AREA) for p in pics]
        space = np.full((high, 2 if joined else gap, 3), 236, np.uint8)
        strip = np.hstack([q for i, im in enumerate(ims) for q in ((space, im) if i else (im,))])
        if strip.shape[1] > width - 2 * pad:
            k = (width - 2 * pad) / strip.shape[1]
            strip = cv2.resize(strip, (width - 2 * pad, max(1, round(high * k))), interpolation=cv2.INTER_AREA)
        parts.append((name, strip))
    x = y = pad
    line = 0
    spots = []
    for name, im in parts:
        if x > pad and x + im.shape[1] > width - pad:
            x, y, line = pad, y + line + label + 1.6 * pad, 0
        spots.append((x, round(y)))
        x += im.shape[1] + 2 * pad
        line = max(line, im.shape[0])
    used = max(s[0] + im.shape[1] for s, (_, im) in zip(spots, parts)) + pad
    r = Raster(min(width, used), round(y + line + label + pad))
    r.a[...] = (236, 236, 236, 255)
    for (x, y), (name, im) in zip(spots, parts):
        r.a[y + label : y + label + im.shape[0], x : x + im.shape[1], :3] = im
    for (x, y), (name, im) in zip(spots, parts):
        block(name, Style("Inter", 600, "left", 1.0, 0.0), 19, max(260, im.shape[1]), lines=1, color=INK).draw(r.canvas, x, y)
    out = r.done()[..., :3].copy()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(path, quality=88)
    return out


def fitted(path: str, side: int = 1560) -> bytes:
    """The sheet small enough to be looked at in one go."""
    import io

    from PIL import Image

    with Image.open(path) as im:
        im.thumbnail((side, side * 2), Image.Resampling.LANCZOS)
        b = io.BytesIO()
        im.convert("RGB").save(b, "JPEG", quality=86)
    return b.getvalue()
