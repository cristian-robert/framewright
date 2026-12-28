"""An invented app screen, so that designs can be shown before there is a screenshot."""

from __future__ import annotations

import numpy as np
import skia

from ..core.color import parse_color
from .draw import Raster, Style, block, paint


def app_screen(n: int = 0, w: int = 1206, h: int = 2622) -> np.ndarray:
    """A plain list, a chart or a card, with a status bar."""
    r = Raster(w, h)
    cv = r.canvas
    u = w / 402
    ink, soft, accent, card = (parse_color(c) for c in ("#15171C", "#8A909C", "#4F5BFF", "#FFFFFF"))
    cv.clear(skia.Color4f(0.955, 0.96, 0.975, 1))
    rr = lambda x, y, a, b, q, c: cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x * u, y * u, a * u, b * u), q * u, q * u), paint(c))  # noqa: E731
    word = lambda s, x, y, size, c=ink, weight=700: block(s, Style("Inter", weight, "left", 1.0, -0.02), size * u, 360 * u, lines=1, color=c).draw(cv, x * u, y * u)  # noqa: E731
    word("9:41", 44, 22, 16, weight=600)
    rr(334, 24, 26, 12, 4, ink)
    word(("Today", "Overview", "Library")[n % 3], 22, 72, 32, weight=800)
    if n % 3 == 0:
        rr(20, 126, 362, 170, 24, accent)
        word("Next up", 42, 146, 16, (1, 1, 1, 0.8), 500)
        word("Morning review", 42, 172, 27, card)
        rr(42, 232, 140, 42, 21, card)
        word("Start", 90, 243, 17, accent)
        rows = 6
        top = 318
    elif n % 3 == 1:
        rr(20, 126, 362, 270, 24, card)
        for i, v in enumerate((0.4, 0.62, 0.5, 0.78, 0.66, 0.94, 0.72)):
            rr(44 + i * 46, 370 - 200 * v, 28, 200 * v, 8, accent if i == 5 else parse_color("#C9CDFB"))
        rows, top = 4, 420
    else:
        for i in range(4):
            rr(20 + (i % 2) * 187, 126 + (i // 2) * 200, 175, 186, 22, parse_color(("#FFD9C2", "#CFE8DA", "#D9DBFF", "#FBE4A6")[i]))
        rows, top = 3, 540
    for i in range(rows):
        y = top + i * 74
        rr(20, y, 362, 64, 18, card)
        rr(34, y + 12, 40, 40, 12, parse_color(("#C9CDFB", "#CFE8DA", "#FFD9C2")[i % 3]))
        rr(88, y + 17, 150 - 18 * (i % 3), 11, 5, ink)
        rr(88, y + 37, 96 + 16 * (i % 2), 8, 4, soft)
    rr(0, 792, 402, 82, 0, card)
    for i in range(4):
        rr(46 + i * 92, 810, 26, 26, 9, accent if i == n % 4 else parse_color("#C5C9D2"))
    return r.done()


def preview(design: str) -> np.ndarray:
    """Three pictures of a set in this design, small."""
    from . import draw as dr
    from .designs import DESIGNS, Card, Sheet
    from .palette import Colors

    words = [("Every day, *sorted*", "Free for one person"), ("See what counts", ""), ("All in *one place*", "")]
    s = Sheet(660, 1434, [Card(t, q, dr.screen(app_screen(i), "phone")) for i, (t, q) in enumerate(words)], Colors(parse_color("#4F5BFF"), parse_color("#FFB23E"), ""), "Your app")
    pics = DESIGNS[design].draw(s)
    gap = np.zeros((1434, 2 if design == "flow" else 24, 4), np.uint8)
    out = np.hstack([pics[0], gap, pics[1], gap, pics[2]])
    out[..., 3] = 255
    return out
