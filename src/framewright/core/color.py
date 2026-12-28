"""Colour parsing. Colours are RGBA float tuples in gamma-encoded sRGB/Rec.709."""

from __future__ import annotations

import colorsys
import re
from functools import lru_cache

from .errors import UserError

NAMED = {
    "black": "#000000", "white": "#FFFFFF", "red": "#FF3B30", "green": "#34C759", "blue": "#0A84FF",
    "yellow": "#FFD60A", "orange": "#FF9F0A", "purple": "#BF5AF2", "pink": "#FF375F", "cyan": "#64D2FF",
    "teal": "#30B0C7", "magenta": "#FF00FF", "lime": "#A8FF00", "gray": "#8E8E93", "grey": "#8E8E93",
    "gold": "#FFC83D", "silver": "#C7C7CC", "navy": "#0B1F3A", "brown": "#8B5E3C", "beige": "#F5EBDD",
    "transparent": "#00000000", "none": "#00000000",
}

RGBA = tuple[float, float, float, float]


@lru_cache(4096)
def _parse_str(s: str) -> RGBA:
    raw = s
    s = s.strip().lower()
    s = NAMED.get(s, s).lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            h += "ff"
        if len(h) == 8 and re.fullmatch(r"[0-9a-f]{8}", h):
            r, g, b, a = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4, 6))
            return (r, g, b, a)
    m = re.fullmatch(r"(rgba?|hsla?)\(([^)]+)\)", s)
    if m:
        parts = [p for p in re.split(r"[,\s/]+", m.group(2).strip()) if p]
        a = 1.0
        if len(parts) == 4:
            a = float(parts[3][:-1]) / 100 if parts[3].endswith("%") else float(parts[3])
        if m.group(1).startswith("rgb") and len(parts) >= 3:
            v = [float(p[:-1]) / 100 if p.endswith("%") else float(p) / 255 for p in parts[:3]]
            return (v[0], v[1], v[2], a)
        if len(parts) >= 3:
            hue = float(parts[0].replace("deg", "")) / 360
            sat, lig = (float(p.rstrip("%")) / 100 for p in parts[1:3])
            r, g, b = colorsys.hls_to_rgb(hue % 1, lig, sat)
            return (r, g, b, a)
    raise UserError(f"Not a colour: {raw!r}", "Use #RRGGBB, #RRGGBBAA, rgba(r,g,b,a), hsl(h,s%,l%) or a basic name.")


def parse_color(v: object) -> RGBA:
    if isinstance(v, str):
        return _parse_str(v)
    if isinstance(v, (list, tuple)) and len(v) in (3, 4) and all(isinstance(x, (int, float)) for x in v):
        vals = [float(x) for x in v]
        if max(vals[:3]) > 4:  # 0-255 input
            vals[:3] = [x / 255 for x in vals[:3]]
        if len(vals) == 3:
            vals.append(1.0)
        return (vals[0], vals[1], vals[2], vals[3])
    raise UserError(f"Not a colour: {v!r}")


def is_color(v: object) -> bool:
    if not isinstance(v, str):
        return False
    try:
        _parse_str(v)
        return True
    except UserError:
        return False


def to_hex(c: RGBA) -> str:
    def b(x: float) -> str:
        return f"{max(0, min(255, round(x * 255))):02X}"

    return "#" + b(c[0]) + b(c[1]) + b(c[2]) + ("" if c[3] >= 0.999 else b(c[3]))


def mix(a: RGBA, b: RGBA, t: float) -> RGBA:
    return tuple(x + (y - x) * t for x, y in zip(a, b))  # type: ignore[return-value]
