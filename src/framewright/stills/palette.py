"""Colours for drawn pictures: shades of a brand colour that keep their hue, and writing that stays readable on them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.color import RGBA, parse_color, to_hex
from ..core.errors import UserError

WHITE: RGBA = (1.0, 1.0, 1.0, 1.0)
INK: RGBA = (0.07, 0.07, 0.09, 1.0)


def _lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _gam(v: float) -> float:
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def oklch(c: RGBA) -> tuple[float, float, float]:
    """Lightness 0..1, strength, hue in radians, as the eye judges them."""
    r, g, b = (_lin(max(0.0, min(1.0, v))) for v in c[:3])
    x = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    y = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    z = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    a, q = 1.9779984951 * x - 2.4285922050 * y + 0.4505937099 * z, 0.0259040371 * x + 0.7827717662 * y - 0.8086757660 * z
    return 0.2104542553 * x + 0.7936177850 * y - 0.0040720468 * z, math.hypot(a, q), math.atan2(q, a)


def lch(light: float, strength: float, hue: float) -> RGBA:
    """The colour, with less strength where a screen cannot show it."""
    while True:
        a, q = strength * math.cos(hue), strength * math.sin(hue)
        x, y, z = (v**3 for v in (light + 0.3963377774 * a + 0.2158037573 * q, light - 0.1055613458 * a - 0.0638541728 * q, light - 0.0894841775 * a - 1.2914855480 * q))
        rgb = (4.0767416621 * x - 3.3077115913 * y + 0.2309699292 * z, -1.2684380046 * x + 2.6097574011 * y - 0.3413193965 * z, -0.0041960863 * x - 0.7034186147 * y + 1.7076147010 * z)
        if strength < 0.004 or all(-0.0005 <= v <= 1.0005 for v in rgb):
            r, g, b = (_gam(max(0.0, min(1.0, v))) for v in rgb)
            return (r, g, b, 1.0)
        strength *= 0.94


def shade(c: RGBA, light: float, strength: float | None = None) -> RGBA:
    """The same hue at another lightness. strength: at most this much colour."""
    _, s, h = oklch(c)
    return lch(light, s if strength is None else min(s, strength), h)


def luminance(c: RGBA) -> float:
    return 0.2126 * _lin(c[0]) + 0.7152 * _lin(c[1]) + 0.0722 * _lin(c[2])


def contrast(a: RGBA, b: RGBA) -> float:
    """1 to 21, as in the accessibility guidelines; 4.5 is readable small, 3 is readable large."""
    x, y = sorted((luminance(a), luminance(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


def on(ground: RGBA, *wanted: RGBA, least: float = 4.5) -> RGBA:
    """The first of the wanted colours that is readable on this ground, else a shade of the first that is, else black or white."""
    for c in wanted:
        if contrast(c, ground) >= least:
            return c
    if wanted:
        dark = luminance(ground) > 0.25
        light = oklch(wanted[0])[0]
        for _ in range(30):
            light += -0.03 if dark else 0.03
            if not 0.12 < light < 0.98:
                break
            c = shade(wanted[0], light)
            if contrast(c, ground) >= least:
                return c
    return max((WHITE, INK), key=lambda c: contrast(c, ground))


@dataclass(frozen=True)
class Colors:
    accent: RGBA
    second: RGBA
    source: str  # where they come from, for the reply

    def names(self) -> list[str]:
        return [to_hex(self.accent), to_hex(self.second)]


def _strong(pics: Sequence[np.ndarray]) -> list[RGBA]:
    """The colour that stands out in the screenshots, strong and more than a speck, and a second one of another hue if there is one."""
    from ..photo.base import oklab

    total, weight = np.zeros((36, 3)), np.zeros(36)
    for a in pics:
        h, w = a.shape[:2]
        lab = oklab(a[:: max(1, h // 200), :: max(1, w // 120), :3].astype(np.float32) / 255).reshape(-1, 3)
        c = np.hypot(lab[:, 1], lab[:, 2])
        keep = (c > 0.08) & (lab[:, 0] > 0.3) & (lab[:, 0] < 0.88)
        if keep.mean() < 0.002:
            continue
        q, much = lab[keep], c[keep] ** 1.5
        k = ((np.arctan2(q[:, 2], q[:, 1]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        weight += np.bincount(k, much, 36)
        for i in range(3):
            total[:, i] += np.bincount(k, q[:, i] * much, 36)
    out: list[RGBA] = []
    most = weight.max()
    while len(out) < 2 and weight.max() > max(1e-6, 0.06 * most):
        j = int(np.argmax(weight))
        m = total[j] / weight[j]
        out.append(lch(float(m[0]), float(np.hypot(m[1], m[2])), float(np.arctan2(m[2], m[1]))))
        away = np.abs((np.arange(36) - j + 18) % 36 - 18)
        weight[away < 5] = 0  # the next one lies at least 50 degrees further
    return out


def choose(brand: Any, given: Any, pics: Sequence[np.ndarray], fallback: str = "#3D5AFE") -> Colors:
    """Given colours first, then the brand kit, then what stands out in the screenshots."""
    def two(v: Any) -> list[str]:
        if isinstance(v, str):
            return [v]
        if isinstance(v, dict):
            first = next((v[q] for q in ("accent", "primary", "main") if v.get(q)), None) or next(iter(v.values()), None)
            return [q for q in (first, v.get("secondary") or v.get("accent2") or v.get("second")) if q]
        if isinstance(v, (list, tuple)):
            return [q for q in v if q]
        raise UserError(f"colors: expected a list like [\"#8F1446\", \"#FFD45C\"], got {v!r}")

    names, source = (two(given), "given") if given else (two(brand), "brand kit") if brand else ([], "")
    if names:
        a = parse_color(names[0])
        b = parse_color(names[1]) if len(names) > 1 else None
    else:
        found = _strong(pics)
        a, source = (found[0], "the strongest colours of the screenshots") if found else (parse_color(fallback), "a default blue: no brand colours, and the screenshots are grey")
        b = found[1] if len(found) > 1 else None
    if b is None:  # a neighbour that gets along: a warm one for cool colours and the other way round
        light, s, h = oklch(a)
        b = lch(0.80 if light < 0.7 else 0.55, max(0.11, min(0.16, s)), h + (math.radians(150) if s > 0.03 else 0))
    return Colors((*a[:3], 1.0), (*b[:3], 1.0), source)
