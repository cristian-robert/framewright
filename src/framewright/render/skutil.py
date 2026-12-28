"""Skia helpers shared by text, shapes and masks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import skia

from ..core.color import RGBA, parse_color
from ..core.errors import UserError
from ..core.model import Gradient


def sk_color(c: RGBA, alpha: float = 1.0) -> skia.Color4f:
    return skia.Color4f(max(0.0, c[0]), max(0.0, c[1]), max(0.0, c[2]), max(0.0, min(1.0, c[3] * alpha)))


def paint(c: RGBA | None = None, alpha: float = 1.0, *, stroke: float = 0.0, join: str = "round", cap: str = "round", blur: float = 0.0) -> skia.Paint:
    p = skia.Paint()
    p.setAntiAlias(True)
    p.setDither(True)
    if c is not None:
        p.setColor4f(sk_color(c, alpha), None)
    if stroke > 0:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeJoin({"round": skia.Paint.kRound_Join, "miter": skia.Paint.kMiter_Join, "bevel": skia.Paint.kBevel_Join}[join])
        p.setStrokeCap({"round": skia.Paint.kRound_Cap, "butt": skia.Paint.kButt_Cap, "square": skia.Paint.kSquare_Cap}[cap])
    if blur > 0:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur / 2))
    return p


def gradient_shader(g: Gradient, r: skia.Rect, angle: float | None = None) -> Any:
    cols = [skia.Color(*(int(max(0, min(1, x)) * 255 + 0.5) for x in parse_color(c))) for c in g.colors]
    if len(cols) == 1:
        cols = cols * 2
    stops = g.stops if g.stops and len(g.stops) == len(cols) else None
    w, h = max(r.width(), 1e-3), max(r.height(), 1e-3)
    a = math.radians(angle if angle is not None else float(g.angle) if isinstance(g.angle, (int, float)) else 90.0)
    cx, cy = r.left() + w * g.center[0], r.top() + h * g.center[1]
    if g.type == "linear":
        dx, dy = math.cos(a), math.sin(a)
        half = (abs(dx) * w + abs(dy) * h) / 2
        mx, my = r.left() + w / 2, r.top() + h / 2
        return skia.GradientShader.MakeLinear([skia.Point(mx - dx * half, my - dy * half), skia.Point(mx + dx * half, my + dy * half)], cols, stops)
    if g.type == "radial":
        return skia.GradientShader.MakeRadial(skia.Point(cx, cy), g.radius * max(w, h), cols, stops)
    m = skia.Matrix()
    m.setRotate(math.degrees(a), cx, cy)
    return skia.GradientShader.MakeSweep(cx, cy, cols, stops, localMatrix=m)


class Raster:
    """A premultiplied RGBA8 surface over a numpy array."""

    def __init__(self, w: int, h: int):
        self.a = np.zeros((max(1, h), max(1, w), 4), np.uint8)
        self.surface = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(max(1, w), max(1, h), skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), self.a, max(1, w) * 4)
        self.canvas = self.surface.getCanvas()

    def done(self) -> np.ndarray:
        self.surface.flushAndSubmit() if hasattr(self.surface, "flushAndSubmit") else None
        return self.a


# --------------------------------------------------------------------------- SVG path data

import re  # noqa: E402

_TOK = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|(-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def parse_path(d: str) -> skia.Path:
    toks = [(m.group(1), m.group(2)) for m in _TOK.finditer(d)]
    b = skia.PathBuilder()
    i = 0
    x = y = sx = sy = 0.0
    lcx = lcy = 0.0
    prev = ""
    cmd = ""

    def nums(n: int) -> list[float]:
        nonlocal i
        out = []
        for _ in range(n):
            if i >= len(toks) or toks[i][1] is None:
                raise UserError(f"Bad SVG path near {cmd!r}: {d[:80]!r}")
            out.append(float(toks[i][1]))
            i += 1
        return out

    while i < len(toks):
        if toks[i][0]:
            cmd = toks[i][0]
            i += 1
        elif not cmd:
            raise UserError(f"SVG path must start with M: {d[:80]!r}")
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == "Z":
            b.close()
            x, y = sx, sy
        elif c == "M":
            nx, ny = nums(2)
            x, y = ox + nx, oy + ny
            sx, sy = x, y
            b.moveTo(x, y)
            cmd = "l" if rel else "L"
        elif c == "L":
            nx, ny = nums(2)
            x, y = ox + nx, oy + ny
            b.lineTo(x, y)
        elif c == "H":
            x = ox + nums(1)[0]
            b.lineTo(x, y)
        elif c == "V":
            y = oy + nums(1)[0]
            b.lineTo(x, y)
        elif c == "C":
            v = nums(6)
            b.cubicTo(ox + v[0], oy + v[1], ox + v[2], oy + v[3], ox + v[4], oy + v[5])
            lcx, lcy, x, y = ox + v[2], oy + v[3], ox + v[4], oy + v[5]
        elif c == "S":
            v = nums(4)
            c1x, c1y = (2 * x - lcx, 2 * y - lcy) if prev in "CS" and prev else (x, y)
            b.cubicTo(c1x, c1y, ox + v[0], oy + v[1], ox + v[2], oy + v[3])
            lcx, lcy, x, y = ox + v[0], oy + v[1], ox + v[2], oy + v[3]
        elif c == "Q":
            v = nums(4)
            b.quadTo(ox + v[0], oy + v[1], ox + v[2], oy + v[3])
            lcx, lcy, x, y = ox + v[0], oy + v[1], ox + v[2], oy + v[3]
        elif c == "T":
            v = nums(2)
            lcx, lcy = (2 * x - lcx, 2 * y - lcy) if prev in "QT" and prev else (x, y)
            x, y = ox + v[0], oy + v[1]
            b.quadTo(lcx, lcy, x, y)
        elif c == "A":
            v = nums(7)
            nx, ny = ox + v[5], oy + v[6]
            b.arcTo(
                skia.Point(v[0], v[1]), v[2], skia.PathBuilder.kLarge_ArcSize if v[3] else skia.PathBuilder.kSmall_ArcSize,
                skia.PathDirection.kCW if v[4] else skia.PathDirection.kCCW, skia.Point(nx, ny),
            )  # fmt: skip
            x, y = nx, ny
        prev = c
    return b.detach()
