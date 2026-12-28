"""Drawn devices around a picture: phone, tablet, laptop, browser, window. Own neutral artwork, drawn at the size it is shown.

Everything lies outside the picture's box, so the picture is never stretched, cut or covered, and zooms inside the box leave the device alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import skia

from ..core.anim import EvalCtx
from ..core.color import RGBA, mix, parse_color
from ..core.model import Device, TextSpec
from .gl import GPU, Target
from .skutil import Raster, paint

METAL = {"graphite": "#53555B", "black": "#26272B", "silver": "#C6C8CD", "white": "#E9EAEC", "gold": "#D8C3A2", "blue": "#465D7A"}
WHITE: RGBA = (1.0, 1.0, 1.0, 1.0)
BLACK: RGBA = (0.0, 0.0, 0.0, 1.0)
GLASS = parse_color("#08080A")  # the unlit edge of a screen
INK, PAPER = parse_color("#111216"), parse_color("#FFFFFF")

# The iPhone-like status bar, in screen widths: where its middle lies and how much room it takes above the page
BAR = {"island": 0.150, "hole": 0.105, "none": 0.105}
HOME = 0.075  # room for the home gesture below the page
CORNER = {"phone": 0.150, "tablet": 0.034}


@dataclass(frozen=True)
class Shell:
    """Measures in canvas px, from the top left corner of the picture (0, 0)."""

    left: float  # how far the device reaches beyond the picture on each side
    top: float
    right: float
    bottom: float
    screen: tuple[float, float, float, float]  # the lit area
    radius: float  # its corners
    unit: float

    def size(self, w: float, h: float) -> tuple[float, float]:
        return self.left + w + self.right, self.top + h + self.bottom


def shell(d: Device, w: float, h: float) -> Shell:
    """The device around a picture of w x h."""
    u = min(w, h)
    x, t, b = d.side * u, d.top * u, d.bottom * u
    scr = (-x, -t, w + x, h + b)
    sw, sh = w + 2 * x, h + t + b
    if d.type in ("phone", "tablet"):
        e = (0.036 if d.type == "phone" else 0.050) * min(sw, sh)
        return Shell(x + e, t + e, x + e, b + e, scr, CORNER[d.type] * min(sw, sh), min(sw, sh))
    if d.type == "laptop":
        e, foot = 0.017 * sw, 0.092 * sw
        return Shell(x + e + foot, t + 0.030 * sw, x + e + foot, b + 0.026 * sw + 0.034 * sw, scr, 0.008 * sw, sw)
    s = math.sqrt(sw * sh)
    line = 0.0016 * s
    if d.type == "browser":
        return Shell(x + line, t + min(0.092 * s, 0.25 * sh), x + line, b + line, scr, 0.024 * s, s)
    return Shell(x + line, t + line, x + line, b + line, scr, 0.034 * s, s)


def _rr(x0: float, y0: float, x1: float, y1: float, r: float) -> skia.RRect:
    return skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0, y0, x1, y1), r, r)


def _corners(x0: float, y0: float, x1: float, y1: float, top: float, bottom: float) -> skia.RRect:
    rr = skia.RRect()
    rr.setRectRadii(skia.Rect.MakeLTRB(x0, y0, x1, y1), [skia.Point(top, top), skia.Point(top, top), skia.Point(bottom, bottom), skia.Point(bottom, bottom)])
    return rr


def _sweep(cols: list[RGBA], a: tuple[float, float], b: tuple[float, float], stops: list[float] | None = None) -> skia.Paint:
    p = paint(WHITE)
    p.setShader(skia.GradientShader.MakeLinear([skia.Point(*a), skia.Point(*b)], [skia.Color(*(int(max(0.0, min(1.0, v)) * 255 + 0.5) for v in c)) for c in cols], stops))
    return p


def _clear(cv: skia.Canvas, rr: skia.RRect) -> None:
    p = paint(BLACK)
    p.setBlendMode(skia.BlendMode.kClear)
    cv.drawRRect(rr, p)


def _write(cv: skia.Canvas, text: str, size: float, x: float, y: float, col: RGBA, weight: int = 600, align: float = 0.5, room: float | None = None) -> float:
    """One line with the middle of its capitals at y. Returns its width; too long a line ends in an ellipsis."""
    from .text import layout_text

    def lay(s: str) -> Any:
        return layout_text(TextSpec(text=s, font="Inter", weight=weight, size=size, max_width=None, features=["tnum"]), EvalCtx())

    got = lay(text)
    if room is not None and got.w > room:
        n = len(text)
        while n > 1 and got.w > room:
            n -= 1
            got = lay(text[:n].rstrip() + "…")
    if not got.clusters:
        return 0.0
    x0 = x - align * got.w
    cv.save()
    cv.translate(x0, y - (got.clusters[0].y - 0.364 * size))
    for c in got.clusters:
        cv.drawPath(c.path(), paint(col))
    cv.restore()
    return float(got.w)


def _handheld(cv: skia.Canvas, d: Device, g: Shell, metal: RGBA, keys: list[tuple[int, float, float]] | None = None) -> None:
    """keys: (side -1 or 1, place along the body, length); default as on an iPhone or iPad."""
    x0, y0, x1, y1 = g.screen
    phone = d.type == "phone"
    e = g.left + x0
    X0, Y0, X1, Y1 = x0 - e, y0 - e, x1 + e, y1 + e
    R = g.radius + e * (1.0 if phone else 0.9)
    u, wide = g.unit, (x1 - x0) > (y1 - y0)
    dark, light = mix(metal, BLACK, 0.42), mix(metal, WHITE, 0.34)
    knob = _sweep([dark, light, dark], (X0, Y0), (X1, Y1))
    out, deep = 0.0065 * u, 0.02 * u
    side = keys or ([(-1, 0.205, 0.045), (-1, 0.285, 0.085), (-1, 0.395, 0.085), (1, 0.30, 0.135)] if phone else [(1, 0.10, 0.07)])
    long0, long = (X0, X1 - X0) if wide else (Y0, Y1 - Y0)
    body = (X1 - X0) if not wide else (Y1 - Y0)
    for way, at, size in side:  # keys, half hidden behind the body
        a, b = long0 + at * long * (1 if phone else 0.8), long0 + (at * long + size * body * 1.6)
        lo, hi = (X0 - out, X0 + deep) if way < 0 else (X1 - deep, X1 + out)
        if wide:
            lo, hi = (Y1 - deep, Y1 + out) if way < 0 else (Y0 - out, Y0 + deep)
            cv.drawRRect(_rr(a, lo, b, hi, out), knob)
        else:
            cv.drawRRect(_rr(lo, a, hi, b, out), knob)
    cv.drawRRect(_rr(X0, Y0, X1, Y1, R), _sweep([light, metal, dark, metal, light], (X0, Y0), (X1, Y1), [0, 0.22, 0.5, 0.78, 1]))
    hair = 0.0022 * u
    cv.drawRRect(_rr(X0 + hair / 2, Y0 + hair / 2, X1 - hair / 2, Y1 - hair / 2, R - hair / 2), paint(mix(metal, BLACK, 0.55), 0.9, stroke=hair))
    rim = 0.30 * e
    cv.drawRRect(_rr(X0 + rim, Y0 + rim, X1 - rim, Y1 - rim, R - rim), paint(GLASS))
    cv.drawRRect(_rr(X0 + rim, Y0 + rim, X1 - rim, Y1 - rim, R - rim), paint(mix(metal, BLACK, 0.7), 1.0, stroke=hair))
    _clear(cv, _rr(x0, y0, x1, y1, g.radius))
    if d.cutout != "none" and not wide:
        cx = (x0 + x1) / 2
        if d.cutout == "island":
            w, h, cy = 0.306 * u, 0.089 * u, y0 + 0.081 * u
            cv.drawRRect(_rr(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, h / 2), paint(BLACK))
            lens = cx + w / 2 - h / 2
        else:
            h, cy, lens = 0.056 * u, y0 + 0.056 * u, cx
            cv.drawCircle(cx, cy, h / 2, paint(BLACK))
        cv.drawCircle(lens, cy, 0.27 * h, paint(parse_color("#12141D")))
        cv.drawCircle(lens, cy, 0.13 * h, paint(parse_color("#1C2338")))
    elif not phone:
        cv.drawCircle(*(((X0 + X1) / 2, y0 - e * 0.45) if not wide else ((X0 + X1) / 2, y0 - e * 0.45)), 0.0055 * u, paint(parse_color("#1B2030")))


def _laptop(cv: skia.Canvas, g: Shell, metal: RGBA) -> None:
    x0, y0, x1, y1 = g.screen
    w = g.unit
    e, foot = 0.017 * w, 0.092 * w
    X0, X1, Y0, lid = x0 - e, x1 + e, y0 - 0.030 * w, y1 + 0.026 * w
    dark, light = mix(metal, BLACK, 0.35), mix(metal, WHITE, 0.45)
    cv.drawRRect(_corners(X0, Y0, X1, lid, 0.024 * w, 0.004 * w), paint(mix(metal, BLACK, 0.25)))
    rim = 0.0028 * w
    cv.drawRRect(_corners(X0 + rim, Y0 + rim, X1 - rim, lid, 0.0215 * w, 0.003 * w), paint(GLASS))
    _clear(cv, _rr(x0, y0, x1, y1, g.radius))
    cv.drawCircle((x0 + x1) / 2, (Y0 + rim + y0) / 2, 0.0033 * w, paint(parse_color("#1B2030")))
    B0, B1, base = X0 - foot, X1 + foot, lid + 0.034 * w
    cv.drawRRect(_corners(B0, lid, B1, base, 0.005 * w, 0.026 * w), _sweep([light, metal, dark], (0, lid), (0, base), [0, 0.45, 1]))
    cv.drawRect(skia.Rect.MakeLTRB(B0 + 0.003 * w, lid, B1 - 0.003 * w, lid + 0.0016 * w), paint(WHITE, 0.55))
    cx = (x0 + x1) / 2
    cv.drawRRect(_corners(cx - 0.085 * w, lid, cx + 0.085 * w, lid + 0.0115 * w, 0, 0.010 * w), _sweep([dark, mix(metal, BLACK, 0.12)], (0, lid), (0, lid + 0.0115 * w)))


def _window(cv: skia.Canvas, d: Device, g: Shell) -> None:
    x0, y0, x1, y1 = g.screen
    s, bar = g.unit, g.top + y0 if d.type == "browser" else 0.0
    line = 0.0016 * s
    if d.type == "browser":
        ground, field, ink, soft = ("#2A2C32", "#17181C", "#E4E6EB", "#5B5E67") if d.dark else ("#ECEEF2", "#FFFFFF", "#33363E", "#C5C8D0")
        cv.drawRRect(_corners(x0, y0 - bar, x1, y0 + 0.5, g.radius, 0), paint(parse_color(ground)))
        cv.drawRect(skia.Rect.MakeLTRB(x0, y0 - max(line, 0.02 * bar), x1, y0), paint(BLACK, 0.35 if d.dark else 0.09))
        cy, r = y0 - bar / 2, 0.105 * bar
        for i in range(3):
            cv.drawCircle(x0 + 0.42 * bar + i * 0.34 * bar, cy, r, paint(parse_color(soft)))
        edge = 0.42 * bar + 0.68 * bar + 0.32 * bar
        w = x1 - x0
        if w > 9 * bar:  # back and forward
            for i, way in enumerate((-1, 1)):
                x = x0 + edge + 0.24 * bar + i * 0.46 * bar
                p = skia.Path()
                p.moveTo(x - way * 0.055 * bar, cy - 0.115 * bar)
                p.lineTo(x + way * 0.06 * bar, cy)
                p.lineTo(x - way * 0.055 * bar, cy + 0.115 * bar)
                cv.drawPath(p, paint(parse_color(ink), 0.75 if way < 0 else 0.35, stroke=0.036 * bar))
            edge += 0.95 * bar
        fw = min(0.62 * w, w - 2 * edge) if w > 9 * bar else w - edge - 0.35 * bar
        fx = (x0 + x1 - fw) / 2 if w > 9 * bar else x0 + edge
        if fw > bar:
            cv.drawRRect(_rr(fx, cy - 0.31 * bar, fx + fw, cy + 0.31 * bar, 0.17 * bar), paint(parse_color(field)))
            if d.address:
                size, lock = 0.33 * bar, 0.30 * bar
                room = fw - 0.6 * bar - lock
                from .text import layout_text

                tw = min(room, layout_text(TextSpec(text=d.address, font="Inter", weight=500, size=size, max_width=None, features=["tnum"]), EvalCtx()).w)
                a = fx + (fw - tw - lock) / 2
                col = parse_color(ink)
                bw, bh = 0.165 * bar, 0.135 * bar
                cv.drawRRect(_rr(a, cy - 0.02 * bar, a + bw, cy - 0.02 * bar + bh, 0.03 * bar), paint(col, 0.6))
                arc = skia.Path()
                arc.addArc(skia.Rect.MakeLTRB(a + bw * 0.2, cy - 0.125 * bar, a + bw * 0.8, cy + 0.045 * bar), 180, 180)
                cv.drawPath(arc, paint(col, 0.6, stroke=0.028 * bar, cap="butt"))
                _write(cv, d.address, size, a + lock, cy, col, 500, 0.0, room)
    # a line around the window keeps a white page apart from a white background
    cv.drawRRect(_rr(x0 - line / 2, y0 - bar - line / 2, x1 + line / 2, y1 + line / 2, g.radius + line / 2), paint(WHITE if d.dark else BLACK, 0.16, stroke=line))


def _status(cv: skia.Canvas, d: Device, g: Shell) -> None:
    """Time, signal, network and battery in the added screen above the page, and the home bar below it, as one mask."""
    x0, y0, x1, y1 = g.screen
    u = g.unit
    if d.status and d.top > 0.02:
        isle = d.cutout == "island"
        size = 0.0425 * u if d.type == "phone" and isle else 0.037 * u if d.type == "phone" else min(0.022 * u, 0.7 * d.top * u)
        cy = y0 + (0.081 * u if isle else 0.056 * u if d.type == "phone" else d.top * u / 2)
        inset = 0.158 * u if isle else 0.065 * u + size
        _write(cv, d.status, size, x0 + inset, cy, WHITE, 600, 0.5 if isle else 0.4)
        s = size
        bx = x1 - inset + (0.95 * s if isle else 0.55 * s)  # right edge of the battery
        bw, bh = 1.42 * s, 0.70 * s
        cv.drawRRect(_rr(bx - bw, cy - bh / 2, bx, cy + bh / 2, 0.22 * s), paint(WHITE, 0.45, stroke=0.06 * s))
        cv.drawRRect(_rr(bx - bw + 0.11 * s, cy - bh / 2 + 0.11 * s, bx - 0.11 * s, cy + bh / 2 - 0.11 * s, 0.13 * s), paint(WHITE))
        cv.drawRRect(_rr(bx + 0.08 * s, cy - 0.13 * s, bx + 0.16 * s, cy + 0.13 * s, 0.04 * s), paint(WHITE, 0.5))
        wx, wy = bx - bw - 0.72 * s, cy + 0.31 * s  # foot of the fan
        for k in range(3):
            r = (0.16 + 0.27 * k) * s
            p = skia.Path()
            p.addArc(skia.Rect.MakeLTRB(wx - r, wy - r, wx + r, wy + r), 225, 90)
            cv.drawPath(p, paint(WHITE, stroke=0.15 * s, cap="butt"))
        for k in range(4):
            h = (0.24 + 0.153 * k) * s
            a = wx - 1.95 * s + k * 0.29 * s
            cv.drawRRect(_rr(a, cy + 0.35 * s - h, a + 0.19 * s, cy + 0.35 * s, 0.05 * s), paint(WHITE))
    if d.home and d.bottom > 0.02:
        w, h, cy = (0.345 if d.type == "phone" else 0.26) * u, 0.0125 * u if d.type == "phone" else 0.007 * u, y1 - 0.0225 * u
        cv.drawRRect(_rr((x0 + x1 - w) / 2, cy - h / 2, (x0 + x1 + w) / 2, cy + h / 2, h / 2), paint(WHITE))


def artwork(d: Device, g: Shell, W: int, H: int, k: float, ox: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
    """The device with a hole for the screen, and the mask of what is written on the screen. (ox, oy): the picture's corner in the buffer, px."""
    metal = parse_color(METAL.get(d.color, d.color))
    out = []
    for part in ("body", "marks"):
        r = Raster(W, H)
        cv = r.canvas
        cv.translate(ox, oy)
        cv.scale(k, k)
        if part == "marks":
            _status(cv, d, g)
        elif d.type in ("phone", "tablet"):
            _handheld(cv, d, g, metal)
        elif d.type == "laptop":
            _laptop(cv, g, metal)
        else:
            _window(cv, d, g)
        out.append(r.done())
    return out[0], out[1][..., 3].copy()


PUT_ON = """uniform sampler2D art,marks;uniform vec4 screen,topc,botc;uniform vec2 ink;uniform float radius;
vec4 effect(vec2 uv){vec2 p=uv*res,a=screen.xy,b=screen.zw;float d=sdBox(p-(a+b)*.5,(b-a)*.5,radius);
  vec4 c=texture(tex,uv);bool up=p.y<(a.y+b.y)*.5;c+=pre(up?topc:botc)*(1.-c.a);
  float m=texture(marks,uv).r;c.rgb=mix(c.rgb,vec3(up?ink.x:ink.y)*c.a,m);
  c*=sat(.5-d+SPILL);vec4 f=texture(art,uv);return f+c*(1.-f.a);}"""


def _ink(c: RGBA) -> float:
    """Dark writing on a light bar, light writing on a dark one."""
    return 0.07 if 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 0.5 else 1.0


def put_on(gpu: GPU, tex: Target, d: Device, box: tuple[float, float, float, float], k: float, colours: tuple[RGBA, RGBA]) -> Target:
    """Draw the device around the picture in ``tex``. box: the visible picture in buffer px (x, y, w, h). k: buffer px per canvas px."""
    x, y, w, h = box
    g = shell(d, w / k, h / k)
    key = ("device", d.model_dump_json(exclude={"top_color", "bottom_color"}), tex.w, tex.h, *(round(v, 2) for v in (x, y, w, h)), round(k, 4))
    art, marks = gpu.uploads.get((*key, 0)), gpu.uploads.get((*key, 1))
    if art is None or marks is None:
        a, m = artwork(d, g, tex.w, tex.h, k, x, y)
        art, marks = gpu.upload(a, (*key, 0)), gpu.upload(m, (*key, 1))
    x0, y0, x1, y1 = (v * k for v in g.screen)
    if d.type == "browser":  # the bar covers the upper corners, only the lower ones are round
        y0 -= (g.top + g.screen[1]) * k
    spill = "1." if d.type in ("phone", "tablet", "laptop") else "0."  # under the edge of the body, so that nothing shines through between them
    out = gpu.draw(
        gpu.target(tex.w, tex.h), gpu.full_source(PUT_ON.replace("SPILL", spill)),
        {"screen": (x + x0, y + y0, x + x1, y + y1), "radius": g.radius * k, "topc": colours[0], "botc": colours[1], "ink": (_ink(colours[0]), _ink(colours[1]))},
        {"tex": tex, "art": art, "marks": marks},
    )  # fmt: skip
    gpu.release(tex)
    return out
