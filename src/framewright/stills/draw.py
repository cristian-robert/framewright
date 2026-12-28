"""Drawing for still pictures: fitted text, screens in the device they belong to, shadows. Everything is drawn at its final size, nothing is scaled up."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import skia

from ..core.anim import EvalCtx
from ..core.color import RGBA, mix, parse_color, to_hex
from ..core.model import Device, Gradient, Shadow, Span, Stroke, TextSpec
from ..render import devices as dv
from ..render.skutil import Raster, paint
from ..render.text import Layout, draw_text, layout_text

SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
Kind = Literal["phone", "android", "tablet", "android_tablet", "laptop", "browser", "window", "tv", "none"]


def picture(a: np.ndarray) -> skia.Image:
    """A numpy picture (RGBA8, straight alpha) for the canvas."""
    return skia.Image.fromarray(np.ascontiguousarray(a), skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kUnpremul_AlphaType).makeRasterImage()


# --------------------------------------------------------------------------- text


@dataclass
class Style:
    font: str
    weight: int = 700
    align: Literal["left", "center"] = "left"
    line: float = 1.08
    spacing: float = -0.02
    case: Literal["none", "upper"] = "none"
    italic: bool = False


@dataclass
class Block:
    """Text that has found its size."""

    spec: TextSpec
    lay: Layout
    ctx: EvalCtx

    @property
    def h(self) -> float:
        return self.lay.h

    @property
    def w(self) -> float:
        return self.lay.w

    @property
    def size(self) -> float:
        return self.lay.size

    def draw(self, cv: skia.Canvas, x: float, y: float) -> None:
        """x: the left edge, or the middle of centred text."""
        cv.save()
        cv.translate(x - (self.lay.w / 2 if self.spec.align == "center" else 0), y)
        draw_text(cv, self.lay, self.spec, self.ctx)
        cv.restore()


def marked(text: str, upper: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """"Your *whole week* planned" -> the words without the stars, and where the marked ones are."""
    out, spots = "", []
    for i, part in enumerate(re.split(r"\*([^*\n]+)\*", text)):
        part = part.upper() if upper else part
        if i % 2:
            spots.append((len(out), len(out) + len(part)))
        out += part
    return out, spots


def block(
    text: str, style: Style, size: float, width: float, *, height: float | None = None, lines: int = 3, color: RGBA, mark: dict[str, Any] | None = None, strokes: list[Stroke] | None = None,
    shadows: list[Shadow] | None = None, gradient: Gradient | None = None,
) -> Block:  # fmt: skip
    """Text no larger than size that fits width, height and the number of lines. Words are never broken."""
    words, spots = marked(text.strip(), style.case == "upper")
    spec = TextSpec(
        text=words, font=style.font, weight=style.weight, italic=style.italic, size=size, color=to_hex(color), align=style.align, line_height=style.line, letter_spacing=style.spacing, max_width=width, max_height=height,
        max_lines=lines, fit=True, spans=[Span(start=a, end=b, **(mark or {})) for a, b in spots if mark], strokes=strokes or [], shadows=shadows or [], gradient=gradient,
    )  # fmt: skip
    ctx = EvalCtx(w=int(width), h=int(height or width))
    return Block(spec, layout_text(spec, ctx), ctx)


# --------------------------------------------------------------------------- screens and devices


@dataclass
class Screen:
    """One screenshot, ready to be drawn."""

    image: skia.Image
    w: int
    h: int
    kind: Kind
    device: Device | None = None
    shell: dv.Shell | None = None  # measures in px of the screenshot
    colours: tuple[RGBA, RGBA] = ((1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0))  # of an added bar above and below
    metal: RGBA = field(default_factory=lambda: parse_color(dv.METAL["black"]))
    notes: list[str] = field(default_factory=list)

    @property
    def outer(self) -> tuple[float, float]:
        """Size with the device around it, in px of the screenshot."""
        return self.shell.size(self.w, self.h) if self.shell else (float(self.w), float(self.h))

    @property
    def aspect(self) -> float:
        """Height for a width of 1."""
        w, h = self.outer
        return h / w


ANDROID_KEYS = [(1, 0.215, 0.062), (1, 0.315, 0.125)]


def _row(a: np.ndarray, y: int) -> RGBA:
    r, g, b = (float(v) / 255 for v in np.median(a[max(0, min(len(a) - 1, y)), :, :3], 0))
    return (r, g, b, 1.0)


def _bar(a: np.ndarray, high: float) -> tuple[bool, bool]:
    """(does the picture bring its own status bar, is the middle of its upper edge free) judged by what is written there."""
    h, w = a.shape[:2]
    top = a[int(0.012 * w) : max(4, int(high * w)), :, :3].astype(np.int16)
    ground = np.median(top.reshape(-1, 3), 0)
    ink = np.abs(top - ground).max(2) > 48
    part = lambda x0, x1: float(ink[:, int(x0 * w) : int(x1 * w)].mean())  # noqa: E731
    middle = part(0.34, 0.66) < 0.002
    return middle and part(0.04, 0.34) > 0.006 and part(0.66, 0.97) > 0.006, middle


def screen(a: np.ndarray, kind: Kind, *, metal: str = "black", status: str = "auto", clock: str = "9:41", address: str = "", dark: bool = False, web: bool = False) -> Screen:
    """Put a screenshot into the device it was made on. status: "add" draws a status bar above it, "keep" leaves it as it is,
    "auto" adds one to phone pictures from a browser, which have none."""
    h, w = a.shape[:2]
    s = Screen(picture(a), w, h, kind)
    s.metal = parse_color(dv.METAL.get(metal, metal))
    if kind == "none":
        return s
    if kind == "tv":
        e = 0.012 * w
        s.shell = dv.Shell(e, e, e, e * 1.5, (0, 0, w, h), 0.004 * w, w)
        return s
    if kind in ("laptop", "browser", "window"):
        s.device = Device(type=kind, address=address, dark=dark, color=metal)
        s.shell = dv.shell(s.device, w, h)
        return s
    phone, tall = kind in ("phone", "android"), h > w
    cut: Literal["none", "island", "hole"] = "none"
    if phone and tall:
        own, free = _bar(a, 0.135 if kind == "phone" else 0.10)
        add = status == "add" or status == "auto" and web and not own
        cut = "island" if kind == "phone" else "hole"
        if h / w < 1.9 and not add:  # an older phone, or a picture that is not a whole screen
            cut = "none"
        elif not free and not add:
            cut = "none"
            s.notes.append("something stands where the camera of the phone would be, so none is drawn")
    else:
        add = False
    top = dv.BAR[cut] if add else 0.0
    s.device = Device(type="phone" if phone else "tablet", cutout=cut, top=top, status=clock if add else "", color=metal)
    if add:
        s.notes.append("a status bar was added above the page")
        s.colours = (_row(a, 1), _row(a, h - 2))
    s.shell = dv.shell(s.device, w, h)
    if kind == "android":
        s.shell = replace(s.shell, radius=0.105 * s.shell.unit)
    return s


def device(cv: skia.Canvas, s: Screen, x: float, y: float, width: float, *, angle: float = 0.0, shadow: tuple[float, float, float, RGBA] | None = None, edge: tuple[float, RGBA] | None = None) -> tuple[float, float]:
    """Draw a screen in its device; (x, y) is the upper left corner of the device and width its whole width. angle turns it about its middle.
    shadow: (dx, dy, blur, colour); edge: (width, colour) of an outline around the device. Returns the size of the device."""
    ow, oh = s.outer
    k = width / ow
    cv.save()
    cv.translate(x + width / 2, y + oh * k / 2)
    cv.rotate(angle)
    cv.scale(k, k)
    cv.translate(-ow / 2, -oh / 2)
    g = s.shell
    if g:
        cv.translate(g.left, g.top)
    x0, y0, x1, y1 = g.screen if g else (0.0, 0.0, float(s.w), float(s.h))
    body = _body(s)
    if shadow:
        dx, dy, blur, col = shadow
        cv.save()
        cv.translate(dx / k, dy / k)
        cv.drawRRect(body, paint(col, blur=blur / k))
        cv.restore()
    if edge:
        cv.drawRRect(body, paint(edge[1], stroke=2 * edge[0] / k))
    hole = dv._rr(x0, y0, x1, y1, g.radius if g else 0.02 * min(s.w, s.h))
    cv.save()
    cv.clipRRect(hole, True)
    if s.device and (s.device.top or s.device.bottom):
        cv.drawRect(skia.Rect.MakeLTRB(x0, y0, x1, 1), paint(s.colours[0]))
        cv.drawRect(skia.Rect.MakeLTRB(x0, s.h - 1, x1, y1), paint(s.colours[1]))
    cv.drawImageRect(s.image, skia.Rect.MakeWH(s.w, s.h), SMOOTH)
    if s.device and s.device.status and g:
        ink = dv._ink(s.colours[0])
        layer = skia.Paint(ColorFilter=skia.ColorFilters.Blend(skia.Color4f(ink, ink, ink, 1).toColor(), skia.BlendMode.kSrcIn))
        cv.saveLayer(None, layer)
        dv._status(cv, s.device, g)
        cv.restore()
    cv.restore()
    if g:
        cv.saveLayer(None, None)
        if s.kind == "tv":
            cv.drawRRect(body, paint(parse_color("#101114")))
            dv._clear(cv, hole)
        elif s.kind == "laptop":
            dv._laptop(cv, g, s.metal)
        elif s.kind in ("browser", "window") and s.device:
            dv._window(cv, s.device, g)
        elif s.device:
            dv._handheld(cv, s.device, g, s.metal, ANDROID_KEYS if s.kind == "android" else None)
        cv.restore()
    cv.restore()
    return width, oh * k


def _body(s: Screen) -> skia.RRect:
    """The outline of the device."""
    g = s.shell
    if g is None:
        return dv._rr(0, 0, s.w, s.h, 0.02 * min(s.w, s.h))
    if s.kind == "laptop":  # the lid throws the shadow
        return dv._rr(-0.017 * g.unit, -0.030 * g.unit, s.w + 0.017 * g.unit, s.h + g.bottom, 0.024 * g.unit)
    e = g.left + g.screen[0]
    r = g.radius + e * (1.0 if s.kind in ("phone", "android") else 0.9)
    return dv._rr(-g.left, -g.top, s.w + g.right, s.h + g.bottom, r)


def fill(cv: skia.Canvas, w: float, h: float, colors: list[RGBA], angle: float = 90.0, stops: list[float] | None = None) -> None:
    """The whole canvas in one colour or a gradient."""
    from ..render.skutil import gradient_shader

    p = paint(colors[0])
    if len(colors) > 1:
        p.setShader(gradient_shader(Gradient(colors=[to_hex(c) for c in colors], angle=angle, stops=stops), skia.Rect.MakeWH(w, h)))
    cv.drawRect(skia.Rect.MakeWH(w, h), p)


def glow(cv: skia.Canvas, x: float, y: float, r: float, color: RGBA, strength: float = 1.0) -> None:
    """A soft light that fades out without an edge."""
    c = [skia.Color4f(*color[:3], strength * v).toColor() for v in (1.0, 0.72, 0.38, 0.13, 0.03, 0.0)]
    p = paint((1.0, 1.0, 1.0, 1.0))
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), r, c, [0, 0.2, 0.42, 0.65, 0.84, 1]))
    cv.drawCircle(x, y, r, p)


__all__ = ["Block", "Raster", "Screen", "Style", "block", "device", "fill", "glow", "marked", "mix", "paint", "picture", "screen"]
