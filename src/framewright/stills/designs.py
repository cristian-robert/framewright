"""Designs for pictures that show an app: a caption and the screen in its device, laid out anew for every shape.

One set is one language in one size. Texts of a set share their size and their height, so the devices of neighbouring pictures line up.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import skia

from ..core.color import RGBA, mix
from ..core.model import Gradient, Shadow, Stroke
from . import draw as dr
from .draw import Block, Raster, Screen, Style, paint
from .palette import INK, WHITE, Colors, contrast, lch, oklch, on, shade


@dataclass
class Card:
    """One picture of a set."""

    title: str
    line: str = ""
    screen: Screen | None = None
    scale: float = 1.0  # of the device
    clear: bool = False  # no device drawn around the screen


@dataclass
class Sheet:
    """One set: what it shows, how large it is and in which colours."""

    w: int
    h: int
    cards: list[Card]
    colors: Colors
    app: str = ""
    logo: skia.Image | None = None
    fonts: tuple[str, str] | None = None  # headline and text of the brand
    backdrop: skia.Image | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def wide(self) -> bool:
        return self.w >= 1.2 * self.h

    @property
    def u(self) -> float:
        """What sizes are measured in: the width of an upright picture, less for wide and square ones."""
        return min(float(self.w), 0.62 * self.h if not self.wide else 0.78 * self.h)


@dataclass(frozen=True)
class Design:
    id: str
    name: str
    desc: str
    tags: str
    draw: Callable[[Sheet], list[np.ndarray]]


DESIGNS: dict[str, Design] = {}


def design(id: str, name: str, desc: str, tags: str) -> Callable[[Callable[[Sheet], list[np.ndarray]]], Callable[[Sheet], list[np.ndarray]]]:
    def deco(fn: Callable[[Sheet], list[np.ndarray]]) -> Callable[[Sheet], list[np.ndarray]]:
        DESIGNS[id] = Design(id, name, desc, tags, fn)
        return fn

    return deco


# --------------------------------------------------------------------------- layout

SMALLEST = 0.056  # headline, times the unit: in a search result a store shows the picture about 120 points wide
SMALLEST_LINE = 0.032


@dataclass
class Type:
    """The type of a design: headline, second line, their sizes times the unit."""

    head: Style
    body: Style
    size: float = 0.094
    sub: float = 0.042
    lines: int = 3


@dataclass
class Text:
    title: Block | None
    line: Block | None
    gap: float

    @property
    def h(self) -> float:
        return (self.title.h if self.title else 0) + (self.gap + self.line.h if self.line else 0)

    def draw(self, cv: skia.Canvas, x: float, y: float) -> None:
        if self.title:
            self.title.draw(cv, x, y)
        if self.line:
            self.line.draw(cv, x, y + (self.title.h + self.gap if self.title else 0))


def _brand(s: Sheet, t: Type) -> Type:
    if s.fonts:
        return replace(t, head=replace(t.head, font=s.fonts[0]), body=replace(t.body, font=s.fonts[1]))
    return t


def texts(s: Sheet, t: Type, width: float, room: float, colors: Callable[[int], tuple[RGBA, RGBA, dict[str, Any]]], **more: Any) -> list[Text]:
    """All captions of the set in one size: that of the longest, unless one alone would drag the others down. room: height for headline and line."""
    t = _brand(s, t)
    u = s.u
    gap = 0.30 * t.sub * u + 0.012 * u
    subs = [c.line for c in s.cards if c.line]
    small = min((dr.block(q, t.body, t.sub * u, width, height=0.34 * room, lines=2, color=INK).size for q in subs), default=0.0)
    tall = max((dr.block(q, t.body, small, width, lines=2, color=INK).h + gap for q in subs), default=0.0)
    heads = [dr.block(c.title, t.head, t.size * u, width, height=max(1.0, room - tall), lines=t.lines, color=INK).size for c in s.cards if c.title]
    common = max(min(heads), 0.80 * max(heads)) if heads else 0.0
    out = []
    for i, c in enumerate(s.cards):
        ink, soft, mark = colors(i)
        a = dr.block(c.title, t.head, common, width, height=max(1.0, room - tall), lines=t.lines, color=ink, mark=mark, **more) if c.title else None
        b = dr.block(c.line, t.body, small, width, lines=2, color=soft) if c.line else None
        if a and a.size < SMALLEST * u * 0.995:
            s.notes.append(f"picture {i + 1}: the headline came down to {a.size:.0f} px, which is hard to read in a store; {len(c.title)} characters are too many here, about {max(8, int(len(c.title) * (a.size / (SMALLEST * u)) ** 1.6))} fit")
        if b and b.size < SMALLEST_LINE * u * 0.995:
            s.notes.append(f"picture {i + 1}: the second line is only {b.size:.0f} px high; shorten it")
        out.append(Text(a, b, gap))
    return out


def head_height(ts: list[Text]) -> float:
    return max((t.h for t in ts), default=0.0)


def sized(sc: Screen, most_w: float, most_h: float, scale: float = 1.0) -> tuple[float, float]:
    """Width and height of a device that fits this room."""
    w = min(most_w, most_h / sc.aspect) * scale
    return w, w * sc.aspect


def lowered(sc: Screen, room: float, bleed: float) -> float:
    """The height a device may have when a part of it may run out of the frame. A laptop without its base would be a monitor, so it stays whole."""
    return room * (0.94 if sc.kind in ("laptop", "tv") else 1 / (1 - bleed))


def tilt(sc: Screen, angle: float) -> float:
    return 0.0 if sc.kind in ("laptop", "tv") else angle


def larger(t: Type, align: str = "left") -> Type:
    """The type for wide pictures with the text at the side: few words in much room."""
    return replace(t, head=replace(t.head, align=align), body=replace(t.body, align=align), size=1.38 * t.size, sub=1.2 * t.sub, lines=4)


def settled(w: float, h: float, room: float, margin: float) -> tuple[float, float]:
    """A device either stands free with a margin or clearly runs out of the frame; a hair over the edge looks like a mistake."""
    if room - margin < h < 1.07 * room:
        k = (room - margin) / h
        return w * k, h * k
    return w, h


def beside(s: Sheet, sc: Screen | None) -> bool:
    """Wide pictures set the text beside the device, unless the device is as wide as they are."""
    if not s.wide or sc is None:
        return False
    return sc.aspect > 0.95 or s.w / s.h >= 1.85 and sc.kind not in ("phone", "android")


def side_box(s: Sheet, sc: Screen, share: float = 0.0) -> tuple[float, float, float, float, float]:
    """For wide pictures: x of the text, its width, and x, y, width of the device at the right."""
    m = 0.066 * s.w
    if sc.aspect > 0.95:  # an upright phone or tablet, running out at the lower edge
        w = min(share or 0.30 * s.w, 1.18 * s.h / sc.aspect) if sc.aspect > 1.6 else min(0.40 * s.w, 1.02 * s.h / sc.aspect)
        w = max(w, 0.62 * s.h / sc.aspect)
        x = s.w - w - 1.55 * m
        return m, x - 1.75 * m, x, 0.115 * s.h, w
    w = max(0.60 * s.w, 0.80 * s.h / sc.aspect)  # a window, running out at the right edge
    x = 0.455 * s.w
    return m, x - 1.75 * m, x, max(0.13 * s.h, (s.h - w * sc.aspect) / 2), w


def fits_own_pixels(s: Sheet, i: int, sc: Screen, width: float) -> None:
    shown = width * sc.w / sc.outer[0]
    if shown > 1.3 * sc.w:
        s.notes.append(f"picture {i + 1}: the screenshot is only {sc.w}x{sc.h} and is shown {shown / sc.w:.1f}x as large, so it looks soft; take it again at a higher scale")


def signature(s: Sheet, cv: skia.Canvas, x: float, y: float, size: float, color: RGBA, font: str, align: str = "left") -> float:
    """Logo and name of the app in one line; returns the height used."""
    if not s.app and s.logo is None:
        return 0.0
    name = dr.block(s.app, Style(font, 700, "left", 1.0, -0.01), size, 0.6 * s.w, lines=1, color=color) if s.app else None
    lw = 1.45 * size * s.logo.width() / s.logo.height() if s.logo else 0.0
    gap = 0.42 * size if s.logo and name else 0.0
    w = lw + gap + (name.w if name else 0)
    x0 = x - w / 2 if align == "center" else x
    high = max(1.45 * size if s.logo else 0, name.h if name else 0)
    if s.logo:
        cv.drawImageRect(s.logo, skia.Rect.MakeXYWH(x0, y + (high - 1.45 * size) / 2, lw, 1.45 * size), dr.SMOOTH)
    if name:
        name.draw(cv, x0 + lw + gap, y + (high - name.h) / 2)
    return high


def new(s: Sheet) -> Raster:
    return Raster(s.w, s.h)


def _backdrop(s: Sheet, cv: skia.Canvas, i: int, n: int, veil: RGBA, strength: float) -> bool:
    """A picture of the owner behind everything, running on across the set, with a veil so that the text stays readable."""
    if s.backdrop is None:
        return False
    bw, bh = s.backdrop.width(), s.backdrop.height()
    total = s.w * n if bw / bh > 1.6 * s.w / s.h else s.w
    k = max(total / bw, s.h / bh)
    x = (total - bw * k) / 2 - (i * s.w if total > s.w else 0)
    cv.drawImageRect(s.backdrop, skia.Rect.MakeXYWH(x, (s.h - bh * k) / 2, bw * k, bh * k), dr.SMOOTH)
    p = paint(WHITE)
    a, b = (skia.Color4f(*veil[:3], v).toColor() for v in (strength, 0.12))
    p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(s.w if s.wide else 0, 0 if s.wide else s.h)], [a, a, b], [0, 0.26, 0.62]))
    cv.drawRect(skia.Rect.MakeWH(s.w, s.h), p)
    return True


# --------------------------------------------------------------------------- clean


@design("clean", "Clean", "Calm tint of the brand colour, dark headline in the middle, upright device with a soft shadow", "minimal light simple calm business productivity finance health default")
def clean(s: Sheet) -> list[np.ndarray]:
    a = s.colors.accent
    top, low = shade(a, 0.975, 0.018), shade(a, 0.90, 0.055)
    ink = shade(a, 0.24, 0.07)
    mark = {"color": dr.to_hex(on(low, a, least=3.6))}
    soft = on(low, shade(a, 0.46, 0.06), least=5)
    t = Type(Style("Plus Jakarta Sans", 800, "center", 1.10, -0.028), Style("Plus Jakarta Sans", 600, "center", 1.25, -0.005))
    return _stacked(s, t, lambda i: (ink, soft, mark), lambda cv, i: _backdrop(s, cv, i, len(s.cards), WHITE, 0.90) or dr.fill(cv, s.w, s.h, [top, low]), shade(a, 0.30, 0.09))


def _stacked(s: Sheet, t: Type, colors: Callable[[int], tuple[RGBA, RGBA, dict[str, Any]]], ground: Callable[[skia.Canvas, int], Any], shadow: RGBA, bleed: float = 0.10, share: float = 0.80, dark: bool = False) -> list[np.ndarray]:
    """Headline above, device below; beside each other where the picture is wide."""
    u, first = s.u, next((c.screen for c in s.cards if c.screen), None)
    side = beside(s, first)
    if side and first:
        tx, tw, dx, dy, dw = side_box(s, first)
        t = larger(t)
        ts = texts(s, t, tw, 0.60 * s.h, colors)
    else:
        ts = texts(s, t, s.w * (0.84 if not s.wide else 0.80), (0.205 if s.h > 1.9 * s.w else 0.19 if s.h > s.w else 0.22) * s.h, colors)
        tx = tw = dx = dy = dw = 0.0
    out = []
    for i, (c, q) in enumerate(zip(s.cards, ts)):
        r = new(s)
        cv = r.canvas
        ground(cv, i)
        sh = lambda w: (0, 0.028 * w, 0.085 * w, (*shadow[:3], 0.60 if dark else 0.34))  # noqa: E731
        if side:
            high = signature(s, r.canvas, tx, 0.085 * s.h, 0.047 * s.h, colors(i)[0], t.body.font)
            q.draw(cv, tx, max(0.085 * s.h + high * 1.6, (s.h - q.h) / 2))
            if c.screen:
                w = dw * c.scale
                dr.device(cv, c.screen, dx + (dw - w) / 2, dy, w, shadow=sh(w))
                fits_own_pixels(s, i, c.screen, w)
        else:
            y = (0.058 if s.h > s.w else 0.05) * s.h
            q.draw(cv, s.w / 2, y + (head_height(ts) - q.h) / 2)
            y += head_height(ts) + 0.055 * u
            if c.screen:
                room = s.h - y
                w, h = settled(*sized(c.screen, share * s.w, lowered(c.screen, room, bleed), c.scale), room, 0.045 * u)
                y += max(0.0, room - 0.045 * u - h) * 0.5
                dr.device(cv, c.screen, (s.w - w) / 2, y, w, shadow=sh(w))
                fits_own_pixels(s, i, c.screen, w)
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- poster


@design("poster", "Poster", "Full colour that changes from picture to picture, huge condensed capitals, tilted device running out of the frame", "bold loud strong energetic sport fitness music launch")
def poster(s: Sheet) -> list[np.ndarray]:
    a, b = s.colors.accent, s.colors.second
    dark = shade(a, 0.20, 0.06)
    grounds = [a, dark, b]
    accents = any(ord(q) > 0xBF for c in s.cards for q in c.title)  # capitals with marks above them need air between the lines
    t = Type(Style("Anton", 400, "left", 1.17 if accents else 1.02, 0.0, "upper"), Style("Barlow Condensed", 600, "left", 1.15, 0.0), 0.168, 0.056)
    n = len(s.cards)
    g = [grounds[i % 3] if n != 1 else a for i in range(n)]
    pair = [on(q, *(b if q is not b else dark, WHITE, INK), least=3.2) for q in g]
    ink = [on(q, WHITE, dark, least=3.4) for q in g]
    cols = lambda i: (ink[i], ink[i], {"color": dr.to_hex(pair[i] if pair[i] != ink[i] else ink[i])})  # noqa: E731
    first = next((c.screen for c in s.cards if c.screen), None)
    side = beside(s, first)
    m = 0.07 * s.u
    tx, tw, dx, dy, dw = side_box(s, first) if side and first else (m, s.w - 2 * m, 0.0, 0.0, 0.0)
    if side:
        t = replace(larger(t), size=0.205)
    ts = texts(s, t, tw, (0.62 if side else 0.27 if s.h > 1.5 * s.w else 0.25) * s.h, cols)
    out = []
    for i, (c, q) in enumerate(zip(s.cards, ts)):
        r = new(s)
        cv = r.canvas
        if not _backdrop(s, cv, i, n, g[i], 0.92):
            dr.fill(cv, s.w, s.h, [g[i]])
            disc = mix(g[i], pair[i] if g[i] is not dark else a, 0.92 if g[i] is dark else 0.24)
            rad = 0.60 * s.u if not side else 0.62 * s.h
            cx, cy = (0.60 * s.w, 0.70 * s.h) if not side else (dx + dw / 2, 0.60 * s.h)
            cv.drawCircle(cx, cy, rad, paint(disc))
        way = -1 if i % 2 else 1
        if c.screen:
            if side:
                w = dw * c.scale * (1.02 if c.screen.aspect > 0.95 else 1.0)
                dr.device(cv, c.screen, dx, dy, w, angle=5.0 if c.screen.aspect > 0.95 else -2.0, shadow=(0.02 * w, 0.04 * w, 0.06 * w, (0, 0, 0, 0.38)))
            else:
                y = 0.055 * s.h + max(q.h, head_height(ts)) + 0.06 * s.u
                w = min(0.84 * s.w, lowered(c.screen, s.h - y - 0.035 * s.u, 0.20) / c.screen.aspect) * c.scale
                x = (s.w - w) / 2 + way * 0.05 * s.w
                dr.device(cv, c.screen, x, y + 0.035 * s.u, w, angle=tilt(c.screen, 7.0 * way if c.screen.aspect > 0.95 else 3.0 * way), shadow=(0.03 * w * way, 0.05 * w, 0.055 * w, (0, 0, 0, 0.38)))
            fits_own_pixels(s, i, c.screen, w)
        if side:
            high = signature(s, cv, tx, 0.085 * s.h, 0.055 * s.h, ink[i], t.body.font)
            q.draw(cv, tx, max(0.085 * s.h + 1.5 * high, (s.h - q.h) / 2))
        else:
            q.draw(cv, m, 0.055 * s.h)
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- flow


@design("flow", "Flow", "A panorama: a ribbon and the devices run on from one picture into the next", "panorama continuous connected story modern swipe travel social")
def flow(s: Sheet) -> list[np.ndarray]:
    a, b = s.colors.accent, s.colors.second
    paper = shade(a, 0.965, 0.022)
    ink = shade(a, 0.23, 0.07)
    t = Type(Style("Bricolage Grotesque", 800, "left", 1.04, -0.03), Style("Bricolage Grotesque", 500, "left", 1.22, -0.01), 0.106, 0.044)
    n = len(s.cards)
    cols = lambda i: (ink, shade(a, 0.42, 0.06), {"color": dr.to_hex(on(paper, a, least=3.4))})  # noqa: E731
    first = next((c.screen for c in s.cards if c.screen), None)
    side = beside(s, first)
    m = 0.075 * s.w if not side else 0.066 * s.w
    tx, tw, dx, dy, dw = side_box(s, first) if side and first else (m, s.w - 2 * m, 0.0, 0.0, 0.0)
    if side:
        t = larger(t)
    ts = texts(s, t, tw, (0.58 if side else 0.205 if s.h > 1.5 * s.w else 0.19) * s.h, cols)
    tall = head_height(ts)
    total = n * s.w
    foot, swing = (0.92, 0.05) if side else (0.62, 0.115)  # beside the text it stays below the words

    def ribbon(cv: skia.Canvas, lift: float, thick: float, colors: list[RGBA], phase: float) -> None:
        wave = lambda x: (foot + lift) * s.h + swing * s.h * math.sin(2 * math.pi * (x / (1.9 * s.w)) + phase) + 0.26 * swing * s.h * math.sin(2 * math.pi * x / (0.83 * s.w) + 2 * phase)  # noqa: E731
        xs = np.linspace(-0.3 * s.w, total + 0.3 * s.w, 60 * n + 40)
        p = skia.Path()
        p.moveTo(float(xs[0]), wave(float(xs[0])))
        for x in xs[1:]:
            p.lineTo(float(x), wave(float(x)))
        q = paint(colors[0], stroke=thick, cap="butt")
        q.setShader(skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(total, 0)], [skia.Color4f(*c).toColor() for c in colors]))
        cv.drawPath(p, q)

    spots = []
    for i, c in enumerate(s.cards):
        if c.screen is None:
            spots.append(None)
            continue
        if side:
            w = dw * c.scale
            spots.append((i * s.w + dx, dy, w, 0.0))
            continue
        low = i % 2 * 0.045 * s.h  # captions stand above, so the devices are free to reach across
        room = s.h - (0.055 * s.h + tall + 0.055 * s.u) - low
        w, h = sized(c.screen, 0.76 * s.w, lowered(c.screen, room + low, 0.10), c.scale)
        cross = 0.70 if i < n - 1 else 0.56  # the last one has no neighbour to reach into
        spots.append(((i + (cross if n > 1 else 0.5)) * s.w - w / 2, s.h - room, w, (-3.0 if i % 2 else 4.0) * max(0.3, min(1.0, c.screen.aspect / 1.6)) if n > 1 else 0.0))
    out = []
    for i, q in enumerate(ts):
        r = new(s)
        cv = r.canvas
        if not _backdrop(s, cv, i, n, paper, 0.9):
            dr.fill(cv, s.w, s.h, [paper])
            cv.save()
            cv.translate(-i * s.w, 0)
            ribbon(cv, 0.06, 0.30 * s.u, [mix(paper, b, 0.55), mix(paper, a, 0.40)], 0.9)
            ribbon(cv, 0.0, 0.21 * s.u, [a, b] if contrast(a, b) > 1.25 else [a, shade(a, 0.75)], 0.0)
            cv.restore()
        cv.save()
        cv.translate(-i * s.w, 0)
        for j in (i - 1, i, i + 1):
            if 0 <= j < n and (sp := spots[j]) and (sc := s.cards[j].screen):
                x, y, w, turn = sp
                dr.device(cv, sc, x, y, w, angle=turn, shadow=(0, 0.03 * w, 0.07 * w, (*shade(a, 0.22, 0.08)[:3], 0.38)))
                if j == i:
                    fits_own_pixels(s, i, sc, w)
        cv.restore()
        if side:
            high = signature(s, cv, tx, 0.085 * s.h, 0.05 * s.h, ink, t.body.font)
            q.draw(cv, tx, max(0.085 * s.h + 1.5 * high, (0.92 * s.h - q.h) / 2))
        else:
            q.draw(cv, m, 0.055 * s.h)
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- editorial


@design("editorial", "Editorial", "Paper, a serif headline with a fine line and a number, the device standing in a block of colour", "elegant magazine serif premium food travel reading luxury craft")
def editorial(s: Sheet) -> list[np.ndarray]:
    a, b = s.colors.accent, s.colors.second
    paper = lch(0.965, 0.014, oklch(b)[2] if oklch(b)[1] > 0.04 else math.radians(85))
    ink = shade(a, 0.22, 0.04)
    t = Type(Style("Playfair Display", 600, "left", 1.08, -0.018), Style("Instrument Sans", 500, "left", 1.3, 0.0), 0.096, 0.037)
    mark = {"italic": True, "color": dr.to_hex(on(paper, a, least=3.6))}
    cols = lambda i: (ink, shade(a, 0.45, 0.03), mark)  # noqa: E731
    first = next((c.screen for c in s.cards if c.screen), None)
    side = beside(s, first)
    m = (0.066 if s.wide else 0.078) * s.w
    tx, tw, dx, dy, dw = side_box(s, first) if side and first else (m, s.w - 2 * m, 0.0, 0.0, 0.0)
    if side:
        t = larger(t)
    ts = texts(s, t, tw, (0.56 if side else 0.185 if s.h > 1.5 * s.w else 0.18) * s.h, cols)
    blocks = [shade(a, 0.86, 0.06), shade(b, 0.88, 0.07), shade(a, 0.42, 0.10)]
    label = Style(_brand(s, t).body.font, 600, "left", 1.0, 0.06)
    small = 0.027 * s.u
    out = []
    for i, (c, q) in enumerate(zip(s.cards, ts)):
        r = new(s)
        cv = r.canvas
        dr.fill(cv, s.w, s.h, [paper])
        tone = blocks[i % 3]
        top = 0.045 * s.h if not side else 0.09 * s.h
        number = dr.block(f"{i + 1:02d}", label, small, 0.3 * s.w, lines=1, color=ink) if len(s.cards) > 1 else None
        name = dr.block(s.app, label, small, 0.5 * s.w, lines=1, color=ink) if s.app else None
        if number:
            number.draw(cv, tx, top)
        right = tx + tw
        if name:
            name.draw(cv, right - name.w if number else tx, top)
        if number or name:
            x0 = tx + ((number or name).w if number or name else 0) + 0.02 * s.u  # type: ignore[union-attr]
            x1 = right - (name.w + 0.02 * s.u if name and number else 0)
            y = top + 0.5 * (number or name).h  # type: ignore[union-attr]
            cv.drawRect(skia.Rect.MakeLTRB(x0, y, x1, y + max(1.0, 0.0016 * s.u)), paint(ink, 0.55))
        head = top + 2.0 * small
        if side:
            px = dx - 1.0 * m
            cv.drawRect(skia.Rect.MakeLTRB(px, 0, s.w, s.h), paint(tone) if not s.backdrop else paint(tone))
            if c.screen:
                w = dw * c.scale
                x = px + (s.w - px - w) / 2 if c.screen.aspect > 0.95 else dx - 0.2 * m
                dr.device(cv, c.screen, x, dy, w, shadow=(0, 0.02 * w, 0.05 * w, (*ink[:3], 0.30)))
                fits_own_pixels(s, i, c.screen, w)
            q.draw(cv, tx, max(head + small, (s.h - q.h) / 2))
        else:
            q.draw(cv, tx, head)
            y = head + head_height(ts) + 0.05 * s.u
            box = skia.Rect.MakeLTRB(m, y, s.w - m, s.h - 0.72 * m)
            cv.save()
            cv.clipRect(box, True)
            cv.drawRect(box, paint(tone))
            if s.backdrop is not None:
                k = max(box.width() / s.backdrop.width(), box.height() / s.backdrop.height())
                bw, bh = s.backdrop.width() * k, s.backdrop.height() * k
                cv.drawImageRect(s.backdrop, skia.Rect.MakeXYWH(box.centerX() - bw / 2, box.centerY() - bh / 2, bw, bh), dr.SMOOTH)
            if c.screen:
                inner = 0.085 * s.u
                w, h = sized(c.screen, 0.80 * box.width(), lowered(c.screen, box.height() - inner, 0.10), c.scale)
                yy = y + inner if h + inner > box.height() else y + (box.height() - h) / 2
                dr.device(cv, c.screen, (s.w - w) / 2, yy, w, shadow=(0, 0.02 * w, 0.05 * w, (*ink[:3], 0.30)))
                fits_own_pixels(s, i, c.screen, w)
            cv.restore()
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- night


@design("night", "Night", "Near black with light in the brand colours behind the device, caption below it", "dark glow tech ai developer crypto game neon")
def night(s: Sheet) -> list[np.ndarray]:
    a, b = s.colors.accent, s.colors.second
    base = shade(a, 0.13, 0.03)
    lit = shade(a, 0.82, 0.13)
    t = Type(Style("Sora", 600, "center", 1.12, -0.035), Style("Sora", 400, "center", 1.35, -0.01), 0.086, 0.038)
    mark = {"gradient": Gradient(colors=[dr.to_hex(lit), dr.to_hex(shade(b, 0.84, 0.13))], angle=0)}
    cols = lambda i: (WHITE, lch(0.80, 0.02, oklch(a)[2]), mark)  # noqa: E731
    first = next((c.screen for c in s.cards if c.screen), None)
    n = len(s.cards)

    def ground(cv: skia.Canvas, i: int) -> None:
        if _backdrop(s, cv, i, n, base, 0.92):
            return
        dr.fill(cv, s.w, s.h, [base])
        big = max(s.w, 0.6 * s.h)
        dr.glow(cv, (0.24 + 0.5 * (i % 2)) * s.w, 0.24 * s.h, 1.05 * big, shade(a, 0.64), 0.95)
        dr.glow(cv, (0.86 - 0.62 * (i % 2)) * s.w, 0.60 * s.h, 0.80 * big, shade(b, 0.64), 0.62)

    if beside(s, first):
        return _stacked(s, t, cols, ground, (0.0, 0.0, 0.0, 1.0), dark=True)
    ts = texts(s, t, 0.84 * s.w, (0.195 if s.h > 1.5 * s.w else 0.185) * s.h, cols)
    tall = head_height(ts)
    out = []
    for i, (c, q) in enumerate(zip(s.cards, ts)):
        r = new(s)
        cv = r.canvas
        ground(cv, i)
        foot = 0.06 * s.h
        room = s.h - foot - tall - 0.075 * s.u
        if c.screen:
            w, h = settled(*sized(c.screen, 0.86 * s.w, lowered(c.screen, room, 0.0 if c.screen.aspect < 0.95 else 0.14), c.scale), room, 0.06 * s.u)
            y = room - h if h > room else 0.06 * s.u + (room - 0.06 * s.u - h) * 0.5
            edge = (max(1.0, 0.0022 * s.u), (*lit[:3], 0.55))
            dr.device(cv, c.screen, (s.w - w) / 2, y, w, shadow=(0, 0.03 * w, 0.12 * w, (0, 0, 0, 0.75)), edge=edge)
            fits_own_pixels(s, i, c.screen, w)
        q.draw(cv, s.w / 2, s.h - foot - tall + (tall - q.h) / 2)
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- pop


@design("pop", "Pop", "Rays, round letters with a thick outline, device like a sticker", "fun playful kids children game cartoon casual family cheerful")
def pop(s: Sheet) -> list[np.ndarray]:
    a, b = s.colors.accent, s.colors.second
    dark = shade(a, 0.24, 0.10)
    n = len(s.cards)
    grounds = [shade(b, max(0.70, min(0.86, oklch(b)[0]))), shade(a, max(0.62, min(0.74, oklch(a)[0])))]
    u = s.u
    line = 0.0125 * u
    t = Type(Style("Baloo 2", 800, "center", 0.98, -0.005), Style("Baloo 2", 700, "center", 1.1, 0.0), 0.114, 0.050)
    third = lch(0.90, 0.17, math.radians(98))
    cols = lambda i: (WHITE, on(grounds[i % 2], dark, least=4), {"color": dr.to_hex(third if contrast(third, dark) > 4 else WHITE)})  # noqa: E731
    first = next((c.screen for c in s.cards if c.screen), None)
    side = beside(s, first)
    tx, tw, dx, dy, dw = side_box(s, first) if side and first else (s.w / 2, 0.86 * s.w, 0.0, 0.0, 0.0)
    if side:
        t = larger(t)
    ts = texts(
        s, t, tw, (0.60 if side else 0.215 if s.h > 1.5 * s.w else 0.20) * s.h, cols, strokes=[Stroke(color=dr.to_hex(dark), width=line, position="outside")], shadows=[Shadow(color=dr.to_hex(dark), blur=0, dx=0, dy=1.05 * line)]
    )  # fmt: skip
    tall = head_height(ts)
    out = []
    for i, (c, q) in enumerate(zip(s.cards, ts)):
        r = new(s)
        cv = r.canvas
        g = grounds[i % 2]
        cx, cy = (0.5 * s.w, 0.62 * s.h) if not side else (dx + dw / 2, 0.6 * s.h)
        if not _backdrop(s, cv, i, n, g, 0.55):
            dr.fill(cv, s.w, s.h, [g])
            ray = shade(g, min(0.95, oklch(g)[0] + 0.055))
            far = math.hypot(s.w, s.h)
            p = skia.Path()
            for k in range(14):
                q0, q1 = (2 * math.pi * (k + f) / 14 + 0.11 for f in (0, 0.5))
                p.moveTo(cx, cy)
                p.lineTo(cx + far * math.cos(q0), cy + far * math.sin(q0))
                p.lineTo(cx + far * math.cos(q1), cy + far * math.sin(q1))
                p.close()
            cv.drawPath(p, paint(ray))
            rng = np.random.default_rng(11 + i)
            for k in range(16):  # confetti at the sides, never behind the words
                x = float(rng.uniform(0.02, 0.10) if k % 2 and not side else rng.uniform(0.90, 0.98)) * s.w
                y = float(rng.uniform(0.36 if not side else 0.05, 0.97)) * s.h
                cv.save()
                cv.translate(x, y)
                cv.rotate(float(rng.uniform(0, 180)))
                z = float(rng.uniform(0.012, 0.024)) * u
                col = (WHITE, third, shade(a, 0.62), dark)[k % 4]
                if k % 3:
                    cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-z, -0.45 * z, z, 0.45 * z), 0.4 * z, 0.4 * z), paint(col))
                else:
                    cv.drawCircle(0, 0, 0.7 * z, paint(col))
                cv.restore()
        if c.screen:
            rim = 0.017 * u
            if side:
                w = dw * c.scale
                x, y, turn = dx, dy, 4.0 if c.screen.aspect > 0.95 else 0.0
            else:
                y = 0.05 * s.h + tall + 0.065 * u
                w, h = sized(c.screen, 0.76 * s.w, lowered(c.screen, s.h - y, 0.10), c.scale)
                x, turn = (s.w - w) / 2, (-2.2 if i % 2 else 2.2)
                y += max(0.0, s.h - y - h) * 0.4
            whole = c.screen.kind in ("laptop", "tv")
            dr.device(cv, c.screen, x, y, w, angle=tilt(c.screen, turn), shadow=(0, (0.03 if whole else 0.045) * w, 0.06 * w if whole else 0, (*dark[:3], 1.0)), edge=None if whole else (rim, WHITE))
            fits_own_pixels(s, i, c.screen, w)
        if side:
            high = signature(s, cv, tx, 0.085 * s.h, 0.055 * s.h, dark, t.body.font)
            q.draw(cv, tx, max(0.085 * s.h + 1.5 * high, (s.h - q.h) / 2))
        else:
            cv.save()
            cv.rotate(-1.6 if i % 2 == 0 else 1.6, s.w / 2, 0.05 * s.h + tall / 2)
            q.draw(cv, s.w / 2, 0.05 * s.h + (tall - q.h) / 2)
            cv.restore()
        out.append(r.done())
    return out


# --------------------------------------------------------------------------- plain


@design("plain", "Plain", "The screenshot alone in the exact size, no device and no caption: for games, TV and watches", "raw bare screenshot only game watch tv steam")
def plain(s: Sheet) -> list[np.ndarray]:
    out = []
    for i, c in enumerate(s.cards):
        r = new(s)
        cv = r.canvas
        if c.screen:
            k = max(s.w / c.screen.w, s.h / c.screen.h)
            w, h = c.screen.w * k, c.screen.h * k
            lost = 1 - s.w * s.h / (w * h)
            if lost > 0.03:
                s.notes.append(f"picture {i + 1}: {lost:.0%} of the screenshot is cut off, because {c.screen.w}x{c.screen.h} has another shape than {s.w}x{s.h}")
            cv.drawImageRect(c.screen.image, skia.Rect.MakeXYWH((s.w - w) / 2, (s.h - h) / 2, w, h), dr.SMOOTH)
            if k > 1.3:
                s.notes.append(f"picture {i + 1}: the screenshot is only {c.screen.w}x{c.screen.h} and is shown {k:.1f}x as large, so it looks soft")
        out.append(r.done())
    return out


def listing() -> list[dict[str, Any]]:
    return [{"id": d.id, "name": d.name, "desc": d.desc, "_tags": d.tags + " store screenshots design"} for d in DESIGNS.values()]
