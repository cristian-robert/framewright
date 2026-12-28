"""Slides of text that lay themselves out: as large as the words allow, never cut off, the same system in every shape."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import skia

from ..core.anim import EvalCtx
from ..core.color import parse_color
from ..core.model import SlideSpec, Span, TextSpec
from ..library.chart_colors import LOOKS, Look, seen
from .charts import CAP, CTX, Clock, NoRoom, Pen, Words, _line, _rect
from .skutil import Raster
from .text import draw_text, layout_text

LEAST, FLOOR = 40.0, 28.0  # body text on a canvas with a short side of 1080: what slides aim for, and the last resort
MARK = "#010203"  # stands for the main colour until the text is drawn
Draw = Callable[[skia.Canvas, float, float, Clock], None]


@dataclass
class Block:
    """A piece of a slide: its height, what draws it, and which item it belongs to (-1 = none)."""

    h: float
    draw: Draw
    item: int = -1
    gap: float = 0.0  # room above it, times the body size


class Quill(Pen):
    """The chart pen with *marked* words."""

    def __init__(self, s: SlideSpec, look: Look, u: float, body: float, main: str):
        super().__init__(s, look, u, body)  # type: ignore[arg-type]
        self.main = main

    def say(self, t: str, size: float, weight: int, w: float, head: bool = False, align: str = "left", lh: float = 1.2, tight: float = 0.0, whole: bool = True) -> Words:
        """whole: a word that is wider than its place does not fit, instead of being broken."""
        plain, spans, at = "", [], 0
        for m in re.finditer(r"\*(?=\S)(.+?)(?<=\S)\*", t):
            plain += t[at : m.start()]
            spans.append(Span(start=len(plain), end=len(plain) + len(m[1]), color=MARK))
            plain += m[1]
            at = m.end()
        plain += t[at:]
        font = (self.s.head_font or self.s.font) if head else self.s.font
        sp = TextSpec(text=plain, font=font, weight=weight, size=size, align=align, max_width=w, line_height=lh, letter_spacing=tight, spans=spans, balance=True)  # type: ignore[arg-type]
        lay = layout_text(sp, CTX, plain)
        wide = max((b.x1 - b.x0 for b in lay.lines), default=0.0)
        if whole and wide > w + 1:
            raise NoRoom(f"{plain!r} is wider than its place")
        return Words(lay, sp, wide, size * CAP + (len(lay.lines) - 1) * size * lh, len(lay.lines))

    def ink(self, cv: skia.Canvas, q: Words, x: float, y: float, color: str, alpha: float, w: float) -> None:
        """The first line's capitals start at y; the text was set in a column w wide."""
        if alpha <= 0.003 or not q.lay.clusters:
            return
        base, main, mark = parse_color(color), parse_color(self.main), parse_color(MARK)
        styles = [replace(st, color=(*(main if st.color[:3] == mark[:3] else base)[:3], (main if st.color[:3] == mark[:3] else base)[3] * alpha)) for st in q.lay.styles]
        first = min(k.y for k in q.lay.clusters)
        shift = {"left": 0.0, "center": (w - q.lay.w) / 2, "right": w - q.lay.w}[str(q.spec.align)]
        cv.save()
        cv.translate(x + shift, y + float(q.spec.size) * CAP - first)
        draw_text(cv, replace(q.lay, styles=styles), q.spec, CTX)
        cv.restore()


@dataclass
class Plan:
    draw: Callable[[skia.Canvas, Clock], None]
    text: float  # size of the smallest running text
    notes: list[str]


def margins(w: float, h: float) -> tuple[float, float, float, float]:
    """Left, top, right, bottom. A vertical video keeps clear of the app's own bar and buttons."""
    side = 0.085 * min(w, h)
    return (side, 0.1 * h, side, 0.17 * h) if w / h < 0.6 else (side, side, side, side) if w / h < 1.3 else (0.09 * w, 0.11 * h, 0.09 * w, 0.11 * h)


_plans: dict[str, Plan] = {}


def plan(s: SlideSpec, w: float, h: float, u: float) -> Plan:
    key = json.dumps([s.model_dump(mode="json", exclude={"intro"}), round(w, 1), round(h, 1), round(u, 4)], sort_keys=True)
    if key in _plans:
        return _plans[key]
    look = LOOKS[s.theme]
    if s.ground:
        c = parse_color(s.ground)
        look = replace(look, surface="#{:02X}{:02X}{:02X}".format(*(round(q * 255) for q in c[:3])))
    main = seen(s.colors[0] if s.colors else look.series[0], look.surface)
    out = None
    top = 1.0
    while out is None:
        body = max(FLOOR * u, 62 * u * top * s.text_scale)
        try:
            out = _compose(Quill(s, look, u, body, main), w, h, top)
        except NoRoom:
            if body <= FLOOR * u + 0.01 and top < 0.3:
                out = _squeezed(s, look, u, main, w, h)
            top *= 0.95
    if len(_plans) > 200:
        _plans.clear()
    _plans[key] = out
    return out


def _squeezed(s: SlideSpec, look: Look, u: float, main: str, w: float, h: float) -> Plan:
    """Far more words than room: set on a larger sheet and made smaller, which is said."""
    for by in (1.3, 1.7, 2.2, 3.0, 4.0, 6.0, 10.0):
        try:
            p = _compose(Quill(s, look, u, FLOOR * u, main), w * by, h * by, 0.45)
        except NoRoom:
            continue

        def draw(cv: skia.Canvas, c: Clock, p: Plan = p, by: float = by) -> None:
            cv.save()
            cv.scale(1 / by, 1 / by)
            p.draw(cv, c)
            cv.restore()

        return Plan(draw, p.text / by, [f"far too much text for one slide: it is only {p.text / by / u:.0f} px high, and {LEAST:.0f} can be read on a phone. Split it over several slides"])
    return Plan(lambda cv, c: None, 0.0, ["there is so much text that nothing can be shown"])


def _compose(q: Quill, w: float, h: float, k: float) -> Plan:
    s, u, b, look = q.s, q.u, q.body, q.look
    ml, mt, mr, mb = margins(w, h)
    iw, ih = w - ml - mr, h - mt - mb
    wide = w / h > 1.3
    blocks: list[Block] = []
    col = min(iw, 1500 * u) if wide else iw  # long lines are hard to follow

    def put(t: str, size: float, weight: int, color: str, gap: float = 0.0, item: int = -1, head: bool = False, tight: float = 0.0, lh: float = 1.2, x: float = 0.0, width: float | None = None) -> None:
        ww = width or (col - x)
        t_ = q.say(t, size, weight, ww, head, s.align, lh, tight)
        blocks.append(Block(t_.h, lambda cv, x0, y0, c: q.ink(cv, t_, x0 + x, y0, color, 1.0, ww), item, gap))

    def heading(size: float, gap_below: float) -> float:
        if s.kicker:
            put(s.kicker, max(b * 0.72, FLOOR * u), 650, q.main)
        if s.heading:
            put(s.heading, size, 760, look.ink, 0.75 if s.kicker else 0.0, head=True, tight=-0.022, lh=1.08)
        return gap_below if blocks else 0.0

    least = b
    if s.layout == "title":
        heading(min(190 * u, (150 if wide else 142) * u * k), 0)
        if s.text:
            put(s.text, b * 0.92, 450, look.soft, 1.25, lh=1.32)
            least = b * 0.92
    elif s.layout == "text":
        g = heading(b * 1.7, 1.2)
        for i, t in enumerate(p for p in re.split(r"\n\s*\n|\n", s.text) if p.strip()):
            put(t.strip(), b, 450, look.ink if not s.heading else look.ink, g if i == 0 else 0.85, i, lh=1.38)
    elif s.layout == "quote":
        z = b * 1.42
        mark = _quote(q, z * 1.5)
        blocks.append(Block(mark.h, lambda cv, x0, y0, c: q.ink(cv, mark, x0, y0, q.main, 1.0, col)))
        put(s.text or s.heading, z, 600, look.ink, 0.75, 0, head=True, tight=-0.012, lh=1.24)
        if s.author:
            put(s.author, b * 0.8, 500, look.soft, 1.25, 1)
            least = b * 0.8
    elif s.layout == "number":
        if s.heading:
            heading(b * 1.25, 0)
        z = 430 * u * (0.35 + 0.65 * k)
        big = q.say(s.number or "0", z, 800, 1e6, True, s.align, 1.0, -0.035)
        while big.w > col and z > b * 1.5:
            z *= 0.95
            big = q.say(s.number or "0", z, 800, 1e6, True, s.align, 1.0, -0.035)
        big = q.say(s.number or "0", z, 800, col * 1.02, True, s.align, 1.0, -0.035)
        blocks.append(Block(big.h, lambda cv, x0, y0, c: q.ink(cv, big, x0 - (z * 0.03 if s.align == "left" else 0), y0, q.main, 1.0, col * 1.02 if s.align == "left" else col), 0, 1.1 if blocks else 0.0))
        if s.text:
            put(s.text, b * 1.05, 500, look.ink, 1.1, 1, lh=1.3)
    elif s.layout in ("points", "agenda"):
        g = heading(b * 1.7, 1.45)
        pairs = [_pair(t) for t in s.items]
        if s.layout == "agenda":
            keys = [q.say(a, b * 0.9, 700, iw) for a, _ in pairs]
            kw = max((t.w for t in keys), default=0.0)
            if kw > 0.42 * col:
                raise NoRoom("times are too wide")
            for i, (a, d) in enumerate(pairs):
                blocks.append(_row(q, a, d, kw + b * 0.95, col, i, g if i == 0 else 0.75, rule=True))
        else:
            for i, (a, d) in enumerate(pairs):
                blocks.append(_point(q, a, d, col, i, g if i == 0 else 0.95 if d else 0.8))
                least = b * 0.86 if d else least
    elif s.layout == "compare":
        g = heading(b * 1.55, 1.3)
        blocks.append(_columns(q, iw if wide else col, ih, g, wide or w / h > 0.95))
        least = b * (0.8 if any(_pair(t)[1] for c in s.columns for t in c.get("items") or []) else 0.9)
    total = sum(x.h + x.gap * b for x in blocks)
    if total > ih:
        raise NoRoom("too high")
    page = q.say(s.page, max(FLOOR * u, 30 * u), 500, iw) if s.page else None
    free = ih - total
    y0 = mt + free * (0.5 if s.layout in ("title", "quote", "number") else 0.42)  # a little above the middle, as pages are set
    x0 = ml if s.align == "left" or not wide else ml + (iw - col) / 2

    def draw(cv: skia.Canvas, c: Clock) -> None:
        if s.ground:
            _rect(cv, 0, 0, w, h, s.ground)
        y = y0
        n = len(blocks)
        for i, bl in enumerate(blocks):
            y += bl.gap * b
            a = _shown(s, c, bl.item, i, n)
            first = i == 0 or (i == 1 and bool(s.kicker))  # there from the first frame: a cut to an empty slide reads as a hole
            if a > 0.003 or (first and bl.item < 0):
                cv.saveLayerAlpha(None, 255 if first and bl.item < 0 else round(255 * min(1.0, a)))
                bl.draw(cv, x0, y + (1 - a) * 22 * u, c)
                cv.restore()
            y += bl.h
        if page:
            q.ink(cv, page, w - mr - page.w, h - mb * (0.5 if h > w * 1.6 else 0.45) - page.h, look.soft, 1.0, page.lay.w)

    notes = [] if least >= LEAST * 0.86 * u else [f"the text is {least / u:.0f} px high; {LEAST:.0f} reads well on a phone. Fewer words or another slide would help"]
    return Plan(draw, least, notes)


def _shown(s: SlideSpec, c: Clock, item: int, i: int, n: int) -> float:
    if item >= 0 and s.reveal and s.layout in ("points", "agenda", "text", "compare"):
        t = s.reveal[min(item, len(s.reveal) - 1)]
        return max(0.0, min(1.0, 1 - (1 - max(0.0, min(1.0, (c.t - t) / 0.4))) ** 3))
    return c.part(0.55 * i / max(1, n), 0.55 * i / max(1, n) + 0.45)


def _pair(t: Any) -> tuple[str, str]:
    if isinstance(t, dict):
        t = list(t.values())
    if isinstance(t, (list, tuple)):
        return str(t[0]), " ".join(str(q) for q in t[1:])
    return str(t), ""


def _quote(q: Quill, size: float) -> Words:
    t = q.say("“", size, 800, 1e6, True, q.s.align, 1.0)
    t.h = size * 0.34  # only the mark itself, which hangs from the top
    return t


def _point(q: Quill, a: str, d: str, w: float, i: int, gap: float) -> Block:
    b, look = q.body, q.look
    s = q.s
    lead = b * 1.35 if s.align == "left" else 0.0
    if s.numbered and s.align == "left":
        lead = max(q.say(str(k + 1), b, 760, 1e6).w for k in range(len(s.items))) + b * 0.6
    if s.numbered and s.align != "left":
        a = f"{i + 1}. {a}"
    t = q.say(a, b, 640 if d else 520, w - lead, align=s.align, lh=1.26)
    more = q.say(d, b * 0.86, 430, w - lead, align=s.align, lh=1.34) if d else None
    num = q.say(str(i + 1), b, 760, 1e6) if s.numbered and s.align == "left" else None

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        if num:
            q.ink(cv, num, x, y, q.main, 1.0, num.lay.w)
        elif lead:
            z = b * 0.3
            cy = y + b * CAP / 2
            _rect(cv, x + b * 0.1, cy - z / 2, x + b * 0.1 + z, cy + z / 2, q.main, 1.0, (z * 0.22,) * 4)
        q.ink(cv, t, x + lead, y, look.ink, 1.0, w - lead)
        if more:
            q.ink(cv, more, x + lead, y + t.h + b * 0.55, look.soft, 1.0, w - lead)

    return Block(t.h + (b * 0.55 + more.h if more else 0), draw, i, gap)


def _row(q: Quill, a: str, d: str, lead: float, w: float, i: int, gap: float, rule: bool) -> Block:
    b, look = q.body, q.look
    k = q.say(a, b * 0.9, 700, lead)
    t = q.say(d, b, 520, w - lead, lh=1.26) if d else None
    h = max(k.h, t.h if t else 0) + b * 0.8

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        if rule:
            _line(cv, x, y, x + w, y, look.grid, 2.5 * q.u)
        yy = y + b * 0.8
        q.ink(cv, k, x, yy + b * 0.05, q.main, 1.0, k.lay.w)
        if t:
            q.ink(cv, t, x + lead, yy, look.ink, 1.0, w - lead)

    return Block(h, draw, i, gap)


def _columns(q: Quill, w: float, room: float, gap: float, beside: bool) -> Block:
    """Two or three things against each other, the last one in colour. On a narrow canvas they stand next to each other only while words stay whole."""
    s, b, u, look = q.s, q.body, q.u, q.look
    cols = [(str(c.get("heading") or ""), [_pair(t) for t in c.get("items") or []]) for c in s.columns]
    n = len(cols)
    if not n:
        raise NoRoom("nothing to compare")
    pad, between = b * 0.8, b * 0.55

    def card(ww: float) -> list[tuple[Words, list[tuple[Words, Words | None]], float]]:
        out = []
        for h, items in cols:
            t = q.say(h, b * 1.12, 740, ww - 2 * pad, True, lh=1.12, tight=-0.01)
            its = [(q.say(i, b * 0.9, 600 if d else 480, ww - 2 * pad, lh=1.28), q.say(d, b * 0.8, 430, ww - 2 * pad, lh=1.3) if d else None) for i, d in items]
            out.append((t, its, pad * 2 + t.h + sum(x.h + (d.h + b * 0.45 if d else 0) for x, d in its) + len(its) * b * 0.8 + (b * 0.15 if its else 0)))
        return out

    ww = (w - between * (n - 1)) / n
    side = beside or b < 50 * u
    try:
        got = card(ww) if side else None
    except NoRoom:
        got = None
    if got is None:
        if beside and b > LEAST * u:
            raise NoRoom("columns are too narrow at this size")
        got, side, ww = card(w), False, w
    h = max(x[2] for x in got) if side else sum(x[2] for x in got) + between * (n - 1)

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        for i, (t, its, hh) in enumerate(got):
            last = i == n - 1
            r = (22 * u,) * 4
            _rect(cv, x, y, x + ww, y + (h if side else hh), q.main if last else look.ink, 0.16 if last else 0.07, r)
            yy = y + pad
            q.ink(cv, t, x + pad, yy, q.main if last else look.ink, 1.0, ww - 2 * pad)
            yy += t.h + b * 0.95
            for it, more in its:
                q.ink(cv, it, x + pad, yy, look.ink if last or more else look.soft, 1.0, ww - 2 * pad)
                yy += it.h
                if more:
                    q.ink(cv, more, x + pad, yy + b * 0.45, look.soft, 1.0, ww - 2 * pad)
                    yy += b * 0.45 + more.h
                yy += b * 0.8
            if side:
                x += ww + between
            else:
                y += hh + between

    return Block(h, draw, -1, gap)


# --------------------------------------------------------------------------- for the renderer


def clock(s: SlideSpec, ctx: EvalCtx) -> Clock:
    return Clock(ctx.own, min(s.intro, 0.5 * ctx.span), ctx.span)


def settled(s: SlideSpec, ctx: EvalCtx) -> bool:
    return ctx.own >= max(clock(s, ctx).intro, max(s.reveal, default=0.0) + ctx.gone + 0.4)


def render_slide(s: SlideSpec, ctx: EvalCtx, k: float, w: float, h: float, u: float) -> np.ndarray:
    """Premultiplied RGBA8 of the whole slide."""
    r = Raster(max(1, round(w * k)), max(1, round(h * k)))
    r.canvas.scale(max(1, round(w * k)) / w, max(1, round(h * k)) / h)
    if ctx.gone and s.reveal:  # these count from the start of the clip
        s = s.model_copy(update={"reveal": [t + ctx.gone for t in s.reveal]})
    plan(s, w, h, u).draw(r.canvas, clock(s, ctx))
    return r.done()
