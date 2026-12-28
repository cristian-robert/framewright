"""Text layout and painting: shaping, wrapping, fitting, curves, per-unit animation."""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import skia
import uharfbuzz as hb

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import RGBA, parse_color
from ..core.model import Gradient, Shadow, Span, Stroke, TextSpec
from .fonts import Font, emoji_font, fallback_for, get_font, is_emoji
from .skutil import Raster, gradient_shader, paint, parse_path


@dataclass(slots=True)
class Mod:
    """What an animation does to one unit of text (or to a whole clip)."""

    x: float = 0.0
    y: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    rot: float = 0.0
    opacity: float = 1.0
    blur: float = 0.0
    skew: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    color: RGBA | None = None
    bright: float = 0.0
    wipe: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    box: RGBA | None = None

    def is_neutral(self) -> bool:
        return self == NEUTRAL


NEUTRAL = Mod()


@dataclass
class Style:
    font: str
    weight: int
    italic: bool
    size: float
    color: RGBA
    gradient: Gradient | None = None
    underline: bool = False
    strike: bool = False
    highlight: str | None = None
    baseline: float = 0.0
    strokes: list[Stroke] | None = None


@dataclass
class Cluster:
    font: Font
    size: float
    glyphs: list[tuple[int, float, float]]
    adv: float
    ci: int
    style: int
    text: str
    word: int = 0
    line: int = 0
    char: int = 0
    x: float = 0.0
    y: float = 0.0
    rot: float = 0.0
    _path: Any = None

    def path(self) -> skia.Path:
        if self._path is None:
            b = skia.PathBuilder()
            k = self.size / self.font.upem
            out = skia.Path()
            for gid, gx, gy in self.glyphs:
                m = skia.Matrix()
                if self.rot:
                    m.setRotate(self.rot)
                    m.postTranslate(self.x, self.y)
                else:
                    m.setTranslate(self.x, self.y)
                m.preTranslate(gx, gy)
                m.preScale(k, k)
                out.addPath(self.font.path(gid), m)
            del b
            self._path = out
        return self._path


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str = ""
    line: int = 0

    @property
    def rect(self) -> skia.Rect:
        return skia.Rect.MakeLTRB(self.x0, self.y0, self.x1, self.y1)


@dataclass
class Layout:
    w: float
    h: float
    size: float
    clusters: list[Cluster]
    lines: list[Box]
    words: list[Box]
    styles: list[Style]
    truncated: bool = False
    counts: dict[str, int] = field(default_factory=dict)

    def unit_index(self, c: Cluster, unit: str) -> int:
        return {"char": c.char, "word": c.word, "line": c.line}.get(unit, 0)

    def unit_box(self, unit: str, i: int) -> Box:
        if unit == "word":
            return self.words[i]
        if unit == "line":
            return self.lines[i]
        return Box(0, 0, self.w, self.h)


def _apply_case(s: str, case: str) -> str:
    if case == "upper":
        return s.upper()
    if case == "lower":
        return s.lower()
    if case == "title":
        return re.sub(r"(\S)(\S*)", lambda m: m.group(1).upper() + m.group(2), s)
    return s


def _span_styles(text: str, spec: TextSpec, size: float, col: RGBA, ctx: EvalCtx) -> tuple[list[int], list[Style]]:
    base = Style(spec.font, spec.weight, spec.italic, size, col, spec.gradient, spec.underline, spec.strike)
    styles = [base]
    idx = [0] * len(text)
    for sp in spec.spans:
        ranges: list[tuple[int, int]] = []
        if sp.match:
            ranges = [m.span() for m in re.finditer(re.escape(sp.match), text, flags=re.I)]
        elif sp.start is not None or sp.end is not None:
            ranges = [(sp.start or 0, sp.end if sp.end is not None else len(text))]
        for a, b in ranges:
            made: dict[int, int] = {}
            for i in range(max(0, a), min(len(text), b)):
                old = idx[i]
                if old not in made:
                    styles.append(_override(styles[old], sp, ctx))
                    made[old] = len(styles) - 1
                idx[i] = made[old]
    return idx, styles


def _override(s: Style, sp: Span, ctx: EvalCtx) -> Style:
    return Style(
        sp.font or s.font, sp.weight or s.weight, s.italic if sp.italic is None else sp.italic, s.size * (sp.size or 1.0),
        s.color if sp.color is None else anim.color(sp.color, ctx), sp.gradient or (None if sp.color is not None else s.gradient),
        s.underline if sp.underline is None else sp.underline, s.strike if sp.strike is None else sp.strike, sp.highlight or s.highlight,
        sp.baseline or s.baseline, sp.strokes if sp.strokes is not None else s.strokes,
    )  # fmt: skip


def _pick(font: Font, ch: str, nxt: str, weight: int) -> Font:
    cp = ord(ch)
    if (is_emoji(cp) and (cp > 0x2BFF or not font.has(cp))) or nxt == "\ufe0f":
        e = emoji_font()
        if e and (e.has(cp) or cp in (0x200D, 0xFE0F)):
            return e
    if cp < 32 or font.has(cp) or cp in (0x200D, 0xFE0F, 0x200B):
        return font
    return fallback_for(cp, weight) or font


def _shape(text: str, a: int, b: int, idx: list[int], styles: list[Style], spec: TextSpec, spacing: float) -> list[Cluster]:
    """Shape text[a:b] (no line breaks) into clusters positioned from 0."""
    runs: list[tuple[int, int, int, Font]] = []
    for i in range(a, b):
        st = styles[idx[i]]
        f = _pick(get_font(st.font, st.weight, st.italic), text[i], text[i + 1] if i + 1 < b else "", st.weight)
        if runs and runs[-1][2] == idx[i] and (runs[-1][3] is f or (ord(text[i]) in (0x200D, 0xFE0F) or 0x1F3FB <= ord(text[i]) <= 0x1F3FF) and runs[-1][3].color):
            runs[-1] = (runs[-1][0], i + 1, idx[i], runs[-1][3])
        else:
            runs.append((i, i + 1, idx[i], f))
    out: list[Cluster] = []
    feats: dict[str, bool | int] = {"kern": True, "liga": abs(spacing) < 1e-4}
    for ft in spec.features:
        feats[ft.lstrip("+-")] = not ft.startswith("-")
    for ra, rb, si, f in runs:
        st = styles[si]
        buf = hb.Buffer()
        buf.add_str(text[ra:rb])
        buf.guess_segment_properties()
        rtl = buf.direction == "rtl"
        hb.shape(f.hbfont, buf, feats)
        k = st.size / f.upem
        groups: OrderedDict[int, list[Any]] = OrderedDict()
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            groups.setdefault(info.cluster, []).append((info.codepoint, pos))
        cl: list[Cluster] = []
        starts = sorted(groups)
        for c0, items in groups.items():
            x = 0.0
            gl = []
            for gid, pos in items:
                gl.append((gid, x + pos.x_offset * k, -pos.y_offset * k))
                x += pos.x_advance * k
            nxt = next((s for s in starts if s > c0), rb - ra)
            cl.append(Cluster(f, st.size, gl, x + spacing * st.size, ra + c0, si, text[ra + c0 : ra + nxt]))
        out.extend(cl)
        if rtl:
            for c in cl:
                c.char = -1  # marks right-to-left runs for the line builder
    return out


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af\uff00-\uffef]")


def _tokens(text: str, a: int, b: int) -> list[tuple[int, int]]:
    """Unbreakable pieces of a paragraph (words; single characters for CJK)."""
    out = []
    i = a
    while i < b:
        if text[i].isspace():
            i += 1
            continue
        j = i + 1
        if not _CJK.match(text[i]):
            while j < b and not text[j].isspace() and not _CJK.match(text[j]):
                j += 1
                if text[j - 1] == "-" and j < b and text[j].isalpha() and j - i > 3:
                    break
        out.append((i, j))
        i = j
    return out


_layouts: OrderedDict[str, Layout] = OrderedDict()


def layout_text(spec: TextSpec, ctx: EvalCtx, text: str | None = None, size: float | None = None) -> Layout:
    text = _apply_case(spec.text if text is None else text, spec.case)
    size = max(1.0, anim.num(spec.size, ctx, ctx.h) if size is None else size)
    spacing = anim.num(spec.letter_spacing, ctx)
    maxw = None if spec.max_width is None else anim.num(spec.max_width, ctx, ctx.w)
    maxh = None if spec.max_height is None else anim.num(spec.max_height, ctx, ctx.h)
    curve = anim.num(spec.curve, ctx)
    col = anim.color(spec.color, ctx)
    key = json.dumps(
        [text, size, spacing, maxw, maxh, curve, col, spec.model_dump(mode="json", exclude={"text", "size", "letter_spacing", "max_width", "max_height", "curve", "color", "shadows", "strokes", "glow", "box", "counter", "typewriter", "texture", "extrude"})],
        default=str,
    )  # fmt: skip
    hit = _layouts.get(key)
    if hit is not None:
        _layouts.move_to_end(key)
        return hit
    if spec.fit and (maxw or maxh):
        lo, hi = 4.0, size
        best = _build(text, spec, size, spacing, maxw, col, ctx)
        if not _fits(best, maxw, maxh, spec.max_lines):
            for _ in range(14):
                mid = (lo + hi) / 2
                cand = _build(text, spec, mid, spacing, maxw, col, ctx)
                if _fits(cand, maxw, maxh, spec.max_lines):
                    lo, best = mid, cand
                else:
                    hi = mid
            best = _build(text, spec, lo, spacing, maxw, col, ctx)
        lay = best
    else:
        lay = _build(text, spec, size, spacing, maxw, col, ctx)
    if curve or spec.path:
        _bend(lay, spec, curve)
    _layouts[key] = lay
    while len(_layouts) > 400:
        _layouts.popitem(last=False)
    return lay


def _fits(lay: Layout, maxw: float | None, maxh: float | None, max_lines: int | None) -> bool:
    return (maxw is None or lay.w <= maxw + 0.5) and (maxh is None or lay.h <= maxh + 0.5) and (max_lines is None or len(lay.lines) <= max_lines)


def _build(text: str, spec: TextSpec, size: float, spacing: float, maxw: float | None, col: RGBA, ctx: EvalCtx) -> Layout:
    idx, styles = _span_styles(text, spec, size, col, ctx)
    font = get_font(spec.font, spec.weight, spec.italic)
    space = font.hbfont.get_glyph_h_advance(font.hbfont.get_nominal_glyph(32) or 0) / font.upem * size + (spacing + spec.word_spacing) * size
    lines: list[list[tuple[tuple[int, int], list[Cluster], float]]] = []
    pos = 0
    for para in text.split("\n"):
        a, b = pos, pos + len(para)
        pos = b + 1
        if spec.vertical:
            toks = [(i, i + 1) for i in range(a, b)]
        else:
            toks = _tokens(text, a, b)
        shaped = [(t, cs, sum(c.adv for c in cs)) for t in toks for cs in [_shape(text, t[0], t[1], idx, styles, spec, spacing)]]
        lines.extend(_wrap(shaped, text, space, maxw, spec.balance) if not spec.vertical else [[s] for s in shaped])
    truncated = False
    if spec.max_lines and len(lines) > spec.max_lines and not spec.fit:
        lines = lines[: spec.max_lines]
        truncated = True
    asc, desc = font.ascent * size, font.descent * size
    lh = spec.line_height * size
    natural = asc + desc
    widths = []
    for ln in lines:
        x = 0.0
        for i, (t, _cs, w) in enumerate(ln):
            if i and _gap(text, ln[i - 1][0], t):
                x += space
            x += w
        widths.append(max(0.0, x - spacing * size if ln else 0.0))
    W = max(widths, default=0.0)
    if spec.align == "justify" and maxw:
        W = max(W, maxw)
    clusters: list[Cluster] = []
    lboxes: list[Box] = []
    wboxes: list[Box] = []
    y = 0.0
    nchar = 0
    for li, ln in enumerate(lines):
        big = max((styles[c.style].size for _, cs, _ in ln for c in cs), default=size) / size
        step = lh * big
        base = y + (step - natural * big) / 2 + asc * big
        extra = 0.0
        x = {"left": 0.0, "justify": 0.0, "center": (W - widths[li]) / 2, "right": W - widths[li]}[spec.align]
        if spec.align == "justify" and li < len(lines) - 1 and len(ln) > 1:
            extra = (W - widths[li]) / (len(ln) - 1)
        lboxes.append(Box(x, base - asc * big * 0.92, x + widths[li] + extra * max(0, len(ln) - 1), base + desc * big, "", li))
        rtl_line = bool(ln) and any(c.char == -1 for c in ln[0][1])
        seq = _visual(ln) if rtl_line or any(c.char == -1 for _, cs, _ in ln for c in cs) else ln
        for i, (t, cs, w) in enumerate(seq):
            if i and _gap(text, seq[i - 1][0], t):
                x += space + extra
            x0 = x
            for c in cs:
                c.x, c.y, c.line, c.word, c.char = x, base - styles[c.style].baseline * size, li, len(wboxes), nchar
                x += c.adv
                nchar += 1
                clusters.append(c)
            wboxes.append(Box(x0, base - asc * big * 0.92, x - spacing * size, base + desc * big, text[t[0] : t[1]], li))
            del w
        y += step
    H = y if lines else lh
    lay = Layout(W, H, size, clusters, lboxes, wboxes, styles, truncated)
    lay.counts = {"char": nchar, "word": len(wboxes), "line": len(lboxes), "all": 1}
    return lay


def _gap(text: str, a: tuple[int, int], b: tuple[int, int]) -> bool:
    lo, hi = (a[1], b[0]) if a[1] <= b[0] else (b[1], a[0])
    return any(ch.isspace() for ch in text[lo:hi]) or hi > lo


def _visual(ln: list[Any]) -> list[Any]:
    """Order words visually for a line whose base direction is right-to-left (or mixed)."""
    is_rtl = [any(c.char == -1 for c in cs) for _, cs, _ in ln]
    base_rtl = is_rtl[0]
    runs: list[list[Any]] = []
    for item, r in zip(ln, is_rtl):
        if runs and runs[-1][0] == r:
            runs[-1][1].append(item)
        else:
            runs.append([r, [item]])
    ordered = [list(reversed(items)) if r else items for r, items in runs]
    return [i for run in (reversed(ordered) if base_rtl else ordered) for i in run]


def _wrap(shaped: list[Any], text: str, space: float, maxw: float | None, balance: bool) -> list[list[Any]]:
    if not shaped:
        return [[]]
    if maxw is None:
        return [shaped]

    def fill(limit: float) -> list[list[Any]]:
        out: list[list[Any]] = [[]]
        x = 0.0
        for s in shaped:
            g = space if out[-1] and _gap(text, out[-1][-1][0], s[0]) else 0.0
            if out[-1] and x + g + s[2] > limit + 0.01:
                out.append([s])
                x = s[2]
            else:
                out[-1].append(s)
                x += g + s[2]
        return out

    lines = fill(maxw)
    if balance and 1 < len(lines) <= 6:
        lo, hi = max(s[2] for s in shaped), maxw
        for _ in range(12):
            mid = (lo + hi) / 2
            if len(fill(mid)) <= len(lines):
                hi = mid
            else:
                lo = mid
        lines = fill(hi)
    return lines


def _bend(lay: Layout, spec: TextSpec, curve: float) -> None:
    if spec.path:
        meas = skia.PathMeasure(parse_path(spec.path), False)
        total = meas.getLength()
        start = {"left": 0.0, "justify": 0.0, "center": (total - lay.w) / 2, "right": total - lay.w}[spec.align]
        b0 = lay.lines[0].y1 if lay.lines else 0
        pts = []
        for c in lay.clusters:
            d = max(0.0, min(total, start + c.x + c.adv / 2))
            res = meas.getPosTan(d)
            if not res:
                continue
            p, t = res
            ang = math.atan2(t.y(), t.x())
            off = c.y - b0 + lay.size * 0.3
            c.rot = math.degrees(ang)
            c.x = p.x() - math.cos(ang) * c.adv / 2 - math.sin(ang) * off
            c.y = p.y() - math.sin(ang) * c.adv / 2 + math.cos(ang) * off
            c._path = None
            pts.append((p.x(), p.y()))
        lay.w = max((p[0] for p in pts), default=lay.w) + lay.size
        lay.h = max((p[1] for p in pts), default=lay.h) + lay.size
        return
    if not lay.clusters or abs(curve) < 0.1:
        return
    th = math.radians(abs(curve))
    R = lay.w / th
    sgn = 1 if curve > 0 else -1
    base = lay.clusters[0].y
    minx = miny = 1e9
    maxx = maxy = -1e9
    for c in lay.clusters:
        a = (c.x + c.adv / 2 - lay.w / 2) / R * sgn
        r = R - (c.y - base) * sgn
        cx, cy = math.sin(a) * r * sgn, (R - math.cos(a) * r) * sgn
        c.rot = math.degrees(a)
        c.x = cx - math.cos(a) * c.adv / 2
        c.y = cy - math.sin(a) * c.adv / 2
        for px, py in ((cx - lay.size * 0.6, cy - lay.size), (cx + lay.size * 0.6, cy + lay.size * 0.35)):
            minx, maxx, miny, maxy = min(minx, px), max(maxx, px), min(miny, py), max(maxy, py)
    for c in lay.clusters:
        c.x -= minx
        c.y -= miny
        c._path = None
    lay.w, lay.h = maxx - minx, maxy - miny
    lay.lines = [Box(0, 0, lay.w, lay.h)]


# --------------------------------------------------------------------------- painting


def text_pad(spec: TextSpec, ctx: EvalCtx, animated: bool, size: float) -> float:
    p = size * 0.35
    for s in spec.strokes:
        p = max(p, anim.max_abs(s.width) * 2 + s.blur * 2 + max(abs(s.dx), abs(s.dy)) + size * 0.2)
    for sh in [*spec.shadows, *([spec.glow] if spec.glow else [])]:
        p = max(p, anim.max_abs(sh.blur) * 2.2 + max(anim.max_abs(sh.dx), anim.max_abs(sh.dy)) + sh.spread + size * 0.2)
    if spec.box:
        p = max(p, max(spec.box.pad_x, spec.box.pad_y) + max(abs(spec.box.dx), abs(spec.box.dy)) + 8 + (anim.max_abs(spec.box.stroke.width) if spec.box.stroke else 0) + abs(spec.box.skew) * size * 0.02)
    if spec.extrude:
        p = max(p, float(spec.extrude.get("depth", 12)) + size * 0.3)
    if animated:
        p += size * 2.0
    return math.ceil(p)


def counted(spec: TextSpec, ctx: EvalCtx) -> float:
    """How far an animated number has come, 0..1, before easing."""
    c = spec.counter or {}
    return max(0.0, min(1.0, (ctx.own - float(c.get("start", 0))) / max(1e-6, float(c.get("duration", ctx.span)))))


def current_text(spec: TextSpec, ctx: EvalCtx) -> str:
    if not spec.counter:
        return spec.text
    c = spec.counter
    a, b = float(c.get("from", 0)), float(c.get("to", 100))
    if c.get("roll"):  # wheels: one number stands there until the next one does
        return _number(spec, b if counted(spec, ctx) > 0 else a)
    k = anim.ease_fn(c.get("ease", "out_cubic"))(counted(spec, ctx))
    return _number(spec, a + (b - a) * k)


def _number(spec: TextSpec, v: float) -> str:
    c = spec.counter or {}
    sep = str(c.get("sep", ","))
    s = f"{v:,.{int(c.get('decimals', 0))}f}".replace(",", "\0").replace(".", str(c.get("point", "," if sep == "." else "."))).replace("\0", sep)
    s = f"{c.get('prefix', '')}{s}{c.get('suffix', '')}"
    return spec.text.replace("{n}", s) if "{n}" in spec.text else s


def _groups(lay: Layout, unit: str) -> list[tuple[int, list[Cluster]]]:
    g: OrderedDict[int, list[Cluster]] = OrderedDict()
    for c in lay.clusters:
        g.setdefault(lay.unit_index(c, unit), []).append(c)
    return list(g.items())


def draw_text(
    cv: skia.Canvas,
    lay: Layout,
    spec: TextSpec,
    ctx: EvalCtx,
    mods: Callable[[int], Mod] | None = None,
    unit: str = "all",
    texture: Any = None,
) -> None:
    """Paint a layout at the canvas origin. ``mods`` gives the animation state of each unit."""
    units: list[tuple[list[Cluster], Mod, skia.Matrix | None]] = []
    for i, cs in _groups(lay, unit):
        m = mods(i) if mods else NEUTRAL
        if m.opacity <= 0.001 or (m.sx == 0 or m.sy == 0):
            continue
        mat = None
        if mods and not m.is_neutral():
            if unit == "char" or not lay.words:
                c = cs[0]
                bx = c.x + c.adv / 2
                by = c.y - c.size * 0.35
            else:
                b = lay.unit_box(unit, i)
                bx, by = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
            cosx = math.cos(math.radians(m.rx)) or 1e-3
            cosy = math.cos(math.radians(m.ry)) or 1e-3
            mat = skia.Matrix()
            mat.setTranslate(bx + m.x * lay.size, by + m.y * lay.size)
            mat.preRotate(m.rot)
            if m.skew:
                mat.preSkew(math.tan(math.radians(m.skew)), 0)
            mat.preScale(m.sx * cosy, m.sy * cosx)
            mat.preTranslate(-bx, -by)
        units.append((cs, m, mat))
    if not units and not spec.box:
        return

    if spec.box and lay.clusters:
        _draw_box(cv, lay, spec, ctx, units, mods, unit)

    # path per (unit, style), reused by every pass
    parts: list[tuple[skia.Path, Style, Mod, skia.Matrix | None, list[Cluster]]] = []
    emojis: list[tuple[Cluster, Mod, skia.Matrix | None]] = []
    for cs, m, mat in units:
        by_style: OrderedDict[int, list[Cluster]] = OrderedDict()
        for c in cs:
            if c.font.color:
                emojis.append((c, m, mat))
            else:
                by_style.setdefault(c.style, []).append(c)
        for si, group in by_style.items():
            p = skia.Path()
            for c in group:
                p.addPath(c.path())
            if mat is not None:
                q = skia.Path()
                p.transform(mat, q)
                p = q
            parts.append((p, lay.styles[si], m, mat, group))

    for st, box in _marks(lay, spec):
        r = skia.Rect.MakeLTRB(box.x0 - lay.size * 0.08, box.y0 + (box.y1 - box.y0) * 0.08, box.x1 + lay.size * 0.08, box.y1)
        cv.drawRoundRect(r, lay.size * 0.06, lay.size * 0.06, paint(parse_color(st.highlight)))

    solid = [q for q in parts if q[2].opacity >= 0.999]
    _paint(cv, lay, spec, ctx, solid, [e for e in emojis if e[1].opacity >= 0.999], texture)
    # A translucent unit is composited as a group so its outline never shows through its fill.
    faded: OrderedDict[int, tuple[Mod, list[Any], list[Any]]] = OrderedDict()
    for q in parts:
        if q[2].opacity < 0.999:
            faded.setdefault(id(q[2]), (q[2], [], []))[1].append(q)
    for e in emojis:
        if e[1].opacity < 0.999:
            faded.setdefault(id(e[1]), (e[1], [], []))[2].append(e)
    for m, ps, es in faded.values():
        full = replace(m, opacity=1.0)
        cv.saveLayerAlpha(None, int(m.opacity * 255 + 0.5))
        _paint(cv, lay, spec, ctx, [(q[0], q[1], full, q[3], q[4]) for q in ps], [(e[0], full, e[2]) for e in es], texture)
        cv.restore()


def _paint(cv: skia.Canvas, lay: Layout, spec: TextSpec, ctx: EvalCtx, parts: list[Any], emojis: list[Any], texture: Any) -> None:
    """Shadows, glow, depth, strokes and fill for units that share one opacity group."""
    base_strokes = spec.strokes
    fattest = max((anim.num(s.width, ctx) * (2 if s.position == "outside" else 1) for s in base_strokes), default=0.0)

    def shadow_pass(sh: Shadow, additive: bool = False) -> None:
        col = anim.color(sh.color, ctx)
        blur = anim.num(sh.blur, ctx)
        dx, dy = anim.num(sh.dx, ctx), anim.num(sh.dy, ctx)
        cv.save()
        cv.translate(dx, dy)
        for p, _st, m, _mat, _g in parts:
            pt = paint(col, m.opacity, blur=blur + m.blur)
            w = fattest + sh.spread * 2
            if w > 0:
                pt.setStyle(skia.Paint.kStrokeAndFill_Style)
                pt.setStrokeWidth(w)
                pt.setStrokeJoin(skia.Paint.kRound_Join)
            if additive:
                pt.setBlendMode(skia.BlendMode.kPlus)
            cv.drawPath(p, pt)
        cv.restore()

    for sh in spec.shadows:
        shadow_pass(sh)
    if spec.glow:
        g = spec.glow
        for k, a in ((1.0, 0.9), (0.45, 0.8), (0.18, 0.7)):
            c0 = anim.color(g.color, ctx)
            shadow_pass(Shadow(color=[c0[0], c0[1], c0[2], c0[3] * a], blur=anim.num(g.blur, ctx) * k, dx=g.dx, dy=g.dy if g.dy != 6.0 else 0.0, spread=g.spread), True)

    if spec.extrude:
        depth = float(spec.extrude.get("depth", 12))
        ang = math.radians(float(spec.extrude.get("angle", 45)))
        col = parse_color(spec.extrude.get("color", "#00000088"))
        n = max(1, int(depth))
        for i in range(n, 0, -1):
            cv.save()
            cv.translate(math.cos(ang) * depth * i / n, math.sin(ang) * depth * i / n)
            for p, _st, m, _mat, _g in parts:
                pt = paint(col, m.opacity)
                if fattest:
                    pt.setStyle(skia.Paint.kStrokeAndFill_Style)
                    pt.setStrokeWidth(fattest)
                    pt.setStrokeJoin(skia.Paint.kRound_Join)
                cv.drawPath(p, pt)
            cv.restore()

    for outer in (True, False):
        for p, st, m, _mat, _g in parts:
            strokes = st.strokes if st.strokes is not None else base_strokes
            for s in sorted(strokes, key=lambda s: -anim.num(s.width, ctx)):
                if (s.position != "inside") != outer:
                    continue
                w = anim.num(s.width, ctx)
                if w <= 0 or s.position == "inside":  # inside strokes are drawn after the fill
                    continue
                pt = paint(anim.color(s.color, ctx), m.opacity, stroke=w * (1 if s.position == "center" else 2), blur=s.blur + m.blur)
                cv.save()
                if s.dx or s.dy:
                    cv.translate(s.dx, s.dy)
                cv.drawPath(p, pt)
                cv.restore()
        if outer:
            _fill_pass(cv, lay, spec, ctx, parts, emojis, texture)
        else:
            for p, st, m, _mat, _g in parts:
                for s in st.strokes if st.strokes is not None else base_strokes:
                    if s.position == "inside":
                        cv.save()
                        cv.clipPath(p, True)
                        cv.drawPath(p, paint(anim.color(s.color, ctx), m.opacity, stroke=anim.num(s.width, ctx) * 2))
                        cv.restore()


def _marks(lay: Layout, spec: TextSpec) -> list[tuple[Style, Box]]:
    out: list[tuple[Style, Box]] = []
    if not any(s.highlight for s in lay.styles):
        return out
    for wi, w in enumerate(lay.words):
        cs = [c for c in lay.clusters if c.word == wi and lay.styles[c.style].highlight]
        if not cs:
            continue
        st = lay.styles[cs[0].style]
        b = Box(cs[0].x, w.y0, cs[-1].x + cs[-1].adv, w.y1, line=w.line)
        if out and out[-1][0].highlight == st.highlight and out[-1][1].line == w.line and b.x0 - out[-1][1].x1 < lay.size:
            out[-1][1].x1 = b.x1
        else:
            out.append((st, b))
    return out


def _fill_pass(cv: skia.Canvas, lay: Layout, spec: TextSpec, ctx: EvalCtx, parts: list[Any], emojis: list[Any], texture: Any) -> None:
    for p, st, m, mat, group in parts:
        col = m.color or st.color
        if m.bright:
            col = (min(1, col[0] + m.bright), min(1, col[1] + m.bright), min(1, col[2] + m.bright), col[3])
        pt = paint(col, m.opacity, blur=m.blur)
        g = st.gradient
        if texture is not None and m.color is None:
            pt.setShader(texture)
        elif g is not None and m.color is None:
            ang = anim.num(g.angle, ctx)
            if g.per == "block":
                rect = skia.Rect.MakeWH(lay.w, lay.h)
                pt.setShader(gradient_shader(g, rect, ang))
            elif g.per == "line":
                pt.setShader(gradient_shader(g, lay.lines[min(group[0].line, len(lay.lines) - 1)].rect, ang))
            else:
                for c in group:
                    q = c.path()
                    if mat is not None:
                        qq = skia.Path()
                        q.transform(mat, qq)
                        q = qq
                    pt.setShader(gradient_shader(g, q.getBounds(), ang))
                    cv.drawPath(q, pt)
                continue
            pt.setAlphaf(col[3] * m.opacity)
        cv.drawPath(p, pt)
        if st.underline or st.strike:
            for c in group:
                for on, off in ((st.underline, 0.12), (st.strike, -0.28)):
                    if on:
                        r = skia.Rect.MakeXYWH(c.x - 0.5, c.y + off * c.size, c.adv + 1, c.size * 0.065)
                        cv.save()
                        if mat is not None:
                            cv.concat(mat)
                        cv.drawRect(r, pt)
                        cv.restore()
    for c, m, mat in emojis:
        f = skia.Font(c.font.skia_face, c.size)
        f.setEmbeddedBitmaps(True)
        cv.save()
        if mat is not None:
            cv.concat(mat)
        if c.rot:
            cv.translate(c.x, c.y)
            cv.rotate(c.rot)
            cv.translate(-c.x, -c.y)
        b = skia.TextBlobBuilder()
        b.allocRunPos(f, [g[0] for g in c.glyphs], [skia.Point(c.x + g[1], c.y + g[2]) for g in c.glyphs])
        blob = b.make()
        pt = skia.Paint()
        pt.setAlphaf(max(0.0, min(1.0, m.opacity)))
        if m.blur > 0:
            pt.setImageFilter(skia.ImageFilters.Blur(m.blur / 2, m.blur / 2))
        if blob:
            cv.drawTextBlob(blob, 0, 0, pt)
        cv.restore()


def _draw_box(cv: skia.Canvas, lay: Layout, spec: TextSpec, ctx: EvalCtx, units: list[Any], mods: Any, unit: str) -> None:
    b = spec.box
    assert b is not None
    col = anim.color(b.color, ctx)
    op = max((m.opacity for _, m, _ in units), default=0.0) if unit != "all" else (units[0][1].opacity if units else 0.0)

    def one(r: skia.Rect, alpha: float, mat: skia.Matrix | None, fill: RGBA) -> None:
        r = skia.Rect.MakeLTRB(r.left() - b.pad_x + b.dx, r.top() - b.pad_y + b.dy, r.right() + b.pad_x + b.dx, r.bottom() + b.pad_y + b.dy)
        cv.save()
        if mat is not None:
            cv.concat(mat)
        if b.skew:
            cx, cy = r.centerX(), r.centerY()
            cv.translate(cx, cy)
            cv.skew(-math.tan(math.radians(b.skew)), 0)
            cv.translate(-cx, -cy)
        rad = min(b.radius, r.height() / 2, r.width() / 2)
        pt = paint(fill, alpha)
        if b.gradient:
            pt.setShader(gradient_shader(b.gradient, r))
            pt.setAlphaf(alpha)
        cv.drawRoundRect(r, rad, rad, pt)
        if b.stroke:
            cv.drawRoundRect(r, rad, rad, paint(anim.color(b.stroke.color, ctx), alpha, stroke=anim.num(b.stroke.width, ctx)))
        cv.restore()

    whole = units[0][2] if unit == "all" and units else None
    if b.mode == "block":
        one(skia.Rect.MakeLTRB(min((w.x0 for w in lay.words), default=0), min((w.y0 for w in lay.lines), default=0), max((w.x1 for w in lay.words), default=lay.w), max((w.y1 for w in lay.lines), default=lay.h)), op, whole, col)
    elif b.mode == "line":
        for i, ln in enumerate(lay.lines):
            if ln.x1 - ln.x0 < 1:
                continue
            if unit == "char" or b.grow:  # typed text: the box grows with the letters
                seen = [c for cs, q, _ in units for c in cs if c.line == i and q.opacity > 0.01]
                if not seen:
                    continue
                one(skia.Rect.MakeLTRB(ln.x0, ln.y0, max(c.x + c.adv for c in seen), ln.y1), op, None, col)
                continue
            m = next((u for u in units if u[0][0].line == i), None)
            one(ln.rect, (m[1].opacity if m and unit in ("line", "all") else op), m[2] if m and unit in ("line", "all") else None, col)
    else:
        for cs, m, mat in units:
            for wi in sorted({c.word for c in cs}):
                if unit in ("word", "all"):
                    one(lay.words[wi].rect, m.opacity, mat, m.box or col)


def render_text(
    spec: TextSpec, ctx: EvalCtx, k: float, mods: Callable[[int], Mod] | None = None, unit: str = "all", texture: Any = None, text: str | None = None, max_px: int = 8192
) -> tuple[np.ndarray, float, float, float]:
    """Paint to a premultiplied RGBA8 array. Returns (pixels, width, height, pad) with sizes in canvas px."""
    if spec.counter and spec.counter.get("roll") and text is None and unit == "all" and texture is None:
        ends = [layout_text(spec, ctx, _number(spec, float(spec.counter.get(q, d)))) for q, d in (("from", 0), ("to", 100))]
        size = min(q.size for q in ends)
        pad = text_pad(spec, ctx, False, size)
        k = min(k, max_px / max(1.0, max(q.w for q in ends) + 2 * pad))
        w = ends[0].w + (ends[1].w - ends[0].w) * anim.ease_fn(spec.counter.get("ease", "out_quart"))(counted(spec, ctx)) if ends[0].size == ends[1].size else max(q.w for q in ends)
        r = Raster(math.ceil((w + 2 * pad) * k), math.ceil((ends[1].h + 2 * pad) * k))
        r.canvas.scale(k, k)
        r.canvas.translate(pad, pad)
        lay = _roll(r.canvas, spec, ctx, size)
        return r.done(), lay.w, lay.h, pad
    lay = layout_text(spec, ctx, current_text(spec, ctx) if text is None else text)
    pad = text_pad(spec, ctx, mods is not None and unit != "all", lay.size)
    k = min(k, max_px / max(1.0, lay.w + 2 * pad), max_px / max(1.0, lay.h + 2 * pad))
    r = Raster(math.ceil((lay.w + 2 * pad) * k), math.ceil((lay.h + 2 * pad) * k))
    r.canvas.scale(k, k)
    r.canvas.translate(pad, pad)
    if spec.typewriter is not None:
        mods, unit = _typewriter(spec, lay, ctx, r.canvas)
    draw_text(r.canvas, lay, spec, ctx, mods, unit, texture)
    return r.done(), lay.w, lay.h, pad


Wheel = tuple[float, float, int | None, str]  # x of its middle, baseline, rank of a digit counted from the right, sign


def _wheels(lay: Layout, at: tuple[int, int]) -> dict[tuple[str, int], Wheel]:
    """The signs of a number by their place in it: digits from the right, so that the ones stay the ones when it gets longer."""
    out: dict[tuple[str, int], Wheel] = {}
    rank = 0
    for c in reversed(lay.clusters):
        inside = at[0] <= c.ci < at[1]
        digit = inside and c.text.isdigit()
        key = ("digit", rank) if digit else ("mark", rank) if inside else ("before", c.ci) if c.ci < at[0] else ("after", c.ci - at[1])
        out[key] = (c.x + c.adv / 2, c.y, rank if digit else None, c.text)
        rank += digit
    return out


def _roll(cv: skia.Canvas, spec: TextSpec, ctx: EvalCtx, size: float) -> Layout:
    """A number whose digits turn like wheels from one value to another. Every wheel goes the way the number goes, the right one furthest, and all
    stand on the last frame of the movement. Returns the layout of the moment, for its size."""
    c = spec.counter or {}
    a, b = float(c.get("from", 0)), float(c.get("to", 100))
    p, ease = counted(spec, ctx), anim.ease_fn(c.get("ease", "out_quart"))
    texts = [_number(spec, a), _number(spec, b)]
    lays = [layout_text(spec, ctx, t, size) for t in texts]
    digits = layout_text(spec.model_copy(update={"spans": [], "max_width": None}), ctx, "0123456789", size)
    glyph = {q.text: q for q in digits.clusters}

    def spot(i: int) -> tuple[int, int]:
        t = lays[i].clusters
        at = [q.ci for q in t if q.text.isdigit()]
        if "{n}" in spec.text:
            lo = spec.text.index("{n}")
            at = [q for q in at if lo <= q < len(texts[i]) - (len(spec.text) - lo - 3)]
        return (min(at), max(at) + 1) if at else (0, 0)

    was, now = (_wheels(lays[i], spot(i)) for i in (0, 1))
    k = ease(p)
    w = lays[0].w + (lays[1].w - lays[0].w) * k
    lay = replace(lays[1], w=w)
    up = 1 if b >= a else -1
    plain = spec.model_copy(update={"shadows": [], "glow": None, "box": None})
    cap = lay.size * 0.72
    step = 1 / ctx.fps / max(1e-6, float(c.get("duration", ctx.span)))

    def put(sign: str, x: float, y: float, alpha: float = 1.0) -> None:
        q = glyph.get(sign) or next((q for m in lays for q in m.clusters if q.text == sign), None)
        if q is None or alpha <= 0.004:
            return
        path = skia.Path()
        path.addPath(q.path(), x - q.x - q.adv / 2, y - q.y)
        _paint(cv, lay, plain, ctx, [(path, lay.styles[0], NEUTRAL, None, [q])], [], None) if alpha > 0.996 else _faded(cv, alpha, lambda: _paint(cv, lay, plain, ctx, [(path, lay.styles[0], NEUTRAL, None, [q])], [], None))

    shadow = None
    for sh in [*spec.shadows, *([spec.glow] if spec.glow else [])]:
        sigma = max(0.01, anim.num(sh.blur, ctx) / 2)
        shadow = skia.ImageFilters.DropShadow(anim.num(sh.dx, ctx), anim.num(sh.dy, ctx), sigma, sigma, skia.Color4f(*anim.color(sh.color, ctx)).toColor(), shadow)
    if shadow is not None:
        cv.saveLayer(None, skia.Paint(ImageFilter=shadow))
    for key in {**was, **now}:
        o, n = was.get(key), now.get(key)
        x0, x1 = (o[0] + (w - lays[0].w) / 2 if o else None), (n[0] + (w - lays[1].w) / 2 if n else None)
        x = x0 + (x1 - x0) * k if x0 is not None and x1 is not None else x0 if x1 is None else x1
        assert x is not None
        y = (n or o)[1]  # type: ignore[index]
        rank = (n or o)[2]  # type: ignore[index]
        seen = k if o is None else 1 - k if n is None else 1.0
        if rank is None:
            put((n or o)[3], x, y, seen)  # type: ignore[index]
            continue
        d0, d1 = (int(o[3]) if o else 0), (int(n[3]) if n else 0)
        turns = (1 if rank == 0 and abs(b - a) >= 10 else 0) + (1 if rank <= 1 and abs(b - a) >= 100 else 0)
        way = ((d1 - d0) * up) % 10 + 10 * turns
        if not way:
            put(str(d1), x, y, seen)
            continue
        last = max(0.55, 1 - 0.09 * rank)  # the left wheels stand first
        gap = cap * 1.55  # from one digit of a wheel to the next
        room = skia.Rect.MakeLTRB(x - lay.size, y - cap * 1.32, x + lay.size, y + cap * 0.32)
        cv.save()
        cv.clipRect(room)
        cv.saveLayer(None, skia.Paint(Alphaf=max(0.0, min(1.0, seen * 2 if o is None or n is None else 1.0))))
        speed = abs(ease(min(1.0, p / last)) - ease(max(0.0, min(1.0, (p - step) / last)))) * way
        blur = 1 if speed < 0.15 else 5 if speed < 0.6 else 12  # a wheel that turns fast is seen as a camera sees it
        for j in range(blur):
            pos = d0 + up * way * ease(max(0.0, min(1.0, (p - step * 0.5 * j / blur) / last)))
            low = math.floor(pos)
            if blur > 1:
                cv.saveLayer(None, skia.Paint(Alphaf=1 / blur, BlendMode=skia.BlendMode.kPlus))
            for q in (low, low + 1):
                if abs(q - pos) < 0.999:
                    put(str(q % 10), x, y + (q - pos) * gap)
            if blur > 1:
                cv.restore()
        edge = skia.Paint(BlendMode=skia.BlendMode.kDstIn)
        edge.setShader(skia.GradientShader.MakeLinear([skia.Point(0, room.top()), skia.Point(0, room.bottom())], [0x00FFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x00FFFFFF], [0.0, 0.17, 0.83, 1.0]))
        cv.drawRect(room.makeOutset(8, 8), edge)
        cv.restore()
        cv.restore()
    if shadow is not None:
        cv.restore()
    return lay


def _faded(cv: skia.Canvas, alpha: float, draw: Callable[[], None]) -> None:
    cv.saveLayerAlpha(None, int(alpha * 255 + 0.5))
    draw()
    cv.restore()


def _typewriter(spec: TextSpec, lay: Layout, ctx: EvalCtx, cv: skia.Canvas) -> tuple[Callable[[int], Mod], str]:
    tw = spec.typewriter or {}
    cps = float(tw.get("cps", 18))
    n = int(max(0.0, ctx.own - float(tw.get("start", 0))) * cps)
    if tw.get("cursor", True) and lay.clusters:
        done = n >= len(lay.clusters)
        if not done or (ctx.t * 1.6) % 1 < 0.55:
            c = lay.clusters[min(max(0, n - 1), len(lay.clusters) - 1)]
            x = c.x + (c.adv if n > 0 else 0) + lay.size * 0.05
            cv.drawRect(skia.Rect.MakeXYWH(x, c.y - lay.size * 0.78, lay.size * 0.07, lay.size * 0.95), paint(lay.styles[c.style].color))
    hidden = Mod(opacity=0.0)
    return (lambda i: NEUTRAL if i < n else hidden), "char"
