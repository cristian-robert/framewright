"""Charts drawn from their rows, frame by frame: measured, laid out for the room there is, and never cut off or drawn off scale."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from typing import Any

import numpy as np
import skia

from ..core import anim, locale
from ..core.anim import EvalCtx
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import ChartSpec, TextSpec
from ..library.chart_colors import LOOKS, Look, on, seen, series
from .skutil import Raster, paint
from .text import Layout, draw_text, layout_text

CAP = 0.727  # height of a capital, times the size
LEAST, SMALL = 32.0, 26.0  # smallest text and smallest print on a canvas with a short side of 1080
OTHER = {"en": "Other", "ro": "Altele", "de": "Andere", "fr": "Autres", "es": "Otros", "it": "Altri", "pt": "Outros", "nl": "Overig", "pl": "Inne", "hu": "Egyéb"}
REST = {"en": "Rest", "ro": "Rest", "de": "Rest", "fr": "Reste", "es": "Resto", "it": "Resto", "pt": "Resto", "nl": "Rest", "pl": "Reszta", "hu": "Maradék"}
GOAL = {"en": "Goal", "ro": "Țintă", "de": "Ziel", "fr": "Objectif", "es": "Objetivo", "it": "Obiettivo", "pt": "Meta", "nl": "Doel", "pl": "Cel", "hu": "Cél"}
CTX = EvalCtx()


class NoRoom(Exception):
    """This form does not fit at this text size."""


def word(table: dict[str, str], lang: str) -> str:
    return table[locale.language(lang).split("-")[0]]


# --------------------------------------------------------------------------- the data as it is shown


@dataclass
class Data:
    names: list[str]  # as in the rows
    shown: list[str]  # translated, dates in the language's form
    cols: list[str]
    heads: list[str]
    v: list[list[Any]]  # per row, per column
    dates: list[date] | None = None
    spec: ChartSpec = field(default_factory=ChartSpec)

    def column(self, j: int) -> list[float | None]:
        return [r[j] if isinstance(r[j], (int, float)) else None for r in self.v]

    def how(self, j: int) -> dict[str, Any]:
        """How numbers of a column are written: what the data says, then what was asked for all, then for this column."""
        f, c = self.spec.format, self.cols[j] if j < len(self.cols) else ""
        mine = {k: v for k, v in f.items() if not isinstance(v, dict)}
        own = f.get(c) if isinstance(f.get(c), dict) else {}
        d = dict(self.spec.formats.get(c, {}))
        for more in (mine, own):
            if any(k in more for k in ("money", "percent", "unit")):  # one kind of number at a time
                d = {k: v for k, v in d.items() if k == "decimals"}
            d |= more
        if d.get("money") and "decimals" not in mine and "decimals" not in own and d.get("decimals"):
            d["decimals"] = 2
        return d

    def say(self, v: float | None, j: int = 0, compact: bool = False, sign: bool = False, plain: bool = False, decimals: int | None = None, power: int = 0) -> str:
        if v is None:
            return "–"
        d = self.how(j)
        dec = int(d.get("decimals", 0)) if decimals is None else decimals
        if plain:
            return locale.number(v, self.spec.lang, dec, percent=bool(d.get("percent")), compact=compact, sign=sign, power=power)
        return locale.number(v, self.spec.lang, dec, str(d.get("money") or ""), bool(d.get("percent")), str(d.get("unit") or ""), compact, sign)


def _dates(names: list[str], lang: str) -> tuple[list[date], str] | None:
    got = locale.read_dates(list(names), lang)
    days = [d for d in got.days if d] if got else []
    return (days, got.fine) if got and len(days) == len(names) else None


def data_of(s: ChartSpec) -> Data:
    """Rows in the order and number they are drawn."""
    rows = [list(r) for r in s.rows]
    m = max((len(r) for r in rows), default=1) - 1
    rows = [r + [None] * (m + 1 - len(r)) for r in rows]
    names = [str(r[0]) for r in rows]
    when = _dates(names, s.lang)
    if when:
        ds, fine = when
        years = len({d.year for d in ds}) > 1
        shown = [locale.day(d, s.lang, years) if fine == "day" else locale.month_year(d, s.lang) if years or len(ds) == 1 or s.type == "race" else locale.month(d.month, s.lang) for d in ds]
        shown = [s.words.get(n, q) for n, q in zip(names, shown)]
    else:
        shown = [s.words.get(n, n) for n in names]
    cols = [str(c) for c in s.columns[1 : m + 1]] + ["value"] * (m + 1 - len(s.columns[: m + 1]))
    d = Data(names, shown, cols, [s.words.get(c, c) for c in cols], [r[1:] for r in rows], when[0] if when else None, s)
    order = list(range(len(rows)))
    key = lambda i: d.v[i][0] if d.v[i] and isinstance(d.v[i][0], (int, float)) else -math.inf  # noqa: E731
    if s.type in ("bar", "column", "donut", "table", "progress"):
        if s.sort != "none":
            order.sort(key=key, reverse=s.sort == "desc")
        if s.top and s.type != "donut" and len(order) > s.top:
            most = set(sorted(order, key=key, reverse=True)[: s.top])
            order = [i for i in order if i in most]
    if s.type == "line" or s.type == "area":
        if d.dates and d.dates != sorted(d.dates):
            order.sort(key=lambda i: d.dates[i] if d.dates else 0)
    if order != list(range(len(rows))):
        d.names, d.shown, d.v = [d.names[i] for i in order], [d.shown[i] for i in order], [d.v[i] for i in order]
        d.dates = [d.dates[i] for i in order] if d.dates else None
    return d


def find(d: Data, want: str | int | None, over: str = "rows") -> int | None:
    """The row or column a highlight means."""
    if want is None or want == "":
        return None
    keys, vals = (d.names, d.column(0) if d.cols else []) if over == "rows" else (d.cols, [next((v for v in reversed(d.column(j)) if v is not None), None) for j in range(len(d.cols))])
    n = len(keys)
    if isinstance(want, int) and not -n <= want < n and str(want) in keys:  # a year
        return keys.index(str(want))
    if isinstance(want, int) or (isinstance(want, str) and want.lstrip("-").isdigit() and want not in keys):
        i = int(want)
        return i % n if n and -n <= i < n else None
    w = str(want).strip().lower()
    if w in ("last", "first"):
        return n - 1 if w == "last" else 0
    if w in ("max", "min"):
        ok = [i for i in range(n) if vals[i] is not None]
        return (max if w == "max" else min)(ok, key=lambda i: vals[i] or 0) if ok else None
    words = d.shown if over == "rows" else d.heads
    hit = next((i for i in range(n) if w in (keys[i].strip().lower(), words[i].strip().lower())), None)
    if hit is None and over == "rows" and d.dates and (day := locale.read_date(w, d.spec.lang)):  # 24.12.2026 is 2026-12-24
        return d.dates.index(day[0]) if day[0] in d.dates else None
    return hit


def ticks(lo: float, hi: float, most: int) -> list[float]:
    """Round numbers that cover lo..hi, at most ``most`` of them if that is possible."""
    span = max(hi - lo, abs(hi) * 1e-9, 1e-9)
    raw = span / max(1, most - 1)
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10, 20, 25, 50):
        a, b = math.floor(lo / (p * m) + 1e-9), math.ceil(hi / (p * m) - 1e-9)
        if b - a + 1 <= max(2, most):
            break
    return [round(i * p * m, 10) for i in range(a, max(b, a + 1) + 1)]


def axis_form(ts: list[float]) -> tuple[int, int]:
    """How the numbers of an axis are written, all alike and none of them rounded: in thousands (1), millions (2) ..., and with how many decimals."""
    top = max(abs(t) for t in ts)
    needs = lambda k: next((n for n in range(11) if all(abs(round(t / k, n) - t / k) < 1e-9 * max(1.0, top / k) for t in ts)), 10)  # noqa: E731
    for power in (3, 2, 1) if top >= 9999.5 else ():
        if top >= 0.9995 * 1000**power and (dec := needs(1000**power)) <= 1:
            return power, dec
    return 0, needs(1)


def shares(vals: list[float], total: float) -> list[int]:
    """Whole percents that add up to 100."""
    raw = [v / total * 100 for v in vals]
    out = [math.floor(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: out[i] - raw[i])[: round(sum(raw)) - sum(out)]:
        out[i] += 1
    return out


# --------------------------------------------------------------------------- pen and clock


@dataclass
class Words:
    lay: Layout
    spec: TextSpec
    w: float
    h: float  # from the top of the first line's capitals to the last baseline
    lines: int


@dataclass
class Clock:
    """How far the chart has drawn itself. Parts are fractions of the intro."""

    t: float
    intro: float
    dur: float

    def part(self, a: float, b: float, ease: str = "out_cubic") -> float:
        if self.intro <= 0:
            return 1.0
        return anim.ease_fn(ease)(max(0.0, min(1.0, (self.t / self.intro - a) / max(1e-6, b - a))))

    def row(self, i: int, n: int, a: float = 0.12, long: float = 0.62) -> float:
        """The i-th of n marks: each starts a little after the one before, all end within the intro."""
        d = min(0.08, (1 - a - long) / max(1, n - 1))
        return self.part(a + d * i, a + d * i + long, "out_quart")


Draw = Callable[[skia.Canvas, float, float, Clock], None]


@dataclass
class Part:
    h: float
    draw: Draw


class Pen:
    def __init__(self, s: ChartSpec, look: Look, u: float, body: float):
        self.s, self.look, self.u, self.body = s, look, u, body
        self.small = max(SMALL * u, body * 0.76)
        self.notes: list[str] = []

    def text(self, t: str, size: float | None = None, weight: int = 500, w: float | None = None, head: bool = False, align: str = "left", lines: int | None = None, tight: float = 0.0, lh: float = 1.16) -> Words:
        z = size or self.body
        sp = TextSpec(text=t, font=(self.s.head_font or self.s.font) if head else self.s.font, weight=weight, size=z, align=align, max_width=w, line_height=lh, letter_spacing=tight, features=["tnum"], balance=lines is None or lines > 1)  # type: ignore[arg-type]
        lay = layout_text(sp, CTX, t)
        n = len(lay.lines)
        if lines and n > lines:
            raise NoRoom(f"{t!r} needs {n} lines")
        width = max((b.x1 - b.x0 for b in lay.lines), default=0.0)
        if w is not None and width > w + 1:
            raise NoRoom(f"{t!r} is wider than its place")
        return Words(lay, sp, width, z * CAP + (n - 1) * z * lh, n)

    def put(self, cv: skia.Canvas, q: Words, x: float, y: float, color: str | None = None, alpha: float = 1.0, align: str = "left") -> None:
        """Draw with the top of the first capitals at y. align: which side of the text x is."""
        if alpha <= 0.003 or not q.lay.clusters:
            return
        c = parse_color(color or self.look.ink)
        lay = replace(q.lay, styles=[replace(st, color=(c[0], c[1], c[2], c[3] * alpha)) for st in q.lay.styles])  # the layout itself is shared
        left = min((b.x0 for b in lay.lines), default=0.0)
        first = min(k.y for k in lay.clusters)
        cv.save()
        cv.translate(x - left - {"left": 0.0, "center": q.w / 2, "right": q.w}[align], y + float(q.spec.size) * CAP - first)
        draw_text(cv, lay, q.spec, CTX)
        cv.restore()

    def width(self, t: str, size: float | None = None, weight: int = 500, head: bool = False, tight: float = 0.0) -> float:
        return self.text(t, size, weight, head=head, tight=tight).w


def _rect(cv: skia.Canvas, x0: float, y0: float, x1: float, y1: float, color: str, alpha: float = 1.0, r: tuple[float, float, float, float] = (0, 0, 0, 0)) -> None:
    """r: corner radii top left, top right, bottom right, bottom left."""
    if x1 - x0 < 0.05 or y1 - y0 < 0.05:
        return
    lim = min(x1 - x0, y1 - y0) / (1 if sum(q > 0 for q in r) <= 2 else 2)
    rr = skia.RRect()
    rr.setRectRadii(skia.Rect.MakeLTRB(x0, y0, x1, y1), [skia.Point(min(q, lim), min(q, lim)) for q in r])
    cv.drawRRect(rr, paint(parse_color(color), alpha))


def _mix(a: str, b: str, k: float) -> str:
    x, y = parse_color(a), parse_color(b)
    return to_hex((x[0] + (y[0] - x[0]) * k, x[1] + (y[1] - x[1]) * k, x[2] + (y[2] - x[2]) * k, 1.0))


def _line(cv: skia.Canvas, x0: float, y0: float, x1: float, y1: float, color: str, w: float, alpha: float = 1.0, dash: tuple[float, float] | None = None) -> None:
    p = paint(parse_color(color), alpha, stroke=w, cap="butt")
    if dash:
        p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
    cv.drawLine(x0, y0, x1, y1, p)


def _dot(cv: skia.Canvas, x: float, y: float, r: float, color: str, ring: str, wide: float, alpha: float = 1.0) -> None:
    cv.drawCircle(x, y, r + wide, paint(parse_color(ring)[:3] + (1.0,), alpha))
    cv.drawCircle(x, y, r, paint(parse_color(color), alpha))


# --------------------------------------------------------------------------- the plan: head, body, foot


@dataclass
class Plan:
    w: float
    h: float
    draw: Callable[[skia.Canvas, Clock], None]
    notes: list[str]
    text: float  # size of the ordinary text, canvas px


def ground(s: ChartSpec) -> Look:
    """The colours around the data, worked out for the card if there is one."""
    base = LOOKS[s.theme]
    if s.panel or s.ground:
        c = parse_color(s.panel or s.ground)
        return replace(base, surface="#{:02X}{:02X}{:02X}".format(*(round(q * 255) for q in c[:3])))
    return base


def palette(s: ChartSpec, d: Data, look: Look, n: int) -> list[str]:
    given = [seen(c, look.surface) if i == 0 else c for i, c in enumerate(s.colors)]
    return series(n, given, look)


_plans: dict[str, Plan] = {}


def plan(s: ChartSpec, w: float, room: float, u: float) -> Plan:
    """Lay the chart out in a box w wide and at most ``room`` high; u is the canvas's short side / 1080. The text shrinks to its floor before
    anything is left out, and what is left out is named."""
    key = json.dumps([s.model_dump(mode="json", exclude={"intro", "file"}), round(w, 2), round(room, 2), round(u, 4)], sort_keys=True, default=str)
    if key in _plans:
        return _plans[key]
    d = data_of(s)
    look = ground(s)
    pad = min(56 * u, 0.06 * min(w, room)) if s.panel else 0.0
    best = min(52 * u, max(LEAST * u, min(w, room * 1.3) * 0.049)) * s.text_scale
    sizes = sorted({max(LEAST * u, best * (1 - 0.06 * i)) for i in range(8)}, reverse=True)
    out: Plan | None = None
    said: list[str] = []
    if s.type == "column":  # names that do not fit under columns: better the same numbers as bars than tiny print
        for body in [q for q in sizes if q > 0.8 * best] or sizes[:1]:
            try:
                out = _compose(Pen(s, look, u, body), d, w, room, pad, False)
                break
            except NoRoom:
                continue
        if out is None:
            s, d = s.model_copy(update={"type": "bar"}), replace(d, spec=d.spec.model_copy(update={"type": "bar"}))
            said = ["the names have no room under columns in this shape, so the same numbers are drawn as bars"]
    big = 1.0
    for big in (1.0, 1.25, 1.6, 2.0, 2.6, 3.5, 5.0, 8.0) if out is None else (1.0,):  # past the first: drawn on more room and made smaller, which is said
        for body in sizes if big == 1 and out is None else sizes[-1:] if out is None else []:
            try:
                out = _compose(Pen(s, look, u, body), d, w * big, room * big, pad, body == sizes[-1])
                break
            except NoRoom:
                continue
        if out:
            break
    if out is None:
        raise UserError("The chart has far more in it than its place can hold", "Give it fewer rows or columns, or a larger size")
    if big > 1:
        out = _shrunk(out, big, u)
    out.notes[:0] = said
    if len(_plans) > 200:
        _plans.clear()
    _plans[key] = out
    return out


def _shrunk(p: Plan, by: float, u: float) -> Plan:
    def draw(cv: skia.Canvas, c: Clock) -> None:
        cv.save()
        cv.scale(1 / by, 1 / by)
        p.draw(cv, c)
        cv.restore()

    return Plan(p.w / by, p.h / by, draw, [f"there is too much in it for this size: its text is only {p.text / by / u:.0f} px high on a phone-sized canvas, and it needs {LEAST:.0f}. Give it a larger size, fewer rows or shorter names", *p.notes], p.text / by)


def _compose(pen: Pen, d: Data, w: float, room: float, pad: float, last: bool) -> Plan:
    s, u, look, body = pen.s, pen.u, pen.look, pen.body
    inner = w - 2 * pad
    parts: list[tuple[float, Draw]] = []  # offset from the top of the content, what draws it
    y = 0.0
    single = s.type == "number" and len(d.cols) == 1

    def words(t: str, size: float, weight: int, color: str, lines: int, head: bool, a: float, b: float, tight: float = 0.0) -> float:
        first = not parts  # on the first frame there is something to read, not an empty picture
        for k in (1.0, 0.9, 0.8, 0.7, 0.62):
            try:
                q = pen.text(t, max(size * k, SMALL * u), weight, inner, head, lines=lines, tight=tight)
                break
            except NoRoom:
                if k == 0.62:
                    if not last:
                        raise
                    q = pen.text(t, max(size * k, SMALL * u), weight, inner, head, tight=tight)
        parts.append((y, lambda cv, x, yy, c, q=q, first=first: pen.put(cv, q, x, yy + (1 - c.part(a, b)) * 14 * u, color, 1.0 if first and not s.panel else c.part(a, b))))
        return q.h

    if s.title:
        y += words(s.title, body * (1.62 if not single else 1.25), 750, look.ink, 3, True, 0.0, 0.25, -0.015)
    if s.note:
        y += body * 0.85 if y else 0
        y += words(s.note, body, 450, look.soft, 3, False, 0.04, 0.3)
    if y:
        y += body * (1.15 if s.type not in ("number",) else 0.95)
    foot = pen.text(s.source, pen.small, 450, inner) if s.source and pen.width(s.source, pen.small, 450) <= inner else pen.text(s.source, pen.small, 450, inner, lines=None if last else 3) if s.source else None
    low = foot.h + body * 1.25 if foot else 0.0
    left = room - 2 * pad - y - low
    if left < 3 * body:
        raise NoRoom("the title leaves no room for the chart")
    part = BUILD[s.type](pen, d, inner, left, last)
    top = y
    h = min(room, y + part.h + low + 2 * pad)

    def draw(cv: skia.Canvas, c: Clock) -> None:
        if s.panel:
            k = c.part(0, 0.18)
            _rect(cv, 0, 0, w, h, s.panel, k, (30 * u,) * 4)
        for off, fn in parts:
            fn(cv, pad, pad + off, c)
        part.draw(cv, pad, pad + top, c)
        if foot:
            pen.put(cv, foot, pad, h - pad - foot.h, look.soft, c.part(0.3, 0.6))

    return Plan(w, h, draw, list(dict.fromkeys(pen.notes)), body)


def _legend(pen: Pen, names: list[str], colors: list[str], w: float) -> Part:
    """Swatch and name, in rows from the left."""
    b, u = pen.body, pen.u
    items = [pen.text(n, b * 0.92, 500, w - b) for n in names]
    rows: list[list[int]] = [[]]
    x = 0.0
    for i, q in enumerate(items):
        need = b * 0.9 + q.w + b * 0.9
        if rows[-1] and x + need - b * 0.9 > w:
            rows.append([])
            x = 0.0
        rows[-1].append(i)
        x += need
    line = b * 1.45
    h = line * len(rows) - line + b * CAP + b * 0.9

    def draw(cv: skia.Canvas, x0: float, y0: float, c: Clock) -> None:
        a = c.part(0.05, 0.3)
        for r, row in enumerate(rows):
            x = x0
            for i in row:
                z = b * 0.56
                cy = y0 + r * line + b * 0.92 * CAP / 2
                _rect(cv, x, cy - z / 2, x + z, cy + z / 2, colors[i], a, (5 * u,) * 4)
                pen.put(cv, items[i], x + b * 0.9, y0 + r * line, pen.look.ink, a)
                x += b * 0.9 + items[i].w + b * 0.9

    return Part(h, draw)


def _tones(pen: Pen, d: Data, rows: int) -> tuple[list[str], int | None, int | None]:
    """Colour per column (one column: the main colour), the highlighted row and the highlighted column."""
    s, look = pen.s, pen.look
    m = len(d.cols)
    if m == 1:
        return palette(s, d, look, 1), find(d, s.highlight), None
    j = find(d, s.highlight, "cols") if isinstance(s.highlight, str) and s.highlight not in ("last", "first") else None
    cols = palette(s, d, look, m)
    if j is not None:
        cols = [cols[0] if i == j else look.mute for i in range(m)]
    return cols, None if j is not None else find(d, s.highlight), j


def _partial(pen: Pen, d: Data, n: int) -> None:
    if holes := [f"{d.shown[i]} ({d.heads[j]})" for i in range(n) for j, v in enumerate(d.v[i]) if v is None]:
        pen.notes.append(f"these totals lack a number that is missing in the data: {', '.join(holes[:4])}{' ...' if len(holes) > 4 else ''}")


def _goal(pen: Pen, d: Data) -> Words | None:
    s = pen.s
    if s.goal is None:
        return None
    return pen.text(f"{s.goal_label or word(GOAL, s.lang)} {d.say(s.goal)}", pen.body * 0.9, 600)


# --------------------------------------------------------------------------- bars


def bars(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    n, m = len(d.v), len(d.cols)
    tone, hot, _ = _tones(pen, d, n)
    stack = s.stacked and m > 1
    leg = _legend(pen, d.heads, tone, w) if m > 1 else None
    goal = _goal(pen, d)
    y0 = (leg.h if leg else 0.0) + (goal.h + b * 0.5 if goal else 0.0)
    room -= y0
    names = [pen.width(q, weight=550) for q in d.shown]
    beside = max(names, default=0) <= 0.3 * w
    lanes = 1 if stack else m
    gap = 4 * u
    lab = 0.0 if beside else b * CAP + b * 0.42
    heads = [pen.text(q, weight=600 if i == hot else 550, w=None if beside else w, lines=1) for i, q in enumerate(d.shown)]
    least = lab + max(lanes * (20 * u if lanes == 1 else max(20 * u, b * CAP)) + (lanes - 1) * gap, b * CAP if beside else 0) + b * 0.55  # numbers side by side need a line each
    fits = max(1, int((room + b * 0.55) / least))
    if fits < n:
        if not last or fits < 4:
            raise NoRoom("too many rows")
        pen.notes.append(f"{n} rows, and {fits - 1} fit in this shape: the first {fits - 1} are shown. Use top=, last=, a table or a taller size")
        n = max(1, fits - 1)
    more = pen.text(f"+{len(d.v) - n}", weight=500) if n < len(d.v) else None
    full = room - (b * 1.3 if more else 0)
    thick = min(66 * u if lanes == 1 else 44 * u, (full / n - lab - b * 0.55 - (lanes - 1) * gap) / lanes if n > 1 else 66 * u)
    if beside and lanes == 1:
        thick = min(thick, full / n * 0.66)
    block = lab + lanes * thick + (lanes - 1) * gap
    pitch = min(full / n, block + max(b * 0.7, thick * (0.55 if beside else 0.6)))
    rows = d.v[:n]
    total = [sum(v for v in r if isinstance(v, (int, float))) for r in rows] if stack else []
    if stack:
        _partial(pen, d, n)
    nums = [v for r in rows for v in r if isinstance(v, (int, float))] if not stack else total
    lo, hi = min([0.0, *nums]), max([0.0, *nums, *([s.goal] if s.goal is not None else [])])
    hi = hi if hi > lo else lo + 1

    def label(v: float | None, j: int, short: bool) -> str:
        return d.say(v, j, compact=short)

    for short in ([s.compact] if s.compact is not None else [False, True]):
        wide = [pen.width(label(v, j, bool(short)), weight=700) for r in ([[t] for t in total] if stack else rows) for j, v in enumerate(r)]
        vw = max(wide, default=0.0) + b * 0.4
        if vw <= 0.34 * w:
            break
    neg = vw if lo < 0 else 0.0
    nw = (max(names, default=0) + b * 0.75) if beside else 0.0
    span = w - nw - vw - neg
    if span < (0.15 if last else 0.25) * w:
        raise NoRoom("names and numbers leave no room for bars")
    k = span / (hi - lo)
    zero = nw + neg - lo * k
    fade = [1.0 if hot is None or i == hot else 0.0 for i in range(n)]

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        if leg:
            leg.draw(cv, x, y, c)
        y += y0
        end = y + pitch * (n - 1) + block
        said: list[Callable[[], None]] = []  # numbers come last, over the target line

        def number(t: Words, tx: float, ty: float, color: str, alpha: float, align: str = "left") -> None:
            if goal and s.goal is not None:
                gx, x0 = x + zero + s.goal * k, tx - (t.w if align == "right" else 0)
                if x0 - b * 0.15 < gx < x0 + t.w + b * 0.15:
                    _rect(cv, x0 - b * 0.15, ty - b * 0.2, x0 + t.w + b * 0.15, ty + t.h + b * 0.2, look.surface, alpha, (6 * u,) * 4)
            pen.put(cv, t, tx, ty, color, alpha, align)

        for i, r in enumerate(rows):
            p = c.row(i, n)
            a = c.part(0.04 + 0.2 * i / n, 0.28 + 0.2 * i / n)
            top = y + pitch * i
            if beside:
                pen.put(cv, heads[i], x, top + (block - b * CAP) / 2, look.ink if fade[i] else look.soft, a)
            else:
                pen.put(cv, heads[i], x, top, look.ink if fade[i] else look.soft, a)
            yy = top + lab
            at = 0.0
            for j, v in enumerate(r):
                if not isinstance(v, (int, float)):
                    if not stack:
                        pen.put(cv, pen.text("–", weight=500), x + zero + b * 0.3, yy + (thick - b * CAP) / 2, look.soft, a)
                        yy += thick + gap
                    continue
                color = tone[j] if fade[i] or m > 1 else look.mute
                shade = 1.0 if fade[i] else (1.0 if m == 1 else 0.4)
                rr = min(9 * u, thick / 3)
                if stack:
                    x0, x1 = x + zero + at * k * p, x + zero + (at + v) * k * p
                    tip = all(not q for q in r[j + 1 :])
                    _rect(cv, x0 + (gap / 2 if j else 0), yy, x1, yy + thick, color, shade, (0, rr, rr, 0) if tip else (0, 0, 0, 0))
                    q = d.say(v, j, compact=bool(short))
                    if (x1 - x0) > pen.width(q, b * 0.86, 650) + b and thick > b * 1.05 and p > 0.98:
                        t = pen.text(q, b * 0.86, 650)
                        pen.put(cv, t, (x0 + x1) / 2, yy + (thick - b * 0.86 * CAP) / 2, on(color), 1.0, "center")
                    at += v
                    continue
                length = v * k * p
                if v >= 0:
                    _rect(cv, x + zero, yy, x + zero + length, yy + thick, color, shade, (0, rr, rr, 0))
                else:
                    _rect(cv, x + zero + length, yy, x + zero, yy + thick, color, shade, (rr, 0, 0, rr))
                t = pen.text(label(v * p if p < 1 else v, j, bool(short)), weight=700 if fade[i] else 600)
                said.append(partial(number, t, x + zero + length + (b * 0.4 if v >= 0 else -b * 0.4), yy + (thick - b * CAP) / 2, look.ink if fade[i] else look.soft, a, "left" if v >= 0 else "right"))
                yy += thick + gap
            if stack:
                t = pen.text(label(total[i] * p, 0, bool(short)), weight=700)
                said.append(partial(number, t, x + zero + total[i] * k * p + b * 0.4, yy + (thick - b * CAP) / 2, look.ink, a))
        a = c.part(0, 0.2)
        for i in range(n) if not beside else [0]:  # the zero line; names above the bars are not crossed by it
            z0, z1 = (y + pitch * i + lab, y + pitch * i + block) if not beside else (y, end)
            _line(cv, x + zero, z0 - 6 * u, x + zero, z0 + (z1 - z0) * a + 6 * u, look.axis, 2 * u, a)
        if goal and s.goal is not None:
            gx = x + zero + s.goal * k
            _line(cv, gx, y - b * 0.35, gx, end + 6 * u, look.ink, 3 * u, c.part(0.6, 0.85), (12 * u, 8 * u))
            pen.put(cv, goal, min(max(gx - goal.w / 2, x), x + w - goal.w), y - b * 0.5 - goal.h, look.ink, c.part(0.6, 0.85))
        for fn in said:
            fn()
        if more:
            pen.put(cv, more, x, end + b * 0.6, look.soft, c.part(0.6, 0.9))

    return Part(y0 + pitch * (n - 1) + block + (b * 0.6 + b * CAP if more else 0), draw)


# --------------------------------------------------------------------------- columns


def _gutter(pen: Pen, d: Data, lo: float, hi: float, h: float, most: int = 6) -> tuple[list[float], list[Words], float]:
    """Axis numbers, as many as have room, and how wide they are."""
    ts = ticks(lo, hi, max(2, min(most, int(h / (pen.body * 2.6)) + 1)))
    power, dec = axis_form(ts)
    lab = [pen.text(d.say(t, 0, plain=True, decimals=dec, power=power), pen.body * 0.86, 500) for t in ts]
    return ts, lab, max(q.w for q in lab) + pen.body * 0.55


def _thin(words: list[Words], xs: list[float], w: float, gap: float) -> list[int]:
    """Which names have room along an axis: every one, or every second, third ... counted from the newest, with even gaps."""
    n = len(words)

    def spot(i: int) -> tuple[float, float]:
        cx = min(max(xs[i], words[i].w / 2), w - words[i].w / 2)
        return cx - words[i].w / 2, cx + words[i].w / 2

    def fits(pick: list[int]) -> bool:
        s = [spot(i) for i in pick]
        return all(b[0] - a[1] >= gap for a, b in zip(s, s[1:]))

    if some := [i for i in range(n) if words[i].w > 0 and any(not q.w for q in words)]:  # only a few have a name at all
        return some
    ok = [q for step in range(1, n) if fits(q := list(range((n - 1) % step, n, step)))]
    if not ok:
        return [n - 1]
    most = max(len(q) for q in ok)
    ends = [q for q in ok if q[0] == 0 and len(q) >= min(most, max(3.0, 0.6 * most))]  # first and last both named, if that costs little
    return max(ends or ok, key=len)


def _below(pen: Pen, d: Data, slot: float, xs: list[float], w: float) -> tuple[list[Words | None], float]:
    """Names under the marks: all of them on up to two lines, or, when they follow each other in time, as many as have room."""
    n = len(d.shown)
    size = pen.body * 0.9
    runs = d.dates is not None or all(q.strip(" .%").isdigit() for q in d.names) or n > 14
    if not runs or n <= 14:
        for z in (size, max(LEAST * 0.9 * pen.u, size * 0.86)):
            try:
                got = [pen.text(q, z, 500, slot * 0.94, align="center", lines=2, lh=1.12) for q in d.shown]
                return list(got), max(q.h for q in got)
            except NoRoom:
                pass
    if not runs:
        raise NoRoom("names are wider than the columns")
    q0 = [pen.text(q, size, 500) for q in d.shown]
    keep = _thin(q0, xs, w, pen.body * 0.6)
    return [q if i in keep else None for i, q in enumerate(q0)], max(q.h for q in q0)


def columns(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    n, m = len(d.v), len(d.cols)
    tone, hot, _ = _tones(pen, d, n)
    stack = s.stacked and m > 1
    leg = _legend(pen, d.heads, tone, w) if m > 1 else None
    y0 = leg.h if leg else 0.0
    lanes = 1 if stack else m
    gap = 4 * u
    total = [sum(v for v in r if isinstance(v, (int, float))) for r in d.v] if stack else []
    if stack:
        _partial(pen, d, n)
    nums = [v for r in d.v for v in r if isinstance(v, (int, float))] if not stack else total
    lo, hi = min([0.0, *nums]), max([0.0, *nums, *([s.goal] if s.goal is not None else [])])
    hi = hi if hi > lo else lo + 1
    slot = w / n
    shown = [[t] for t in total] if stack else d.v
    size, short, all_named = b, False, False
    lane = (min(slot * 0.72, lanes * 104 * u + (lanes - 1) * gap) - (lanes - 1) * gap) / lanes
    for z in (b, b * 0.92, max(LEAST * u, b * 0.84)):
        for comp in ([s.compact] if s.compact is not None else [False, True]):
            wide = max((pen.width(d.say(v, j, compact=bool(comp)), z, 700) for r in shown for j, v in enumerate(r)), default=0)
            if wide <= (slot if lanes == 1 else lane + gap) - 8 * u:
                size, short, all_named = z, bool(comp), True
                break
        if all_named:
            break
    ts: list[float] = []
    lab: list[Words] = []
    side = 0.0
    if not all_named:  # too many for a number on each: an axis carries them, and one mark is named
        ts, lab, side = _gutter(pen, d, lo, hi, room - y0 - 2.4 * b)
        lo, hi = min(lo, ts[0]), max(hi, ts[-1])
        slot = (w - side) / n
        lane = (min(slot * 0.72, lanes * 104 * u + (lanes - 1) * gap) - (lanes - 1) * gap) / lanes
    if lane < 5 * u:
        raise NoRoom("too many columns")
    xs = [side + slot * (i + 0.5) for i in range(n)]
    names, below = _below(pen, d, slot, xs, w)
    named = hot if hot is not None else (max(range(n), key=lambda i: max([v for v in shown[i] if v is not None], default=-math.inf)) if not all_named else None)
    head = b * 1.35
    foot = below + b * 0.6
    ph = min(room - y0 - head - foot - (b * 1.2 if lo < 0 else 0), max(w * 0.78, 6 * b))
    if ph < (2 if last else 3.2) * b:
        raise NoRoom("columns would be too low")
    under = b * 1.2 if lo < 0 and all_named else 0.0
    k = ph / (hi - lo)
    goal = _goal(pen, d)
    tag: float | None = None
    if goal and s.goal is not None:  # its name goes where no column and no number stands in the way, from the left; else into a line above the plot
        high = [max([v for v in r if v is not None], default=0.0) * k + b * 0.42 + size * CAP for r in shown]
        clear = s.goal * k + b * 0.2
        for i in range(n):
            x0 = xs[i] - slot * 0.42
            under_it = [high[j] for j in range(n) if xs[j] + slot / 2 > x0 and xs[j] - slot / 2 < x0 + goal.w]
            if x0 + goal.w <= w and max(under_it, default=0.0) < clear:
                tag = x0
                break
        if tag is None:
            y0 += goal.h + b * 0.75
            ph = min(ph, room - y0 - head - foot - under)
            if ph < 2 * b:
                raise NoRoom("columns would be too low")
            k = ph / (hi - lo)

    def label(cv: skia.Canvas, t: Words, px: float, py: float, color: str, alpha: float) -> None:
        if goal and s.goal is not None:  # the target line does not run through a number
            gy = here[0] - s.goal * k
            if py - b * 0.2 < gy < py + t.h + b * 0.2:
                _rect(cv, px - t.w / 2 - b * 0.15, py - b * 0.2, px + t.w / 2 + b * 0.15, py + t.h + b * 0.2, look.surface, alpha, (6 * u,) * 4)
        pen.put(cv, t, px, py, color, alpha, "center")

    here = [0.0]

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        if leg:
            leg.draw(cv, x, y, c)
        top = y + y0 + head
        here[0] = top + hi * k
        zero = top + hi * k
        for t, q in zip(ts, lab):
            yy = zero - t * k
            if abs(t) > 1e-12:
                _line(cv, x + side, yy, x + w, yy, look.grid, 2 * u, c.part(0, 0.25))
            pen.put(cv, q, x + side - b * 0.55, yy - q.h / 2, look.soft, c.part(0, 0.25), "right")
        said: list[Callable[[], None]] = []  # labels come last, over the target line
        for i, r in enumerate(d.v):
            p = c.row(i, n)
            cx = x + xs[i]
            lit = hot is None or i == hot
            left = cx - (lanes * lane + (lanes - 1) * gap) / 2
            rr = min(9 * u, lane / 3)
            at = 0.0
            for j, v in enumerate(r):
                if not isinstance(v, (int, float)):
                    if not stack and all_named:
                        pen.put(cv, pen.text("–", size, 500), left + (lane + gap) * j + lane / 2, zero - b * CAP - b * 0.3, look.soft, p, "center")
                    continue
                color = tone[j] if lit or m > 1 else look.mute
                shade = 1.0 if lit or m == 1 else 0.4
                if stack:
                    y1, y2 = zero - (at + v) * k * p, zero - at * k * p
                    tip = all(not q for q in r[j + 1 :])
                    _rect(cv, left, y1, left + lane, y2 - (gap / 2 if j else 0), color, shade, (rr, rr, 0, 0) if tip else (0, 0, 0, 0))
                    q = d.say(v, j, compact=short)
                    if lane > pen.width(q, b * 0.84, 650) + b * 0.4 and y2 - y1 > b * 1.5 and p > 0.98:
                        pen.put(cv, pen.text(q, b * 0.84, 650), cx, (y1 + y2) / 2 - b * 0.84 * CAP / 2, on(color), 1.0, "center")
                    at += v
                    continue
                lx = left + (lane + gap) * j
                ty = zero - v * k * p
                if v >= 0:
                    _rect(cv, lx, ty, lx + lane, zero, color, shade, (rr, rr, 0, 0))
                else:
                    _rect(cv, lx, zero, lx + lane, ty, color, shade, (0, 0, rr, rr))
                if all_named or (i == named and m == 1):
                    t = pen.text(d.say(v * p if p < 1 else v, j, compact=short), size, 700 if lit else 600)
                    px = min(max(lx + lane / 2, x + t.w / 2), x + w - t.w / 2)
                    said.append(partial(label, cv, t, px, ty - b * 0.42 - size * CAP if v >= 0 else ty + b * 0.42, look.ink if lit else look.soft, min(1.0, p * 2)))
            if stack and all_named:
                t = pen.text(d.say(total[i] * p, 0, compact=short), size, 700)
                said.append(partial(label, cv, t, cx, zero - total[i] * k * p - b * 0.42 - size * CAP, look.ink, min(1.0, p * 2)))
            if q := names[i]:
                px = min(max(cx, x + q.w / 2), x + w - q.w / 2)
                pen.put(cv, q, px, top + ph + under + b * 0.6, look.ink if lit else look.soft, c.part(0.05, 0.3), "center")
        _line(cv, x + side, zero, x + side + (w - side) * c.part(0, 0.2), zero, look.axis, 2 * u)
        if goal and s.goal is not None:
            gy, a = zero - s.goal * k, c.part(0.6, 0.85)
            _line(cv, x + side, gy, x + w, gy, look.ink, 3 * u, a, (12 * u, 8 * u))
            for fn in said:
                fn()
            if tag is not None:
                pen.put(cv, goal, x + tag, gy - b * 0.4 - goal.h, look.ink, a)
            else:
                yy = y + (leg.h if leg else 0.0)
                _line(cv, x, yy + goal.h / 2, x + b * 1.5, yy + goal.h / 2, look.ink, 3 * u, a, (12 * u, 8 * u))
                pen.put(cv, goal, x + b * 1.9, yy, look.ink, a)
        else:
            for fn in said:
                fn()

    return Part(y0 + head + ph + under + foot, draw)


# --------------------------------------------------------------------------- lines and areas


def lines(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    n, m = len(d.v), len(d.cols)
    fill = s.type == "area"
    tone, hot, hotcol = _tones(pen, d, n)
    if m == 1:
        tone = [tone[0]]
    vals = [d.column(j) for j in range(m)]
    if fill and m > 1:  # areas on top of each other: each one is what it adds
        gone = [next((j for j in range(m) if vals[j][i] is None), None) for i in range(n)]
        if holes := [f"{d.shown[i]} ({d.heads[j]})" for i, j in enumerate(gone) if j is not None]:  # a part that is not known is not nothing, and moves all above it
            pen.notes.append(f"left open, because a number is missing: {', '.join(holes[:4])}{' ...' if len(holes) > 4 else ''}; type=line shows the others there")
        run = [0.0] * n
        for j in range(m):
            run = [a + (v or 0.0) for a, v in zip(run, vals[j])]
            vals[j] = [None if gone[i] is not None else q for i, q in enumerate(run)]
    nums = [v for q in vals for v in q if v is not None] + ([s.goal] if s.goal is not None else [])
    lo, hi = min(nums, default=0.0), max(nums, default=1.0)
    if fill:
        lo, hi = min(0.0, lo), max(0.0, hi)
    elif s.base is not None:
        lo = min(lo, s.base)
    elif lo >= 0 and (hi - lo) > 0.3 * hi:
        lo = 0.0
    if hi - lo < 1e-9:
        lo, hi = lo - max(1.0, abs(lo) * 0.1), hi + max(1.0, abs(hi) * 0.1)
    ends = [next(((i, v) for i, v in reversed(list(enumerate(q))) if v is not None), (0, 0.0)) for q in vals]
    raw_end = [d.column(j)[ends[j][0]] for j in range(m)]
    named = m > 1 and not (fill and m > 1)
    tags: list[tuple[Words, Words | None]] = []
    big = any(pen.width(d.say(raw_end[j], j), b * 1.1, 750) > 0.26 * w for j in range(m)) if s.compact is None else s.compact
    for j in range(m):
        tags.append((pen.text(d.say(raw_end[j], j, compact=bool(big)), b * (1.25 if m == 1 else 1.0), 750), pen.text(d.heads[j], b * 0.84, 500) if named else None))
    right = max(max(a.w, q.w if q else 0) for a, q in tags) + b * 0.75
    if named and right > 0.33 * w:
        named, tags = False, [(a, None) for a, _ in tags]
        right = max(a.w for a, _ in tags) + b * 0.75
    if fill and m > 1:
        tags = []
        right = b * 0.4
    leg = _legend(pen, d.heads, tone, w) if m > 1 and not named else None
    y0 = leg.h if leg else 0.0
    foot = b * 0.9 * CAP + b * 0.75
    above = b * (1.75 if hot is not None and m == 1 else 0.7)  # a highlighted point has its number over it
    ph = min(room - y0 - foot - above, max(w * 0.72, 7 * b))
    if ph < max((2.4 if last else 4) * b, sum(a.h + (q.h + b * 0.3 if q else 0) + b * 0.5 for a, q in tags) - b * 1.5):
        raise NoRoom("the plot would be too low")
    ts, lab, side = _gutter(pen, d, lo, hi, ph)
    if not fill and lo > 0 and ts[0] <= 0:
        lo = 0.0
    lo, hi = min(lo, ts[0]), max(hi, ts[-1])
    pw = w - side - right
    if pw < (0.15 if last else 0.35) * w:
        raise NoRoom("numbers leave no room for the line")
    if d.dates and n > 1 and d.dates[-1] > d.dates[0]:  # days lie as far apart as they are
        span = (d.dates[-1] - d.dates[0]).days
        fx = [(q - d.dates[0]).days / span for q in d.dates]
    else:
        fx = [i / max(1, n - 1) if n > 1 else 0.5 for i in range(n)]
    xs = [side + pw * f for f in fx]
    size = b * 0.9
    q0 = [pen.text(q, size, 500) for q in d.shown]
    names = [(i, q0[i]) for i in _thin(q0, xs, w, b * 0.7)]
    if any(q.w > w for _, q in names):
        raise NoRoom("a name is wider than the chart")
    if len(names) > 6:
        every = math.ceil((n - 1) / 5)
        names = [(i, q0[i]) for i in range((n - 1) % every, n, every)]
    if ts[0] > 0:
        pen.notes.append(f"the axis starts at {d.say(ts[0], 0)}, not at zero; base=0 shows it from zero")
    k = ph / (hi - lo)
    thick = (7 if m == 1 else 6) * u
    goal = _goal(pen, d)
    spot = hot if hot is not None and m == 1 else None

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        if leg:
            leg.draw(cv, x, y, c)
        top = y + y0 + above
        Y = lambda v: top + (hi - v) * k  # noqa: E731, N806
        a0 = c.part(0, 0.25)
        for t, q in zip(ts, lab):
            _line(cv, x + side, Y(t), x + side + pw, Y(t), look.axis if t == 0 else look.grid, 2 * u, a0)
            pen.put(cv, q, x + side - b * 0.55, Y(t) - q.h / 2, look.soft, a0, "right")
        for i, q in names:
            half = q.w / 2
            pen.put(cv, q, min(max(x + xs[i], x + half), x + w - half), top + ph + b * 0.75, look.soft, a0, "center")
        p = c.part(0.12, 0.92, "in_out_cubic")
        now = xs[0] + (xs[-1] - xs[0]) * p if n > 1 else xs[0]
        heads: list[tuple[float, float]] = []
        order = sorted(range(m), key=lambda j: (j == hotcol, -j))
        for j in order:
            runs: list[list[tuple[float, float, float]]] = [[]]
            for i in range(n):
                v = vals[j][i]
                if v is None:
                    runs.append([])
                    continue
                if xs[i] <= now + 1e-6:
                    runs[-1].append((xs[i], v, v))
                elif runs[-1] and i and vals[j][i - 1] is not None:
                    f = (now - xs[i - 1]) / max(1e-6, xs[i] - xs[i - 1])
                    q0_ = vals[j][i - 1] or 0.0
                    runs[-1].append((now, q0_ + (v - q0_) * f, 0.0))
                    break
                else:
                    break
            tip = next((r[-1] for r in reversed(runs) if r), None)
            heads.append((j, tip[1] if tip else 0.0))  # type: ignore[arg-type]
            for r in runs:
                if not r:
                    continue
                pts = [(x + q[0], Y(q[1])) for q in r]
                if fill and len(pts) > 1:
                    pb = skia.PathBuilder()
                    pb.moveTo(pts[0][0], Y(0) if not (m > 1 and j) else Y(_under(vals[j - 1], xs, r[0][0])))
                    for q in pts:
                        pb.lineTo(*q)
                    if m > 1 and j:
                        for q in reversed(r):
                            pb.lineTo(x + q[0], Y(_under(vals[j - 1], xs, q[0])))
                    else:
                        pb.lineTo(pts[-1][0], Y(0))
                    pb.close()
                    cv.drawPath(pb.detach(), paint(parse_color(tone[j]), 0.2 if m == 1 else 0.85))
                if len(pts) == 1:
                    _dot(cv, *pts[0], thick * 1.3, tone[j], look.surface, 3 * u, a0)
                elif not (fill and m > 1):
                    pb = skia.PathBuilder()
                    pb.moveTo(*pts[0])
                    for q in pts[1:]:
                        pb.lineTo(*q)
                    cv.drawPath(pb.detach(), paint(parse_color(tone[j]), stroke=thick * (1.25 if j == hotcol else 1)))
        if goal and s.goal is not None:
            a = c.part(0.6, 0.85)
            _line(cv, x + side, Y(s.goal), x + side + pw, Y(s.goal), look.ink, 3 * u, a, (12 * u, 8 * u))
            pen.put(cv, goal, x + side + b * 0.2, Y(s.goal) - goal.h - b * 0.35 if Y(s.goal) - goal.h - b * 0.4 > top - b * 0.7 else Y(s.goal) + b * 0.35, look.ink, a)
        if tags:
            where = dict(heads)
            done = p >= 0.9999
            ex = x + (now if done or n == 1 else now)
            spots = [(j, Y(where[j])) for j in range(m)]
            for j, yy in spots:
                if done and ends[j][0] < n - 1:
                    ex_j = x + xs[ends[j][0]]
                else:
                    ex_j = ex
                _dot(cv, ex_j, yy, thick * 1.55, tone[j], look.surface, 4 * u, a0)
            tall = [a.h + (q.h + b * 0.3 if q else 0) for a, q in tags]
            place = _spread([yy for _, yy in spots], tall, b * 0.5, top - b * 0.5, top + ph + b * 0.5)
            for (j, yy), py, (final, q), hh in zip(spots, place, tags, tall):
                j2 = j
                live = final if done else pen.text(d.say(where[j2], j2, compact=bool(big)), b * (1.25 if m == 1 else 1.0), 750)
                tx = ex + b * 0.6
                aa = c.part(0.14, 0.3)
                if abs(py - yy) > b * 0.4:
                    _line(cv, ex + thick * 2, yy, tx - b * 0.1, py, look.axis, 2 * u, aa)
                lit = hotcol is None or j == hotcol
                pen.put(cv, live, tx, py - hh / 2, look.ink if lit else look.soft, aa)
                if q:
                    pen.put(cv, q, tx, py - hh / 2 + live.h + b * 0.3, look.soft, aa)
        if spot is not None and spot < n and vals[0][spot] is not None and spot != ends[0][0] and now >= xs[spot]:
            v = vals[0][spot] or 0.0
            a = c.part(0.55, 0.8)
            sx, sy = x + xs[spot], Y(v)
            _dot(cv, sx, sy, thick * 1.55, tone[0], look.surface, 4 * u, a)
            t = pen.text(d.say(v, 0, compact=bool(big)), b * 1.1, 750)
            up = v >= max((q for q in (vals[0][max(0, spot - 1)], vals[0][min(n - 1, spot + 1)]) if q is not None), default=v)
            pen.put(cv, t, max(x + t.w / 2, min(max(sx, x + side + t.w / 2), x + side + pw - t.w / 2)), sy - b * 0.7 - t.h if up else sy + b * 0.7, look.ink, a, "center")

    return Part(y0 + above + ph + foot, draw)


def _under(v: list[float | None], xs: list[float], x: float) -> float:
    return float(np.interp(x, xs, [q or 0.0 for q in v]))


def _spread(ys: list[float], hs: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Centres of labels that want to be at ys, pushed apart just enough not to touch."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    at = lo
    for i in order:
        out[i] = max(ys[i], at + hs[i] / 2)
        at = out[i] + hs[i] / 2 + gap
    at = hi
    for i in reversed(order):
        out[i] = min(out[i], at - hs[i] / 2)
        at = out[i] - hs[i] / 2 - gap
    return out


# --------------------------------------------------------------------------- donut


def parts_of(d: Data) -> tuple[list[tuple[str, float, int | None]], float]:
    """Name, value and row of every part, small ones folded into one, and what the whole is."""
    s = d.spec
    got = [(d.shown[i], float(v), i) for i, v in enumerate(d.column(0)) if v]
    most = min(s.top or 6, 7)
    total = sum(q[1] for q in got)
    out: list[tuple[str, float, int | None]] = list(got)
    if len(got) > most:
        keep = {q[2] for q in sorted(got, key=lambda q: -q[1])[: most - 1 if s.top is None else most]}
        out = [q for q in got if q[2] in keep] + [(word(OTHER, s.lang), sum(q[1] for q in got if q[2] not in keep), None)]
    if d.how(0).get("percent") and total < 99.5:
        out.append((word(REST, s.lang), 100 - total, None))
        total = 100.0
    return out, total


def donut(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    got, total = parts_of(d)
    total = total or 1.0
    hot = find(d, s.highlight)
    real = [q for q in got if q[2] is not None]
    pal = palette(s, d, look, len(real))
    if hot is None:
        tone = [look.mute if i is None else pal[[q[2] for q in real].index(i)] for _, _, i in got]
    else:  # greys of their own, so that each part is still the one its name belongs to
        tone, g = [], 0
        for _, _, i in got:
            tone.append(pal[0] if i == hot else _mix(look.mute, look.surface, 0.45 * g / max(1, len(got) - 2)))
            g += i != hot
    pct = shares([q[1] for q in got], total)
    share = [locale.number(p, s.lang, percent=True) if p or not q[1] else "<" + locale.number(1, s.lang, percent=True) for p, q in zip(pct, got)]
    amounts = not d.how(0).get("percent")
    tall = w < 1.25 * room
    lw = w if tall else w * 0.5
    sw = max(pen.width(q, weight=700) for q in share)
    aw = max((pen.width(d.say(q[1]), b * 0.9, 500) for q in got), default=0) + b * 0.8 if amounts else 0.0
    if aw and b * 1.1 + max(pen.width(q[0], weight=550) for q in got) + aw + sw + b * 0.8 > lw:
        amounts, aw = False, 0.0
    names = [pen.text(q[0], weight=700 if q[2] == hot and hot is not None else 550, w=lw - b * 1.1 - aw - sw - b * 0.6, lines=2 if not last else None) for q in got]
    row = [max(b * 1.75, q.h + b * 0.95) for q in names]
    lh = sum(row)
    if tall:
        dia = min(w * 0.78, room - lh - b * 1.1, 760 * u)
    else:
        dia = min(w * 0.44, room, 820 * u)
    if dia < (3 if last else 5.5) * b or (not tall and lh > room):
        raise NoRoom("the ring would be too small")
    ring = dia * 0.17
    key = next((i for i, q in enumerate(got) if q[2] == hot and hot is not None), None)
    centre = share[key] if key is not None else (d.say(sum(q[1] for q in got), 0) if amounts or not d.how(0).get("percent") else "")
    hole = dia - 2 * ring - b * 0.9
    mid = None
    if centre:
        z = dia * 0.2
        while z > LEAST * u * 0.9 and pen.width(centre, z, 750, True, -0.02) > hole * 0.86:
            z *= 0.92
        mid = pen.text(centre, z, 750, head=True, tight=-0.02) if pen.width(centre, z, 750, True, -0.02) <= hole else None
    under = None
    if mid and key is not None:
        try:
            under = pen.text(got[key][0], max(LEAST * u * 0.9, b * 0.86), 500, hole * 0.74, align="center", lines=2)
        except NoRoom:
            under = None
    h = dia + b * 1.1 + lh - row[-1] + names[-1].h if tall else max(dia, lh)

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        cx = x + (w / 2 if tall else dia / 2 + (w * 0.44 - dia) / 2)
        cy = y + (dia / 2 if tall else h / 2)
        r = dia / 2 - ring / 2
        p = c.part(0.08, 0.85, "in_out_cubic")
        gap = math.degrees(4 * u / r) if len(got) > 1 else 0.0
        at = -90.0
        oval = skia.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r)
        for (_, v, _), color in zip(got, tone):
            sweep = v / total * 360 * p
            if sweep > gap:
                cv.drawArc(oval, at + gap / 2, min(359.99, sweep - gap) if len(got) > 1 else min(359.99, sweep), False, paint(parse_color(color), stroke=ring, cap="butt"))
            at += sweep
        if mid:
            a = c.part(0.35, 0.65)
            hh = mid.h + (under.h + b * 0.55 if under else 0)
            pen.put(cv, mid, cx, cy - hh / 2, look.ink, a, "center")
            if under:
                pen.put(cv, under, cx, cy - hh / 2 + mid.h + b * 0.55, look.soft, a, "center")
        lx, ly = (x, y + dia + b * 1.1) if tall else (x + w - lw, y + (h - lh) / 2 + (row[0] - names[0].h) / 2)
        for i, q in enumerate(names):
            a = c.part(0.15 + 0.4 * i / len(names), 0.45 + 0.4 * i / len(names))
            lit = hot is None or got[i][2] == hot
            z = b * 0.56
            _rect(cv, lx, ly + b * CAP / 2 - z / 2, lx + z, ly + b * CAP / 2 + z / 2, tone[i], a, (5 * u,) * 4)
            pen.put(cv, q, lx + b * 1.1, ly, look.ink if lit else look.soft, a)
            pen.put(cv, pen.text(share[i], weight=700), lx + lw, ly, look.ink if lit else look.soft, a, "right")
            if amounts:
                pen.put(cv, pen.text(d.say(got[i][1]), b * 0.9, 500), lx + lw - sw - b * 0.8, ly + b * 0.1 * CAP, look.soft, a, "right")
            ly += row[i]

    return Part(h, draw)


# --------------------------------------------------------------------------- progress


def goals(d: Data) -> list[float | None]:
    """What is 100 % for every row."""
    s = d.spec
    if len(d.cols) > 1:
        return d.column(1)
    one = s.goal if s.goal is not None else 100.0 if d.how(0).get("percent") else None
    return [one] * len(d.v)


def progress(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    n = len(d.v)
    aim = goals(d)
    val = d.column(0)
    ratio = [(v or 0.0) / g if g else 0.0 for v, g in zip(val, aim)]
    tone, hot, _ = palette(s, d, look, 1), find(d, s.highlight), None
    percent = bool(d.how(0).get("percent"))

    def right(i: int, p: float) -> str:
        v = val[i]
        if v is None:
            return "–"
        if percent and aim[i] == 100:
            return d.say(v * p if p < 1 else v)
        return f"{d.say(v * p if p < 1 else v)} / {d.say(aim[i])}"

    if s.ring and n == 1:
        dia = min(w * 0.74, room, 720 * u)
        if not s.title or d.shown[0] != "1":
            name = d.shown[0] if d.shown[0] not in ("1", "value") else ""
        else:
            name = ""
        ring = dia * 0.12
        z = dia * 0.25
        share = locale.number(ratio[0] * 100, s.lang, 0, percent=True)
        while pen.width(share, z, 750, True, -0.03) > (dia - 2 * ring) * 0.8:
            z *= 0.94
        sub = "" if percent and aim[0] == 100 else right(0, 1.0)
        lines_ = [q for q in (sub, name) if q]
        small = [pen.text(q, max(LEAST * u * 0.9, b * 0.9), 500, (dia - 2 * ring) * 0.78, align="center", lines=2 if not last else None) for q in lines_]

        def draw_ring(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
            cx, cy, r = x + w / 2, y + dia / 2, dia / 2 - ring / 2
            oval = skia.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r)
            p = c.part(0.05, 0.95, "in_out_cubic")
            cv.drawArc(oval, 0, 359.99, False, paint(parse_color(tone[0]), 0.22 * c.part(0, 0.2), stroke=ring))
            cv.drawArc(oval, -90, min(359.99, 360 * max(0.0, min(1.0, ratio[0])) * p), False, paint(parse_color(tone[0]), stroke=ring))
            t = pen.text(locale.number(ratio[0] * 100 * p, s.lang, 0, percent=True), z, 750, head=True, tight=-0.03)
            hh = t.h + sum(q.h + b * 0.5 for q in small)
            pen.put(cv, t, cx, cy - hh / 2, look.ink, c.part(0, 0.2), "center")
            yy = cy - hh / 2 + t.h + b * 0.5
            for q in small:
                pen.put(cv, q, cx, yy, look.soft, c.part(0.2, 0.5), "center")
                yy += q.h + b * 0.5

        return Part(dia, draw_ring)

    top = max(1.0, *ratio)
    rw = [pen.width(right(i, 1.0), weight=700) for i in range(n)]
    names = [pen.text(q if q not in ("1", "value") else "", weight=550, w=w - rw[i] - b * 0.8, lines=2 if not last else None) for i, q in enumerate(d.shown)]
    heads = [max(q.h, b * CAP) for q in names]
    thick = min(44 * u, max(18 * u, (room - sum(heads) - n * b * 1.35) / n))
    h = sum(heads) + n * (b * 0.5 + thick) + (n - 1) * b * 0.95
    if h > room:
        if not last:
            raise NoRoom("too many bars")
        fits = int(room / (h / n))
        if fits < 2:
            raise NoRoom("no place for two bars")
        pen.notes.append(f"{n} rows, and {fits} fit in this shape: the first {fits} are shown")
        n = fits
        h = sum(heads[:n]) + n * (b * 0.5 + thick) + (n - 1) * b * 0.95

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        for i in range(n):
            p, a = c.row(i, n), c.part(0.03 + 0.2 * i / n, 0.27 + 0.2 * i / n)
            lit = hot is None or i == hot
            color = tone[0] if lit else look.mute
            pen.put(cv, names[i], x, y, look.ink if lit else look.soft, a)
            pen.put(cv, pen.text(right(i, p), weight=700), x + w, y, look.ink if lit else look.soft, a, "right")
            y += heads[i] + b * 0.5
            full = w / top
            _rect(cv, x, y, x + full, y + thick, color, 0.24 * a, (thick / 2,) * 4)
            _rect(cv, x, y, x + max(0.0, w * ratio[i] / top * p), y + thick, color, 1.0, (thick / 2,) * 4)
            if top > 1:  # beyond the goal: a mark says where 100 % was
                _line(cv, x + full, y - 6 * u, x + full, y + thick + 6 * u, look.ink, 3 * u, a)
            y += thick + b * 0.95

    return Part(h, draw)


# --------------------------------------------------------------------------- numbers


def change(d: Data, j: int) -> tuple[float, str] | None:
    """How a figure moved: its direction and the words for it. Percent of percent would mislead, so those are given in points."""
    s = d.spec
    v = d.column(j)
    was = s.previous if s.previous is not None and len(d.cols) == 1 else v[-2] if len(v) > 1 else None
    now = v[-1] if v else None
    if now is None or was is None:
        return None
    if d.how(j).get("percent"):
        pts = "p.p." if locale.language(s.lang) == "ro" else "pp"
        diff = round(now - was, 1)
        return diff, locale.number(diff, s.lang, 0 if float(diff).is_integer() else 1, unit=pts, sign=True)
    if was == 0 or (was < 0) != (now < 0):
        return now - was, d.say(now - was, j, sign=True)
    r = (now - was) / abs(was) * 100
    return r, locale.number(r, s.lang, 0 if abs(r) >= 100 or abs(r - round(r)) < 0.05 else 1, percent=True, sign=True)


def numbers(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    m = len(d.cols)
    main = palette(s, d, look, 1)[0]
    now = [d.column(j)[-1] for j in range(m)]
    if open_ := [d.heads[j] for j in range(m) if now[j] is None]:
        pen.notes.append(f"no number for {d.shown[-1]}, the newest row: {', '.join(open_)}")
    moved = [change(d, j) for j in range(m)]
    side = m > 1 and w > 1.25 * room
    gap = b * 1.6
    cw = (w - gap * (m - 1)) / m if side else w
    ws = [cw] * m
    hist = [q for q in d.column(0) if q is not None] if m == 1 else []
    trend = d.column(0) if len(hist) >= 4 and min(hist) >= 0 else []
    named = m > 1
    names = [pen.text(d.heads[j], b, 550, cw, lines=2 if not last else None) if named else None for j in range(m)]
    beside = bool(s.versus) and all(0.92 * b + pen.width(q[1], weight=700) + b * 0.4 + pen.width(s.versus, weight=450) <= cw for q in moved if q)
    below = pen.text(s.versus, b * 0.86, 450, cw, lines=2 if not last else None) if s.versus and not beside and any(moved) else None
    rest = (max((q.h for q in names if q), default=0) + b * 0.6 if named else 0) + (b * 1.5 if any(moved) else 0) + (b * 0.2) + (below.h + b * 0.5 if below else 0)
    chart = min(room * 0.34, w * 0.3) if trend else 0.0
    each = (room - (0 if side else gap * (m - 1))) / (1 if side else m) - rest - (chart + b if trend else 0)
    if each < b * 1.3:
        raise NoRoom("too many figures")
    z = min(each / CAP, (300 if m == 1 else 190) * u, w * 0.34)
    short = bool(s.compact)

    def widest(j: int) -> float:
        """Also while it counts up: 45.7K is wider than the 46K it ends on."""
        v = now[j]
        return max(pen.width(d.say(None if v is None else v * q, j, compact=short), z, 780, True, -0.03) for q in (1, 0.987, 0.888))

    def fits() -> bool:
        nonlocal ws
        if not side:
            return max(widest(j) for j in range(m)) <= cw
        need = [max(widest(j), pen.width(moved[j][1], weight=700) + b if moved[j] else 0.0) for j in range(m)]  # type: ignore[index]
        spare = w - gap * (m - 1) - sum(need)
        ws = [q + spare / m for q in need]
        return spare >= 0

    while not fits():
        z *= 0.96
        if z <= b * 1.9 and s.compact is None and not short:
            short, z = True, min(each / CAP, 190 * u)
        elif z <= b * 1.2:
            raise NoRoom("the number is too long")
    if side and any(q and q.w > ws[j] for j, q in enumerate(names)):
        raise NoRoom("the names are too long")
    left = [sum(ws[:j]) + gap * j for j in range(m)] if side else [0.0] * m
    one = z * CAP + rest
    h = (one if side else one * m + gap * (m - 1)) + (chart + b * 0.9 if trend else 0)

    def tone(v: float, j: int) -> str:
        good = s.good.get(d.cols[j], "none") if isinstance(s.good, dict) else s.good
        if good == "none" or v == 0:
            return look.ink
        return look.up if (v > 0) == (good == "up") else look.down

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        for j in range(m):
            fx, fy = (x + left[j], y) if side else (x, y + (one + gap) * j)
            if j and side:
                _line(cv, fx - gap / 2, y, fx - gap / 2, y + one, look.grid, 2 * u, c.part(0, 0.3))
            elif j:
                _line(cv, x, fy - gap / 2, x + w * c.part(0, 0.4), fy - gap / 2, look.grid, 2 * u)
            p = c.part(0.06 * j, 0.7 + 0.06 * j, "out_quart")
            a = c.part(0.06 * j, 0.2 + 0.06 * j)
            if q := names[j]:
                pen.put(cv, q, fx, fy, look.soft, a)
                fy += max(r.h for r in names if r) + b * 0.6
            v = now[j]
            pen.put(cv, pen.text(d.say(v * p if v is not None and p < 1 else v, j, compact=short), z, 780, head=True, tight=-0.03), fx - z * 0.03, fy, main if m == 1 and s.colors else look.ink, a)
            fy += z * CAP + b * 0.75
            if mv := moved[j]:
                a = c.part(0.45, 0.75)
                val, txt = mv
                r = b * 0.34
                color = tone(val, j)
                if val:
                    t = skia.PathBuilder()
                    yy, up = fy + b * CAP / 2, 1 if val > 0 else -1
                    t.moveTo(fx, yy + r * 0.8 * up)
                    t.lineTo(fx + 2 * r, yy + r * 0.8 * up)
                    t.lineTo(fx + r, yy - r * 0.9 * up)
                    t.close()
                    cv.drawPath(t.detach(), paint(parse_color(color), a))
                q = pen.text(txt, weight=700)
                pen.put(cv, q, fx + (2.7 * r if val else 0), fy, color, a)
                if below:
                    pen.put(cv, below, fx, fy + b * CAP + b * 0.5, look.soft, a)
                elif s.versus:
                    pen.put(cv, pen.text(s.versus, weight=450), fx + (2.7 * r if val else 0) + q.w + b * 0.4, fy, look.soft, a)
        if trend:  # small columns from zero, the current one in colour
            base, n = y + h, len(trend)
            step = min(w / n, 120 * u)
            top = max(hist) or 1.0
            for i, v in enumerate(trend):
                if v is None:
                    continue
                bw = min(step * 0.7, 70 * u)
                hh = max(2 * u, chart * v / top) * c.row(i, n, 0.25)
                rr = min(7 * u, bw / 3)
                _rect(cv, x + step * i, base - hh, x + step * i + bw, base, main if i == n - 1 else look.mute, 1.0, (rr, rr, 0, 0))

    if s.versus and not any(moved):
        pen.notes.append("versus is not shown: there is no earlier number to compare with")
    return Part(h, draw)


# --------------------------------------------------------------------------- table


def grid(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    n, m = len(d.v), len(d.cols)
    main = palette(s, d, look, 1)[0]
    hot = find(d, s.highlight)
    hotcol = find(d, s.highlight, "cols") if hot is None and isinstance(s.highlight, str) else None
    nums = [any(isinstance(r[j], (int, float)) for r in d.v) for j in range(m)]
    say = lambda v, j: d.say(v, j, compact=bool(s.compact)) if v is None or isinstance(v, (int, float)) else str(d.spec.words.get(v, v))  # noqa: E731
    cells = [[say(r[j], j) for j in range(m)] for r in d.v]
    first = "" if s.columns[:1] in (["name"], []) else s.words.get(s.columns[0], s.columns[0])
    gap = b * 0.9
    cw = [max([pen.width(d.heads[j], b * 0.86, 600), *(pen.width(r[j], weight=700) for r in cells)]) for j in range(m)]
    drop = 0
    room_first = w - sum(cw) - gap * m
    need = min(max(pen.width(q, weight=600) for q in d.shown), w * 0.32)
    if room_first < need:
        for j in range(m):  # long words in a column wrap before anything goes
            if not nums[j] or len(d.heads[j].split()) > 1:
                cw[j] = min(cw[j], max(w * 0.24, max((pen.width(q, weight=700) for r in cells for q in r[j].split()), default=0) if not nums[j] else max(pen.width(r[j], weight=700) for r in cells)))
        room_first = w - sum(cw) - gap * m
    if room_first < need:
        if not last:
            raise NoRoom("columns are too wide")
        while m - drop > 1 and w - sum(cw[: m - drop]) - gap * (m - drop) < need:
            drop += 1
        pen.notes.append(f"{drop} of {m} columns have no room in this shape ({', '.join(d.heads[m - drop :])}); choose with values=[...] or make it wider")
        m -= drop
        room_first = w - sum(cw[:m]) - gap * m
    names = [pen.text(q, weight=600, w=room_first, lines=2 if not last else None) for q in d.shown]
    texts = [[pen.text(r[j], weight=700 if j == hotcol else 550, w=cw[j] + 2, align="right" if nums[j] else "left", lines=3 if not last else None) for j in range(m)] for r in cells]
    head = [pen.text(d.heads[j], b * 0.86, 600, cw[j] + 2, align="right" if nums[j] else "left", lines=2 if not last else None) for j in range(m)]
    corner = pen.text(first, b * 0.86, 600, room_first, lines=2 if not last else None) if first else None
    hh = max([q.h for q in head] + ([corner.h] if corner else [])) + b * 0.75
    tall = [max(names[i].h, *(q.h for q in texts[i])) if m else names[i].h for i in range(n)]
    air = min(b * 1.5, (room - hh - sum(tall)) / n)
    if air < b * 0.75:
        if not last:
            raise NoRoom("too many rows")
        fits, used = 0, hh + b * 1.2
        for q in tall:
            if used + q + b * 0.75 > room:
                break
            used += q + b * 0.75
            fits += 1
        if fits < 2:
            raise NoRoom("no place for two rows")
        air = b * 0.75
        pen.notes.append(f"{n} rows, and {fits} fit in this shape: the first {fits} are shown. Use top=, last= or several charts")
        n = max(1, fits)
    more = pen.text(f"+{len(d.v) - n}", weight=500) if n < len(d.v) else None
    right = [w - sum(cw[j + 1 : m]) - gap * (m - 1 - j) for j in range(m)]
    h = hh + sum(tall[:n]) + air * n + (b * 1.1 if more else 0)

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        a = c.part(0, 0.25)
        if corner:
            pen.put(cv, corner, x, y + hh - b * 0.75 - corner.h, look.soft, a)
        for j, q in enumerate(head):
            pen.put(cv, q, x + right[j] - (0 if nums[j] else cw[j]), y + hh - b * 0.75 - q.h, look.ink if j == hotcol else look.soft, a, "right" if nums[j] else "left")
        _line(cv, x, y + hh, x + w * c.part(0, 0.3), y + hh, look.axis, 3 * u)
        yy = y + hh
        for i in range(n):
            a = c.part(0.1 + 0.6 * i / n, 0.38 + 0.6 * i / n)
            rh = tall[i] + air
            slide = (1 - a) * 12 * u
            if i == hot:
                g = min(b * 0.35, 18 * u)
                _rect(cv, x - g, yy + 2 * u, x + w + g, yy + rh - 2 * u, main, 0.28 * a, (10 * u,) * 4)
            cy = yy + rh / 2 + slide
            pen.put(cv, names[i], x, cy - names[i].h / 2, look.ink, a)
            for j, q in enumerate(texts[i]):
                pen.put(cv, q, x + right[j] - (0 if nums[j] else cw[j]), cy - q.h / 2, look.ink if hotcol is None or j == hotcol else look.soft, a, "right" if nums[j] else "left")
            yy += rh
            if i < n - 1:
                _line(cv, x, yy, x + w, yy, look.grid, 2 * u, a)
        if more:
            pen.put(cv, more, x, yy + b * 0.35, look.soft, c.part(0.7, 1))

    return Part(h, draw)


# --------------------------------------------------------------------------- race


def race(pen: Pen, d: Data, w: float, room: float, last: bool) -> Part:
    """Columns compete, rows are the moments. Lengths, numbers and places move together; the scale always starts at zero."""
    s, u, b, look = pen.s, pen.u, pen.body, pen.look
    m, n = len(d.cols), len(d.v)
    a = np.array([[float(v) if isinstance(v, (int, float)) else np.nan for v in r] for r in d.v])
    live = ~np.isnan(a)
    a = np.where(live, np.maximum(a, 0), 0.0)
    if holes := [f"{d.shown[i]} ({d.heads[j]})" for i, j in zip(*np.nonzero(~live)) if live[:i, j].any()]:
        pen.notes.append(f"without a bar, because a number is missing: {', '.join(holes[:4])}{' ...' if len(holes) > 4 else ''}")
    hot = find(d, s.highlight, "cols")
    pal = palette(s, d, look, min(m, 8))
    tone = [pal[0] if j == hot else look.mute for j in range(m)] if hot is not None else pal if m <= 8 else [pal[0]] * m
    longest = max(pen.width(q, b * 1.9, 750, head=True) for q in d.shown)
    big = b * min(1.9, 1.9 * 0.98 * w / longest) if longest else b * 1.9  # the moment, in large letters if it is short
    if big < b * 0.9:
        raise NoRoom("the names of the moments are too long")
    clock = max((pen.text(q, big, 750, w, head=True, lines=1) for q in d.shown), key=lambda q: q.w)
    room -= clock.h + b * 0.8
    names_w = max(pen.width(q, weight=600) for q in d.heads)
    beside = names_w <= 0.3 * w
    lab = 0.0 if beside else b * CAP + b * 0.38
    show = min(m, s.top or (8 if room > 14 * b else 6), max(1, int((room + b * 0.4) / (lab + max(b * CAP, 22 * u) + b * 0.5))))
    if show < min(m, s.top or 6) and not last:
        raise NoRoom("too many bars")
    pitch = min(room / show, lab + 66 * u + b * 0.8)
    thick = min(66 * u, (pitch - lab) * 0.72)
    short = bool(s.compact)
    vw = max(pen.width(d.say(v, 0, compact=short), weight=700) for v in (float(a.max()), float(a.max()) * 0.888)) + b * 0.5
    if vw > 0.32 * w and s.compact is None:
        short = True
        vw = max(pen.width(d.say(float(a.max()) * q, 0, compact=True), weight=700) for q in (1, 0.888)) + b * 0.5
    nw = names_w + b * 0.7 if beside else 0.0
    span = w - nw - vw
    if span < 0.15 * w:
        raise NoRoom("names and numbers leave no room for bars")
    heads = [pen.text(q, weight=600, w=None if beside else w, lines=1) for q in d.heads]

    if hot is not None and (a[-1] > a[-1][hot]).sum() >= show:
        pen.notes.append(f"{d.heads[hot]}, the highlighted one, is not among the first {show} at the end; top={int((a[-1] > a[-1][hot]).sum()) + 1} would show it if there is room")

    def at(f: float) -> np.ndarray:
        f = min(max(f, 0.0), n - 1.0)
        if n < 2:
            return a[0]
        i = min(int(f), n - 2)
        k = np.where(live[i] & live[i + 1], f - i, np.where(live[i], 0.0, 1.0))  # beside a gap a number stays what it is
        return a[i] + (a[i + 1] - a[i]) * k

    def there(f: float) -> np.ndarray:
        """How much of every bar is shown: none where its number is missing."""
        if n < 2:
            return live[0].astype(float)
        f = min(max(f, 0.0), n - 1.0)
        i = min(int(f), n - 2)
        k = f - i
        return np.where(live[i] & live[i + 1], 1.0, np.where(live[i], np.clip((0.5 - k) * 10, 0, 1), np.where(live[i + 1], np.clip((k - 0.5) * 10, 0, 1), 0.0)))  # as long as its moment is named

    def places(f: float) -> np.ndarray:
        """Rank of every column, softened over a moment so that they slide past each other."""
        out = np.zeros(m)
        wide = min(0.28, max(0.0, f), max(0.0, n - 1.0 - f))  # at the ends everything stands in its place
        for q in np.linspace(-wide, wide, 9):
            v = np.where(there(f + q) > 0, at(f + q), -1.0)
            order = np.lexsort((np.arange(m), -v))
            r = np.empty(m)
            r[order] = np.arange(m)
            out += r
        return out / 9

    h = pitch * show - (pitch - lab - thick) + clock.h + b * 0.8

    def draw(cv: skia.Canvas, x: float, y: float, c: Clock) -> None:
        lead = 0.0 if c.intro <= 0 else min(0.5, 0.12 * c.dur)
        run = max(1e-6, c.dur - lead - min(1.2, 0.2 * c.dur))
        f = max(0.0, min(1.0, (c.t - lead) / run)) * (n - 1)
        v, rank, here = at(f), places(f), there(f)
        grow = anim.ease_fn("out_cubic")(min(1.0, c.t / lead)) if lead else 1.0
        top = float(np.where(here > 0, v, 0.0).max()) or 1.0
        cv.save()
        cv.clipRect(skia.Rect.MakeLTRB(x - 4 * u, y - 4 * u, x + w + 4 * u, y + pitch * show))
        for j in sorted(range(m), key=lambda j: -rank[j]):
            if rank[j] > show - 0.2 or not here[j]:
                continue
            alpha = max(0.0, min(1.0, (show - 0.2 - rank[j]) * 2)) * grow * float(here[j])
            yy = y + pitch * rank[j]
            lit = hot is None or j == hot
            if not beside:
                pen.put(cv, heads[j], x, yy, look.ink if lit else look.soft, alpha)
            else:
                pen.put(cv, heads[j], x, yy + (thick - b * CAP) / 2, look.ink if lit else look.soft, alpha)
            yy += lab
            length = span * float(v[j]) / top * grow
            rr = min(9 * u, thick / 3)
            _rect(cv, x + nw, yy, x + nw + length, yy + thick, tone[j], alpha, (0, rr, rr, 0))
            pen.put(cv, pen.text(d.say(float(v[j]) * grow, 0, compact=short), weight=700), x + nw + length + b * 0.4, yy + (thick - b * CAP) / 2, look.ink if lit else look.soft, alpha)
        cv.restore()
        _line(cv, x + nw, y - 4 * u, x + nw, y + pitch * show - (pitch - lab - thick) + 4 * u, look.axis, 2 * u, grow) if beside else None
        i = min(n - 1, int(f + 0.5))
        pen.put(cv, pen.text(d.shown[i], big, 750, head=True), x + w, y + h - clock.h, look.ink, grow, "right")

    return Part(h, draw)


BUILD: dict[str, Callable[[Pen, Data, float, float, bool], Part]] = {
    "bar": bars, "column": columns, "line": lines, "area": lines, "donut": donut, "progress": progress, "number": numbers, "table": grid, "race": race,
}  # fmt: skip


# --------------------------------------------------------------------------- for the renderer


def clock(s: ChartSpec, ctx: EvalCtx) -> Clock:
    return Clock(ctx.own, min(s.intro, 0.6 * ctx.span), ctx.span)


def settled(s: ChartSpec, ctx: EvalCtx) -> bool:
    """Whether nothing moves any more, so that one picture serves all further frames."""
    return s.type != "race" and ctx.own >= clock(s, ctx).intro


def room_for(width: float, height: float) -> tuple[str, str]:
    """The place a chart takes on a canvas when nothing else is said: width and greatest height."""
    r = width / height
    return ("88%", "62%") if r < 0.7 else ("88%", "80%") if r < 1.2 else ("84%", "80%")


def place_of(size: Any, W: float, H: float, ctx: EvalCtx) -> tuple[float, float]:  # noqa: N803
    """Width and greatest height of a chart clip in canvas px."""
    v = list(anim.evaluate(size, ctx)) if isinstance(size, (list, tuple, dict)) else [size, None]
    w0, h0 = room_for(W, H)
    v += [None] * (2 - len(v))
    return max(40.0, anim.num(v[0] if v[0] is not None else w0, ctx, W)), max(40.0, anim.num(v[1] if v[1] is not None else h0, ctx, H))


def render_chart(s: ChartSpec, ctx: EvalCtx, k: float, w: float, room: float, u: float) -> tuple[np.ndarray, float, float, float]:
    """Premultiplied RGBA8, and width, height and margin in canvas px. The height is what the chart needs, at most ``room``."""
    p = plan(s, w, room, u)
    pad = math.ceil(24 * u)
    k = min(k, 8192 / (w + 2 * pad), 8192 / (p.h + 2 * pad))
    r = Raster(math.ceil((w + 2 * pad) * k), math.ceil((p.h + 2 * pad) * k))
    r.canvas.scale(k, k)
    r.canvas.translate(pad, pad)
    p.draw(r.canvas, clock(s, ctx))
    return r.done(), w, p.h, pad
