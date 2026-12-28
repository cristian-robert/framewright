"""Marks on a recording: arrow, box, underline, circle, number, with a short label. They belong to an element and point at it wherever it goes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..core.anim import EvalCtx, num
from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import Clip, TextSpec, Track, new_id
from ..core.retime import clip_time, source_time
from ..media.shown import bare
from . import _screen as sc
from . import clips as cl
from .registry import Ed, op
from .screen import _on_screen, _over, _wipe

Style = Literal["arrow", "box", "underline", "circle", "number", "label"]
FIELDS = ("on", "style", "label", "at", "start", "duration", "color", "side")
RED = "#FF3B30"
STAY = 3.0  # s a mark stays when nothing is said


@dataclass
class Trail:
    """Where an element is in the picture over time; clip seconds and moves in shares of the picture."""

    a: float
    b: float
    ts: list[float]
    dx: list[float]
    dy: list[float]

    @property
    def moves(self) -> bool:
        return bool(self.ts) and max(np.ptp(self.dx), np.ptp(self.dy)) > 0.004

    def at(self, t: float) -> tuple[float, float]:
        return (float(np.interp(t, self.ts, self.dx)), float(np.interp(t, self.ts, self.dy))) if self.ts else (0.0, 0.0)


def trail(ed: Ed, c: Clip, t: float, box: sc.Box, lo: float, hi: float) -> Trail:
    """Follows an element through the recording around a clip time, until it is gone."""
    lo, hi = max(0.0, lo), min(c.duration, hi)
    if c.kind != "video" or not c.asset or c.retime.freeze is not None:
        return Trail(lo, hi, [], [], [])
    import cv2

    from ..ai._vision_io import Source
    from ..ai._vision_private import MATCH, along, around, rough, same_patch

    a = ed.asset(c.asset)
    u, v = sorted((source_time(c, lo, a.duration or None), source_time(c, hi, a.duration or None)))
    src = Source(bare(a, "follows an element, returns where it goes"))
    size = src.fit(1280)
    fs = [(f.t, cv2.GaussianBlur(f.img, (0, 0), 0.8).astype(np.float32)) for f in src.frames(max(0.0, u - 0.02), min(a.duration, v + 0.05), "gray", size, 1 / 30)]
    here = source_time(c, t, a.duration or None)
    k = min(range(len(fs)), key=lambda i: abs(fs[i][0] - here))
    ref = fs[k][1]
    px = around(box, size[0], size[1])
    if rough(ref[px[1] : px[3], px[0] : px[2]]) < 2:  # an even area looks the same everywhere
        return Trail(lo, hi, [], [], [])
    got: dict[int, tuple[int, int]] = {k: (0, 0)}
    for way in (-1, 1):
        was, step, miss = (0, 0), (0, 0), 0
        i = k + way
        while 0 <= i < len(fs) and miss < 4:
            best = max((same_patch(ref, fs[i][1], px, *d, stays=d == was) for d in dict.fromkeys([was, (was[0] + step[0], was[1] + step[1])])), key=lambda q: q[0])
            if best[0] < MATCH - 0.06:
                best = along(ref, fs[i][1], px, was, step)
            if best[0] < MATCH - 0.06:
                miss += 1
            else:
                step, was, miss = (best[1] - was[0], best[2] - was[1]), (best[1], best[2]), 0
                got[i] = was
            i += way
    rows = sorted((ct, dx / size[0], dy / size[1]) for i, (dx, dy) in got.items() if (ct := clip_time(c, fs[i][0])) is not None)
    first, last = rows[0][0], rows[-1][0]
    return Trail(lo if first - lo < 0.08 else first, hi if hi - last < 0.08 else last, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


def placed(ed: Ed, c: Clip, t: float) -> tuple[sc.Box, sc.Box]:
    """The whole picture of a clip on the canvas, and the part of the canvas in which it shows, both x0, y0, x1, y1 in px."""
    x, y, w, h = cl.picture_box(ed, c, t)
    k = EvalCtx(t=t, dur=c.duration, T=c.start + t, fps=ed.fps, w=ed.seq.width, h=ed.seq.height)
    left, right, top, low = (num(v, k) for v in (c.crop.left, c.crop.right, c.crop.top, c.crop.bottom))
    win = (max(0.0, x + left * w), max(0.0, y + top * h), min(float(ed.seq.width), x + w - right * w), min(float(ed.seq.height), y + h - low * h))
    if c.view:
        z = max(0.01, num(c.view.zoom, k))
        x, y, w, h = x + w / 2 - num(c.view.x, k) * w * z, y + h / 2 - num(c.view.y, k) * h * z, w * z, h * z
    return (x, y, x + w, y + h), win


def _on(pic: sc.Box, b: sc.Box, d: tuple[float, float] = (0.0, 0.0)) -> sc.Box:
    w, h = pic[2] - pic[0], pic[3] - pic[1]
    return pic[0] + (b[0] + d[0]) * w, pic[1] + (b[1] + d[1]) * h, pic[0] + (b[2] + d[0]) * w, pic[1] + (b[3] + d[1]) * h


def _share(a: sc.Box, b: sc.Box) -> float:
    """How much of a lies in b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1])) if w > 0 and h > 0 else 0.0


def _target(ed: Ed, c: Clip, q: dict[str, Any]) -> tuple[float, sc.Box, str, bool]:
    """(clip time at which it is there, box, what it is, whether it is a logged tap)."""
    on, at = q.get("on"), q.get("at", q.get("start"))
    t = None if at is None else min(c.duration - 1 / ed.fps, max(0.0, ed.local(at, c)))
    if isinstance(on, (list, tuple)) and len(on) in (2, 4) and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in on):
        b = (on[0] - 0.012, on[1] - 0.006, on[0] + 0.012, on[1] + 0.006) if len(on) == 2 else tuple(on)
        if b[2] <= b[0] or b[3] <= b[1]:
            raise UserError(f"on: {on!r} is not a box", "Use [x0, y0, x1, y1] with x1 > x0 and y1 > y0, in shares of the picture")
        return t if t is not None else min(0.5, c.duration / 2), (float(b[0]), float(b[1]), float(b[2]), float(b[3])), "", False
    if not isinstance(on, str) or not on.strip():
        raise UserError(f"on: {on!r} is not understood", 'What should it point at? The label of a tap in the recording log, text on screen ("Buy now"), or a place: [x, y] or [x0, y0, x1, y1] in shares 0..1 of the picture')
    if t is None and (tap := sc.by_label(ed, c, on, None)):
        b2 = tap.area()
        if tap.box is None:
            b2 = (tap.x - 0.02, tap.y - 0.01, tap.x + 0.02, tap.y + 0.01)
        return max(0.0, tap.t - 0.1), b2, tap.label or on, True
    t, box = _on_screen(ed, c, on, t)
    return t, box, on, False


def _label(ed: Ed, text: str, color: str, unit: float) -> tuple[dict[str, Any], float, float]:
    """A pill with a few words, and its size."""
    from ..render.text import layout_text

    r, g, b, _ = parse_color(color)
    dark = 0.2126 * r**2.2 + 0.7152 * g**2.2 + 0.0722 * b**2.2 > 0.42
    fonts = ed.doc.brand.get("fonts")
    font = next((f for f in (fonts.values() if isinstance(fonts, dict) else fonts or []) if isinstance(f, str)), ed.doc.font or "Inter")
    from ..render.fonts import registry

    if registry().find(font, 600, False) is None:
        font = "Inter"
    spec: dict[str, Any] = {
        "text": text, "font": font, "weight": 650, "size": round(36 * unit, 1), "color": "#111318" if dark else "#FFFFFF", "max_width": round(min(0.62 * ed.seq.width, 640 * unit)), "line_height": 1.15,
        "box": {"color": color, "pad_x": round(20 * unit, 1), "pad_y": round(12 * unit, 1), "radius": round(16 * unit, 1)},
    }  # fmt: skip
    lay = layout_text(TextSpec.model_validate(spec), EvalCtx(w=ed.seq.width, h=ed.seq.height))
    return spec, lay.w + 40 * unit, lay.h + 24 * unit


SIDES = {"above": (0, -1), "below": (0, 1), "right": (1, 0), "left": (-1, 0)}


def _side(ed: Ed, rects: list[sc.Box], w: float, h: float, gap: float, taken: list[sc.Box], text: list[sc.Box], only: str | None) -> tuple[str, float, float, float]:
    """The side of the element on which a label of w x h has room at every moment: name, its centre relative to the middle of that edge, and how bad it is."""
    W, H = ed.seq.width, ed.seq.height
    mx, my = 0.035 * W, 0.045 * H
    best: tuple[float, str, float, float] | None = None
    for n, (name, (ux, uy)) in enumerate(SIDES.items()):
        if only and name != only:
            continue
        ex = [((r[0] + r[2]) / 2 + ux * (r[2] - r[0]) / 2, (r[1] + r[3]) / 2 + uy * (r[3] - r[1]) / 2) for r in rects]
        cx, cy = ux * (gap + w / 2), uy * (gap + h / 2)
        if ux == 0:  # may slide along the edge to stay in the picture
            lo, hi = max(mx + w / 2 - x for x, _ in ex), min(W - mx - w / 2 - x for x, _ in ex)
            cx = min(max(0.0, lo), hi) if lo <= hi else (lo + hi) / 2
        else:
            lo, hi = max(my + h / 2 - y for _, y in ex), min(H - my - h / 2 - y for _, y in ex)
            cy = min(max(0.0, lo), hi) if lo <= hi else (lo + hi) / 2
        bad = 0.02 * n
        for x, y in ex:
            b = (x + cx - w / 2, y + cy - h / 2, x + cx + w / 2, y + cy + h / 2)
            bad += (10 * (1 - _share(b, (mx * 0.5, my * 0.5, W - mx * 0.5, H - my * 0.5))) + 6 * sum(_share(b, q) for q in taken) + sum(_share(q, b) * min(1.0, (q[2] - q[0]) / w) for q in text)) / len(ex)
        if best is None or bad < best[0]:
            best = (bad, name, cx, cy)
    assert best
    return best[1], best[2], best[3], best[0]


def _tie(ed: Ed, c: Clip, tr: Trail, x: float, y: float, base: float | None) -> dict[str, Any]:
    """A place in the picture as something to follow: fixed, or as a motion track when the page moves."""
    more = {"zoom": base} if base else {}
    if not tr.moves:
        return {"point": [round(x, 5), round(y, 5)], **more}
    assert c.asset
    a = ed.asset(c.asset)
    tid = new_id("mt")
    rows = sorted((source_time(c, t, a.duration or None), x + dx, y + dy) for t, dx, dy in zip(tr.ts, tr.dx, tr.dy, strict=True))
    ed.doc.tracks_data[tid] = {"name": "marked element", "asset": a.id, "t": [round(r[0], 4) for r in rows], "x": [round(r[1], 5) for r in rows], "y": [round(r[2], 5) for r in rows]}
    return {"track": tid, **more}


def _each(q: dict[str, Any], marks: list[dict[str, Any]] | None) -> Iterator[dict[str, Any]]:
    if not marks:
        yield q
        return
    for m in marks:
        if not isinstance(m, dict) or (bad := set(m) - set(FIELDS)):
            raise UserError(f"marks: {m!r} is not understood" if not isinstance(m, dict) else f"marks: unknown field {', '.join(sorted(bad))}", f"Fields: {', '.join(FIELDS)}")
        yield {**{k: v for k, v in q.items() if v is not None and k != "on"}, **m}


@op("screens")
def annotate(
    ed: Ed, clip: str = "main", on: str | list[float] | None = None, style: Style = "arrow", label: str = "", at: Any = None, start: Any = None, duration: float | None = None, color: str | None = None,
    side: Literal["above", "below", "left", "right"] | None = None, size: float = 1.0, marks: list[dict[str, Any]] | None = None, clear: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Point at something in a recording: style arrow, box, underline, circle, number or only a label, each with a short label if you give one.
    on: the label of a tap in the recording log ("Publish"), text on screen ("Buy now"), or a place [x, y] or [x0, y0, x1, y1] in 0..1 of the
    picture. The mark stays on its element while the picture zooms, scrolls or its device moves, stands beside it and never on it, keeps its
    label in the picture, and goes when the element goes. at: clip time at which to look for the text; start, duration: when it shows (by itself:
    just before a tap, else 3 s). marks=[{"on":"Search","style":"number","label":"Look for it"}, ...]: several at once, numbers count up. color:
    by itself the first strong colour of the brand kit, else red. clear=true takes away the marks made before on this clip."""
    tr, c = ed.find(clip)
    if c.kind not in ("video", "image", "html", "sequence"):
        raise UserError(f"{c.id} is a {c.kind} clip, not a recording")
    gone = _wipe(ed, c, ("Mark",)) if clear else 0
    if clear and on is None and not marks:
        ed.touched.append(c.id)
        return {"clip": c.id, "removed": gone}
    unit = min(ed.seq.width, ed.seq.height) / 1080 * size
    brand = sc.accent(ed)
    out, taken = [], []
    count = 0
    for q in _each({"on": on, "style": style, "label": label, "at": at, "start": start, "duration": duration, "color": color, "side": side}, marks):
        kind, words, col = q.get("style") or "arrow", str(q.get("label") or "").strip(), q.get("color") or brand or RED
        if kind not in ("arrow", "box", "underline", "circle", "number", "label"):
            raise UserError(f"style {kind!r} is not known", "Styles: arrow, box, underline, circle, number, label")
        if kind == "label" and not words:
            raise UserError("style label needs label=<a few words>")
        if len(words) > 60:
            raise UserError(f"A label of {len(words)} characters cannot be read in a few seconds", "At most 60; put longer text into a caption or title")
        count += kind == "number"
        t, box, what, tap = _target(ed, c, q)
        long = float(q["duration"]) if q.get("duration") is not None else None
        if long is not None and long <= 0.1:
            raise UserError("duration: a mark needs more than 0.1 s")
        t0 = min(c.duration, max(0.0, ed.local(q["start"], c))) if q.get("start") is not None else None
        a0 = t0 if t0 is not None else max(0.0, t - 1.5) if tap else t
        b0 = min(c.duration, a0 + (long if long is not None else 1.75 if tap else STAY))
        way = trail(ed, c, t, box, min(a0, t), max(b0, t))
        a, b = max(a0, way.a), min(b0, way.b)
        if b - a < 0.2:
            raise UserError(f"{what or 'This place'} is on screen only at {way.a:.2f}-{way.b:.2f}s of {c.id}, not at {a0:.2f}-{b0:.2f}s", "Leave start out, or give one inside that time")
        ids, row = _draw(ed, tr, c, kind, words, col, unit, box, way, a, b, count, taken, q.get("side"))
        ed.touched += ids
        out.append({"style": kind, **({"on": what} if what else {}), "from": round(a, 2), "to": round(b, 2), **row, "added": ids})
    ed.touched.append(c.id)
    return {"clip": c.id, "marks": out, **({"removed": gone} if gone else {})}


def _draw(ed: Ed, tr: Track, c: Clip, kind: str, words: str, col: str, unit: float, box: sc.Box, way: Trail, a: float, b: float, count: int, taken: list[sc.Box], only: str | None) -> tuple[list[str], dict[str, Any]]:
    W, H = ed.seq.width, ed.seq.height
    ts = [a + (b - a) * k / 6 for k in range(7)]
    rects = []
    for t in ts:
        pic, win = placed(ed, c, t)
        r = _on(pic, box, way.at(t))
        if _share(r, win) > 0.3:
            rects.append(r)
    whole = [_share(_on(placed(ed, c, t)[0], box, way.at(t)), placed(ed, c, t)[1]) for t in ts]
    if rects and min(whole) < 0.75:
        ed.warn(f"The element marked at {a:.1f}s is partly outside the visible part of {c.id} for a while; zoom out, move the focus, or let the mark start later")
    if not rects:
        raise UserError(f"The element is outside the visible part of {c.id} at that time", "Zoom or crop differently, or choose another moment")
    mid = (a + b) / 2
    pic, _ = placed(ed, c, mid)
    lines = [_on(pic, ln.box) for ln in sc.read(ed, c, mid)]
    me = _on(pic, box, way.at(mid))
    lines = [q for q in lines if _share(q, me) < 0.5]
    base = float(cl.resting(c.transform.scale, 1.0)) * (float(cl.resting(c.view.zoom, 1.0)) if c.view else 1.0)
    high, px = sc.at_rest(ed, c)
    wide = px * sc.media_size(ed, c)[0]
    w, h = (box[2] - box[0]) * wide, (box[3] - box[1]) * high  # the element on the canvas without a zoom
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    line = 7 * unit
    out, dur = [], b - a
    row: dict[str, Any] = {}

    def add(dx: float, dy: float, tie: dict[str, Any], late: float = 0.0, **kw: Any) -> None:
        tf = {"x": round(W / 2 + dx, 2), "y": round(H / 2 + dy, 2)}
        out.append(_over(ed, tr, c, c.start + a + late, max(0.2, dur - late), "Mark", tie, transform=tf, anim_out={"type": "fade", "duration": min(0.2, dur / 4)}, **kw))

    shade = [{"color": "#00000040", "blur": round(10 * unit, 1), "dx": 0, "dy": round(3 * unit, 1)}]
    drawn = {"kf": [{"t": 0, "v": [0, 0.01], "ease": "in_out_cubic"}, {"t": round(min(0.4, dur / 3), 3), "v": [0, 1]}]}
    edge = 0.0  # how far the mark itself reaches beyond the element
    if kind == "box":
        edge = 10 * unit + line
        add(0, 0, _tie(ed, c, way, cx, cy, base), kind="shape", shape={"shape": "rect", "w": round(w + 2 * edge - line, 1), "h": round(h + 2 * edge - line, 1), "radius": round(14 * unit, 1), "fill": None, "stroke": col, "stroke_width": round(line, 1), "trim": drawn, "shadows": shade})
    elif kind == "circle":
        edge = 16 * unit + line
        add(0, 0, _tie(ed, c, way, cx, cy, base), kind="shape", shape={"shape": "circle_mark", "w": round(max(1.3 * w, w + 2 * edge), 1), "h": round(max(1.6 * h, h + 2 * edge), 1), "fill": None, "stroke": col, "stroke_width": round(line, 1), "trim": drawn})
        edge = max(edge, 0.3 * h + line)
    elif kind == "underline":
        edge = 6 * unit + line
        add(0, 6 * unit + line / 2, _tie(ed, c, way, cx, box[3], base), kind="shape", shape={"shape": "line", "w": round(w, 1), "h": 0, "fill": None, "stroke": col, "stroke_width": round(line, 1), "trim": drawn})
    elif kind == "number":
        r = 30 * unit
        edge = 0.0
        corners = [(box[0], box[1], -1, -1), (box[2], box[1], 1, -1), (box[0], box[3], -1, 1), (box[2], box[3], 1, 1)]

        def bad(k: tuple[float, float, int, int]) -> float:
            n = 0.0
            for t in ts:
                p = _on(placed(ed, c, t)[0], (k[0], k[1], k[0], k[1]), way.at(t))
                q = (p[0] + k[2] * 0.78 * r - r, p[1] + k[3] * 0.78 * r - r, p[0] + k[2] * 0.78 * r + r, p[1] + k[3] * 0.78 * r + r)
                n += 10 * (1 - _share(q, (0, 0, W, H))) + sum(_share(q, o) for o in [*taken, *lines])
            return n

        k = min(corners, key=bad)
        spec, tw, _ = _label(ed, str(count), col, unit)
        hh = 36 * unit * 1.15
        spec["box"] |= {"pad_x": round(r - (tw - 40 * unit) / 2, 1), "pad_y": round(r - hh / 2, 1), "radius": round(r, 1)}
        add(k[2] * 0.78 * r, k[3] * 0.78 * r, _tie(ed, c, way, k[0], k[1], None), kind="text", text=spec, anim_in={"type": "pop", "duration": 0.3})
        p = _on(pic, (k[0], k[1], k[0], k[1]), way.at(mid))
        taken.append((p[0] + k[2] * 0.78 * r - r, p[1] + k[3] * 0.78 * r - r, p[0] + k[2] * 0.78 * r + r, p[1] + k[3] * 0.78 * r + r))
        row["number"] = count
    if words or kind == "arrow":
        reach = 118 * unit if kind == "arrow" else edge + 14 * unit
        spec, tw, th = _label(ed, words, col, unit) if words else ({}, 60 * unit, 10 * unit)
        name, lx, ly, cost = _side(ed, rects, tw, th, reach, taken, lines, only)
        ux, uy = SIDES[name]
        tie = _tie(ed, c, way, cx + ux * (box[2] - box[0]) / 2, cy + uy * (box[3] - box[1]) / 2, None)
        if kind == "arrow":
            p1 = (ux * 14 * unit, uy * 14 * unit)
            # from the side of the label that faces the element
            p0 = (lx - ux * tw / 2 if ux else min(max(0.0, lx - 0.3 * tw), lx + 0.3 * tw), ly - uy * th / 2 if uy else min(max(0.0, ly - 0.2 * th), ly + 0.2 * th))
            if not words:
                p0 = (ux * reach + (0 if ux else 0.45 * reach), uy * reach + (0 if uy else -0.45 * reach))
            bend = 0.16 * (1 if (p0[0] - p1[0]) * uy - (p0[1] - p1[1]) * ux >= 0 else -1)
            pm = ((p0[0] + p1[0]) / 2 - bend * (p1[1] - p0[1]), (p0[1] + p1[1]) / 2 + bend * (p1[0] - p0[0]))
            xs, ys = [p[0] for p in (p0, pm, p1)], [p[1] for p in (p0, pm, p1)]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            add((x0 + x1) / 2, (y0 + y1) / 2, tie, 0.12 if words else 0.0, kind="shape", shape={"shape": "arrow", "w": round(max(1.0, x1 - x0), 1), "h": round(max(1.0, y1 - y0), 1), "points": [[round(p[0] - x0, 1), round(p[1] - y0, 1)] for p in (p0, pm, p1)],
                "fill": None, "stroke": col, "stroke_width": round(9 * unit, 1), "head": 3.6, "trim": drawn, "shadows": shade})  # fmt: skip
        if words:
            add(lx, ly, tie, kind="text", text=spec, anim_in={"type": "pop", "duration": 0.3})
            r2 = rects[len(rects) // 2]
            ex, ey = (r2[0] + r2[2]) / 2 + ux * (r2[2] - r2[0]) / 2 + lx, (r2[1] + r2[3]) / 2 + uy * (r2[3] - r2[1]) / 2 + ly
            taken.append((ex - tw / 2, ey - th / 2, ex + tw / 2, ey + th / 2))
        row["side"] = name
        if cost > 1.2:
            ed.warn(f"The label of the mark at {a:.1f}s has little room {name} its element and may touch other text or the edge; look at it, or give side=, a shorter label or a smaller size")
    return out, row
