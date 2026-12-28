"""Vector shapes, SVG files and masks, painted with Skia."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import skia

from ..core import anim
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import Mask, ShapeSpec, TextSpec
from .skutil import Raster, gradient_shader, paint, parse_path

# --------------------------------------------------------------------------- shapes


def _poly(pts: list[tuple[float, float]], closed: bool = True) -> skia.Path:
    b = skia.PathBuilder()
    for i, (x, y) in enumerate(pts):
        (b.moveTo if i == 0 else b.lineTo)(x, y)
    if closed:
        b.close()
    return b.detach()


def _smooth(pts: list[tuple[float, float]], closed: bool) -> skia.Path:
    n = len(pts)
    if n < 3:
        return _poly(pts, closed)
    b = skia.PathBuilder()
    b.moveTo(*pts[0])
    for i in range(n if closed else n - 1):
        p0 = pts[(i - 1) % n] if closed or i > 0 else pts[i]
        p1, p2 = pts[i], pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if closed or i + 2 < n else p2
        b.cubicTo(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6, p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6, p2[0], p2[1])
    if closed:
        b.close()
    return b.detach()


def _round_corners(p: skia.Path, r: float) -> skia.Path:
    if r <= 0:
        return p
    out = skia.Path()
    pt = skia.Paint()
    pt.setPathEffect(skia.CornerPathEffect.Make(r))
    pt.getFillPath(p, out) if hasattr(pt, "getFillPath") else skia.FillPathWithPaint(p, pt, out)
    return out


HEART = "M50 91 C 10 62 2 40 8 24 C 15 7 38 6 50 26 C 62 6 85 7 92 24 C 98 40 90 62 50 91 Z"


def shape_path(s: ShapeSpec, w: float, h: float, ctx: EvalCtx) -> tuple[skia.Path, bool]:
    """The outline in a w x h box and whether it is an open stroke-only figure."""
    r = anim.num(s.radius, ctx)
    k = s.shape
    prog = max(0.0, min(1.0, anim.num(s.progress, ctx)))
    cx, cy = w / 2, h / 2
    b = skia.PathBuilder()
    if k in ("rect", "progress_bar"):
        rr = min(r, w / 2, h / 2)
        ww = max(0.0, w * (prog if k == "progress_bar" else 1.0))
        if ww <= 0:
            return skia.Path(), False
        b.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeWH(ww, h), min(rr, ww / 2), min(rr, ww / 2)))
        return b.detach(), False
    if k == "ellipse":
        b.addOval(skia.Rect.MakeWH(w, h))
        return b.detach(), False
    if k in ("polygon", "triangle"):
        n = 3 if k == "triangle" else max(3, round(anim.num(s.sides, ctx)))
        pts = [(cx + math.sin(2 * math.pi * i / n) * w / 2, cy - math.cos(2 * math.pi * i / n) * h / 2) for i in range(n)]
        if k == "triangle":
            pts = [(cx, 0), (w, h), (0, h)]
        return _round_corners(_poly(pts), r), False
    if k in ("star", "burst"):
        n = max(3, round(anim.num(s.sides, ctx)))
        inner = anim.num(s.inner, ctx)
        pts = []
        for i in range(n * 2):
            q = 1.0 if i % 2 == 0 else inner
            a = math.pi * i / n
            pts.append((cx + math.sin(a) * w / 2 * q, cy - math.cos(a) * h / 2 * q))
        return _round_corners(_poly(pts), r), False
    if k == "heart":
        m = skia.Matrix()
        m.setScale(w / 100, h / 100)
        out = skia.Path()
        parse_path(HEART).transform(m, out)
        return out, False
    if k == "ring":
        inner = anim.num(s.inner, ctx)
        b.addOval(skia.Rect.MakeWH(w, h))
        b.addOval(skia.Rect.MakeXYWH(cx - w / 2 * inner, cy - h / 2 * inner, w * inner, h * inner))
        p = b.detach()
        p.setFillType(skia.PathFillType.kEvenOdd)
        return p, False
    if k in ("arc", "pie", "progress_ring"):
        st, sw = anim.num(s.start_angle, ctx), anim.num(s.sweep, ctx) * (prog if k == "progress_ring" else 1)
        if abs(sw) < 0.01:
            return skia.Path(), k != "pie"
        sw = max(-359.99, min(359.99, sw))
        if k == "pie":
            b.moveTo(cx, cy)
            b.arcTo(skia.Rect.MakeWH(w, h), st, sw, False)
            b.close()
            return b.detach(), False
        b.addArc(skia.Rect.MakeWH(w, h), st, sw)
        return b.detach(), True
    if k == "path":
        if s.d:
            p = _moving(s.d, ctx, _parsed)
        elif s.points:
            p = _moving(s.points, ctx, lambda v: _poly([(q[0], q[1]) for q in v], False))
        else:
            raise UserError("shape 'path' needs d (SVG path data) or points")
        return p, s.fill is None
    if k in ("line", "arrow", "underline", "bracket", "check", "cross", "circle_mark"):
        if s.points:
            return _moving(s.points, ctx, lambda v: _smooth([(q[0], q[1]) for q in v], False)), True
        if k in ("line", "arrow"):
            return _poly([(0, cy), (w, cy)] if h <= w * 0.5 or h < 1 else [(0, h), (w, 0)], False), True
        if k == "underline":
            return _smooth([(0, h * 0.6), (w * 0.35, h * 0.35), (w * 0.7, h * 0.5), (w, h * 0.25)], False), True
        if k == "bracket":
            return _poly([(w, 0), (0, 0), (0, h), (w, h)], False), True
        if k == "check":
            return _poly([(0, h * 0.55), (w * 0.36, h * 0.92), (w, h * 0.08)], False), True
        if k == "cross":
            b.moveTo(0, 0)
            b.lineTo(w, h)
            b.moveTo(w, 0)
            b.lineTo(0, h)
            return b.detach(), True
        pts = []
        for i in range(29):  # hand-drawn circle that overshoots its start
            a = -2.2 + i / 28 * 7.0
            q = 1 + 0.03 * math.sin(a * 0.9 + 1) + 0.004 * i
            pts.append((cx + math.cos(a) * w / 2 * q, cy + math.sin(a) * h / 2 * q))
        return _smooth(pts, False), True
    if k == "bubble":
        rr = min(r or min(w, h) * 0.18, w / 2, h / 2)
        b.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeWH(w, h), rr, rr))
        tail = _poly([(w * 0.22, h - 2), (w * 0.16, h + h * 0.24), (w * 0.40, h - 2)])
        return skia.Op(b.detach(), tail, skia.PathOp.kUnion_PathOp) or skia.Path(), False
    if k == "grid":
        n = max(1, round(anim.num(s.sides, ctx)))
        for i in range(n + 1):
            b.moveTo(w * i / n, 0)
            b.lineTo(w * i / n, h)
        m2 = max(1, round(n * h / w))
        for i in range(m2 + 1):
            b.moveTo(0, h * i / m2)
            b.lineTo(w, h * i / m2)
        return b.detach(), True
    raise UserError(f"Unknown shape {k!r}")


@lru_cache(256)
def _parsed(d: str) -> skia.Path:
    return parse_path(d)


def _moving(v: Any, ctx: EvalCtx, draw: Any) -> skia.Path:
    """The outline a value describes now. Keyframes blend outlines; point lists of one length blend point by point."""
    if not isinstance(v, dict):
        return draw(v)
    if "kf" not in v or not v["kf"]:
        raise UserError("An outline can be animated with keyframes only", '{"kf": [[0, "M..."], [1, "M...", "smooth"]]}')
    keys = [k["v"] for k in v["kf"]]
    if all(isinstance(q, list) and len(q) == len(keys[0]) for q in keys):
        return draw(anim.evaluate(v, ctx))
    where = anim.eval_keyframes({**v, "kf": [{**k, "v": float(i)} for i, k in enumerate(v["kf"])]}, ctx.t)
    from .pathops import between

    return between([draw(q) for q in keys], where)


def shape_outline(s: ShapeSpec, w: float, h: float, ctx: EvalCtx) -> tuple[skia.Path, bool]:
    """``shape_path`` with the shape's operators applied."""
    p, is_open = shape_path(s, w, h, ctx)
    if s.operators:
        from .pathops import apply

        p, is_open = apply(s.operators, p, is_open, w, h, ctx, shape_outline)
    return p, is_open


def _arrow_head(p: skia.Path, size: float) -> skia.Path | None:
    meas = skia.PathMeasure(p, False)
    ln = meas.getLength()
    if ln <= 0:
        return None
    res = meas.getPosTan(ln)
    if not res:
        return None
    q, t = res
    a = math.atan2(t.y(), t.x())
    tip = (q.x() + math.cos(a) * size * 0.35, q.y() + math.sin(a) * size * 0.35)
    pts = [tip] + [(tip[0] - math.cos(a + d) * size, tip[1] - math.sin(a + d) * size) for d in (0.48, 0.0, -0.48)]
    pts[2] = (tip[0] - math.cos(a) * size * 0.72, tip[1] - math.sin(a) * size * 0.72)
    return _poly(pts)


def shape_pad(s: ShapeSpec, ctx: EvalCtx) -> float:
    sw = anim.max_abs(s.stroke_width) if s.stroke is not None else (8 if s.shape in ("line", "arrow", "check", "cross") else 0)
    p = sw * (1 + (s.head if s.shape == "arrow" else 0)) + s.sketch * 3 + 4
    for sh in s.shadows:
        p = max(p, sw + anim.max_abs(sh.blur) * 2.2 + max(anim.max_abs(sh.dx), anim.max_abs(sh.dy)))
    if s.shape == "bubble":
        p = max(p, anim.max_abs(s.h) * 0.3)
    if s.shape == "circle_mark":
        p = max(p, max(anim.max_abs(s.w), anim.max_abs(s.h)) * 0.1 + sw)
    if s.wiggle:
        p += float(s.wiggle.get("amount", 10)) * 2
    if s.repeat:
        n = int(s.repeat.get("count", 3))
        p += max(abs(float(s.repeat.get("dx", 0))), abs(float(s.repeat.get("dy", 0)))) * n
    if s.shape == "path" and isinstance(s.d, str):
        b = parse_path(s.d).getBounds()
        p = max(p, sw - min(b.left(), b.top()), sw + max(b.right() - anim.max_abs(s.w), b.bottom() - anim.max_abs(s.h)))
    return math.ceil(p)


def render_shape(s: ShapeSpec, ctx: EvalCtx, k: float, max_px: int = 8192) -> tuple[np.ndarray, float, float, float]:
    w, h = max(0.0, anim.num(s.w, ctx, ctx.w)), max(0.0, anim.num(s.h, ctx, ctx.h))
    pad = shape_pad(s, ctx)
    base, is_open = shape_outline(s, w, h, ctx)
    if s.operators or isinstance(s.d, dict) or isinstance(s.points, dict):  # these can reach far outside the box
        b = base.computeTightBounds()
        pad += math.ceil(max(0.0, -b.left(), -b.top(), b.right() - w, b.bottom() - h) / 8) * 8
    k = min(k, max_px / max(1.0, w + 2 * pad), max_px / max(1.0, h + 2 * pad))
    r = Raster(math.ceil((w + 2 * pad) * k), math.ceil((h + 2 * pad) * k))
    cv = r.canvas
    cv.scale(k, k)
    cv.translate(pad, pad)
    if s.wiggle:
        amt, det, spd = (float(s.wiggle.get(n, d)) for n, d in (("amount", 10), ("detail", 30), ("speed", 2)))
        base = _displace(base, amt, det, ctx.own * spd, ctx.seed)
    if s.sketch:
        base = _displace(base, s.sketch, 26, math.floor(ctx.own * 8) * 3.1, ctx.seed)
    sw = anim.num(s.stroke_width, ctx)
    scol = anim.color(s.stroke, ctx) if s.stroke is not None else None
    fill = None if is_open else (anim.color(s.fill, ctx) if s.fill is not None else None)
    if is_open:
        scol = scol or anim.color(s.fill if s.fill is not None else "#FFFFFF", ctx)
        sw = sw or 8.0
    tr = anim.evaluate(s.trim, ctx)
    a0, a1 = (float(tr[0]), float(tr[1])) if isinstance(tr, (list, tuple)) else (0.0, float(tr))
    off = anim.num(s.trim_offset, ctx)
    trimmed = a0 > 0.0001 or a1 < 0.9999
    outline = base
    if trimmed:
        outline = _trim(base, a0, a1, off)
    count = int(s.repeat.get("count", 1)) if s.repeat else 1

    def draw_one(alpha: float) -> None:
        def stroke_paint(col: Any, extra: float = 0, blur: float = 0) -> skia.Paint:
            p = paint(col, alpha, stroke=sw + extra, join=s.join, cap=s.cap, blur=blur)
            if s.dash:
                d = s.dash if len(s.dash) % 2 == 0 else s.dash * 2
                p.setPathEffect(skia.DashPathEffect.Make(d, anim.num(s.dash_offset, ctx)))
            return p

        head = _arrow_head(outline, sw * s.head) if s.shape == "arrow" else None
        for sh in s.shadows:
            c, bl = anim.color(sh.color, ctx), anim.num(sh.blur, ctx)
            cv.save()
            cv.translate(anim.num(sh.dx, ctx), anim.num(sh.dy, ctx))
            if (fill is not None and fill[3] > 0.004) or s.gradient:
                cv.drawPath(base, paint(c, alpha * (fill[3] if fill is not None and not s.gradient else 1.0), blur=bl))
            if scol is not None and sw > 0:
                cv.drawPath(outline, stroke_paint(c, sh.spread * 2, bl))
            if head:
                cv.drawPath(head, paint(c, alpha, blur=bl))
            cv.restore()
        rect = skia.Rect.MakeWH(max(w, 1), max(h, 1))
        if not is_open and (fill is not None or s.gradient):
            p = paint(fill or (1, 1, 1, 1), alpha)
            if s.gradient:
                p.setShader(gradient_shader(s.gradient, rect, anim.num(s.gradient.angle, ctx)))
                p.setAlphaf(alpha)
            if s.shape == "progress_bar" and scol is not None:
                bg = skia.RRect.MakeRectXY(rect, min(anim.num(s.radius, ctx), w / 2, h / 2), min(anim.num(s.radius, ctx), w / 2, h / 2))
                cv.drawRRect(bg, paint(scol, alpha))
            cv.drawPath(base, p)
        if s.shape == "progress_ring" and s.gradient is None and s.stroke is not None and s.fill is not None:
            track = skia.PathBuilder()
            track.addOval(rect)
            cv.drawPath(track.detach(), paint(scol, alpha, stroke=sw))
            cv.drawPath(outline, paint(anim.color(s.fill, ctx), alpha, stroke=sw, cap=s.cap))
        elif scol is not None and sw > 0 and s.shape != "progress_bar":
            p = stroke_paint(scol)
            if is_open and s.gradient:
                p.setShader(gradient_shader(s.gradient, rect, anim.num(s.gradient.angle, ctx)))
            cv.drawPath(outline, p)
            if head:
                cv.drawPath(head, paint(scol, alpha))

    rep = s.repeat or {}
    for i in range(count):
        cv.save()
        if i:
            cv.translate(float(rep.get("dx", 0)) * i, float(rep.get("dy", 0)) * i)
            cv.translate(w / 2, h / 2)
            cv.rotate(float(rep.get("rotation", 0)) * i)
            z = float(rep.get("scale", 1.0)) ** i
            cv.scale(z, z)
            cv.translate(-w / 2, -h / 2)
        draw_one(float(rep.get("opacity", 1.0)) ** i)
        cv.restore()
    return r.done(), w, h, pad


def _trim(p: skia.Path, a: float, b: float, off: float) -> skia.Path:
    out = skia.Path()
    lo, hi = min(a, b) + off, max(a, b) + off
    if hi - lo <= 1e-5:
        return out
    meas = skia.PathMeasure(p, False)
    while True:
        ln = meas.getLength()
        if ln > 0:
            s, e = lo % 1.0, lo % 1.0 + (hi - lo)
            meas.getSegment(s * ln, min(1.0, e) * ln, out, True)
            if e > 1.0:
                meas.getSegment(0, (e - 1.0) * ln, out, True)
        if not meas.nextContour():
            break
    return out


def _displace(p: skia.Path, amount: float, detail: float, phase: float, seed: float) -> skia.Path:
    out = skia.Path()
    meas = skia.PathMeasure(p, False)
    ci = 0
    while True:
        ln = meas.getLength()
        if ln > 0:
            closed = meas.isClosed()
            n = max(6, int(ln / max(4.0, detail)))
            pts = []
            for i in range(n if closed else n + 1):
                res = meas.getPosTan(ln * i / n)
                if not res:
                    continue
                q, _ = res
                sd = seed + ci * 7 + i * 3.7
                pts.append((q.x() + anim.value_noise(phase + sd, 1) * amount, q.y() + anim.value_noise(phase + sd + 50, 2) * amount))
            out.addPath(_smooth(pts, closed))
        ci += 1
        if not meas.nextContour():
            return out


# --------------------------------------------------------------------------- SVG


def _svg_source(path: str) -> bytes:
    """The file with the short names written out that Illustrator gives to namespaces in the DOCTYPE; Skia refuses every file that declares any.
    Long or nested ones are left alone, so that a file made to blow up is refused."""
    import re

    data = Path(path).read_bytes()
    dtd = re.search(rb"<!DOCTYPE[^\[>]*\[(.*?)\]\s*>", data, re.S)
    if dtd is None:
        return data
    names: dict[bytes, bytes] = dict(re.findall(rb"<!ENTITY\s+([\w.:-]+)\s+[\"']([^\"'&<%]{0,200})[\"']\s*>", dtd.group(1)))
    rest, ref = data[: dtd.start()] + data[dtd.end() :], rb"&([\w.:-]+);"
    if sum(len(names.get(n, b"")) for n in re.findall(ref, rest)) > 100_000:
        return data
    return re.sub(ref, lambda m: names.get(m.group(1), m.group(0)), rest)


def svg_tree(path: str) -> Any:
    """The elements of an SVG, or None when it cannot be read or declares entities beyond the short names of Illustrator: those are the one
    way an XML file can attack its reader."""
    import xml.etree.ElementTree as ET

    data = _svg_source(path)
    if any("<!ENTITY".encode(q) in data for q in ("ascii", "utf-16-le", "utf-16-be")):
        return None
    try:
        return ET.fromstring(data)
    except (ET.ParseError, ValueError, LookupError):
        return None


@lru_cache(64)
def _svg(path: str, mtime: float) -> Any:
    data = _svg_source(path)  # the stream reads from it without a copy, so it has to have a name
    dom = skia.SVGDOM.MakeFromStream(skia.MemoryStream(data))
    if dom is None:
        raise UserError(f"Cannot parse SVG {path}", "The file is cut off or damaged; export it again from the program it came from")
    return dom


def svg_size(p: Path) -> tuple[int, int]:
    import re

    head = p.read_text(errors="ignore")[:4000]
    m = re.search(r"<svg[^>]*>", head, re.S)
    tag = m.group(0) if m else ""
    vb = re.search(r'viewBox\s*=\s*["\']([^"\']+)', tag)
    dims = []
    for a in ("width", "height"):
        q = re.search(rf'\b{a}\s*=\s*["\']\s*([\d.]+)(?:px)?\s*["\']', tag)
        dims.append(float(q.group(1)) if q else 0.0)
    if (not dims[0] or not dims[1]) and vb:
        v = [float(x) for x in re.split(r"[\s,]+", vb.group(1).strip())]
        dims = [dims[0] or v[2], dims[1] or v[3]]
    return max(1, round(dims[0] or 512)), max(1, round(dims[1] or 512))


def render_svg(path: str, w: int, h: int) -> np.ndarray:
    dom = _svg(path, Path(path).stat().st_mtime)
    nw, nh = svg_size(Path(path))
    r = Raster(w, h)
    r.canvas.scale(w / nw, h / nh)
    dom.setContainerSize(skia.Size(nw, nh))
    under, over = _embedded(path, Path(path).stat().st_mtime)
    smooth = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    for im, box in under:
        r.canvas.drawImageRect(im, box, smooth)
    dom.render(r.canvas)
    for im, box in over:
        r.canvas.drawImageRect(im, box, smooth)
    return r.done()


@lru_cache(16)
def _embedded(path: str, mtime: float) -> tuple[list[tuple[Any, Any]], list[tuple[Any, Any]]]:
    """Pictures stored inside an SVG, which this build of Skia skips: those below everything else and those on top of everything else."""
    import base64

    del mtime
    text = _svg_source(path).decode(errors="ignore")
    if "<image" not in text or ";base64," not in text:
        return [], []
    root = svg_tree(path)
    if root is None:
        return [], []
    vb = [float(v) for v in root.get("viewBox", "").replace(",", " ").split()]
    nw, nh = svg_size(Path(path))
    x0, y0, kx, ky = (vb[0], vb[1], nw / vb[2], nh / vb[3]) if len(vb) == 4 else (0.0, 0.0, 1.0, 1.0)
    drawn = [e for e in root if isinstance(e.tag, str) and e.tag.rpartition("}")[2] not in ("defs", "title", "desc", "metadata", "style")]
    other = [i for i, e in enumerate(drawn) if e.tag.rpartition("}")[2] != "image"]
    under: list[tuple[Any, Any]] = []
    over: list[tuple[Any, Any]] = []
    for i, e in enumerate(drawn):
        ref = e.get("href") or e.get("{http://www.w3.org/1999/xlink}href") or ""
        if i in other or ";base64," not in ref or e.get("transform") or other and other[0] < i < other[-1]:
            continue
        try:
            im = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(base64.b64decode(ref.partition(";base64,")[2])))
            x, y, w, h = ((float(e.get(k, "0").removesuffix("px")) - o) * s for k, o, s in (("x", x0, kx), ("y", y0, ky), ("width", 0, kx), ("height", 0, ky)))
        except ValueError:
            continue
        if im is None or w <= 0 or h <= 0:
            continue
        k = min(w / im.width(), h / im.height())  # as preserveAspectRatio does unless told otherwise
        (under if not other or i < other[0] else over).append((im.withDefaultMipmaps(), skia.Rect.MakeXYWH(x + (w - im.width() * k) / 2, y + (h - im.height() * k) / 2, im.width() * k, im.height() * k)))
    return under, over


# --------------------------------------------------------------------------- masks


def mask_shape(m: Mask, ctx: EvalCtx, w: int, h: int, k: float, offset: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """Rasterise a geometric mask into a w x h buffer. ``k`` = buffer px per canvas px; ``offset`` = track delta (dx, dy, scale, rot)."""
    r = Raster(w, h)
    cv = r.canvas
    x, y = anim.num(m.x, ctx) * w, anim.num(m.y, ctx) * h
    mw, mh = anim.num(m.w, ctx) * w, anim.num(m.h, ctx) * h
    rot = anim.num(m.rotation, ctx)
    if offset:
        x += offset[0] * w
        y += offset[1] * h
        mw *= offset[2]
        mh *= offset[2]
        rot += offset[3]
    feather, expand = anim.num(m.feather, ctx) * k, anim.num(m.expand, ctx) * k
    white = (1.0, 1.0, 1.0, 1.0)
    pt = paint(white, blur=feather)
    if m.type in ("linear", "radial"):
        cv.save()
        if m.type == "linear":
            soft = max(feather, 1.0)
            cv.translate(x, y)
            cv.rotate(rot)
            big = (w + h) * 2.0
            sh = skia.GradientShader.MakeLinear([skia.Point(0, -soft / 2), skia.Point(0, soft / 2)], [skia.Color(255, 255, 255, 255), skia.Color(0, 0, 0, 0)])
            q = skia.Paint()
            q.setShader(sh)
            cv.drawRect(skia.Rect.MakeLTRB(-big, -big, big, big), q)
        else:
            cv.translate(x, y)
            cv.rotate(rot)
            cv.scale(max(1e-3, mw / 2), max(1e-3, mh / 2))
            q = skia.Paint()
            inner = max(0.0, 1 - feather / max(1.0, min(mw, mh) / 2))
            q.setShader(skia.GradientShader.MakeRadial(skia.Point(0, 0), 1.0, [skia.Color(255, 255, 255, 255), skia.Color(255, 255, 255, 255), skia.Color(0, 0, 0, 0)], [0, min(inner, 0.999), 1]))
            cv.drawCircle(0, 0, 1, q)
        cv.restore()
        return r.done()[..., 3]
    if m.type == "split":
        cv.translate(x, y)
        cv.rotate(rot)
        cv.drawRect(skia.Rect.MakeLTRB(-(w + h) * 2, -mh / 2, (w + h) * 2, mh / 2), pt)
        return r.done()[..., 3]
    if m.type == "text":
        from .text import draw_text, layout_text

        spec = TextSpec(text=m.text or "TEXT", font=m.font or "Anton", size=mh, max_width=None)
        lay = layout_text(spec, ctx)
        cv.translate(x, y)
        cv.rotate(rot)
        z = min(mw / max(1, lay.w), 4.0)
        cv.scale(z, z)
        cv.translate(-lay.w / 2, -lay.h / 2)
        draw_text(cv, lay, spec, ctx)
        a = r.done()[..., 3]
        return _feather(a, feather)
    if m.type == "brush":
        for st in anim.evaluate(m.points, ctx) or []:
            size = float(st.get("size", 0.05)) * min(w, h)
            soft = float(st.get("soft", 0.5)) * size
            pts = [(p[0] * w, p[1] * h) for p in st["points"]]
            q = paint(white, float(st.get("flow", 1.0)), stroke=max(1.0, size - soft), blur=soft)
            if st.get("erase"):
                q.setBlendMode(skia.BlendMode.kDstOut)
            if len(pts) == 1:
                q.setStyle(skia.Paint.kFill_Style)
                cv.drawCircle(pts[0][0], pts[0][1], max(0.5, (size - soft) / 2), q)
            else:
                cv.drawPath(_smooth(pts, False), q)
        return _feather(r.done()[..., 3], feather)
    if m.type == "path":
        if m.d:
            p = skia.Path()
            mt = skia.Matrix()
            mt.setScale(w, h)
            parse_path(m.d).transform(mt, p)
        else:
            raw = anim.evaluate(m.points, ctx)
            if not raw or len(raw) < 3:
                raise UserError("A path mask needs at least 3 points or SVG path data 'd'")
            if any(len(q) >= 6 for q in raw):
                b = skia.PathBuilder()
                b.moveTo(raw[0][0] * w, raw[0][1] * h)
                n = len(raw)
                for i in range(n):
                    a, c = raw[i], raw[(i + 1) % n]
                    o = a[4:6] if len(a) >= 6 else [0, 0]
                    j = c[2:4] if len(c) >= 6 else [0, 0]
                    b.cubicTo((a[0] + o[0]) * w, (a[1] + o[1]) * h, (c[0] + j[0]) * w, (c[1] + j[1]) * h, c[0] * w, c[1] * h)
                b.close()
                p = b.detach()
            else:
                p = _smooth([(q[0] * w, q[1] * h) for q in raw], True) if m.smooth else _poly([(q[0] * w, q[1] * h) for q in raw])
        if offset:
            b0 = p.getBounds()
            cx, cy = b0.centerX(), b0.centerY()
            mt = skia.Matrix()
            mt.setTranslate(cx + offset[0] * w, cy + offset[1] * h)
            mt.preRotate(offset[3])
            mt.preScale(offset[2], offset[2])
            mt.preTranslate(-cx, -cy)
            q2 = skia.Path()
            p.transform(mt, q2)
            p = q2
        if expand > 0:
            pt.setStyle(skia.Paint.kStrokeAndFill_Style)
            pt.setStrokeWidth(expand * 2)
            pt.setStrokeJoin(skia.Paint.kRound_Join)
        cv.drawPath(p, pt)
        return r.done()[..., 3]
    kinds: dict[str, Any] = {"rect": "rect", "ellipse": "ellipse", "star": "star", "heart": "heart"}
    if m.type not in kinds:
        raise UserError(f"Mask type {m.type!r} is not geometric")
    mw, mh = max(0.0, mw + expand * 2), max(0.0, mh + expand * 2)
    spec2 = ShapeSpec(shape=kinds[m.type], radius=anim.num(m.radius, ctx) * min(mw, mh))
    p, _ = shape_path(spec2, mw, mh, ctx)
    cv.translate(x, y)
    cv.rotate(rot)
    cv.translate(-mw / 2, -mh / 2)
    cv.drawPath(p, pt)
    return r.done()[..., 3]


def _feather(a: np.ndarray, px: float) -> np.ndarray:
    if px < 0.5:
        return a
    import cv2

    return cv2.GaussianBlur(a, (0, 0), px / 2)


def seeded(seed: float) -> random.Random:
    return random.Random(int(seed * 1000) & 0x7FFFFFFF)
