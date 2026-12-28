"""Shape operators, as in After Effects: merge, offset, round corners, pucker and bloat, zigzag, twist, morph.

An outline is handled as contours of cubic curves. A straight side is a cubic whose handles sit on its ends, which is what makes
pucker and bloat bend it. Every operator is a pure function of its numbers, so any of them can be animated.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import skia

from ..core import anim
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import PathOp, ShapeSpec
from .skutil import paint

MERGE = {
    "union": skia.PathOp.kUnion_PathOp, "subtract": skia.PathOp.kDifference_PathOp,
    "intersect": skia.PathOp.kIntersect_PathOp, "exclude": skia.PathOp.kXOR_PathOp,
}  # fmt: skip
AMOUNT = {"offset": 20.0, "round": 24.0, "pucker_bloat": 40.0, "zigzag": 12.0, "twist": 90.0, "morph": 1.0}
Outline = Callable[[ShapeSpec, float, float, EvalCtx], tuple[skia.Path, bool]]


@dataclass
class Contour:
    c: np.ndarray  # (n, 4, 2) cubic curves, each starting where the one before ended
    closed: bool


# --------------------------------------------------------------------------- outlines <-> curves


def contours(p: skia.Path) -> list[Contour]:
    out: list[Contour] = []
    cur: list[np.ndarray] = []
    closed = False

    def end() -> None:
        nonlocal cur, closed
        if cur:
            out.append(Contour(np.stack(cur), closed))
        cur, closed = [], False

    it = skia.Path.Iter(p, False)
    while True:
        verb, raw = it.next()
        if verb == skia.Path.kDone_Verb:
            break
        c = None
        q = np.array([(a.x(), a.y()) for a in raw], float).reshape(-1, 2)
        if verb == skia.Path.kMove_Verb:
            end()
        elif verb == skia.Path.kLine_Verb:
            c = np.stack([q[0], q[0], q[1], q[1]])
        elif verb == skia.Path.kQuad_Verb:
            c = np.stack([q[0], q[0] + (q[1] - q[0]) * 2 / 3, q[2] + (q[1] - q[2]) * 2 / 3, q[2]])
        elif verb == skia.Path.kConic_Verb:
            c = _arc(q[0], q[1], q[2], it.conicWeight())
        elif verb == skia.Path.kCubic_Verb:
            c = q
        else:
            closed = True
            end()
        if c is not None and np.abs(c - c[0]).max() > 1e-6:
            cur.append(c)
    end()
    return out


def _arc(a: np.ndarray, corner: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """The cubic that follows a conic; for w = cos(half the turn) that is a circular arc."""
    k = 4 / 3 * w / (1 + w)
    return np.stack([a, a + (corner - a) * k, b + (corner - b) * k, b])


def to_path(cs: list[Contour], fill: Any = None) -> skia.Path:
    b = skia.PathBuilder()
    for q in cs:
        b.moveTo(*map(float, q.c[0, 0]))
        for s in q.c:
            if np.allclose(s[0], s[1], atol=1e-6) and np.allclose(s[2], s[3], atol=1e-6):
                b.lineTo(*map(float, s[3]))
            else:
                b.cubicTo(*map(float, s[1:].ravel()))
        if q.closed:
            b.close()
    p = b.detach()
    if fill is not None:
        p.setFillType(fill)
    return p


def polyline(pts: np.ndarray, closed: bool) -> Contour:
    nxt = np.roll(pts, -1, 0) if closed else pts[1:]
    a = pts if closed else pts[:-1]
    return Contour(np.stack([a, a, nxt, nxt], 1), closed)


def at(c: np.ndarray, t: Any) -> np.ndarray:
    """Points of curves ``c`` (..., 4, 2) at ``t`` (...)."""
    t = np.asarray(t, float)[..., None]
    u = 1 - t
    return c[..., 0, :] * u**3 + 3 * c[..., 1, :] * u * u * t + 3 * c[..., 2, :] * u * t * t + c[..., 3, :] * t**3


def _dir(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _start(c: np.ndarray) -> np.ndarray:
    """Direction in which a curve leaves its first point."""
    for i in (1, 2, 3):
        if np.linalg.norm(c[i] - c[0]) > 1e-5:
            return _dir(c[i] - c[0])
    return np.array([1.0, 0.0])


def _end(c: np.ndarray) -> np.ndarray:
    return -_start(c[::-1])


class Ruler:
    """Places along a contour by distance."""

    N = 24

    def __init__(self, q: Contour):
        self.c = q.c
        t = np.linspace(0, 1, self.N + 1)
        p = at(q.c[:, None], np.broadcast_to(t, (len(q.c), self.N + 1)))
        d = np.linalg.norm(np.diff(p, axis=1), axis=2)
        self.cum = np.concatenate([[0.0], np.cumsum(d.ravel())])
        self.g = np.concatenate([[0.0], (np.arange(len(q.c))[:, None] + t[1:]).ravel()])
        self.length = float(self.cum[-1])
        self.knots = self.cum[:: self.N]  # distance of every vertex

    def point(self, d: Any) -> np.ndarray:
        g = np.interp(d, self.cum, self.g)
        i = np.minimum(np.floor(g + 1e-12).astype(int), len(self.c) - 1)
        return at(self.c[i], np.clip(g - i, 0, 1))

    def piece(self, a: float, b: float) -> list[np.ndarray]:
        """The curves between two distances, cut exactly."""
        ga, gb = np.interp([a, b], self.cum, self.g)
        out = []
        for i in range(int(ga + 1e-9), min(len(self.c), math.ceil(gb - 1e-9))):
            lo, hi = max(0.0, ga - i), min(1.0, gb - i)
            if hi - lo > 1e-9:
                out.append(_part(self.c[i], lo, hi))
        return out


def _part(c: np.ndarray, a: float, b: float) -> np.ndarray:
    if a <= 1e-9 and b >= 1 - 1e-9:
        return c

    def left(q: np.ndarray, t: float) -> np.ndarray:
        x = [q]
        for _ in range(3):
            x.append(x[-1][:-1] * (1 - t) + x[-1][1:] * t)
        return np.stack([v[0] for v in x])

    q = left(c, b)
    return left(q[::-1], 1 - a / b)[::-1] if a > 1e-9 else q


# --------------------------------------------------------------------------- operators on one outline


def _path(p: skia.Path, f: Callable[[Contour], Contour | None]) -> skia.Path:
    return to_path([r for q in contours(p) for r in [f(q)] if r is not None and len(r.c)], p.getFillType())


def round_corners(p: skia.Path, radius: float) -> skia.Path:
    """A true circle of this radius in every corner, between straight sides and curves alike; smaller where the sides are too short."""
    if radius <= 0.01:
        return p

    def one(q: Contour) -> Contour:
        n = len(q.c)
        turn = np.zeros(n)  # at the start of curve i
        for i in range(0 if q.closed else 1, n):
            a, b = _end(q.c[i - 1]), _start(q.c[i])
            turn[i] = abs(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b)))
        r = Ruler(q)
        side = np.diff(r.knots)
        corners = [i for i in range(n) if turn[i] > 0.3 or (turn[i] > 0.03 and min(side[i - 1], side[i]) > radius / 2)]  # a curve drawn with many short sides has no corners
        if not corners:
            return q
        k = corners[0]  # start the contour at a corner, so that every side runs from corner to corner
        if q.closed and k:
            q = Contour(np.roll(q.c, -k, 0), True)
            turn = np.roll(turn, -k)
            corners = [i - k for i in corners]
            r = Ruler(q)
        stops = [*corners, n] if q.closed else [0, *corners, n]
        d = [r.knots[i] for i in stops]
        side = np.diff(d)
        m = len(side)
        cut = np.zeros(m + 1)
        for j in range(m + 1):
            v = stops[j] % n if q.closed else stops[j]
            if not q.closed and j in (0, m):
                continue
            room = min(side[j - 1] if j else side[-1], side[j % m])
            cut[j] = min(radius * math.tan(min(turn[v], math.pi * 0.98) / 2), room / 2 * 0.999)
        out: list[np.ndarray] = []
        parts = [r.piece(d[j] + cut[j], d[j + 1] - cut[j + 1]) for j in range(m)]
        for j in range(m):
            out += parts[j]
            nxt = parts[(j + 1) % m] if q.closed or j + 1 < m else None
            if nxt and parts[j]:
                a, b = parts[j][-1][3], nxt[0][0]
                ta, tb = _end(parts[j][-1]), _start(nxt[0])
                den = ta[0] * tb[1] - ta[1] * tb[0]
                e = b - a
                s = (e[0] * tb[1] - e[1] * tb[0]) / den if abs(den) > 1e-6 else 0.0
                top = a + ta * s if 0 < s < 4 * np.linalg.norm(e) else q.c[stops[j + 1] % n, 0]
                half = abs(math.atan2(den, float(ta @ tb))) / 2
                out.append(_arc(a, top, b, max(0.05, math.cos(half))))
        return Contour(np.stack(out), q.closed)

    return _path(p, one)


def pucker_bloat(p: skia.Path, amount: float) -> skia.Path:
    """Vertices move to the centre and handles away from it (bloat, above 0), or the other way round (pucker)."""
    k = amount / 100
    if abs(k) < 1e-4:
        return p

    def one(q: Contour) -> Contour:
        v = q.c[:, 0] if q.closed else np.concatenate([q.c[:, 0], q.c[-1:, 3]])
        mid = v.mean(0)
        c = q.c.copy()
        c[:, [0, 3]] += (mid - c[:, [0, 3]]) * k
        c[:, [1, 2]] -= (mid - c[:, [1, 2]]) * k
        return Contour(c, q.closed)

    return _path(p, one)


def zigzag(p: skia.Path, size: float, ridges: float, smooth: bool) -> skia.Path:
    """Points step out and in by ``size`` along the outline, ``ridges`` times between two corners."""
    n = max(0, round(ridges))
    if abs(size) < 0.01 or not n:
        return p
    from .shapes import _poly, _smooth

    out = skia.Path()
    for q in contours(p):
        count = [n] * len(q.c)
        if q.closed and sum(count) % 2 != len(q.c) % 2:
            count[-1] += 1  # an even number of points, or two neighbours would step the same way
        r = Ruler(q)
        pts, nor = [], []
        for i, m in enumerate(count):
            d = r.knots[i] + (r.knots[i + 1] - r.knots[i]) * np.arange(m + 1) / (m + 1)
            x = r.point(d)
            e = 0.5
            t = _dir(r.point(np.minimum(d + e, r.knots[i + 1])) - r.point(np.maximum(d - e, r.knots[i])))
            before = _end(q.c[i - 1]) if q.closed or i else _start(q.c[0])
            t[0] = _dir(before + _start(q.c[i]) + 1e-9)
            pts.append(x)
            nor.append(np.stack([t[:, 1], -t[:, 0]], 1))
        if not q.closed:
            pts.append(q.c[-1:, 3])
            t = _end(q.c[-1])
            nor.append(np.array([[t[1], -t[0]]]))
        x, y = np.concatenate(pts), np.concatenate(nor)
        x = x + y * size * np.where(np.arange(len(x)) % 2, -1.0, 1.0)[:, None]
        pairs = [(float(a), float(b)) for a, b in x]
        out.addPath(_smooth(pairs, q.closed) if smooth else _poly(pairs, q.closed))
    out.setFillType(p.getFillType())
    return out


def _dense(q: Contour, step: float = 3.0) -> np.ndarray:
    """Points close enough to look like the curve, with every corner among them."""
    r = Ruler(q)
    n = int(min(1600, max(48, r.length / step)))
    d = np.union1d(np.round(np.linspace(0, r.length, n + 1), 4), np.round(r.knots, 4))
    d = d[np.concatenate([[True], np.diff(d) > 1e-3])]
    return r.point(d[:-1] if q.closed else d)


def twist(p: skia.Path, angle: float) -> skia.Path:
    """Turns the middle by ``angle`` degrees and the rim not at all."""
    if abs(angle) < 0.01:
        return p
    b = p.computeTightBounds()
    mid = np.array([b.centerX(), b.centerY()])
    cs = contours(p)
    far = max((float(np.linalg.norm(q.c.reshape(-1, 2) - mid, axis=1).max()) for q in cs), default=1.0) or 1.0

    def one(q: Contour) -> Contour:
        x = _dense(q) - mid
        a = math.radians(angle) * (1 - np.clip(np.linalg.norm(x, axis=1) / far, 0, 1))
        c, s = np.cos(a), np.sin(a)
        return polyline(np.stack([x[:, 0] * c - x[:, 1] * s, x[:, 0] * s + x[:, 1] * c], 1) + mid, q.closed)

    return _path(p, one)


def offset(p: skia.Path, amount: float, join: str) -> skia.Path:
    """Grow or shrink by a distance."""
    if abs(amount) < 0.01:
        return p
    band = outline_of(p, abs(amount) * 2, join, "butt")
    return skia.Op(p, band, skia.PathOp.kUnion_PathOp if amount > 0 else skia.PathOp.kDifference_PathOp) or p


def outline_of(p: skia.Path, width: float, join: str = "round", cap: str = "round") -> skia.Path:
    """The area a stroke covers."""
    out = skia.Path()
    paint(None, stroke=width, join=join, cap=cap).getFillPath(p, out)
    return out


# --------------------------------------------------------------------------- morph


def _area(x: np.ndarray) -> float:
    a, b = x, np.roll(x, -1, 0)
    return float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)


def _flip(q: Contour) -> Contour:
    return Contour(q.c[::-1, ::-1], q.closed)


def _corner_to_corner(a: Contour, b: Contour, k: float) -> Contour | None:
    """Outlines built alike (two rectangles, two stars, a path and its edited copy) keep their corners and curves on the way."""
    n = len(a.c)
    if a.closed != b.closed or len(b.c) != n:
        return None
    line = lambda c: np.linalg.norm(c[:, 0] - c[:, 1], axis=1) + np.linalg.norm(c[:, 2] - c[:, 3], axis=1) < 1e-5  # noqa: E731
    la, lb = line(a.c), line(b.c)
    x, y = a.c[:, 0] - a.c[:, 0].mean(0), b.c[:, 0] - b.c[:, 0].mean(0)
    best: tuple[float, int] | None = None
    for s in range(n if a.closed else 1):
        if (la == np.roll(lb, -s)).all():
            d = float(((x - np.roll(y, -s, 0)) ** 2).sum())
            if best is None or d < best[0] * 0.998 - 1e-6:
                best = (d, s)
    return Contour(a.c + (np.roll(b.c, -best[1], 0) - a.c) * k, a.closed) if best else None


def _pair(a: Contour, b: Contour, k: float) -> Contour:
    """Between two contours: same direction, starts matched so that points travel as little as possible, corners of both kept."""
    closed = a.closed and b.closed
    ra = Ruler(a)
    n = 96
    u = np.arange(n) / n
    xa = ra.point(u * ra.length)
    if closed and _area(xa) * _area(Ruler(b).point(u * Ruler(b).length)) < 0:
        b = _flip(b)
    if alike := _corner_to_corner(a, b, k):
        return alike
    rb = Ruler(b)
    shift = 0.0
    if closed:
        xb = rb.point(u * rb.length)
        p, q = xa - xa.mean(0), xb - xb.mean(0)
        cost = np.array([((p - np.roll(q, -s, 0)) ** 2).sum() for s in range(n)])
        s = int(np.flatnonzero(cost <= cost.min() * 1.002 + 1e-6)[0])  # symmetrical shapes have several best answers: always take the first
        shift = s / n
    m = int(min(900, max(120, max(ra.length, rb.length) / 3)))
    grid = np.linspace(0, 1, m + 1)[: m if closed else m + 1]
    ka, kb = ra.knots / ra.length, rb.knots / rb.length - shift
    w = np.concatenate([grid, ka, kb % 1.0 if closed else kb])
    w = np.unique(np.round(w % 1.0 if closed else np.clip(w, 0, 1), 7))
    pa = ra.point(w * ra.length)
    v = w + shift
    pb = rb.point((v % 1.0 if closed else np.clip(v, 0, 1)) * rb.length)
    return polyline(pa + (pb - pa) * k, closed)


def morph(p: skia.Path, to: skia.Path, k: float) -> skia.Path:
    """0 is the first outline, 1 the second. Holes and separate parts are matched by size; extra ones grow out of a point."""
    if abs(k) < 1e-5:
        return p
    if abs(k - 1) < 1e-5:
        return to
    a, b = contours(p), contours(to)
    if not a or not b:
        return p if k < 0.5 else to
    size = lambda q: -abs(_area(_dense(q, 12))) if q.closed else -Ruler(q).length  # noqa: E731
    a, b = sorted(a, key=size), sorted(b, key=size)
    out = [_pair(x, y, k) for x, y in zip(a, b)]
    for rest, share in ((a[len(b) :], 1 - k), (b[len(a) :], k)):
        for q in rest:
            mid = q.c[:, 0].mean(0)
            out.append(Contour(mid + (q.c - mid) * max(0.0, share), q.closed))
    r = to_path(out, p.getFillType() if k < 0.5 else to.getFillType())
    if len(out) > 1 and all(q.closed for q in out):  # holes stay holes whatever way each contour runs
        r.setFillType(skia.PathFillType.kEvenOdd)
    return r


def between(paths: list[skia.Path], where: float) -> skia.Path:
    """A position in a list of outlines: 1.25 is a quarter of the way from the second to the third."""
    i = max(0, min(len(paths) - 2, math.floor(where)))
    return morph(paths[i], paths[i + 1], where - i) if len(paths) > 1 else paths[0]


# --------------------------------------------------------------------------- the stack


def _placed(o: PathOp, w: float, h: float, ctx: EvalCtx, outline: Outline) -> tuple[skia.Path, bool]:
    """The second shape, its box centred on the first one's and moved from there."""
    s = o.shape
    if s is None:
        raise UserError(f"Shape operator {o.type} needs a second shape", '{"type":"subtract","shape":{"shape":"ellipse","w":120,"h":120},"x":80}')
    sw, sh = max(0.0, anim.num(s.w, ctx, ctx.w)), max(0.0, anim.num(s.h, ctx, ctx.h))
    p, is_open = outline(s, sw, sh, ctx)
    if is_open and o.type != "morph":
        p, is_open = outline_of(p, anim.num(s.stroke_width, ctx) or 8.0, s.join, s.cap), False
    kx, ky = anim.vec2(o.scale, ctx)
    m = skia.Matrix()
    m.setTranslate(w / 2 + anim.num(o.x, ctx, w), h / 2 + anim.num(o.y, ctx, h))
    m.preRotate(anim.num(o.rotation, ctx))
    m.preScale(kx or 1e-6, ky or 1e-6)
    m.preTranslate(-sw / 2, -sh / 2)
    out = skia.Path()
    p.transform(m, out)
    return out, is_open


def apply(ops: list[PathOp], p: skia.Path, is_open: bool, w: float, h: float, ctx: EvalCtx, outline: Outline) -> tuple[skia.Path, bool]:
    """Run operators in order, each on the result of the one before."""
    for o in ops:
        if not o.enabled:
            continue
        a = anim.num(o.amount, ctx) if o.amount is not None else AMOUNT.get(o.type, 0.0)
        if o.type in MERGE:
            other, _ = _placed(o, w, h, ctx, outline)
            if is_open:
                p, is_open = outline_of(p, 8.0), False
            got = skia.Op(p, other, MERGE[o.type])
            if got is None:
                raise UserError(f"These outlines could not be merged ({o.type})", "Move one of them by a pixel, or simplify the path")
            p = got
        elif o.type == "morph":
            other, other_open = _placed(o, w, h, ctx, outline)
            p = morph(p, other, a)
            is_open = is_open and other_open
        elif o.type == "offset":
            p = offset(p, a, o.join)
        elif o.type == "round":
            p = round_corners(p, a)
        elif o.type == "pucker_bloat":
            p = pucker_bloat(p, a)
        elif o.type == "zigzag":
            p = zigzag(p, a, anim.num(o.ridges, ctx), o.smooth)
        elif o.type == "twist":
            p = twist(p, a)
    return p, is_open
