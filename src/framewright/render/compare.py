"""Two pictures of the same thing in one clip: both sides, the divider, its handle and the labels come from one position, so they stay together."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import skia

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import parse_color
from ..core.model import Clip, CompareSpec, Sequence, Side, Stroke, TextBox, TextSpec
from ..library.align import plain
from ..library.chart_colors import on
from .gl import Target
from .skutil import Raster, paint

if TYPE_CHECKING:
    from .compositor import Layer, Renderer

# position 0..1 of the divider over the clip: (seconds at normal speed, position)
SWEEP = ((0.0, 1.0), (0.5, 1.0), (1.8, 0.0), (2.5, 0.0), (3.5, 0.5))
CROSS = ((0.0, 1.0), (0.9, 1.0), (1.5, 0.0), (2.6, 0.0), (3.2, 1.0))
REVEAL = {"slide": ((0.0, 1.0), (0.5, 1.0), (2.1, 0.0)), "cross": ((0.0, 1.0), (0.9, 1.0), (1.7, 0.0))}

MIX = """uniform sampler2D B;uniform float p,at,line,soft;uniform int stand,cross;uniform vec4 ink;
vec4 effect(vec2 uv){vec4 a=texture(tex,uv),b=texture(B,uv);if(cross==1)return mix(b,a,p);
  float d=(stand==1?uv.x*res.x:uv.y*res.y)-at;vec4 c=mix(a,b,sat(d+.5));
  float sh=exp(-max(0.,abs(d)-line*.5)/max(soft,1.))*.28*step(.001,line);c.rgb*=1.-sh;
  float l=sat(line*.5-abs(d)+.5)*step(.001,line)*ink.a;return mix(c,vec4(ink.rgb,1.)*max(c.a,l),l);}"""


def moves(s: CompareSpec, t: float, dur: float) -> float:
    """Where the divider is: 1 = only before, 0 = only after."""
    if s.motion == "still":
        return 0.5 if s.style != "cross" else 0.0
    if s.motion == "loop":
        turns = max(1, round(dur / 4.0))
        x = math.cos(2 * math.pi * turns * t / max(1e-6, dur))
        if s.style == "cross":  # rests at both ends instead of standing half-way
            return anim.ease_fn("in_out_cubic")(min(1.0, max(0.0, 0.5 + x * 1.6)))
        return 0.5 + 0.44 * math.sin(2 * math.pi * turns * t / max(1e-6, dur))
    keys = REVEAL["cross" if s.style == "cross" else "slide"] if s.motion == "reveal" else CROSS if s.style == "cross" else SWEEP
    k = min(1.0, 0.86 * dur / keys[-1][0])  # a short clip moves faster and still comes to rest
    for (a, u), (b, v) in zip(keys, keys[1:]):
        if t < b * k:
            return u + (v - u) * anim.ease_fn("in_out_cubic")(max(0.0, (t / k - a) / (b - a)))
    return keys[-1][1]


def place(s: CompareSpec, ctx: EvalCtx) -> float:
    p = moves(s, ctx.own, ctx.span) if s.position is None else anim.num(s.position, ctx)
    return max(0.0, min(1.0, p))


def stands(s: CompareSpec, w: float, h: float) -> bool:
    if s.upright is not None:
        return s.upright
    return s.style != "side" or w > h * 1.15


def _source(r: Renderer, c: Clip, side: Side, which: str, ctx: EvalCtx, w: float, h: float) -> tuple[Target, float, float]:
    a = r.doc.asset(side.asset)
    if a.kind == "image":
        return r.image(a, w, h), float(a.width), float(a.height)
    rt = c.retime if c.retime.freeze is None else c.retime.model_copy(update={"freeze": c.retime.freeze + side.src_in})
    q = c.model_copy(update={"id": f"{c.id}:{which}", "kind": "video", "asset": a.id, "src_in": c.src_in + side.src_in, "retime": rt})
    tex = r.video(a, q, ctx)
    assert tex is not None
    return tex, float(a.width), float(a.height)


def window(s: CompareSpec, aw: float, ah: float, w: float, h: float) -> np.ndarray:
    """From a cell w x h (canvas px) to the before picture in 0..1: the shared part fills the cell, cut around the focus."""
    x0, y0, x1, y1 = s.area
    pw, ph = max(1e-6, (x1 - x0) * aw), max(1e-6, (y1 - y0) * ah)
    f = max(w / pw, h / ph)
    vw, vh = w / f, h / f
    cx = min(max(s.focus[0] * aw, x0 * aw + vw / 2), x1 * aw - vw / 2)
    cy = min(max(s.focus[1] * ah, y0 * ah + vh / 2), y1 * ah - vh / 2)
    return np.array([[1 / f / aw, 0, (cx - vw / 2) / aw], [0, 1 / f / ah, (cy - vh / 2) / ah], [0, 0, 1.0]])


def box_of(s: CompareSpec, c: Clip, aw: float, ah: float, w: float, h: float) -> tuple[float, float]:
    """Room taken in a box: all of it, or with fit="contain" as much as both pictures need uncut."""
    if c.fit != "contain":
        return w, h
    r = (s.area[2] - s.area[0]) * aw / max(1e-6, (s.area[3] - s.area[1]) * ah)
    if s.style == "side":
        r = r * 2 if stands(s, w, h) else r / 2
    return (w, w / r) if w / r <= h else (h * r, h)


def layer(r: Renderer, seq: Sequence, c: Clip, ctx: EvalCtx, scale: float, zoom: float) -> Layer:
    from .compositor import Layer

    s = c.compare
    assert s
    gpu = r.gpu
    W = seq.width if c.size is None else r.box(c, ctx, seq, seq.width, seq.height)[0]
    H = seq.height if c.size is None else r.box(c, ctx, seq, seq.width, seq.height)[1]
    ba = r.doc.asset(s.before.asset)
    w, h = box_of(s, c, float(ba.width or 1), float(ba.height or 1), W, H)
    k = min(scale * min(zoom, 2.0), 8192 / max(w, h))
    u = min(seq.width, seq.height) / 1080
    stand = stands(s, w, h)
    gap = s.gap * u if s.style == "side" else 0.0
    cw, ch = ((w - gap) / 2, h) if s.style == "side" and stand else (w, (h - gap) / 2) if s.style == "side" else (w, h)
    pw, ph = max(1, round(cw * k)), max(1, round(ch * k))
    seen = window(s, float(ba.width or 1), float(ba.height or 1), cw, ch)
    A, aw, ah = _source(r, c, s.before, "before", ctx, k / seen[0, 0], k / seen[1, 1])
    B, bw, bh = _source(r, c, s.after, "after", ctx, k / seen[0, 0], k / seen[1, 1])
    view = seen @ np.diag([cw / pw, ch / ph, 1.0])
    warp = np.array(s.warp) if s.warp else plain(aw, ah, bw, bh)

    def draw(tex: Target, inv: np.ndarray, size: tuple[float, float]) -> Target:
        shrink = tex.w / size[0] * abs(inv[0, 0])
        if shrink > 1.05 and (tex.fbo is not None or tex.cached):
            gpu.mipmaps(tex)
        out = gpu.solid((0, 0, 0, 0), pw, ph)
        r.draw_place(out, tex, [inv], size, 1.0, False, cubic=shrink < 0.95)
        gpu.release(tex)
        return out

    one, two = draw(A, np.diag([aw, ah, 1.0]) @ view, (aw, ah)), draw(B, np.diag([bw, bh, 1.0]) @ warp @ view, (bw, bh))
    p = place(s, ctx)
    long = w if stand else h
    out_by = (s.line / 2 + (46 if s.handle and s.line else 0) + 4) * u if s.line else 0.0  # at 0 and 1 the divider has left the picture
    at = p * (long + 2 * out_by) - out_by
    tw, th = max(1, round(w * k)), max(1, round(h * k))
    if s.style == "side":
        out = gpu.solid((0, 0, 0, 0), tw, th)
        for tex, x, y in ((one, 0.0, 0.0), (two, tw - pw if stand else 0.0, 0.0 if stand else th - ph)):
            r.draw_place(out, tex, [np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.0]])], (pw, ph), 1.0, True)
    else:
        ink = parse_color(s.line_color)
        out = gpu.draw(gpu.target(tw, th), gpu.full_source(MIX), {"p": p, "at": at * k, "line": s.line * u * k, "soft": 14 * u * k, "stand": int(stand), "cross": int(s.style == "cross"), "ink": ink}, {"tex": one, "B": two})
    gpu.release(one, two)

    def stamp(art: tuple[Target, float, float, float], x: float, y: float, alpha: float) -> None:
        """Lay a small drawing on the picture, its left top corner at x, y canvas px."""
        tex, _, _, pad = art
        if alpha > 0.003:
            r.draw_place(out, tex, [np.array([[1, 0, -round((x - pad) * k)], [0, 1, -round((y - pad) * k)], [0, 0, 1.0]])], (tex.w, tex.h), alpha, True)

    if s.style == "slide" and s.handle and s.line > 0:
        d = 92 * u
        art = _handle(r, d, stand, s.line_color, k)
        x, y = (at, h / 2) if stand else (w / 2, at)
        stamp(art, x - d / 2, y - d / 2, 1.0)
    full = c.size is None
    tall = h > w * 1.15
    m = 0.05 * min(w, h) if not full else 0.06 * min(w, h)
    top = max(m, 0.09 * h) if full and tall else m  # clear of the app's own bar
    for i, side in enumerate((s.before, s.after)):
        if not side.label:
            continue
        art = _label(r, s, side.label, i, u, k, (cw if s.style == "side" else w * (0.5 if stand else 1.0)) - 2 * m)
        _, lw, lh, _ = art
        soft = 0.6 * lh
        if s.style == "side":
            x0, y0 = (w - cw if stand else 0.0) if i else 0.0, (0.0 if stand else h - ch) if i else 0.0
            stamp(art, x0 + m, y0 + (top if not i or stand else m), 1.0)
        elif s.style == "cross":
            stamp(art, m, top if tall else h - m - lh, max(0.0, 1 - 2.5 * (p if i else 1 - p)))
        elif stand:
            x = w - m - lw if i else m
            stamp(art, x, top if tall else h - m - lh, _ramp((x - at) if i else (at - x - lw), soft))
        else:
            y = h - max(m, 0.2 * h if full and tall else m) - lh if i else top
            stamp(art, m, y, _ramp((y - at) if i else (at - y - lh), soft))
    return Layer(out, w, h, tw / w, 0.0, s.style != "side" and ba.has_alpha is False)


def _ramp(x: float, over: float) -> float:
    """A label is there while the divider is clear of it."""
    k = max(0.0, min(1.0, x / over))
    return k * k * (3 - 2 * k)


def _label(r: Renderer, s: CompareSpec, text: str, i: int, u: float, k: float, room: float) -> tuple[Target, float, float, float]:
    from .text import render_text

    ground = (s.colors + ["#101114E0", "#FFFFFF"][len(s.colors) :])[i]
    z = s.label_size * u
    key = ("compare", text, ground, s.font, round(z, 2), round(k, 4), round(room))
    if key not in r.gpu.uploads:
        px, py = z * 0.62, z * 0.42
        sp = TextSpec(text=text, font=s.font, weight=700, size=z, color=on(ground[:7]) if ground.startswith("#") else "#FFFFFF", max_width=max(z * 2, room - 2 * px), max_lines=2, fit=True, line_height=1.1, box=TextBox(color=ground, pad_x=px, pad_y=py, radius=z * 0.36, stroke=Stroke(color="#00000040", width=0.045 * z)))  # an edge, for a light label on a light picture
        arr, w, h, pad = render_text(sp, EvalCtx(), k)
        r.gpu.upload(arr, key)
        r._dims[key] = (w + 2 * px, h + 2 * py, pad - px)
    w, h, pad = r._dims[key]
    return r.gpu.uploads[key], w, h, pad


def _handle(r: Renderer, d: float, stand: bool, color: str, k: float) -> tuple[Target, float, float, float]:
    key = ("compare handle", round(d, 2), stand, color, round(k, 4))
    pad = d * 0.3
    if key not in r.gpu.uploads:
        n = math.ceil((d + 2 * pad) * k)
        q = Raster(n, n)
        cv = q.canvas
        cv.scale(k, k)
        cv.translate(pad + d / 2, pad + d / 2)
        if not stand:
            cv.rotate(90)
        cv.drawCircle(0, d * 0.03, d / 2, paint(parse_color("#00000066"), blur=d * 0.2))
        cv.drawCircle(0, 0, d / 2, paint(parse_color(color)))
        for side in (-1, 1):
            b = skia.PathBuilder()
            b.moveTo(side * d * 0.15, -d * 0.15)
            b.lineTo(side * d * 0.3, 0)
            b.lineTo(side * d * 0.15, d * 0.15)
            cv.drawPath(b.detach(), paint(parse_color(on(color)), stroke=d * 0.075))
        r.gpu.upload(q.done(), key)
        r._dims[key] = (d, d, pad)
    return r.gpu.uploads[key], d, d, pad
