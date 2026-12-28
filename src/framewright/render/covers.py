"""Draws the covers of private places. They are part of the media, below every crop, zoom, effect and device.

Nothing of what lies below goes into a cover: its colours come from around the place, never out of another covered place, and its letters are
invented. A blurred or pixelated copy of real text can be read again with the right font and some patience; this cannot, because there is
nothing in it. Only faces are different: they become a few colours, at most six across. Which covers hold for a file: media/shown.py.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from ..core.color import parse_color
from ..core.model import Cover

Box = tuple[float, float, float, float]
PAD = 0.2  # room above and below the letters, times their height
NEAR = 24  # other covered places one cover can keep clear of
STYLES = {"blur": 0, "pixels": 0, "text": 0, "bar": 1}

SHADER = """uniform sampler2D ink_;uniform vec4 box;uniform vec4 ink,solid;uniform int even,face,hole;uniform float soft,cells;uniform vec4 near[%d];uniform int others;
const float NO=1e6;
vec4 blank(){return vec4(vec3(1.)-ink.rgb,1.);}
float seen(vec2 p){for(int i=0;i<others;i++)if(all(greaterThanEqual(p,near[i].xy))&&all(lessThanEqual(p,near[i].zw)))return 0.;return 1.;}
vec2 on(vec2 p){return clamp(p,.5/res,1.-.5/res);}
vec4 at(vec2 p){return textureLod(tex,on(p),0.);}
vec4 middle(vec4 a[24],float k[24]){int n=0;for(int i=0;i<24;i++)if(k[i]<NO)n++;if(n==0)return blank();
  for(int i=1;i<24;i++)for(int j=i;j>0;j--){if(k[j]<k[j-1]){vec4 q=a[j];a[j]=a[j-1];a[j-1]=q;float h=k[j];k[j]=k[j-1];k[j-1]=h;}}
  int u=max(0,n/2-2),v=min(n,n/2+2);vec4 s=vec4(0);for(int i=u;i<v;i++)s+=a[i];return s/float(v-u);}
vec4 side(vec2 a,vec2 b,out float w){vec4 s=vec4(0);w=0.;for(int i=0;i<8;i++){vec2 p=on(mix(a,b,(float(i)+.5)/8.));float k=seen(p);s+=k*at(p);w+=k;}return w>0.?s/w:s;}
vec4 effect(vec2 uv){vec2 q=(uv-box.xy)/(box.zw-box.xy),px=1./res,o=px*(soft+2.);
  vec2 d=max(max(box.xy-uv,uv-box.zw),vec2(0))*res;float far=length(d);if(far>soft+.5)return vec4(0);
  float a=soft>0.?1.-smoothstep(0.,soft+.5,far):1.;q=clamp(q,vec2(0),vec2(1));vec4 c;
  if(face==1){vec2 g=vec2(cells,max(1.,floor(cells*(box.w-box.y)*res.y/((box.z-box.x)*res.x)+.5)));float lod=max(0.,log2((box.z-box.x)*res.x/cells));
    if(even==1){c=textureLod(tex,mix(box.xy,box.zw,(floor(q*g)+.5)/g),lod);}
    else{c=vec4(0);float w=0.;for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){vec2 e=vec2(x,y)*.5;float k=exp(-dot(e,e)*1.2);c+=k*textureLod(tex,clamp(mix(box.xy,box.zw,q+e/g),box.xy,box.zw),lod);w+=k;}c/=w;}
    float r=length((q-.5)*2.);a*=1.-smoothstep(1.32,1.42,r);return hole==1?vec4(a):c*a;}
  vec2 p0=box.xy-o,p1=box.zw+o;
  if(even==1){vec2 e[24];for(int i=0;i<8;i++){float f=(float(i)+.5)/8.;e[i]=vec2(mix(p0.x,p1.x,f),p0.y);e[8+i]=vec2(mix(p0.x,p1.x,f),p1.y);}for(int i=0;i<4;i++){float f=(float(i)+.5)/4.;e[16+i]=vec2(p0.x,mix(p0.y,p1.y,f));e[20+i]=vec2(p1.x,mix(p0.y,p1.y,f));}
    vec4 s[24];float k[24];for(int i=0;i<24;i++){vec2 p=on(e[i]);s[i]=at(p);k[i]=seen(p)>0.?luma(s[i].rgb):NO;}c=middle(s,k);}
  else{vec4 n;vec4 l=side(p0,vec2(p0.x,p1.y),n.x),r=side(vec2(p1.x,p0.y),p1,n.y),t=side(p0,vec2(p1.x,p0.y),n.z),b=side(vec2(p0.x,p1.y),p1,n.w);vec4 w=step(vec4(.5),n)/(vec4(q.x,1.-q.x,q.y*.6,(1.-q.y)*.6)+.08);float z=w.x+w.y+w.z+w.w;c=z>0.?(l*w.x+r*w.y+t*w.z+b*w.w)/z:blank();}
  if(solid.a>0.)c=vec4(solid.rgb,1.);
  float k=textureLod(ink_,q,0.).r;c=mix(c,vec4(ink.rgb,1.)*max(c.a,step(.01,k)),k);return hole==1?vec4(a):c*a;}""".replace("%d", str(NEAR))


def places(c: Cover, t: float) -> list[Box]:
    """Where a cover is at a source time."""
    out: list[Box] = []
    for p in c.paths:
        if not p or t < p[0][0] - 1e-4 or t > p[-1][0] + 1e-4:
            continue
        i = 0
        while i + 1 < len(p) and p[i + 1][0] < t:
            i += 1
        a, b = p[i], p[min(i + 1, len(p) - 1)]
        f = 0.0 if b[0] <= a[0] else min(1.0, max(0.0, (t - a[0]) / (b[0] - a[0])))
        out.append(tuple(a[k] + (b[k] - a[k]) * f for k in (1, 2, 3, 4)))  # type: ignore[arg-type]
    return [b for b in out if b[2] > 0 and b[3] > 0 and b[0] < 1 and b[1] < 1]


def _moments(c: Cover) -> list[float]:
    """Times at which a cover changes, and the middle between them."""
    out: list[float] = []
    for path in c.paths:
        ts = [q[0] for q in path]
        out += ts + [(a + b) / 2 for a, b in zip(ts, ts[1:], strict=False)]
    return out


def holds(over: Sequence[Cover], c: Cover, slack: float = 0.002) -> bool:
    """Whether some covers hide everything that this one hides, at every moment."""
    for t in sorted({*_moments(c), *(u for q in over for t in _moments(q) for u in (t - 0.001, t, t + 0.001))}):
        have = [b for q in over for b in places(q, t)]
        for x0, y0, x1, y1 in places(c, t):
            if not any(a <= x0 + slack and b <= y0 + slack and u >= x1 - slack and v >= y1 - slack for a, b, u, v in have):
                return False
    return True


def stamp(cs: list[Cover]) -> str:
    return hashlib.sha1("|".join(c.model_dump_json() for c in cs).encode()).hexdigest()[:16]


@lru_cache(512)
def letters(style: str, say: str, seed: int, w: int, h: int, small: bool, size: float) -> np.ndarray:
    """How much ink is where on the cover, 0..255. Made from invented letters only."""
    r = np.random.default_rng(seed)
    m = np.zeros((h, w), np.float32)
    tall = h / (1 + 2 * PAD)
    if style == "bar" or not small and style != "pixels":  # a large place gets no letters
        return m.astype(np.uint8)
    if style == "text" and say:
        return written(say, w, h, size)
    if style == "pixels":
        import cv2

        cell = max(3.0, h / 4) if small else max(6.0, min(w, h) / 7)
        nx, ny = max(2, round(w / cell)), max(3, round(h / cell))
        g = r.uniform(0.12, 0.7, (ny, nx)).astype(np.float32) if small else r.uniform(0.0, 0.3, (ny, nx)).astype(np.float32)
        if small:
            g[0] *= 0.35
            g[-1] *= 0.35
        return (cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8)
    import cv2

    x, y0, y1 = 0.35 * tall, PAD * tall, (1 + PAD) * tall
    while x < w - 0.3 * tall:
        wide = r.uniform(0.28, 0.6) * tall
        up, down = r.random() < 0.35, r.random() < 0.12
        a = y0 + (0.05 if up else 0.28) * tall
        m[int(a) : int(y1 - (0.0 if down else 0.2) * tall), int(x) : int(min(w - 0.25 * tall, x + wide * 0.78))] = r.uniform(0.55, 0.95)
        x += wide
    return (cv2.GaussianBlur(m, (0, 0), max(0.8, 0.2 * tall)) * 235).astype(np.uint8)


def written(say: str, w: int, h: int, size: float) -> np.ndarray:
    import cv2

    from ..core.anim import EvalCtx
    from ..core.model import TextSpec
    from .text import render_text

    a, _, _, _ = render_text(TextSpec(text=say, font="Inter", weight=500, size=100, max_width=None, color="#FFFFFF"), EvalCtx(w=8000, h=2000), 1.0)
    m = a[..., 3]
    xs = np.flatnonzero((m > 40).any(0))
    if not len(xs):
        return np.zeros((h, w), np.uint8)
    full = np.flatnonzero((m > 40).any(1))
    mid, half = (int(full[0]) + int(full[-1])) / 2, 62  # letters of size 100 stand within this much of the middle of a line
    y0, y1 = max(0, int(mid - half)), min(m.shape[0], int(mid + half))
    m = m[y0:y1, xs[0] : xs[-1] + 1]
    tall = h / (1 + 2 * PAD)
    k = min(size / 100 if size else tall * 1.24 / m.shape[0], (w - 0.3 * tall - 3) / m.shape[1])
    s = cv2.resize(m, (max(1, round(m.shape[1] * k)), max(1, round(m.shape[0] * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w), np.uint8)
    if (cut := s.shape[0] - (h - 2)) > 0:  # the empty room above and below the letters
        s = s[cut // 2 : cut // 2 + h - 2]
    x, y = max(1, min(w - s.shape[1] - 1, round(0.3 * tall))), (h - s.shape[0]) // 2
    s = s[:, : w - x - 1]
    out[y : y + s.shape[0], x : x + s.shape[1]] = s  # never up to the edge, which is drawn out into the soft rim
    return out


def look(c: Cover, b: Box, W: int, H: int) -> dict[str, Any]:
    """Everything the drawing needs to know about one place."""
    w, h = max(2.0, (b[2] - b[0]) * W), max(2.0, (b[3] - b[1]) * H)
    face = c.what == "face" and c.style != "bar"
    small = c.what not in ("face", "place") or h < 0.05 * max(W, H) and w > 1.4 * h
    q = 1 if max(w, h) < 512 else 2
    mw, mh = max(2, round(w / q)), max(2, round(h / q))
    seed = int(hashlib.sha1(c.id.encode()).hexdigest()[:8], 16)
    solid = parse_color(c.color) if c.color and c.style == "bar" else (0.0, 0.0, 0.0, 1.0) if c.what == "face" and c.style == "bar" else (0.0, 0.0, 0.0, 0.0)
    return {
        "box": b, "face": face, "solid": solid, "ink": parse_color(c.ink), "soft": 0.0 if c.style in ("pixels", "bar") and not face or c.style == "pixels" else max(1.0, min(0.12 * h, 0.02 * max(W, H))),
        "mask": (c.style, c.say, seed, mw, mh, small and c.what != "face", round(c.size * H / q, 1)), "even": c.even if not face else c.style == "pixels", "cells": 6.0,
    }  # fmt: skip


def _near(b: Box, all_: list[Box], ex: float, ey: float) -> list[Box]:
    """The other covered places that reach into the rim of this one, from which its colours are taken; each a little larger than it is."""
    x0, y0, x1, y1 = b[0] - 2 * ex, b[1] - 2 * ey, b[2] + 2 * ex, b[3] + 2 * ey
    return [(q[0] - ex / 2, q[1] - ey / 2, q[2] + ex / 2, q[3] + ey / 2) for q in all_ if q is not b and q[0] < x1 and q[2] > x0 and q[1] < y1 and q[3] > y0]


def cover(gpu: Any, tex: Any, cs: list[Cover], t: float) -> Any:
    """The picture with its private places covered, or the picture itself when nothing is to be covered now."""
    act = [(c, b) for c in cs for b in places(c, t)]
    if not act:
        return tex
    out = gpu.copy(tex)
    src = gpu.full_source(SHADER)
    faces = [q for q in act if q[0].what == "face" and q[0].style != "bar"]
    words = [q for q in act if q not in faces]
    below = tex
    for part in (words, faces):  # faces last: their few colours are taken from a picture whose words are covered already
        if part is faces and faces:
            below = gpu.copy(out) if words else tex
            gpu.mipmaps(below)
        for c, b in part:
            q = look(c, b, tex.w, tex.h)
            m = gpu.upload(letters(*q["mask"]), ("cover", *q["mask"]))
            rim = q["soft"] + 3
            beside = _near(b, [p for _, p in words], rim / tex.w, rim / tex.h)
            near = np.zeros((NEAR, 4), np.float32)
            near[: len(beside[:NEAR])] = np.array(beside[:NEAR], np.float32).reshape(-1, 4)
            if len(beside) > NEAR:  # too many to look at: no colour is taken at all
                near[0] = (-1, -1, 2, 2)
            for hole in (1, 0):  # first take away what is there, then draw: laid over it, a see-through page would leave the words in sight
                gpu.draw(out, src, {"hole": hole, "box": q["box"], "ink": q["ink"], "solid": q["solid"], "even": int(q["even"]), "face": int(q["face"]), "soft": q["soft"], "cells": q["cells"], "near": near, "others": min(NEAR, len(beside)), "res": (float(tex.w), float(tex.h))}, {"tex": below, "ink_": m}, blend="erase" if hole else "add")
    if below is not tex:
        gpu.release(below)
    return out


def paint(img: np.ndarray, cs: list[Cover], t: float = 0.0, bgr: bool = False) -> np.ndarray:
    """The same without the graphics card: pictures of a file for guides, checks, photo work and media tools. 8 bit or float; the picture given stays as it is."""
    act = [(c, b) for c in cs for b in places(c, t)]
    if not act:
        return img
    H, W = img.shape[:2]
    top = 255.0 if img.dtype == np.uint8 else 1.0
    faces = [q for q in act if q[0].what == "face" and q[0].style != "bar"]
    words = [q for q in act if q not in faces]
    out = img.copy()
    was = img
    for part in (words, faces):
        if part is faces and faces and words:
            was = out.copy()
        for c, b in part:
            _one(out, was, c, b, [p for _, p in words], W, H, top, bgr)
    return out


def _one(out: np.ndarray, was: np.ndarray, c: Cover, b: Box, all_: list[Box], W: int, H: int, top: float, bgr: bool) -> None:
    import cv2

    q = look(c, b, W, H)
    x0, y0, x1, y1 = max(0, int(np.floor(b[0] * W))), max(0, int(np.floor(b[1] * H))), min(W, int(np.ceil(b[2] * W))), min(H, int(np.ceil(b[3] * H)))
    if x1 <= x0 or y1 <= y0:
        return
    h, w = y1 - y0, x1 - x0

    def put(a: np.ndarray) -> None:
        out[y0:y1, x0:x1] = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8) if top > 1 else a.astype(out.dtype)

    if q["face"]:
        part = was[y0:y1, x0:x1].astype(np.float32) / top
        ny = max(1, round(6 * h / w))
        s = cv2.resize(part, (6, ny), interpolation=cv2.INTER_AREA)
        fill = cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST if q["even"] else cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:h, 0:w]
        keep = (np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5) * 2 < 1.38)[..., None]
        put(np.where(keep, np.clip(fill, 0, 1).reshape(h, w, -1), out[y0:y1, x0:x1].astype(np.float32) / top))
        return
    e = int(q["soft"]) + 2
    a0, b0, a1, b1 = max(0, x0 - e), max(0, y0 - e), min(W - 1, x1 + e), min(H - 1, y1 + e)
    lines = [(np.full(h, a0), np.arange(y0, y1)), (np.full(h, a1), np.arange(y0, y1)), (np.arange(x0, x1), np.full(w, b0)), (np.arange(x0, x1), np.full(w, b1))]
    beside = _near(b, all_, (e + 1) / W, (e + 1) / H)
    edges = []
    for xs, ys in lines:  # what is around the place, without what is itself covered
        free = np.ones(len(xs), bool)
        for u0, v0, u1, v1 in beside:
            free &= ~((xs >= np.floor(u0 * W)) & (xs <= np.ceil(u1 * W)) & (ys >= np.floor(v0 * H)) & (ys <= np.ceil(v1 * H)))
        edges.append(was[ys[free], xs[free]].astype(np.float32) / top)
    k = was.shape[2]
    n = min(3, k)
    ink, sol = np.array(q["ink"][:3], np.float32)[:n], np.array(q["solid"][:3], np.float32)[:n]
    if bgr:
        ink, sol = ink[::-1], sol[::-1]
    blank = np.ones(k, np.float32)
    blank[:n] = 1 - ink
    if not any(map(len, edges)):
        fill = np.broadcast_to(blank, (h, w, k)).astype(np.float32)
    elif q["even"]:
        fill = np.broadcast_to(np.median(np.concatenate(edges), 0), (h, w, k)).astype(np.float32)
    else:
        u, v = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / w, (np.arange(h, dtype=np.float32) + 0.5) / h)
        ws = [1 / (u + 0.08), 1 / (1 - u + 0.08), 1 / (v * 0.6 + 0.08), 1 / ((1 - v) * 0.6 + 0.08)]
        some = [i for i in range(4) if len(edges[i])]
        fill = sum(ws[i][..., None] * edges[i].mean(0) for i in some) / sum(ws[i] for i in some)[..., None]  # type: ignore[index, assignment]
    if q["solid"][3] > 0:
        fill[..., :n] = sol
    m = letters(*q["mask"])
    m = (cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR if c.style != "pixels" else cv2.INTER_NEAREST).astype(np.float32) / 255)[..., None]
    fill[..., :n] = fill[..., :n] * (1 - m) + ink * m
    if k == 4:  # on a see-through page the cover itself is there
        fill[..., 3:] = 1 if q["solid"][3] > 0 else fill[..., 3:] * (1 - m) + m
    put(fill)
