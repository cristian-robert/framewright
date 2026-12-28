"""Backgrounds, removal, healing, skin and depth."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from . import see
from .base import Pic, gauss, lin, luma, oklab, over, scale_to, smooth, srgb, unoklab
from .schema import E, N, T, step

# --------------------------------------------------------------------------- subject and background


def clean_edges(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Subject colours without the old background shining through soft edges."""
    from ..ai._vision_util import foreground

    f = min(1.0, 3000 / max(m.shape))
    if f < 1:  # the correction is smooth, so a smaller copy is enough
        h, w = m.shape
        s = cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(m, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
        d = cv2.resize(foreground(np.clip(s, 0, 1), sm) - np.clip(s, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)
        out = rgb + d
    else:
        out = foreground(np.clip(rgb, 0, 1), m)
    k = (m > 0.995)[..., None]
    return np.where(k, rgb, np.clip(out, 0, None)).astype(np.float32)


def cut(p: Pic, o: dict[str, Any]) -> tuple[np.ndarray, str]:
    if o.get("mask") is not None:
        return see.select(p, o["mask"], "mask")
    if o.get("box") is not None or o.get("point") is not None:
        return see.thing(p, o.get("box"), [o["point"]] if o.get("point") else None)
    return see.subject(p, o.get("quality") or "best", o.get("subject") or "auto")


def bounds(m: np.ndarray, t: float = 0.1) -> tuple[int, int, int, int]:
    xs, ys = np.nonzero(m.max(0) > t)[0], np.nonzero(m.max(1) > t)[0]
    if not len(xs):
        raise UserError("The selection is empty")
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def drop(m: np.ndarray, kind: str, strength: float = 1.0) -> tuple[np.ndarray, str]:
    """Shadow opacity for a cut-out standing in front of a wall or on a floor."""
    h, w = m.shape
    x0, y0, x1, y1 = bounds(m)
    size = max(x1 - x0, y1 - y0)
    if kind == "soft":
        s = gauss(np.roll(m, round(size * 0.018), 0) * _below(h, round(size * 0.018)), size * 0.028) * 0.30
        s = np.maximum(s, gauss(np.roll(m, round(size * 0.006), 0) * _below(h, round(size * 0.006)), size * 0.007) * 0.20)
        return s * strength, "soft shadow"
    if y1 > h - 2:
        return np.zeros_like(m), "no contact shadow, because the subject is cut off by the bottom edge"
    # The parts that touch the floor carry the shadow: a thin dark line under them and a wide soft pool.
    low = np.clip((np.arange(h, dtype=np.float32) - (y1 - size * 0.05)) / (size * 0.05), 0, 1)[:, None]
    foot = (m * low).max(0)
    body = m[max(0, y1 - round(size * 0.45)) : y1].max(0)
    yy = np.arange(h, dtype=np.float32)[:, None]

    def pool(col: np.ndarray, spread: float, rise: float, tall: float) -> np.ndarray:
        c = cv2.GaussianBlur(col[None], (0, 0), max(0.6, spread))[0]
        return c[None] * np.exp(-(((yy - (y1 - size * rise)) / (size * tall)) ** 2))

    s = np.maximum(pool(foot, size * 0.010, 0.004, 0.011) * 0.55, np.maximum(pool(foot, size * 0.045, 0.002, 0.030) * 0.34, pool(body, size * 0.07, 0.0, 0.055) * 0.20))
    return s.astype(np.float32) * strength, "contact shadow"


def _below(h: int, n: int) -> np.ndarray:
    r = np.ones((h, 1), np.float32)
    r[:n] = 0
    return r


@step("remove_background", "background", "Cut the subject out; leave it transparent or put something behind it", {
    "replace": T("any", desc="empty = transparent, colour, list of gradient colours, picture path, or 'blur'"), "shadow": E("none", ["none", "soft", "contact"]), "shadow_strength": N(1, 0, 2),
    "margin": N(None, 0, 2, "crop to the subject and leave this much air, as a share of its size"), "aspect": T("any", desc="shape of the result, with margin"), "trim": T("bool", False, desc="crop tightly to the subject"),
    "subject": E("auto", ["auto", "person"]), "quality": E("best", ["best", "fast"]), "box": T("box", desc="or point: which object"), "point": T("point"), "mask": T("any"), "feather": N(0, 0, 50), "shrink": N(0, 0, 20, "px to eat into the edge"),
}, alias={"background": "replace", "bg": "replace"})  # fmt: skip
def remove_background(p: Pic, o: dict[str, Any]) -> str:
    from .compose import backdrop
    from .geometry import ratio

    m, how = cut(p, o)
    if o["shrink"]:
        n = 2 * max(1, round(o["shrink"] * p.k)) + 1
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    if o["feather"]:
        m = gauss(m, o["feather"] * p.k / 2)
    cover = float(m.mean())
    if float(m.max()) < 0.3 or cover < 0.0008:
        raise UserError("No clear subject stands out in this picture", 'Say what to keep: "box": [x0, y0, x1, y1] or "point": [x, y]')
    a = p.a
    m = m * a[..., 3]
    fg = np.dstack([clean_edges(a[..., :3], m), m]).astype(np.float32)
    plate = a
    said = [f"subject covers {cover * 100:.0f}% ({how})"]
    ok = o["replace"]
    if o["trim"] or o["margin"] is not None:
        x0, y0, x1, y1 = bounds(m)
        w, h = x1 - x0, y1 - y0
        g = (o["margin"] or 0) * max(w, h)
        W, H = w + 2 * g, h + 2 * g
        if o["aspect"]:
            r = ratio(o["aspect"], p)
            W, H = (W, W / r) if W / H > r else (H * r, H)
        W, H = max(1, round(W)), max(1, round(H))
        dx, dy = round((W - w) / 2), round((H - h) / 2)
        # what the frame cut off stays cut off: such a side keeps touching the edge
        if y1 >= p.h - 1:
            dy = H - h
        if x0 <= 0 and x1 < p.w - 1:
            dx = 0
        elif x1 >= p.w - 1 and x0 > 0:
            dx = W - w
        new = np.zeros((H, W, 4), np.float32)
        new[dy : dy + h, dx : dx + w] = fg[y0:y1, x0:x1]
        fg = new
        plate = None
        said.append(f"placed on {W}x{H}")
    if ok is None:
        if o["shadow"] != "none":
            s, what = drop(fg[..., 3], o["shadow"], o["shadow_strength"])
            fg = over(np.dstack([np.zeros((*s.shape, 3), np.float32), np.clip(s, 0, 1)]), fg)
            said.append(what)
        p.a = fg
        return "; ".join([*said, "transparent background"])
    H, W = fg.shape[:2]
    if ok == "blur":
        src = plate if plate is not None else scale_to(a, W, H)
        bg = behind(src, m if plate is not None else np.zeros((H, W), np.float32))
        bg = np.dstack([gauss(bg, min(W, H) * 0.03), np.ones((H, W), np.float32)])
    else:
        bg = backdrop(p, ok, W, H, None, 90)
    if o["shadow"] != "none":
        s, what = drop(fg[..., 3], o["shadow"], o["shadow_strength"])
        bg[..., :3] *= 1 - np.clip(s, 0, 1)[..., None]
        said.append(what)
    p.a = over(bg, fg)
    return "; ".join([*said, f"background: {'a gradient' if isinstance(ok, (list, dict)) else Path(ok).name if isinstance(ok, str) and '/' in ok else ok}"])


def behind(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The background with the subject filled from its surroundings, so blurring it leaves no halo."""
    k = np.clip(1 - m * 1.02, 0, 1)
    k = np.where(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0.05, k * 0.02, k)[..., None].astype(np.float32)
    s = min(a.shape[:2])
    num, den = np.zeros_like(a[..., :3]), np.zeros((*m.shape, 1), np.float32)
    for f, wt in ((0.008, 1.0), (0.03, 0.05), (0.12, 0.002), (0.4, 0.0001)):
        g = max(1.0, s * f)
        num += gauss(a[..., :3] * k, g) * wt
        den += gauss(k[..., 0], g)[..., None] * wt
    fill = num / np.maximum(den, 1e-8)
    t = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), np.uint8)), (0, 0), 1.5)[..., None]
    return (a[..., :3] * (1 - t) + fill * t).astype(np.float32)


@step("background", "background", "Change only what is behind the subject", {
    "mode": E("blur", ["blur", "darken", "lighten", "desaturate", "replace"]), "amount": N(50, 0, 100), "with": T("any", desc="for replace: colour, gradient list or picture path"),
    "subject": E("auto", ["auto", "person"]), "quality": E("best", ["best", "fast"]), "box": T("box"), "point": T("point"), "mask": T("any", desc="the subject, when it is not found by itself"),
}, alias={"do_what": "mode", "replace": "with"})  # fmt: skip
def background(p: Pic, o: dict[str, Any]) -> str:
    m, how = cut(p, o)
    k = o["amount"] / 100
    if o["with"] is not None or o["mode"] == "replace":
        if o["with"] is None:
            raise UserError("background replace needs 'with': a colour, gradient list or picture path")
        return remove_background(p, {"replace": o["with"], "shadow": "none", "shadow_strength": 1, "margin": None, "aspect": None, "trim": False, "mask": None, "box": o["box"], "point": o["point"], "subject": o["subject"], "quality": o["quality"], "feather": 0, "shrink": 0} | ({"mask": o["mask"]} if o["mask"] else {}))
    a = p.a
    if o["mode"] == "blur":
        q = Pic(p.eng, np.dstack([behind(a, m), a[..., 3]]), p.path)
        q.fx("lens_blur", radius=8 + 62 * k, highlights=0.35)
        fg = np.dstack([clean_edges(a[..., :3], m), m]).astype(np.float32)
        out = over(q.a, fg)
        out[..., 3] = a[..., 3]
        p.a = out
        return f"background blurred by {8 + 62 * k:.0f} px (subject from {how})"
    b = a[..., :3]
    if o["mode"] == "desaturate":
        new = b + (luma(b)[..., None] - b) * k
    else:
        new = srgb(lin(b) * 2 ** (-2.2 * k if o["mode"] == "darken" else 1.2 * k))
        if o["mode"] == "lighten":
            new = np.where(new > 0.8, 0.8 + 0.2 * (1 - np.exp(-(new - 0.8) / 0.2)), new)
    s = np.maximum(m, gauss(m, min(p.w, p.h) * 0.01) * m)[..., None]
    p.tone(new * (1 - s) + b * s)
    return f"background {o['mode']}ed by {o['amount']:.0f}% (subject from {how})" if o["mode"] != "desaturate" else f"background colour reduced by {o['amount']:.0f}% (subject from {how})"


# --------------------------------------------------------------------------- removing and healing


@step("inpaint", "retouch", "Remove something and fill the hole from the surroundings", {
    "box": T("box", desc="everything in it is replaced"), "boxes": T("list"), "points": T("points", desc="click on the object"), "mask": T("any", desc="any selection, such as a brush or a mask file"), "expand": N(8, 0, 200, "px to include its edge and shadow"),
    "whole_person": T("bool", True, desc="a click on clothes or skin takes the whole person"), "method": E("auto", ["auto", "ai", "classic"]),
}, alias={"point": "points"})  # fmt: skip
def inpaint(p: Pic, o: dict[str, Any]) -> str:
    m = np.zeros((p.h, p.w), np.float32)
    how = []
    for b in [*([o["box"]] if o["box"] else []), *(o["boxes"] or [])]:
        x0, y0, x1, y1 = p.box(b, "inpaint.box")
        m[y0:y1, x0:x1] = 1
        how.append("box")
    if o["points"]:
        pts = o["points"] if isinstance(o["points"][0], (list, tuple)) else [o["points"]]
        t, h = see.thing(p, None, pts)
        who = whole_person(p, t, pts) if o["whole_person"] else None
        m = np.maximum(m, t if who is None else who)
        how.append(f"object ({h})" if who is None else "the whole person (whole_person: false takes only what was clicked)")
    if o["mask"] is not None:
        t, h = see.select(p, o["mask"], "inpaint.mask")
        m = np.maximum(m, t)
        how.append(h)
    if not how:
        raise UserError("inpaint needs 'box', 'points' or 'mask' to know what to remove")
    m = (m > 0.4).astype(np.float32)
    r = round((o["expand"] if any(x != "box" for x in how) else min(o["expand"], 3)) * p.k)
    if r:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    share = float(m.mean())
    if share == 0:
        raise UserError("inpaint: nothing is selected")
    if share > 0.6:
        raise UserError(f"inpaint: the selection covers {share * 100:.0f}% of the picture, which leaves nothing to fill from")
    said = fill(p, m, o["method"])
    return f"removed {', '.join(how)}: {share * 100:.1f}% of the picture filled {said}"


def whole_person(p: Pic, t: np.ndarray, pts: Any) -> np.ndarray | None:
    """The person a clicked garment belongs to; None when the click meant something else, such as a bag."""
    try:
        who, how = see.subject(p, "fast", "person")
    except UserError:
        return None
    if "GrabCut" in how or "transparency" in how:
        return None
    n = max(3, round(max(p.w, p.h) * 0.022) | 1)  # a railing or a table edge in front does not split a person
    _, lb = cv2.connectedComponents(cv2.dilate((who > 0.4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))))
    out = np.zeros_like(t)
    for x, y in p.points([q[:2] for q in pts]):
        i = lb[min(p.h - 1, int(y)), min(p.w - 1, int(x))]
        one = lb == i
        if i and (t * one).sum() > max(0.6 * t.sum(), 0.05 * (who * one).sum()):
            out = np.maximum(out, who * one)
    if not out.any():
        return None
    # A sliver of sleeve left behind would be continued by the fill: close gaps and take a wide margin.
    r = max(2, round(max(p.w, p.h) * 0.007))
    m = (np.maximum(out, t) > 0.12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1)))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(np.float32)


def fill(p: Pic, m: np.ndarray, method: str = "auto") -> str:
    """Fill where m is 1."""
    a = p.a
    soft = np.clip(gauss(m, max(0.8, 1.2 * p.k)) * 1.0, 0, 1)
    soft = np.maximum(soft, m)[..., None]
    if method != "classic":
        import hashlib

        from ..core.paths import cache_dir
        from ..media.images import load_image

        try:
            u = (m * 255).astype(np.uint8)
            f = cache_dir("photo") / f"mask-{hashlib.sha1(u.tobytes()).hexdigest()[:16]}.png"
            cv2.imwrite(str(f), u)
            ans = see.ask(p, "inpaint", {"mask": str(f), "grow": 0.0}, files=(str(f),))
            b = np.asarray(load_image(ans.assets[0].path), np.float32)
            if b.shape[:2] != a.shape[:2]:
                b = scale_to(b, p.w, p.h)
            p.a = np.dstack([a[..., :3] * (1 - soft) + b[..., :3] * soft, np.maximum(a[..., 3], m)])
            return "by the inpainting model"
        except see.Missing as e:
            if method == "ai":
                raise
            why = f" ({e.message})"
    else:
        why = ""
    b = patchwork(a[..., :3], m)
    x0, y0, x1, y1 = bounds(m, 0.5)
    wide = max(1.5, min(x1 - x0, y1 - y0) / 5)
    b = np.where(m[..., None] > 0.01, np.maximum(behind(a[..., :3], m) + b - gauss(b, wide), 0), b)  # brightness and colour from the rim, texture from the patches
    p.a = np.dstack([a[..., :3] * (1 - soft) + b * soft, np.maximum(a[..., 3], m)]).astype(np.float32)
    return "from similar patches nearby, a classical method that suits plain areas" + why


def patchwork(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Classical fill: coarse-to-fine search for matching patches (PatchMatch), averaged where they overlap."""
    x0, y0, x1, y1 = bounds(m, 0.5)
    g = max(24, int(1.1 * max(x1 - x0, y1 - y0)))
    H, W = m.shape
    X0, Y0, X1, Y1 = max(0, x0 - g), max(0, y0 - g), min(W, x1 + g), min(H, y1 + g)
    A, M = rgb[Y0:Y1, X0:X1].astype(np.float32), m[Y0:Y1, X0:X1] > 0.5
    f = min(1.0, 340 / max(M.shape))
    a = cv2.resize(A, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else A.copy()
    mk = cv2.resize(M.astype(np.float32), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) > 0.02
    rng = np.random.default_rng(5)
    levels = []
    s = 1.0
    while min(a.shape[:2]) * s > 26 and len(levels) < 5:
        levels.append(s)
        s /= 2
    cur: np.ndarray | None = None
    nn: np.ndarray | None = None
    for s in reversed(levels):
        sz = (max(12, round(a.shape[1] * s)), max(12, round(a.shape[0] * s)))
        src = cv2.resize(a, sz, interpolation=cv2.INTER_AREA)
        hole = cv2.resize(mk.astype(np.float32), sz, interpolation=cv2.INTER_AREA) > 0.02
        if cur is None:
            cur = cv2.inpaint((np.clip(src, 0, 1) * 255).astype(np.uint8), hole.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32) / 255
        else:
            cur = np.where(hole[..., None], cv2.resize(cur, sz, interpolation=cv2.INTER_LINEAR), src)
        if nn is not None:
            nn = cv2.resize(nn.astype(np.float32), sz, interpolation=cv2.INTER_NEAREST) * 2
        for _ in range(4 if s < 1 else 2):
            cur, nn = _vote(cur, src, hole, nn, rng)
    assert cur is not None
    out = rgb.copy()
    big = cv2.resize(cur, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_CUBIC) if f < 1 else cur
    if f < 1:  # give the fill the grain of its surroundings
        d = A - cv2.GaussianBlur(A, (0, 0), 1 / f)
        ring = cv2.dilate(M.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        sd = float(d[ring & ~M].std()) if (ring & ~M).any() else 0.0
        big = big + rng.normal(0, min(sd, 0.03) * 0.7, (*A.shape[:2], 1)).astype(np.float32)
    out[Y0:Y1, X0:X1] = np.where(M[..., None], big, A)
    return np.clip(out, 0, None)


def _vote(cur: np.ndarray, src: np.ndarray, hole: np.ndarray, nn: np.ndarray | None, rng: Any, r: int = 3) -> tuple[np.ndarray, np.ndarray]:
    h, w = hole.shape
    bad = cv2.dilate(hole.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    bad[:r], bad[-r:], bad[:, :r], bad[:, -r:] = True, True, True, True
    gy, gx = np.nonzero(~bad)
    if len(gy) < 8:
        return cur, np.dstack(np.meshgrid(np.arange(w), np.arange(h)))
    want = cv2.dilate(hole.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    ty, tx = np.nonzero(want)
    P = cv2.copyMakeBorder(cur, r, r, r, r, cv2.BORDER_REFLECT_101)
    off = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)]
    tgt = np.stack([P[ty + r + i, tx + r + j] for i, j in off], 1)  # n, k, 3

    def dist(sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
        d = np.zeros(len(sy), np.float32)
        for q, (i, j) in enumerate(off):
            d += ((src[sy + i, sx + j] - tgt[:, q]) ** 2).sum(-1)
        return d

    n = len(ty)
    if nn is not None:
        by, bx = np.clip(nn[ty, tx, 1].astype(int), r, h - r - 1), np.clip(nn[ty, tx, 0].astype(int), r, w - r - 1)
        lost = bad[by, bx]
        pick = rng.integers(0, len(gy), n)
        by, bx = np.where(lost, gy[pick], by), np.where(lost, gx[pick], bx)
    else:
        pick = rng.integers(0, len(gy), n)
        by, bx = gy[pick], gx[pick]
    best = dist(by, bx)
    field_ = np.zeros((h, w, 2), np.int64)
    for it in range(5):
        field_[ty, tx] = np.stack([by, bx], 1)
        for i, j in ((0, 1), (1, 0), (0, -1), (-1, 0)):  # good neighbours pass their match on
            yy, xx = np.clip(ty - i, 0, h - 1), np.clip(tx - j, 0, w - 1)
            cy, cx = field_[yy, xx, 0] + i, field_[yy, xx, 1] + j
            ok = want[yy, xx] & (cy >= r) & (cy < h - r) & (cx >= r) & (cx < w - r)
            cy, cx = np.where(ok, cy, by), np.where(ok, cx, bx)
            ok &= ~bad[cy, cx]
            cy, cx = np.where(ok, cy, by), np.where(ok, cx, bx)
            d = dist(cy, cx)
            up = d < best
            by, bx, best = np.where(up, cy, by), np.where(up, cx, bx), np.where(up, d, best)
            field_[ty, tx] = np.stack([by, bx], 1)
        z = max(h, w) / 2**it
        for _ in range(3):
            cy, cx = np.clip(by + rng.normal(0, z / 2, n).astype(int), r, h - r - 1), np.clip(bx + rng.normal(0, z / 2, n).astype(int), r, w - r - 1)
            ok = ~bad[cy, cx]
            cy, cx = np.where(ok, cy, by), np.where(ok, cx, bx)
            d = dist(cy, cx)
            up = d < best
            by, bx, best = np.where(up, cy, by), np.where(up, cx, bx), np.where(up, d, best)
    wt = np.exp(-best / (np.percentile(best, 60) + 1e-4))
    hh, ww = h + 2 * r, w + 2 * r
    num, den = np.zeros((hh * ww, 3)), np.zeros(hh * ww)
    for i, j in off:
        g = wt * math.exp(-(i * i + j * j) / 6)
        at = (ty + r + i) * ww + tx + r + j
        s = src[by + i, bx + j]
        den += np.bincount(at, g, hh * ww)
        for c in range(3):
            num[:, c] += np.bincount(at, s[:, c] * g, hh * ww)
    fill_ = (num / np.maximum(den, 1e-9)[:, None]).reshape(hh, ww, 3)[r:-r, r:-r].astype(np.float32)
    out = np.where(hole[..., None], fill_, src)
    nn2 = np.dstack(np.meshgrid(np.arange(w), np.arange(h)))
    nn2[ty, tx] = np.stack([bx, by], 1)
    return out, nn2


def heal_spots(a: np.ndarray, spots: list[tuple[float, float, float]], avoid: np.ndarray | None = None) -> int:
    """Replace each spot (x, y, r in px) by a clean patch nearby, matched in brightness and colour at its rim. In place."""
    h, w = a.shape[:2]
    done = 0
    for x, y, r in spots:
        r = max(1.5, r)
        ring = max(2, round(r * 0.6))
        R = int(math.ceil(r * 1.2)) + ring
        cx, cy = int(round(x)), int(round(y))
        n = 2 * R + 1
        if n >= min(h, w) // 2:
            continue
        P = cv2.copyMakeBorder(a[max(0, cy - R) : cy + R + 1, max(0, cx - R) : cx + R + 1, :3], max(0, R - cy), max(0, cy + R + 1 - h), max(0, R - cx), max(0, cx + R + 1 - w), cv2.BORDER_REPLICATE)
        yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
        d = np.hypot(xx + cx - x, yy + cy - y)
        rim = ((d > r * 1.15) & (d <= R)).astype(np.float32)
        best, src = np.inf, None
        for q in (2.3, 3.0, 4.0, 5.5):
            for t in range(16):
                ang = t * math.pi / 8 + q
                sx, sy = int(round(cx + math.cos(ang) * r * q)), int(round(cy + math.sin(ang) * r * q))
                if sx - R < 0 or sy - R < 0 or sx + R >= w or sy + R >= h:
                    continue
                S = a[sy - R : sy + R + 1, sx - R : sx + R + 1, :3]
                if avoid is not None and avoid[sy - R : sy + R + 1, sx - R : sx + R + 1].max() > 0.5:
                    continue
                if any(math.hypot(sx - ox, sy - oy) < r + orr * 1.1 for ox, oy, orr in spots):
                    continue
                e = (P - S) * rim[..., None]
                mean = e.sum((0, 1)) / rim.sum()
                var = float((((P - S - mean) * rim[..., None]) ** 2).sum() / rim.sum())
                inner_ = S[d <= r]
                bump = float(np.abs(inner_.mean(0) - (S * rim[..., None]).sum((0, 1)) / rim.sum()).sum())
                sc = var + 0.25 * float((mean**2).sum()) + 0.5 * bump**2
                if sc < best:
                    best, src = sc, S.copy()
        if src is None:
            continue
        D = (P - src) * rim[..., None]
        s = max(1.0, r * 0.55)
        off = cv2.GaussianBlur(D, (0, 0), s) / np.maximum(cv2.GaussianBlur(rim, (0, 0), s), 1e-4)[..., None]
        m = (1 - smooth(d, r * 0.85, r * 1.2))[..., None]
        new = P * (1 - m) + (src + off) * m
        y0, x0 = max(0, cy - R), max(0, cx - R)
        y1, x1 = min(h, cy + R + 1), min(w, cx + R + 1)
        a[y0:y1, x0:x1, :3] = np.maximum(new[y0 - (cy - R) : y1 - (cy - R), x0 - (cx - R) : x1 - (cx - R)], 0)
        done += 1
    return done


def features(p: Pic, fs: list[see.Face]) -> np.ndarray:
    """Places where a dark round shape is anatomy: nostrils and wings of the nose, corners of eyes and mouth, ears, outline."""
    m = np.zeros((p.h, p.w), np.float32)
    for f in fs:
        s = f.size
        nose = np.array(f.parts.get("nose") or [], float).reshape(-1, 2)
        if len(nose) > 3:
            y0, y1 = nose[:, 1].min(), nose[:, 1].max()
            low = nose[nose[:, 1] > y0 + 0.45 * (y1 - y0)]
            c, r = low.mean(0), max(np.ptp(low[:, 0]) / 2, s * 0.08)
            m = np.maximum(m, see.ellipse(p, c[0], c[1], r + s * 0.06, s * 0.095, 0.1))
        elif f.mouth and f.eyes:
            e = np.mean(f.eyes, 0)
            c = e + (np.array(f.mouth) - e) * 0.62
            m = np.maximum(m, see.ellipse(p, c[0], c[1], s * 0.17, s * 0.10, 0.1))
        for x, y in f.eyes:
            m = np.maximum(m, see.ellipse(p, x, y, s * 0.17, s * 0.11, 0.1))
        if f.mouth:
            m = np.maximum(m, see.ellipse(p, *f.mouth, s * 0.24, s * 0.12, 0.1))
    return m


def blemishes(p: Pic, m: np.ndarray, size: float, sensitivity: float) -> list[tuple[float, float, float]]:
    """Small round spots on skin that are darker or redder than around them. Lines, features and strong moles are left."""
    f = min(1.0, 260 / size)  # work where a face is 260 px
    s = cv2.resize(np.clip(p.a[..., :3], 0, 1), (max(8, round(p.w * f)), max(8, round(p.h * f))), interpolation=cv2.INTER_AREA)
    k = cv2.resize(m, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    k = cv2.erode((k > 0.75).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    fs, _ = see.faces(p)
    if fs:  # only on faces and the skin right around them
        near = np.zeros((p.h, p.w), np.float32)
        for q in fs:
            near = np.maximum(near, see.ellipse(p, *q.center, q.size * 0.72, q.size * 0.85, 0.05))
        near *= 1 - features(p, fs)
        k *= (cv2.resize(near, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA) > 0.6).astype(np.float32)
    lab = oklab(s)
    # Strong shading such as the side of the nose, hair and folds is form, not a spot.
    gx, gy = (cv2.Sobel(cv2.GaussianBlur(lab[..., 0], (0, 0), 5), cv2.CV_32F, *d, scale=1 / 8) for d in ((1, 0), (0, 1)))
    k *= (np.hypot(gx, gy) < 0.012).astype(np.float32)
    found: list[tuple[float, float, float, float]] = []
    for sg in (1.2, 1.7, 2.4, 3.2):
        big = sg * 1.6
        dogL = cv2.GaussianBlur(lab[..., 0], (0, 0), big) - cv2.GaussianBlur(lab[..., 0], (0, 0), sg)  # plus = darker
        dogA = cv2.GaussianBlur(lab[..., 1], (0, 0), sg) - cv2.GaussianBlur(lab[..., 1], (0, 0), big)  # plus = redder
        v = np.maximum(dogL, 0) + 1.6 * np.maximum(dogA, 0)
        gxx, gyy, gxy = (cv2.Sobel(v, cv2.CV_32F, *d, ksize=5) for d in ((2, 0), (0, 2), (1, 1)))
        tr, det = gxx + gyy, gxx * gyy - gxy**2
        blob = (det > 0) & (tr < 0) & (tr**2 / np.maximum(det, 1e-12) < 6.5)  # round, not a crease or a hair
        n = max(3, int(sg * 2) | 1)
        top = v >= cv2.dilate(v, np.ones((n, n), np.uint8)) - 1e-9
        rough = np.sqrt(cv2.GaussianBlur(v * v, (0, 0), 14))  # freckled or noisy skin: only what stands out from it
        t = np.maximum(0.0105 * (1.6 - sensitivity), rough * 2.6)
        ys, xs = np.nonzero(top & blob & (k > 0) & (v > t) & (dogL < 0.075))
        found += [(float(v[y, x]), x / f, y / f, sg * 1.75 / f) for y, x in zip(ys, xs)]
    found.sort(reverse=True)
    out: list[tuple[float, float, float]] = []
    for _, x, y, r in found:
        if all(math.hypot(x - a, y - b) > (r + c) * 0.8 for a, b, c in out):
            out.append((x, y, r))
        if len(out) >= 60:
            break
    return out


@step("heal", "retouch", "Repair small spots with clean texture from nearby", {"spots": T("list", desc="[[x, y, radius], ...]"), "auto": T("bool", False, desc="find blemishes on skin"), "sensitivity": N(0.5, 0, 1)})
def heal(p: Pic, o: dict[str, Any]) -> str:
    spots: list[tuple[float, float, float]] = []
    for s in o["spots"] or []:
        if not isinstance(s, (list, tuple)) or len(s) not in (2, 3):
            raise UserError(f"heal.spots: expected [x, y, radius], got {s!r}")
        q = p.points([s[:2]])[0]
        r = float(s[2]) if len(s) == 3 else 0.012
        spots.append((q[0], q[1], r * min(p.w, p.h) if r <= 1 else r))
    n = len(spots)
    avoid = None
    if o["auto"] or not spots:
        m, avoid, size, _ = skin_area(p)
        spots += blemishes(p, m, size, o["sensitivity"])
    a = p.a.copy()
    done = heal_spots(a, spots, avoid)
    p.tone(a[..., :3])
    return f"healed {done} spot{'s' * (done != 1)}" + (f" ({len(spots) - n} found on skin)" if avoid is not None else "")


@step("clone", "retouch", "Copy one place over another", {"source": T("point", desc="from"), "target": T("point", desc="to"), "radius": N(0.05, 0.001, 5000, "share of the short side, or px"), "feather": N(50, 0, 100), "opacity": N(1, 0, 1), "heal": T("bool", False, desc="adapt colour to the new place")}, alias={"from": "source", "to": "target"})  # fmt: skip
def clone(p: Pic, o: dict[str, Any]) -> str:
    if o["source"] is None or o["target"] is None:
        raise UserError("clone needs 'source': [x, y] and 'target': [x, y]")
    (sx, sy), (tx, ty) = p.points([o["source"]])[0], p.points([o["target"]])[0]
    r = o["radius"] * min(p.w, p.h) if o["radius"] <= 1 else o["radius"]
    a = p.a
    m = np.array([[1, 0, tx - sx], [0, 1, ty - sy]], np.float64)
    moved = cv2.warpAffine(a, m, (p.w, p.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    k = see.ellipse(p, tx, ty, r, r, max(0.02, o["feather"] / 100))[..., None] * o["opacity"]
    if o["heal"]:
        moved[..., :3] += gauss(a[..., :3] - moved[..., :3], r * 0.5)
    p.a = np.maximum(a * (1 - k) + moved * k, 0)
    return f"cloned a circle of {r:.0f} px from ({sx:.0f}, {sy:.0f}) to ({tx:.0f}, {ty:.0f})"


@step("red_eye", "retouch", "Turn flash-red pupils dark again", {"eyes": T("points", desc="[[x, y], ...], empty = find them"), "size": N(None, 0.001, 1000), "strength": N(1, 0, 1)}, alias={"points": "eyes"})
def red_eye(p: Pic, o: dict[str, Any]) -> str:
    where: list[tuple[float, float, float]] = []
    if o["eyes"]:
        r = o["size"] or 0.02
        where = [(x, y, r * min(p.w, p.h) if r <= 1 else r) for x, y in p.points(o["eyes"], "red_eye.eyes")]
    else:
        fs, _ = see.faces(p, need=True)
        where = [(x, y, f.size * 0.11) for f in fs for x, y in f.eyes]
    b = np.clip(p.a[..., :3], 0, None).copy()
    n = 0
    for x, y, r in where:
        x0, y0, x1, y1 = max(0, int(x - r * 1.4)), max(0, int(y - r * 1.4)), min(p.w, int(x + r * 1.4) + 1), min(p.h, int(y + r * 1.4) + 1)
        q = b[y0:y1, x0:x1]
        if q.size == 0:
            continue
        gb = np.maximum(q[..., 1], q[..., 2])
        excess = q[..., 0] / (gb + 0.03)
        red = smooth(excess, 1.55, 2.2) * smooth(q[..., 0], 0.16, 0.3)
        z = max(3, int(r * 0.3) | 1)
        rim = cv2.dilate((red > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (z, z)))
        red = np.maximum(red, rim * smooth(excess, 1.08, 1.4))
        k = cv2.morphologyEx(red.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(r * 0.35) | 1),) * 2))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        k = k * (1 - smooth(np.hypot(xx - x, yy - y), r * 0.9, r * 1.35))
        if (k > 0.5).sum() < 4:
            continue
        k = gauss(k.astype(np.float32), max(0.6, r * 0.05))[..., None] * o["strength"]
        g = (q[..., 1:2] + q[..., 2:3]) / 2
        b[y0:y1, x0:x1] = q * (1 - k) + g * np.array([0.80, 0.78, 0.80], np.float32) * k
        n += 1
    if not n:
        return "no red pupils found, nothing changed"
    p.tone(b)
    return f"corrected {n} red pupil{'s' * (n != 1)}"


# --------------------------------------------------------------------------- portrait


def skin_area(p: Pic) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Skin without eyes, brows, lips and nostrils; what to keep away from; face size in px; how it was found."""
    fs, _ = see.faces(p)
    m, how = see.skin(p)
    parts = see.face_parts(p)
    if parts.get("skin") is not None:
        for q in ("neck", "ears"):
            if q in parts:
                parts = {**parts, "skin": np.maximum(parts["skin"], parts[q])}
        inside = np.zeros_like(m)
        for f in fs:
            inside = np.maximum(inside, see.ellipse(p, *f.center, f.size * 0.75, f.size * 0.9, 0.3))
        m = np.maximum(parts["skin"], m * (1 - inside * 0.9))
        how = "the face parsing model"
    keep = np.zeros_like(m)
    for n in ("eyes", "brows", "lips", "mouth", "hair", "glasses"):
        if n in parts:
            keep = np.maximum(keep, cv2.dilate(parts[n], np.ones((3, 3), np.uint8)))
    for f in fs:
        s = f.size
        if f.parts:
            for n, pts in f.parts.items():
                if any(w in n for w in ("eye", "brow", "lip", "mouth")) and len(pts) > 2:
                    q = np.round(np.array(pts)).astype(np.int32)
                    b = np.zeros_like(keep)
                    cv2.fillPoly(b, [cv2.convexHull(q)], 1.0)
                    z = max(3, int(s * (0.045 if "eye" in n and "brow" not in n else 0.03)) | 1)
                    keep = np.maximum(keep, cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (z, z))))
        elif not parts:
            for x, y in f.eyes:
                keep = np.maximum(keep, see.ellipse(p, x, y - s * 0.05, s * 0.17, s * 0.13, 0.25))
            if f.mouth:
                keep = np.maximum(keep, see.ellipse(p, *f.mouth, s * 0.21, s * 0.10, 0.25))
                keep = np.maximum(keep, see.ellipse(p, f.mouth[0], f.mouth[1] - s * 0.19, s * 0.13, s * 0.05, 0.3))
    size = fs[0].size if fs else min(p.w, p.h) * 0.45
    k = gauss(keep, size * 0.008)
    if float((m * (1 - k)).mean()) < 0.0015:
        raise UserError("No skin found in this picture", "Use 'local' with a brush or box mask instead")
    return m * (1 - k), keep, size, how


def smooth_skin(rgb: np.ndarray, m: np.ndarray, size: float, amount: float, even: float) -> np.ndarray:
    """Evens out blotches between the size of a pore and the size of a cheek. Pores below and shading above stay."""
    s1, s2, s3 = max(0.7, size / 210), size / 26, size / 9
    w = np.clip(m, 0, 1).astype(np.float32)

    def g(x: np.ndarray, s: float) -> np.ndarray:  # blur that only mixes skin with skin
        ww = w + 1e-3
        d = gauss(ww, s)
        return gauss(x * (ww[..., None] if x.ndim == 3 else ww), s) / (d[..., None] if x.ndim == 3 else d)

    lab = oklab(np.clip(rgb, 0, None))
    fine = g(lab, s1)
    mid_L = fine[..., 0] - g(lab[..., 0], s2)
    # Shallow unevenness goes, real form (strong differences) stays.
    cut_L = mid_L * np.exp(-((mid_L / 0.055) ** 2)) * amount * 0.88
    broad = g(lab[..., 1:], s3)
    mid_c = fine[..., 1:] - broad
    cut_c = mid_c * np.exp(-((np.linalg.norm(mid_c, axis=-1, keepdims=True) / 0.04) ** 2)) * min(0.8, amount * 0.2 + even * 0.5)
    cut_c -= g(cut_c, s3 * 1.5) * 0.85  # cheeks and nose keep their own blush
    out = lab.copy()
    out[..., 0] -= cut_L
    out[..., 1:] -= cut_c
    return rgb + (unoklab(out) - rgb) * w[..., None]


@step("retouch", "retouch", "Portrait retouching that keeps texture and never changes the shape of a face", {
    "skin": N(0.35, 0, 1, "evenness"), "blemishes": T("bool", True, desc="heal temporary spots, moles stay"), "tone": N(0.3, 0, 1, "evens skin colour"), "eyes": N(0.3, 0, 1, "brighter, crisper"),
    "teeth": N(0.3, 0, 1, "whiter"), "under_eyes": N(0.3, 0, 1, "lighter shadows"),
}, alias={"smooth": "skin", "under_eye": "under_eyes", "spots": "blemishes", "teeth_whiten": "teeth", "eye_brighten": "eyes"})  # fmt: skip
def retouch(p: Pic, o: dict[str, Any]) -> str:
    fs, found = see.faces(p)
    m, keep, size, how = skin_area(p)
    said = [f"{len(fs)} face{'s' * (len(fs) != 1)}, skin from {how}"]
    a = p.a.copy()
    if o["blemishes"]:
        n = heal_spots(a, blemishes(p, m, size, 0.45), keep)
        said.append(f"{n} blemish{'es' * (n != 1)} healed")
    b = a[..., :3]
    if o["skin"] or o["tone"]:
        if fs and fs[-1].size < size * 0.6 and len(fs) <= 12:  # faces of different sizes need their own scale
            near = np.stack([see.ellipse(p, *f.center, f.size * 1.6, f.size * 1.8, 0.9) + 1e-4 for f in fs])
            near /= near.sum(0)
            b = np.sum([smooth_skin(b, m, f.size, o["skin"], o["tone"]) * near[i][..., None] for i, f in enumerate(fs)], 0)
        else:
            b = smooth_skin(b, m, size, o["skin"], o["tone"])
        said.append(f"skin {o['skin']:g}, tone {o['tone']:g}")
    parts = see.face_parts(p)
    for f in fs:
        if o["under_eyes"]:
            b = _under_eyes(p, b, f, o["under_eyes"], keep)
    if o["under_eyes"] and fs:
        said.append(f"under-eye shadows lifted {o['under_eyes']:g}")
    if o["eyes"] and fs:
        b = _eyes(p, b, fs, o["eyes"], parts)
        said.append(f"eyes {o['eyes']:g}")
    if o["teeth"] and fs:
        b, share = _teeth(p, b, fs, o["teeth"], parts)
        said.append(f"teeth {o['teeth']:g}" if share else "no teeth visible")
    if not fs:
        said.append(f"no face found by {found}, so eyes and teeth were left")
    p.tone(np.asarray(b, np.float32))
    return "; ".join(said)


def _under_eyes(p: Pic, b: np.ndarray, f: see.Face, k: float, keep: np.ndarray) -> np.ndarray:
    s = f.size
    m = np.zeros((p.h, p.w), np.float32)
    for x, y in f.eyes:
        m = np.maximum(m, see.ellipse(p, x, y + s * 0.095, s * 0.12, s * 0.055, 0.85))
    if not f.eyes:
        return b
    m *= 1 - gauss(keep, s * 0.006)
    x0, y0, x1, y1 = (int(np.clip(v, 0, z)) for v, z in zip((f.box[0], f.box[1], f.box[2], f.box[3]), (p.w, p.h, p.w, p.h)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return b
    r = b[y0:y1, x0:x1]
    lab = oklab(np.clip(r, 0, None))
    low = gauss(lab, s * 0.02)
    out = lab.copy()
    mr = m[y0:y1, x0:x1]
    for x, y in f.eyes:  # aim for the cheek just below that eye
        cx, cy, q = int(x - x0), int(y - y0 + s * 0.2), max(2, int(s * 0.035))
        cheek = np.median(low[max(0, cy - q) : cy + q, max(0, cx - q) : cx + q].reshape(-1, 3), 0) if 0 < cy < y1 - y0 and 0 < cx < x1 - x0 else None
        if cheek is None or np.isnan(cheek).any():
            continue
        side = np.abs(np.arange(x0, x1) - x) < s * 0.17
        d = np.clip(cheek[0] - low[..., 0], 0, 0.09) * 0.75 * k
        out[..., 0] += d * mr * side
        out[..., 1:] += (cheek[1:] - low[..., 1:]) * (0.45 * k * mr * side)[..., None]
    b = b.copy()
    b[y0:y1, x0:x1] = r + (unoklab(out) - r) * smooth(mr, 0, 0.05)[..., None]
    return b


def _eyes(p: Pic, b: np.ndarray, fs: list[see.Face], k: float, parts: dict[str, np.ndarray]) -> np.ndarray:
    m = np.zeros((p.h, p.w), np.float32)
    core = np.zeros_like(m)
    for f in fs:
        for x, y in f.eyes:
            core = np.maximum(core, see.ellipse(p, x, y, f.size * 0.095, f.size * 0.05, 0.5))
        for n, pts in f.parts.items():
            if n in ("left_eye", "right_eye") and len(pts) > 4:
                q = np.zeros_like(m)
                cv2.fillPoly(q, [np.round(np.array(pts)).astype(np.int32)], 1.0)
                m = np.maximum(m, gauss(cv2.erode(q, np.ones((3, 3), np.uint8)), max(0.6, f.size * 0.006)))
    if parts.get("eyes") is not None:
        m = np.maximum(m, parts["eyes"] * (core > 0.02))
    if m.max() < 0.3:
        m = core
    s = fs[0].size
    y = luma(b)
    loc = y - gauss(y, s * 0.02)
    lab = oklab(np.clip(b, 0, None))
    c = np.hypot(lab[..., 1], lab[..., 2])
    white = smooth(lab[..., 0], 0.42, 0.66) * (1 - smooth(c, 0.05, 0.10)) * m
    iris = (1 - white) * m * smooth(lab[..., 0], 0.18, 0.34)
    lab[..., 0] += (0.055 * white + 0.05 * iris) * k + loc * 0.7 * k * m
    lab[..., 1:] *= (1 - 0.35 * k * white + 0.22 * k * iris)[..., None]
    return b + (np.minimum(unoklab(lab), np.maximum(b, 0.96)) - b) * smooth(m, 0, 0.1)[..., None]


def _teeth(p: Pic, b: np.ndarray, fs: list[see.Face], k: float, parts: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    m = np.zeros((p.h, p.w), np.float32)
    known = parts.get("teeth") if parts else None
    if known is None and parts:
        return b, 0.0  # the model looked and saw no teeth
    if known is not None:
        m = known
    for f in fs if known is None else []:
        pts = f.parts.get("inner_lips") or f.parts.get("inner_mouth")
        if pts and len(pts) > 3:
            q = np.zeros_like(m)
            cv2.fillPoly(q, [np.round(np.array(pts)).astype(np.int32)], 1.0)
            if q.sum() > (f.size * 0.02) ** 2:
                m = np.maximum(m, q)
        elif f.mouth:
            m = np.maximum(m, see.ellipse(p, *f.mouth, f.size * 0.15, f.size * 0.045, 0.4) * 0.999)
    lab = oklab(np.clip(b, 0, None))
    t = smooth(lab[..., 0], 0.56, 0.70) * (1 - smooth(lab[..., 1], 0.022, 0.045)) * m
    share = float((t > 0.4).sum()) / max(1.0, (fs[0].size * 0.05) ** 2)
    if share < 0.15:
        return b, 0.0
    t = gauss(t, max(0.6, fs[0].size * 0.004))
    lab[..., 2] -= np.maximum(lab[..., 2] - 0.008, 0) * t * 0.75 * k
    lab[..., 0] += 0.05 * k * t * (1 - smooth(lab[..., 0], 0.88, 0.97))
    return b + (unoklab(lab) - b) * smooth(t, 0, 0.1)[..., None], share


# --------------------------------------------------------------------------- depth


def _depth_file(p: Pic, d: np.ndarray) -> str:
    import hashlib

    from ..core.paths import cache_dir

    f = min(1.0, 2048 / max(p.w, p.h))
    u = (np.clip(cv2.resize(d, (round(p.w * f), round(p.h * f)), interpolation=cv2.INTER_AREA), 0, 1) * 255 + 0.5).astype(np.uint8)
    q = cache_dir("photo") / f"depth-{hashlib.sha1(u.tobytes()).hexdigest()[:16]}.png"
    if not q.exists():
        cv2.imwrite(str(q), u)
    return str(q)


@step("lens_blur", "background", "Shallow depth of field from the real depth of the scene", {
    "amount": N(50, 0, 100), "focus": T("any", "subject", desc='"subject", "face", [x, y] or a depth 0 (far) to 1 (near)'), "range": N(0.12, 0, 1, "depth that stays sharp"), "shape": E("disc", ["disc", "hexagon", "octagon", "pentagon"]), "highlights": N(0.5, 0, 1, "bokeh balls"),
})  # fmt: skip
def lens_blur(p: Pic, o: dict[str, Any]) -> str:
    from ..render.registry import registry

    d, how = see.depth(p)
    a, fo, m = p.a, o["focus"], None
    if isinstance(fo, (int, float)) and not isinstance(fo, bool):
        at, what = float(fo), f"depth {fo:g}"
    elif isinstance(fo, (list, tuple)):
        x, y = p.points([fo], "lens_blur.focus")[0]
        r = max(2, int(min(p.w, p.h) * 0.01))
        at, what = float(np.median(d[max(0, int(y) - r) : int(y) + r, max(0, int(x) - r) : int(x) + r])), "the given point"
    elif fo in ("subject", "face"):
        try:
            m, _ = see.subject(p, "best")
        except UserError:
            m = None
        fs, _ = see.faces(p)
        if fo == "face" and not fs:
            raise UserError("No face found to focus on", "Use focus [x, y]")
        at = float(np.median(d[see.ellipse(p, *fs[0].center, fs[0].size * 0.35, fs[0].size * 0.4, 0.1) > 0.5])) if fs else float(np.median(d[m > 0.7])) if m is not None else float(np.percentile(d, 80))
        what = "the face" if fs else "the subject" if m is not None else "the nearest part"
        if m is not None:  # only the part of the subject that lies in the focus plane is held sharp
            m = m * (1 - smooth(np.abs(d - at), o["range"] * 0.5 + 0.10, o["range"] * 0.5 + 0.34))
    else:
        raise UserError(f"lens_blur.focus: {fo!r}", 'Use "subject", "face", [x, y] or a number 0..1')
    radius = 6 + 74 * o["amount"] / 100
    opts = registry().get("effect", "lens_blur").params["shape"]["options"]
    shape = o["shape"] if o["shape"] in opts else opts[0]
    q = Pic(p.eng, np.dstack([behind(a, m), a[..., 3]]) if m is not None else a, p.path)
    dd = d if m is None else d * (1 - m) + gauss(d * (1 - m), min(p.w, p.h) * 0.04) / np.maximum(gauss(1 - m, min(p.w, p.h) * 0.04), 0.02) * m
    q.fx("lens_blur", radius=radius, shape=shape, highlights=o["highlights"], depth=_depth_file(p, dd), focus=at, focus_range=o["range"])
    b = q.a
    if m is not None:
        b = over(b, np.dstack([clean_edges(a[..., :3], m), m]).astype(np.float32))
        b[..., 3] = a[..., 3]
    p.a = b
    return f"blur up to {radius:.0f} px, sharp at {what} (depth {at:.2f}, from {how})"


@step("depth_fog", "background", "Mist that thickens with distance", {"amount": N(50, 0, 100), "color": T("color", desc="empty = taken from the far part of the picture"), "start": N(0.15, 0, 1, "distance where it begins, 0 = at the camera"), "height": N(0, 0, 1, "keeps it near the ground")})  # fmt: skip
def depth_fog(p: Pic, o: dict[str, Any]) -> str:
    d, how = see.depth(p)
    far = 1 - gauss(d, min(p.w, p.h) * 0.004)
    t = 1 - np.exp(-np.clip((far - o["start"]) / max(0.05, 1 - o["start"]), 0, 1) ** 1.7 * o["amount"] / 100 * 2.6)
    if o["height"]:
        t = t * smooth(np.linspace(0, 1, p.h)[:, None], 0.1, 0.1 + 0.8 * o["height"])
    if o["color"]:
        c = p.ink(o["color"])[:3]
    else:
        q = p.a[..., :3][far > np.percentile(far, 85)]
        c = np.median(q, 0) if len(q) else np.array([0.8, 0.83, 0.86])
        y = float(c @ [0.2126, 0.7152, 0.0722])
        c = y + (0.80 - y) * 0.85 + (c - y) * 0.35  # mist is paler than what it hides
    p.tone(srgb(lin(p.a[..., :3]) * (1 - t[..., None]) + lin(np.clip(c, 0, 1).astype(np.float32)) * t[..., None]))
    return f"fog up to {float(t.max()) * 100:.0f}% (depth from {how})"

