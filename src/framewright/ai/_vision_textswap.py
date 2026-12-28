"""Text that is part of the picture: which pixels it covers, how it is set (font, weight, size, colour, outline, plate) and where it goes from frame to frame."""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ._vision_io import Source

# what captions, ads and titles are mostly set in; every one of them comes with the app or the system
FONTS = [
    "Inter", "Montserrat", "Poppins", "Roboto", "Open Sans", "Helvetica Neue", "Nunito", "Rubik", "Outfit", "DM Sans", "Raleway", "Futura", "Archivo Black", "Arial Black", "Oswald", "Bebas Neue", "Anton", "Barlow Condensed",
    "Impact", "Playfair Display", "Lora", "Georgia", "Times New Roman", "JetBrains Mono", "Bangers", "Permanent Marker", "Pacifico", "Caveat",
]  # fmt: skip
WEIGHTS = (400, 500, 600, 700, 800, 900)
TALL = 48  # px height at which letter shapes are compared

Box = tuple[float, float, float, float]


@dataclass
class Block:
    """One caption, title or label: lines that stand together and come and go together."""

    lines: list[dict[str, Any]]  # OCR items
    start: float
    end: float
    box: Box  # px, at the reference time
    ref_t: float
    path: list[list[float]]  # t, x0, y0, x1, y1 in px as the text recogniser saw it
    ink: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), bool))  # letters, in the window
    hole: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), bool))  # letters, outline, shadow and plate
    win: tuple[int, int, int, int] = (0, 0, 1, 1)  # the window in the picture
    look: dict[str, Any] = field(default_factory=dict)
    track: list[list[float]] = field(default_factory=list)  # t, dx, dy, scale, strength per frame

    @property
    def text(self) -> str:
        return "\n".join(q["text"] for q in self.lines)


def png64(m: np.ndarray) -> str:
    from ._vision_fill import png

    return base64.b64encode(png(m)).decode()


def unpng64(s: str) -> np.ndarray:
    from ._vision_fill import unpng

    return unpng(base64.b64decode(s)) > 0


# --------------------------------------------------------------------------- what the letters would look like


@lru_cache(256)  # 157 KB each
def ink_of(text: str, font: str, weight: int) -> tuple[np.ndarray, float, tuple[float, float, float, float]] | None:
    """The letters of one line cut to their ink at TALL px, ink height per font size, and where the ink sits in the text box (shares of the size)."""
    from ..core.anim import EvalCtx
    from ..core.errors import UserError
    from ..core.model import TextSpec
    from ..render.fonts import registry
    from ..render.text import render_text

    if registry().find(font, weight, False) is None:
        return None
    try:
        a, _, _, pad = render_text(TextSpec(text=text, font=font, weight=weight, size=100, max_width=None, color="#FFFFFF"), EvalCtx(w=4000, h=4000), 1.0)
    except UserError:
        return None
    m = a[..., 3]
    ys, xs = np.flatnonzero((m > 100).any(1)), np.flatnonzero((m > 100).any(0))
    if not len(ys) or not len(xs):
        return None
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    return fit_tall(m[y0:y1, x0:x1].astype(np.float32) / 255), (y1 - y0) / 100, ((x0 - pad) / 100, (y0 - pad) / 100, (x1 - pad) / 100, (y1 - pad) / 100)


def fit_tall(m: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(m, (max(2, round(m.shape[1] * TALL / m.shape[0])), TALL), interpolation=cv2.INTER_AREA if m.shape[0] > TALL else cv2.INTER_LINEAR)


def tight(m: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1) if len(ys) and len(xs) else None


def alike(seen: np.ndarray, want: np.ndarray) -> float:
    """0..1: overlap of two inks of the same height, less when one is much wider."""
    import cv2

    wide = seen.shape[1] / want.shape[1]
    if not 0.5 < wide < 2:
        return 0.0
    w = cv2.resize(want, (seen.shape[1], TALL), interpolation=cv2.INTER_AREA)
    return float(np.minimum(seen, w).sum() / max(1e-6, np.maximum(seen, w).sum())) * float(np.exp(-1.5 * abs(np.log(wide))))


def match_font(lines: list[tuple[str, np.ndarray]]) -> tuple[str, int, float]:
    """The family and weight whose letters cover the seen ones best."""
    seen = []
    for text, m in lines:
        b = tight(m)
        if b and b[3] - b[1] >= 8:
            seen.append((text, fit_tall(m[b[1] : b[3], b[0] : b[2]].astype(np.float32))))
    if not seen:
        return "Inter", 700, 0.0
    size = np.array([s.shape[1] for _, s in seen], float)

    def score(font: str, weight: int) -> float:
        got = [ink_of(t, font, weight) for t, _ in seen]
        return float(np.average([alike(s, g[0]) if g else 0.0 for (_, s), g in zip(seen, got, strict=True)], weights=size))

    first = sorted(((score(f, 700), f) for f in FONTS), reverse=True)[:7]
    best = max((score(f, w), f, w) for _, f in first for w in WEIGHTS)
    # Inter stands in for the many plain sans faces it cannot be told apart from
    return best[1], best[2], best[0]


# --------------------------------------------------------------------------- which pixels are letters


def lab(img: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(img[..., :3].astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def word_ink(crop: np.ndarray, inner: tuple[int, int, int, int], word: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(letters, their colour in Lab, certainty) of a word in a crop; ``inner`` is where the recogniser saw it."""
    import cv2

    x0, y0, x1, y1 = inner
    px = lab(crop)
    h, w = px.shape[:2]
    data = px.reshape(-1, 3)
    cv2.setRNGSeed(1)
    step = max(1, len(data) // 6000)
    _, _, centre = cv2.kmeans(data[::step], 5, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)  # type: ignore[call-overload]
    lab_ = np.linalg.norm(data[:, None] - centre[None], axis=2).argmin(1).reshape(h, w)
    guess = [g for f, v in (("Inter", 700), ("Barlow Condensed", 700), ("Playfair Display", 700)) if (g := ink_of(word, f, v))]
    best: tuple[np.ndarray, np.ndarray, float] = (np.zeros((h, w), bool), np.zeros(3, np.float32), 0.0)
    sets = [[i] for i in range(5)] + [[i, j] for i in range(5) for j in range(i) if np.linalg.norm(centre[i] - centre[j]) < 28]
    for s in sets:
        m = np.isin(lab_, s).astype(np.uint8)
        _, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(len(st), bool)
        for i, (a, b, c, d, n) in enumerate(st):
            touches = a <= 0 or b <= 0 or a + c >= w or b + d >= h
            keep[i] = i > 0 and not touches and n >= 6 and d <= 1.35 * (y1 - y0) and y0 < b + d / 2 < y1  # not the dots of the line below
        m = keep[cc.astype(np.int64)]
        t = tight(m[y0:y1, x0:x1])
        if t is None or t[3] - t[1] < 0.3 * (y1 - y0):
            continue
        m2 = m.copy()
        m2[:, : max(0, x0 - 2)] = False
        m2[:, x1 + 2 :] = False
        b2 = tight(m2)
        if b2 is None:
            continue
        cut = fit_tall(m2[b2[1] : b2[3], b2[0] : b2[2]].astype(np.float32))
        v = max((alike(cut, g[0]) for g in guess), default=0.0) if guess else 0.3
        if v > best[2]:
            core = cv2.erode(m2.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            best = (m2, np.median(px[core if core.sum() > 12 else m2], 0), v)
    return best


def outline(views: list[np.ndarray], ink: np.ndarray, tall: float) -> tuple[dict[str, Any] | None, bool, float]:
    """(stroke {color, width}, soft shadow, how far beyond the letters the text reaches in px) from what surrounds the letters."""
    import cv2

    d = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    far = max(6, round(0.42 * tall))
    r1 = max(2, round(0.035 * tall))
    ring = np.minimum(np.rint(d), far).astype(np.int64).ravel()
    count = np.maximum(1, np.bincount(ring, minlength=far + 1))
    colour, share, light = [], [], []
    pics = [lab(v) for v in views]
    for px in pics:
        c = np.median(px[(d > r1 - 0.8) & (d <= r1 + 0.8)], 0)
        colour.append(c)
        share.append((np.bincount(ring, (np.linalg.norm(px - c, axis=2) < 22).ravel(), far + 1) / count)[1:far])
        light.append((np.bincount(ring, px[..., 0].ravel(), far + 1) / count)[1:far])
    c, s, li = np.median(colour, 0), np.mean(share, 0), np.mean(light, 0)
    steady = max(float(np.linalg.norm(q - c)) for q in colour) < 25
    reach = 0
    while reach < len(s) and s[max(r1 - 1, reach)] > 0.6:
        reach += 1
    ends = float(np.mean(s[reach + 1 : reach + 2 + r1])) < 0.6 * s[r1 - 1] if reach + 1 < len(s) else False  # else it is just an even wall
    if steady and ends and s[r1 - 1] > 0.72 and r1 <= reach < 0.3 * tall:
        # each edge is where a pixel is half outline and half what is next to it: blur and compression do not move that place
        wide = []
        for px in pics:
            gap = np.linalg.norm(px - c, axis=2)
            beyond = gap[(d > reach + 1.5) & (d < reach + 5.5)]
            inner, outer = (np.bincount(ring, (gap < 0.5 * float(np.median(q))).ravel(), far + 1) / count for q in (gap[ink], beyond if beyond.size else gap[ink]))
            at = np.arange(far + 1)
            last = max(r1, int(np.flatnonzero(outer[: reach + 3] > 0.5)[-1])) if (outer[r1 : reach + 3] > 0.5).any() else reach
            wide.append(float(np.interp(-0.5, -outer[last : last + 2], at[last : last + 2]) - np.interp(0.5, inner[: r1 + 1], at[: r1 + 1])))
        return {"color": hexed(c), "width": round(max(1.0, float(np.median(wide))), 1)}, False, reach + 0.5
    base = float(np.mean(li[-max(2, far // 5) :]))
    drop = base - li
    pieces = np.array_split(np.arange(ink.shape[1]), 8)
    dark = []
    for px in (p[..., 0] for p in pics):  # darker all along the text, not just where something dark stands behind it
        for q in pieces:
            a, z = px[:, q][(d[:, q] > r1 - 0.8) & (d[:, q] <= r1 + 0.8)], px[:, q][(d[:, q] > 0.7 * far) & (d[:, q] <= far)]
            if len(a) > 8 and len(z) > 8:
                dark.append(float(np.median(z) - np.median(a)) > 3)
    if drop[r1 - 1] > 7 and len(dark) > 3 and np.mean(dark) > (0.8 if len(views) > 1 else 0.99):
        ends = np.flatnonzero(drop < 2.5)
        return None, True, float(ends[0] if len(ends) else far)
    return None, False, 1.0


def plate(views: list[np.ndarray], box: tuple[int, int, int, int], ink: np.ndarray, tall: float) -> dict[str, Any] | None:
    """A rectangle behind the text: its place in the window, colour, see-through or not, corner radius. Its sides stay put while the picture moves."""
    x0, y0, x1, y1 = box
    h, w = ink.shape
    ls = [lab(v) for v in views]

    def side(axis: int, start: int, step: int, a: int, b: int) -> int | None:
        """First strong straight edge going outwards from the text."""
        best, at = 0.0, None
        for k in range(1, int(1.5 * tall)):
            p = start + step * k
            q, r = p - step, p + 2 * step  # two rows on either side
            lo, hi = min(q, r), max(q, r)
            if lo < 0 or hi >= (h if axis == 0 else w):
                break
            jump = []
            for px in ls:
                band = px[:, a:b] if axis == 0 else px[a:b].transpose(1, 0, 2)
                jump.append((band[p - step] + band[p]) / 2 - (band[p + step] + band[p + 2 * step]) / 2)
            e = np.concatenate(jump)
            mean = e.mean(0)
            even = float((e @ mean > 0.25 * float(mean @ mean)).mean()) if float(mean @ mean) > 0 else 0.0
            v = float(np.linalg.norm(mean)) * (even > 0.8)
            if v > max(7.0, best * 1.05):
                best, at = v, p + (1 if step > 0 else 0)
        return at

    ix, iy = max(2, (x1 - x0) // 10), max(1, (y1 - y0) // 8)
    top, bottom = side(0, y0, -1, x0 + ix, x1 - ix), side(0, y1 - 1, 1, x0 + ix, x1 - ix)
    left, right = side(1, x0, -1, y0 + iy, y1 - iy), side(1, x1 - 1, 1, y0 + iy, y1 - iy)
    if sum(v is not None for v in (top, bottom, left, right)) < 4:
        return None
    assert top is not None and bottom is not None and left is not None and right is not None
    if abs((y0 - top) - (bottom - y1)) > 0.6 * tall or abs((x0 - left) - (right - x1)) > 0.9 * tall:
        return None  # not centred: edges of something in the picture
    import cv2

    free = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    mid = [np.median(px[top + 2 : bottom - 2, left + 2 : right - 2][free[top + 2 : bottom - 2, left + 2 : right - 2]], 0) for px in ls]
    c = np.median(mid, 0)
    same = float(np.mean([(np.linalg.norm(px[top + 2 : bottom - 2, left + 2 : right - 2] - c, axis=2) < 16)[free[top + 2 : bottom - 2, left + 2 : right - 2]].mean() for px in ls]))
    solid = same > 0.85
    alpha = 1.0
    if not solid:  # a dark veil: how much light it takes away at its sides
        inside = np.mean([px[top + 2 : top + 5, left + 4 : right - 4, 0].mean() for px in ls])
        outside = np.mean([px[max(0, top - 5) : max(1, top - 2), left + 4 : right - 4, 0].mean() for px in ls])
        if inside >= outside:
            return None
        alpha = float(np.clip(1 - inside / max(1.0, outside), 0.25, 0.95))
    # corner radius: how far along the diagonal the plate's colour begins
    r = 0.0
    if solid:
        corner = [(px[top + k, left + k], px[top + k, right - 1 - k]) for px in ls for k in range(min(40, (bottom - top) // 2, (right - left) // 2))]
        n = max(1, min(40, (bottom - top) // 2, (right - left) // 2))
        first = [next((k for k in range(n) if np.linalg.norm(corner[i * n + k][j] - c) < 16), 0) for i in range(len(ls)) for j in (0, 1)]
        r = float(np.median(first)) / (1 - np.sqrt(0.5))
    return {"box": [left, top, right, bottom], "color": hexed(c) if solid else "#000000", "alpha": round(alpha, 2), "radius": round(float(r), 1)}


def hexed(c: np.ndarray) -> str:
    import cv2

    v = cv2.cvtColor(np.asarray(c, np.float32).reshape(1, 1, 3), cv2.COLOR_Lab2RGB)[0, 0]
    v = np.clip(np.round(v * 255), 0, 255).astype(int)
    return "#" + "".join(f"{255 if q > 246 else 0 if q < 9 else q:02X}" for q in v)  # compression turns white into almost white


# --------------------------------------------------------------------------- one block


def blocks(items: list[dict[str, Any]], W: int, H: int) -> list[Block]:
    """Lines that belong together: same time, same size, close under each other."""
    out: list[Block] = []
    for q in sorted(items, key=lambda o: (round(o["start"], 1), o["box"][1])):
        path = [[p[0], p[1] * W, p[2] * H, p[3] * W, p[4] * H] for p in q["path"]]
        x0, y0, x1, y1 = q["box"][0] * W, q["box"][1] * H, q["box"][2] * W, q["box"][3] * H
        tall = y1 - y0
        for b in out:
            last = b.lines[-1]["box"]
            lt = (last[3] - last[1]) * H
            over = min(x1, last[2] * W) - max(x0, last[0] * W)
            if abs(q["start"] - b.start) < 0.3 and abs(q["end"] - b.end) < 0.3 and 0.55 < tall / lt < 1.8 and -0.4 * lt < y0 - last[3] * H < 0.75 * lt and over > 0.3 * min(x1 - x0, (last[2] - last[0]) * W):
                b.lines.append(q)
                b.box = (min(b.box[0], x0), min(b.box[1], y0), max(b.box[2], x1), max(b.box[3], y1))
                break
        else:
            out.append(Block([q], q["start"], q["end"], (x0, y0, x1, y1), path[0][0], path))
    return out


def study(b: Block, imgs: list[np.ndarray], film: bool) -> None:
    """Find the letters of a block and how they are set, from pictures in which it stands in the same place."""
    import cv2

    tall = float(np.median([(q["box"][3] - q["box"][1]) for q in b.lines])) * imgs[0].shape[0]
    pad = 1.7 * tall
    win = (int(b.box[0] - pad), int(b.box[1] - pad), int(np.ceil(b.box[2] + pad)), int(np.ceil(b.box[3] + pad)))
    views = [np.dstack([framed(im[..., c], win[0], win[1], win[2] - win[0], win[3] - win[1]) for c in range(3)]) for im in imgs]
    H, W = imgs[0].shape[:2]
    zoom = float(np.clip(56 / tall, 1.0, 4.0))
    shape = views[0].shape[:2]
    ink = np.zeros(shape, bool)
    colours: list[tuple[str, np.ndarray]] = []
    parts: list[tuple[str, np.ndarray]] = []
    sure: list[float] = []
    clear: list[float] = []
    for line in b.lines:
        own = np.zeros(shape, bool)
        for word, box in line.get("words") or [[line["text"], line["box"]]]:
            x0, y0, x1, y1 = box[0] * W - win[0], box[1] * H - win[1], box[2] * W - win[0], box[3] * H - win[1]
            pad = 0.3 * (y1 - y0)
            cx0, cy0, cx1, cy1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(shape[1], x1 + pad)), int(min(shape[0], y1 + pad))
            if cx1 - cx0 < 4 or cy1 - cy0 < 4:
                continue
            votes = np.zeros((cy1 - cy0, cx1 - cx0), np.float32)
            weight, cols = 0.0, []
            for v in views:
                c = v[cy0:cy1, cx0:cx1]
                big = cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC) if zoom > 1 else c
                m, col, s = word_ink(big, (int((x0 - cx0) * zoom), int((y0 - cy0) * zoom), int((x1 - cx0) * zoom), int((y1 - cy0) * zoom)), word)
                if s <= 0:
                    continue
                k = s**3  # a frame where the letters stand clear counts for more
                votes += cv2.resize(m.astype(np.float32), (votes.shape[1], votes.shape[0]), interpolation=cv2.INTER_AREA) * k
                weight += k
                cols.append((s, col))
            if weight <= 0:
                continue
            own[cy0:cy1, cx0:cx1] |= votes / weight > 0.5
            around = [np.median(lab(v[cy0:cy1, cx0:cx1]).reshape(-1, 3), 0) for v in views]
            good = [q for q in cols if q[0] > 0.8 * max(r[0] for r in cols)]
            best = max(good, key=lambda q: float(np.linalg.norm(q[1] - np.median(around, 0))))[1]  # not while it is still fading in
            colours.append((word, best))
            clear.append(float(np.linalg.norm(best - np.median(around, 0))))
            sure.append(max(q[0] for q in cols))
        parts.append((line["text"], own))
        ink |= own
    font, weight_, score = match_font(parts)
    sizes = []
    for text, m in parts:
        t, g = tight(m), ink_of(text, font, weight_)
        if t and g:
            sizes.append((t[3] - t[1] + 1) / g[1])  # half a pixel on each side is mixed with what is around it
    size = float(np.median(sizes)) if sizes else tall / 1.2
    loose = []  # letters set wider apart, or closer, than the font does it
    for text, m in parts:
        t, g = tight(m), ink_of(text, font, weight_)
        if t and g and len(text) > 3:
            loose.append(((t[2] - t[0] + 1) / size - (g[2][2] - g[2][0])) / (len(text) - 1))
    spacing = round(float(np.median(loose)), 3) if loose and abs(np.median(loose)) > 0.015 else 0.0
    leading = round(float(np.median(np.diff([q["box"][1] + q["box"][3] for q in b.lines]))) / 2 * H / size, 2) if len(b.lines) > 1 else None
    b.win = win
    place_, drawn = layout(b, font, weight_, size, leading, spacing, ink, W)
    if drawn is not None and score > 0.55:  # specks of the picture away from every letter are not ink
        ink &= cv2.dilate(drawn.astype(np.uint8), np.ones((2 * max(2, round(0.06 * size)) + 1,) * 2, np.uint8)) > 0
    letters = tight(ink)
    seen = score > 0.35 and letters is not None and float(np.median(sure or [0])) > 0.35
    stroke, shadow, reach = outline(views, ink, tall) if seen else (None, False, 0.0)
    inner = (int(b.box[0] - win[0]), int(b.box[1] - win[1]), int(b.box[2] - win[0]), int(b.box[3] - win[1]))
    behind = plate(views, letters if seen and letters else inner, ink, tall)
    if behind and behind["alpha"] == 1:
        stroke, shadow, reach = None, False, 1.0
    hole = np.zeros(shape, bool)
    if behind:
        x0, y0, x1, y1 = behind["box"]
        hole[max(0, y0 - 2) : y1 + 2, max(0, x0 - 2) : x1 + 2] = True
    if seen:
        r = int(np.ceil(reach + (max(3.0, 0.05 * tall) if film else max(1.5, 0.02 * tall))))  # compression and motion blur carry the letters further than they look
        hole |= cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    elif not behind:
        p = round(0.18 * tall)
        for line in b.lines:
            q = line["box"]
            hole[max(0, int(q[1] * H - win[1]) - p) : int(q[3] * H - win[1]) + p, max(0, int(q[0] * W - win[0]) - p) : int(q[2] * W - win[0]) + p] = True
    main = np.median([c for _, c in colours], 0) if colours else lab(np.full((1, 1, 3), 255, np.uint8))[0, 0]
    b.ink, b.hole, b.win = ink, hole, win
    b.look = {
        "font": font, "weight": weight_, "size": round(size, 1), "color": hexed(main), "stroke": stroke, "shadow": shadow, "plate": behind, "match": round(score, 2), "letters": seen,
        "spans": [{"match": w, "color": hexed(c)} for w, c in colours if np.linalg.norm(c - main) > 35], "upper": b.text.isupper() and any(ch.isalpha() for ch in b.text),
        "line_height": leading, "spacing": spacing, "contrast": round(float(np.median(clear or [0])), 1),
"layout": place_,
    }  # fmt: skip


def layout(b: Block, font: str, weight: int, size: float, leading: float | None, spacing: float, ink: np.ndarray, W: int) -> tuple[list[float], np.ndarray | None]:
    """x, y, w, h in the picture of the text box in which our own letters cover the seen ones, and those letters in the window of ``ink``."""
    import cv2

    from ..core.anim import EvalCtx
    from ..core.model import TextSpec
    from ..render.text import render_text

    spec = TextSpec(text=b.text, font=font, weight=weight, size=max(4.0, size), max_width=None, color="#FFFFFF", letter_spacing=spacing, align=align(b, W), **({"line_height": leading} if leading else {}))  # type: ignore[arg-type]
    a, w, h, pad = render_text(spec, EvalCtx(w=W, h=W), 1.0)
    own = (a[..., 3] > 110).astype(np.float32)
    t, seen = tight(own > 0), tight(ink)
    if t is None or seen is None:
        x0, y0, x1, y1 = b.box
        return [round(float(v), 2) for v in ((x0 + x1 - w) / 2, (y0 + y1 - h) / 2, w, h)], None
    own = own[t[1] : t[3], t[0] : t[2]]
    x = {"left": seen[0], "right": seen[2] - own.shape[1], "center": round((seen[0] + seen[2] - own.shape[1]) / 2)}[spec.align]
    y = round((seen[1] + seen[3] - own.shape[0]) / 2)
    # its own outline is a poor guide when a speck of the picture was taken for ink: slide the letters to where they cover most
    r = max(3, round(0.15 * size))
    view = framed(ink.astype(np.uint8), x - r - 3, y - r - 3, own.shape[1] + 2 * r + 6, own.shape[0] + 2 * r + 6).astype(np.float32)
    fit = cv2.matchTemplate(cv2.GaussianBlur(view, (0, 0), 1.2), cv2.GaussianBlur(np.pad(own, 3), (0, 0), 1.2), cv2.TM_CCORR)
    _, _, _, (dx, dy) = cv2.minMaxLoc(fit)

    def between(a: float, m: float, z: float) -> float:
        """The top of the curve through three neighbours, in pixels from the middle one."""
        return float(np.clip(0.5 * (a - z) / (a - 2 * m + z), -0.5, 0.5)) if a - 2 * m + z < 0 else 0.0

    sx = between(*fit[dy, dx - 1 : dx + 2]) if 0 < dx < fit.shape[1] - 1 else 0.0
    sy = between(*fit[dy - 1 : dy + 2, dx]) if 0 < dy < fit.shape[0] - 1 else 0.0
    x, y = x + dx - r, y + dy - r
    drawn = np.zeros(ink.shape, bool)
    h0, w0 = ink.shape
    c0, r0, c1, r1 = max(0, x), max(0, y), min(w0, x + own.shape[1]), min(h0, y + own.shape[0])
    if c1 > c0 and r1 > r0:
        drawn[r0:r1, c0:c1] = own[r0 - y : r1 - y, c0 - x : c1 - x] > 0
    return [round(float(v), 2) for v in (x + sx + b.win[0] - t[0] + pad, y + sy + b.win[1] - t[1] + pad, w, h)], drawn


def align(b: Block, W: int) -> str:
    """left, center or right: what the lines have in common, else where the block stands in the picture."""
    xs = [(q["box"][0] * W, q["box"][2] * W) for q in b.lines]
    tall = b.box[3] - b.box[1]
    if len(xs) > 1:
        off = {"left": np.ptp([a for a, _ in xs]), "right": np.ptp([z for _, z in xs]), "center": np.ptp([(a + z) / 2 for a, z in xs])}
        best = min(off, key=lambda k: float(off[k]))
        if off["center"] > off[best] + 0.08 * tall:
            return best
        if max(off.values()) > 0.15 * tall:
            return "center"
    mid, lo, hi = (b.box[0] + b.box[2]) / 2, b.box[0], W - b.box[2]
    return "center" if abs(mid - W / 2) < 0.025 * W else "left" if lo < hi else "right"


# --------------------------------------------------------------------------- from frame to frame


@dataclass
class _Hunt:
    """The search for one block, frame after frame."""

    block: Block
    tpl: np.ndarray
    mask: np.ndarray
    at: tuple[int, int, int, int]  # where the template was cut out
    found: list[list[float]] = field(default_factory=list)
    partly: set[float] = field(default_factory=set)  # times at which only some of its words are there

    def words(self) -> list[tuple[int, int, int, int]]:
        """The places of the single words in the template; nothing when it is one word."""
        import cv2

        tall = self.tpl.shape[0] / max(1, len(self.block.lines))
        wide = cv2.morphologyEx(self.mask, cv2.MORPH_CLOSE, np.ones((max(1, round(0.3 * tall)), max(1, round(0.16 * tall))), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(wide)
        out = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in st[1:n] if (self.mask[y : y + h, x : x + w] > 0).sum() >= 60 and h > 0.3 * tall]
        return out if len(out) > 1 else []

    def seek(self, t: float, img: np.ndarray, before: list[list[float]], hint: tuple[float, float] | None, wide: bool) -> list[float]:
        r = self.look(t, img, before, hint, wide)
        if r[5] < 0.8 and 0 < self.there(img) < len(self.parts):
            self.partly.add(t)
        return r

    def there(self, img: np.ndarray) -> int:
        """How many of the words stand near their own place."""
        import cv2

        n, reach = 0, max(3, round(0.3 * self.tpl.shape[0] / max(1, len(self.block.lines))))
        for x0, y0, x1, y1 in self.parts:
            tp, mk = self.tpl[y0:y1, x0:x1], self.mask[y0:y1, x0:x1]
            view = framed(img, self.at[0] + x0 - reach, self.at[1] + y0 - reach, x1 - x0 + 2 * reach, y1 - y0 + 2 * reach)
            r = np.nan_to_num(cv2.matchTemplate(view, tp, cv2.TM_CCOEFF_NORMED, mask=mk), nan=-1.0, posinf=-1.0, neginf=-1.0)
            r[r > 1.001] = -1
            _, v, _, (px, py) = cv2.minMaxLoc(r)
            n += v > 0.62 and strength(view[py : py + y1 - y0, px : px + x1 - x0], tp, mk) > 0.25
        return n

    def __post_init__(self) -> None:
        self.parts = self.words()

    @property
    def sure(self) -> float:
        """Likeness from which it counts as found; chance gets further with few pixels."""
        return 0.37 if int((self.mask > 0).sum()) > 900 else 0.46

    def look(self, t: float, img: np.ndarray, before: list[list[float]], hint: tuple[float, float] | None, wide: bool) -> list[float]:
        """[t, dx, dy, scale, strength, likeness] in search pixels. ``before``: the last places, nearest first."""
        import cv2

        tall = self.tpl.shape[0] / max(1, len(self.block.lines))
        good = [q for q in before[:3] if q[5] > self.sure]
        if len(good) > 1 and abs(good[0][0] - good[1][0]) > 1e-6:
            k = (t - good[0][0]) / (good[0][0] - good[1][0])
            gx, gy, z0 = good[0][1] + k * (good[0][1] - good[1][1]), good[0][2] + k * (good[0][2] - good[1][2]), good[0][3]
            fast = float(np.hypot(good[0][1] - good[1][1], good[0][2] - good[1][2]))
        else:
            (gx, gy), z0, fast = (good[0][1], good[0][2]) if good else hint or (0.0, 0.0), good[0][3] if good else 1.0, 0.0
        reach = 2 if len(good) > 1 and fast == 0 and not wide else int(max(4, 0.12 * tall) + 0.8 * fast + (0.8 * tall if wide else 0))
        best = [t, gx, gy, z0, 0.0, -1.0]
        for s in (1.0, 0.95, 1.05) if wide or fast > 1 or abs(z0 - 1) > 0.02 else (1.0,):
            z = z0 * s
            if not 0.3 < z < 3:
                continue
            tp, mk = (self.tpl, self.mask) if abs(z - 1) < 0.01 else (cv2.resize(self.tpl, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), cv2.resize(self.mask, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST))
            x, y = (self.at[0] + self.at[2]) / 2 + gx - tp.shape[1] / 2, (self.at[1] + self.at[3]) / 2 + gy - tp.shape[0] / 2
            H, W = img.shape
            # what hangs over the edge of the picture cannot be compared
            c0, c1 = max(0, round(reach - x) if x < reach else 0), min(tp.shape[1], round(W - x - reach) if x + tp.shape[1] > W - reach else tp.shape[1])
            r0, r1 = max(0, round(reach - y) if y < reach else 0), min(tp.shape[0], round(H - y - reach) if y + tp.shape[0] > H - reach else tp.shape[0])
            if x >= 0 and x + tp.shape[1] <= W:
                c0, c1 = 0, tp.shape[1]
            if y >= 0 and y + tp.shape[0] <= H:
                r0, r1 = 0, tp.shape[0]
            if c1 - c0 < 0.12 * tp.shape[1] or r1 - r0 < 0.5 * tp.shape[0] or (mk[r0:r1, c0:c1] > 0).sum() < 60:
                continue
            tp, mk = tp[r0:r1, c0:c1], mk[r0:r1, c0:c1]
            X, Y = round(x) + c0 - reach, round(y) + r0 - reach
            view = framed(img, X, Y, tp.shape[1] + 2 * reach, tp.shape[0] + 2 * reach)
            r = np.nan_to_num(cv2.matchTemplate(view, tp, cv2.TM_CCOEFF_NORMED, mask=mk), nan=-1.0, posinf=-1.0, neginf=-1.0)
            r[r > 1.001] = -1
            _, v, _, (px, py) = cv2.minMaxLoc(r)
            if v > best[5] + (0.015 if s != 1.0 else 0):
                best = [t, gx + X + px - round(x) - c0, gy + Y + py - round(y) - r0, z, strength(view[py : py + tp.shape[0], px : px + tp.shape[1]], tp, mk) if v > self.sure else 0.0, v]
        return best


def follow(src: Source, bs: list[Block], a: float, b: float | None, slack: float, tell: Callable[[float], None]) -> None:
    """Place, size and strength of every block in every frame, and the exact frames in which it appears and goes."""
    import cv2

    W, H = src.size
    sw, sh = src.fit(960)
    k = sw / W
    todo: list[_Hunt] = []
    for q in bs:
        x0, y0, x1, y1 = q.win
        img = cv2.resize(src.one(q.ref_t, "gray", (W, H)), (sw, sh), interpolation=cv2.INTER_AREA)
        m = np.zeros((H, W), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        m[sy0:sy1, sx0:sx1] = (q.ink if q.look["letters"] else q.hole)[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
        near = cv2.resize(cv2.dilate(m, np.ones((round(4 / k) | 1,) * 2, np.uint8)) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 60
        t = tight(near)
        if t is not None:
            todo.append(_Hunt(q, img[t[1] : t[3], t[0] : t[2]].copy(), near[t[1] : t[3], t[0] : t[2]].astype(np.uint8) * 255, t))
    past: deque[tuple[float, np.ndarray]] = deque(maxlen=max(4, int(slack * src.fps) + 2))

    def hint(q: Block, t: float) -> tuple[float, float]:
        """Where the text recogniser saw it around that time."""
        ts = np.array([p[0] for p in q.path])
        ref = q.path[int(np.argmin(np.abs(ts - q.ref_t)))]
        return float(np.interp(t, ts, [(p[1] + p[3]) / 2 for p in q.path]) - (ref[1] + ref[3]) / 2) * k, float(np.interp(t, ts, [(p[2] + p[4]) / 2 for p in q.path]) - (ref[2] + ref[4]) / 2) * k

    step = 1 / src.fps
    for f in src.frames(a, b, "gray", (sw, sh)):
        tell(f.t)
        for u in todo:
            q = u.block
            if f.t < q.start - 0.5 * step or f.t > q.end + slack or f.t > q.end and len(u.found) > 6 and max(r[5] for r in u.found[-6:]) < u.sure and not any(r[0] in u.partly for r in u.found[-6:]):
                continue
            if not u.found:  # it was first read here; go back to the frame in which it came
                u.found.append(u.seek(f.t, f.img, [], hint(q, f.t), True))
                back = list(u.found)
                for t, img in reversed(past):
                    if len(back) > 6 and max(r[5] for r in back[:5]) < u.sure and not any(r[0] in u.partly for r in back[:5]):
                        break
                    back.insert(0, u.seek(t, img, back, hint(q, t), len(back) < 4 or back[0][5] < u.sure))
                u.found = back
                continue
            u.found.append(u.seek(f.t, f.img, u.found[-1:-4:-1], hint(q, f.t), u.found[-1][5] < u.sure))
        past.append((f.t, f.img))
    for u in todo:
        q = u.block
        t = np.array(u.found) if u.found else np.zeros((0, 6))
        on = (t[:, 4] > 0.12) & (t[:, 5] > u.sure) if len(t) else np.zeros(0, bool)
        if len(t):
            on &= ~_theirs(u, todo, t[:, 0], t[:, 5])
        if not on.any():
            q.track = [[q.ref_t, 0.0, 0.0, 1.0, 1.0, 1.0]]
            q.start, q.end = min(q.start, q.ref_t), max(q.end, q.ref_t + step)
            continue
        i = int(np.argmin(np.abs(t[:, 0] - q.ref_t) + 1e3 * ~on))
        lo = hi = i
        gap = max(1, round(0.12 / step))
        while lo > 0 and on[max(0, lo - gap) : lo].any():
            lo = max(0, lo - gap) + int(np.flatnonzero(on[max(0, lo - gap) : lo])[0])
        while hi < len(t) - 1 and on[hi + 1 : hi + 1 + gap].any():
            hi = hi + 1 + int(np.flatnonzero(on[hi + 1 : hi + 1 + gap])[-1])
        t = t[lo : hi + 1]
        t[:, 1:3] /= k
        good = t[:, 5] > u.sure
        if good.sum() > 1:
            for c in (1, 2, 3):
                t[:, c] = np.interp(t[:, 0], t[good, 0], t[good, c])
        # less than that is noise of the search, not movement
        if good.any() and np.abs(t[good, 1:3] - np.median(t[good, 1:3], 0)).max(initial=0) < 1.6 / k and np.ptp(t[good, 3]) < 0.08:
            t[:, 1:3], t[:, 3] = 0.0, 1.0
        q.track = t.tolist()
        q.start, q.end = float(t[0, 0]), float(t[-1, 0] + step)
    for side in (-1, 1):  # single words belong to the text that is on its way in, before they can be the rest of the one that goes
        for u in todo:
            _word_by_word(u, [r for r in bs if r is not u.block], step, side)


def _theirs(u: _Hunt, todo: list[_Hunt], times: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Per time, whether what was found belongs to another text in the same place that has some of the same words: that one fits clearly
    better, or only the shared words are there."""
    a, out = u.block.box, np.zeros(len(times), bool)
    some = np.isin(times, list(u.partly))
    for r in todo:
        b = r.block.box
        both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        if r is u or both < 0.4 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])):
            continue
        its = {round(q[0], 4): q[5] for q in r.found}
        other = np.array([its.get(round(float(t), 4), -1.0) for t in times])
        out |= (fit < 0.75) & (other > fit + 0.1) | some & (other > r.sure)
    return out


def _word_by_word(u: _Hunt, others: list[Block], step: float, side: int) -> None:
    """A text that builds up from single words is there from the first of them; it must not run into another text in the same place.
    ``side``: -1 looks before it, 1 after it."""
    q = u.block
    if not u.partly or not q.track:
        return

    def free(t: float) -> bool:
        return not any(r.start - 0.5 * step < t < r.end - 0.5 * step and min(r.box[2], q.box[2]) > max(r.box[0], q.box[0]) and min(r.box[3], q.box[3]) > max(r.box[1], q.box[1]) and not q.text.startswith(r.text) for r in others)

    near, more = q.track[0 if side < 0 else -1], []
    for t in sorted((r[0] for r in u.found if (r[0] - near[0]) * side > 0), key=lambda t: t * side):
        if not free(t) or abs(t - (more[-1][0] if more else near[0])) > 0.2:
            break
        if t in u.partly:
            more.append([t, *near[1:4], near[4], 0.0])
    q.track = sorted([*q.track, *more], key=lambda r: r[0])
    q.start, q.end = q.track[0][0], q.track[-1][0] + step


def once(bs: list[Block]) -> list[Block]:
    """Every text once: pieces that were read of a longer text while it came in or went out are dropped, and a text that was lost for a
    moment because it moved is put together again."""
    from .tools_vision import like, squash

    def middle(b: Block, r: list[float]) -> tuple[float, float]:
        return (b.box[0] + b.box[2]) / 2 + r[1], (b.box[1] + b.box[3]) / 2 + r[2]

    out: list[Block] = []
    for b in sorted(bs, key=lambda b: (-len(squash(b.text)), -b.look["contrast"] * min(1.0, b.end - b.start), b.start - b.end)):
        word, tall = squash(b.text), (b.box[3] - b.box[1]) / max(1, len(b.lines))
        same = part = None
        for q in out:
            if like(squash(q.text), word) > 0.85:
                if b.look["contrast"] < 0.5 * q.look["contrast"] and b.start < q.end + 1 and b.end > q.start - 1:
                    part = q  # the same words, half faded
                near = {round(r[0], 3): r for r in q.track}
                both = [(middle(q, near[k]), middle(b, r)) for r in b.track if (k := round(r[0], 3)) in near]
                if len(both) > 1 and float(np.median([np.hypot(u[0] - v[0], u[1] - v[1]) for u, v in both])) < 0.6 * tall:
                    same = q
            elif word[1:-1] in squash(q.text) and q.start - 0.02 <= b.ref_t <= q.end + 0.02:
                r = min(q.track, key=lambda r: abs(r[0] - b.ref_t))
                mx, my = middle(b, [0, 0, 0])
                if q.box[0] + r[1] - 20 <= mx <= q.box[2] + r[1] + 20 and q.box[1] + r[2] <= my <= q.box[3] + r[2]:
                    part = q
        if same is not None:
            zx, zy = middle(same, [0, 0, 0])
            k = b.look["size"] / max(1e-3, same.look["size"])
            more = [[r[0], middle(b, r)[0] - zx, middle(b, r)[1] - zy, r[3] * k, r[4], r[5]] for r in b.track if not same.start - 1e-6 <= r[0] < same.end - 1e-6]
            same.track = sorted([*same.track, *more], key=lambda r: r[0])
            same.start, same.end = min(same.start, b.start), max(same.end, b.end)
        elif part is None:
            out.append(b)
    return out


def framed(img: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """A window of a picture that may hang over its edge."""
    import cv2

    H, W = img.shape[:2]
    a, b, c, d = max(0, -y), max(0, y + h - H), max(0, -x), max(0, x + w - W)
    sub = img[max(0, min(H, y)) : max(0, min(H, y + h)), max(0, min(W, x)) : max(0, min(W, x + w))]
    if sub.size == 0:
        return np.zeros((h, w), img.dtype)
    return cv2.copyMakeBorder(sub, a, h - sub.shape[0] - a, c, w - sub.shape[1] - c, cv2.BORDER_REPLICATE) if a or b or c or d else sub


def strength(view: np.ndarray, tpl: np.ndarray, mask: np.ndarray) -> float:
    """How much of its full contrast the text has here: below 1 while it fades."""
    m = mask > 0
    x, y = tpl[m].astype(np.float32), view[m].astype(np.float32)
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / max(1e-3, float((x * x).sum())))


def place(b: Block, t: float, W: int, H: int, step: float) -> np.ndarray | None:
    """The hole of a block in the frame at ``t``, None when it is not there."""
    import cv2

    if not b.track or t < b.start - 1.5 * step or t > b.end + 0.5 * step:
        return None
    ts = np.array([q[0] for q in b.track])
    _, dx, dy, s = (float(np.interp(t, ts, [q[j] for q in b.track])) for j in range(4))
    c0, c1 = (b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2
    # the window is scaled about the middle of the text
    m = np.array([[s, 0, c0 + dx + s * (b.win[0] - c0)], [0, s, c1 + dy + s * (b.win[1] - c1)]], np.float32)
    out = cv2.warpAffine(b.hole.astype(np.uint8) * 255, m, (W, H), flags=cv2.INTER_LINEAR) > 90
    if len(b.track[0]) > 5 and min(b.track, key=lambda q: abs(q[0] - t))[5] == 0:  # single words on their way in or out swing past their place
        k = 2 * round(0.32 * (b.box[3] - b.box[1]) / max(1, len(b.lines))) + 1
        out = cv2.dilate(out.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    return out if out.any() else None


def ghost(b: Block, was: np.ndarray, img: np.ndarray, t: float, W: int, H: int) -> bool:
    """Whether the cleaned picture ``img`` still shows the outline of the letters, or a seam around what was put there. ``was`` has the text."""
    import cv2

    full = b.hole
    area = place(b, t, W, H, 1.0)
    rims = []
    for m in (b.ink, full):
        b.hole = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        rims.append(place(b, t, W, H, 1.0))
    b.hole = full
    if area is None:
        return False
    x0, y0, x1, y1 = tight(area) or (0, 0, 1, 1)
    cut = (slice(max(0, y0 - 30), y1 + 30), slice(max(0, x0 - 30), x1 + 30))

    def edges(v: np.ndarray) -> np.ndarray:
        g = lab(v[cut])
        return np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.5)).sum(2)

    now, before = edges(img), edges(was)
    near = cv2.dilate(area[cut].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    for rim in rims:
        if rim is None or rim.sum() < 200:
            continue
        on = rim[cut]
        off = near & ~area[cut] & ~(cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if off.any() and now[on].mean() > 1.5 * now[off].mean() + 1.0 and now[on].mean() > 0.06 * before[on].mean():
            return True
    return False


def difficulty(b: Block, imgs: list[np.ndarray], bare: float, restless: bool = False) -> tuple[str, str]:
    """(easy, fair, hard) and why: how much detail there is around the text, and whether the picture behind it is ever seen."""
    import cv2

    from ._vision_apple import apple

    H, W = imgs[0].shape[:2]
    for q in apple().call("vision", img=np.ascontiguousarray(cv2.cvtColor(imgs[0][..., :3], cv2.COLOR_BGR2BGRA)), do=["faces"])["faces"]:
        x0, y0, x1, y1 = (int(v) for v in (q["box"][0] * W, q["box"][1] * H, q["box"][2] * W, q["box"][3] * H))
        part = framed(b.hole.astype(np.uint8), x0 - b.win[0], y0 - b.win[1], max(1, x1 - x0), max(1, y1 - y0)) if x0 < b.win[2] and x1 > b.win[0] and y0 < b.win[3] and y1 > b.win[1] else np.zeros(1)
        if part.mean() > 0.04 and bare <= 0.6:
            return "hard", "it covers part of a face, and an invented face looks wrong"
    tall = (b.box[3] - b.box[1]) / max(1, len(b.lines))
    v = []
    for img in imgs:
        x0, y0, x1, y1 = b.win
        c = framed(cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY), x0, y0, x1 - x0, y1 - y0).astype(np.float32)
        c = cv2.GaussianBlur(c, (0, 0), max(0.8, tall * 0.02))
        g = np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1)) / 8 * tall / 10  # change per tenth of a line height
        far = cv2.dilate(b.hole.astype(np.uint8), np.ones((max(3, round(0.12 * tall)) | 1,) * 2, np.uint8)) > 0
        near = cv2.dilate(b.hole.astype(np.uint8), np.ones((max(5, round(1.0 * tall)) | 1,) * 2, np.uint8)) > 0
        ring = near & ~far
        v.append(float(np.percentile(g[ring], 75)) if ring.any() else 0.0)
    detail = float(np.mean(v))
    if detail < 7:
        return "easy", "plain background"
    if restless:
        return "hard", "what is behind it moves by itself, so no other frame shows what belongs there"
    if bare > 0.6:
        return "fair", "detailed background, but it is seen without the text at other times"
    return ("fair", "some detail behind it") if detail < 16 else ("hard", "detailed background that is never seen without the text: what is put there is a guess")
