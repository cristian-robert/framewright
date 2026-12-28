"""Pictures for the agent: labelled contact sheets, guides, scopes, waveforms, timeline maps."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

import cv2
import numpy as np
import skia

from ..core.errors import UserError
from ..core.model import Sequence
from ..core.timecode import fmt
from ..render.fonts import BUNDLED


@lru_cache(8)
def _font(size: float) -> skia.Font:
    f = BUNDLED / "Inter[opsz,wght].ttf"
    tf = skia.Typeface.MakeFromFile(str(f)) if f.exists() else skia.Typeface("Helvetica Neue")
    return skia.Font(tf, size)


def canvas(a: np.ndarray) -> Any:
    return skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(a.shape[1], a.shape[0], skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), a, a.shape[1] * 4)


def text(cv: Any, s: str, x: float, y: float, size: float = 15, color: int = 0xFFFFFFFF, bg: int | None = 0xB8000000) -> float:
    f = _font(size)
    w = f.measureText(s)
    if bg:
        cv.drawRoundRect(skia.Rect.MakeXYWH(x, y, w + size * 0.8, size * 1.45), 4, 4, skia.Paint(Color=bg, AntiAlias=True))
    cv.drawString(s, x + (size * 0.4 if bg else 0), y + size * 1.08, f, skia.Paint(Color=color, AntiAlias=True))
    return w


def fit(a: np.ndarray, w: int, h: int) -> np.ndarray:
    k = min(w / a.shape[1], h / a.shape[0])
    if abs(k - 1) < 1e-3:
        return a
    return cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def over_checker(a: np.ndarray) -> np.ndarray:
    if a[..., 3].min() == 255:
        return a
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    c = (((xx // 16 + yy // 16) % 2) * 40 + 70).astype(np.float32)[..., None]
    al = a[..., 3:].astype(np.float32) / 255
    out = a.copy()
    out[..., :3] = (a[..., :3] * al + c * (1 - al)).astype(np.uint8)
    out[..., 3] = 255
    return out


def sheet(frames: list[np.ndarray], labels: list[str], max_w: int = 1560, max_h: int = 1560, cols: int | None = None) -> np.ndarray:
    """Grid that keeps every frame as large as the limits allow."""
    n = len(frames)
    fh, fw = frames[0].shape[:2]
    best = (0.0, 1)
    for c in range(1, n + 1):
        r = math.ceil(n / c)
        k = min((max_w - 4 * (c - 1)) / (c * fw), (max_h - 4 * (r - 1)) / (r * fh), 1.0)
        if k > best[0] + 1e-6:
            best = (k, c)
    k, c = best
    if cols:
        c = min(cols, n)
        k = min((max_w - 4 * (c - 1)) / (c * fw), (max_h - 4 * (math.ceil(n / c) - 1)) / (math.ceil(n / c) * fh), 1.0)
    cw, ch = max(1, round(fw * k)), max(1, round(fh * k))
    r = math.ceil(n / c)
    size = max(11, min(18, cw / 18))
    top = round(size * 1.75) if any(labels) else 0  # labels stand above their picture and hide nothing of it
    out = np.zeros((r * (ch + top) + 4 * (r - 1), c * cw + 4 * (c - 1), 4), np.uint8)
    out[..., 3] = 255
    for i, f in enumerate(frames):
        y, x = (i // c) * (ch + top + 4) + top, (i % c) * (cw + 4)
        out[y : y + ch, x : x + cw] = cv2.resize(over_checker(f), (cw, ch), interpolation=cv2.INTER_AREA)
    out = np.ascontiguousarray(out)
    s = canvas(out)
    for i, lb in enumerate(labels):
        text(s.getCanvas(), lb, (i % c) * (cw + 4) + 2, (i // c) * (ch + top + 4) + 1, size)
    return out


def shelf(items: list[tuple[str, np.ndarray]], width: int = 1560) -> np.ndarray:
    """Pictures of different shapes side by side, each as large as the others in area, in as many rows as that takes."""
    side = 420.0 if len(items) > 6 else 520.0
    rows: list[list[tuple[str, np.ndarray]]] = [[]]
    x = 0
    for lb, f in items:
        h, w = f.shape[:2]
        k = min(1.0, side / math.sqrt(w * h))
        g = cv2.resize(over_checker(f), (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        if rows[-1] and x + g.shape[1] > width:
            rows.append([])
            x = 0
        rows[-1].append((lb, g))
        x += g.shape[1] + 8
    top = 26
    out = np.zeros((sum(max(g.shape[0] for _, g in r) + top + 6 for r in rows), max(sum(g.shape[1] + 8 for _, g in r) - 8 for r in rows), 4), np.uint8)
    out[..., 3] = 255
    spots, y = [], 0
    for r in rows:
        x = 0
        for lb, g in r:
            out[y + top : y + top + g.shape[0], x : x + g.shape[1]] = g
            spots.append((lb, x + 2, y + 3))
            x += g.shape[1] + 8
        y += max(g.shape[0] for _, g in r) + top + 6
    out = np.ascontiguousarray(out)
    s = canvas(out)
    for lb, a, b in spots:
        text(s.getCanvas(), lb, a, b, 15)
    return out


class Area(NamedTuple):
    """What an app leaves free of a 1080x1920 picture: margins in px, and from ``below`` down a wider right one, for the column of buttons."""

    top: float
    bottom: float
    left: float
    right: float
    column: float
    below: float

    def over(self, left: float, top: float, right: float, bottom: float) -> tuple[float, str]:
        """How far a box reaches out of it, and where to."""
        far = 1080 - (self.column if bottom > self.below else self.right)
        out = ((self.left - left, "the left edge area"), (self.top - top, "the top bar area"), (right - far, "the app's buttons on the right"), (bottom - (1920 - self.bottom), "the app's caption area at the bottom"))
        return max(out)


# A normal post and an ad are two things: under an ad stand a longer text and a button. tiktok_ad: measured in TikTok's own template (In-Feed, standard,
# 28 December 2026). shorts_ad: Google's overlay. reels_ad: the 14/35/6 % in circulation, no page of Meta gives pixels. Posts: no platform publishes
# them; these were measured in the apps on tall phones (merginit.com, 9 November 2026). organic and ads fit all three.
SAFE = {
    "tiktok": Area(240, 470, 70, 70, 200, 830), "reels": Area(240, 380, 80, 80, 200, 890), "shorts": Area(230, 290, 70, 70, 220, 1000), "organic": Area(240, 470, 80, 80, 220, 830),
    "tiktok_ad": Area(240, 660, 120, 120, 300, 840), "reels_ad": Area(269, 672, 65, 65, 65, 0), "shorts_ad": Area(288, 672, 48, 192, 192, 0), "ads": Area(290, 680, 120, 192, 300, 840),
}  # fmt: skip


GUIDES = ("thirds", "center", "grid", "title_safe", "reel_cover", *SAFE)


def tile(w: float, h: float) -> tuple[float, float, float, float]:
    """What the Instagram profile grid shows of a picture: the middle, cut to 3:4. A 1080 x 1920 cover loses 240 px at the top and at the bottom."""
    if w / h < 3 / 4:
        cut = (h - w * 4 / 3) / 2
        return 0.0, cut, w, h - cut
    cut = (w - h * 3 / 4) / 2
    return cut, 0.0, w - cut, h


def on_grid(a: np.ndarray) -> np.ndarray:
    """The tile as a phone shows it in the profile, three to a row, to judge whether the words can still be read there."""
    x0, y0, x1, y1 = (round(v) for v in tile(a.shape[1], a.shape[0]))
    return fit(np.ascontiguousarray(a[y0:y1, x0:x1]), 390, 520)


def guides(a: np.ndarray, kinds: list[str]) -> np.ndarray:
    if bad := [k for k in kinds if k not in GUIDES]:
        raise UserError(f"Unknown guide {bad[0]!r}", f"Guides: {', '.join(GUIDES)}")
    a = np.ascontiguousarray(a)
    s = canvas(a)
    cv = s.getCanvas()
    h, w = a.shape[:2]

    def line(x0: float, y0: float, x1: float, y1: float, c: int = 0xA0FFFFFF) -> None:
        cv.drawLine(x0, y0, x1, y1, skia.Paint(Color=0x60000000, StrokeWidth=3, AntiAlias=True))
        cv.drawLine(x0, y0, x1, y1, skia.Paint(Color=c, StrokeWidth=1.2, AntiAlias=True))

    for k in kinds:
        if k == "thirds":
            for i in (1, 2):
                line(w * i / 3, 0, w * i / 3, h)
                line(0, h * i / 3, w, h * i / 3)
        elif k == "center":
            line(w / 2, 0, w / 2, h)
            line(0, h / 2, w, h / 2)
        elif k == "grid":
            for i in range(1, 10):
                line(w * i / 10, 0, w * i / 10, h, 0x70FFFFFF)
                line(0, h * i / 10, w, h * i / 10, 0x70FFFFFF)
                text(cv, f"{i * 10}%", w * i / 10 + 2, 2, 10, bg=None)
                text(cv, f"{i * 10}%", 2, h * i / 10 + 1, 10, bg=None)
        elif k == "title_safe":
            for m, c in ((0.05, 0xA0FFFFFF), (0.1, 0xA0FFD60A)):
                cv.drawRect(skia.Rect.MakeLTRB(w * m, h * m, w * (1 - m), h * (1 - m)), skia.Paint(Color=c, Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True))
        elif k == "reel_cover":
            r = skia.Rect.MakeLTRB(*tile(w, h))
            cv.save()
            cv.clipRect(r, skia.ClipOp.kDifference)
            cv.drawRect(skia.Rect.MakeWH(w, h), skia.Paint(Color=0x8C000000))
            cv.restore()
            cv.drawRect(r, skia.Paint(Color=0xFFFFD60A, Style=skia.Paint.kStroke_Style, StrokeWidth=2, AntiAlias=True))
            text(cv, "3:4 tile in the Instagram profile grid", r.left() + 4, r.top() + 4, 12)
        elif k in SAFE:
            q = SAFE[k]
            r = skia.Rect.MakeLTRB(w * q.left / 1080, h * q.top / 1920, w * (1 - q.right / 1080), h * (1 - q.bottom / 1920))
            step, y = w * (1 - q.column / 1080), max(r.top(), h * q.below / 1920)
            free = skia.Path()
            free.addPoly([skia.Point(*v) for v in ((r.left(), r.top()), (r.right(), r.top()), (r.right(), y), (step, y), (step, r.bottom()), (r.left(), r.bottom()))], True)
            cv.save()
            cv.clipPath(free, skia.ClipOp.kDifference)
            cv.drawRect(skia.Rect.MakeWH(w, h), skia.Paint(Color=0x55FF2D55))
            cv.restore()
            cv.drawPath(free, skia.Paint(Color=0xFFFF2D55, Style=skia.Paint.kStroke_Style, StrokeWidth=2, AntiAlias=True))
            text(cv, f"{k} safe area", r.left() + 4, r.top() + 4, 12)
    return a


def scopes(a: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Waveform, RGB parade, vectorscope and histogram of a frame, plus the numbers a colourist reads off them."""
    small = cv2.resize(a[..., :3], (480, max(2, round(480 * a.shape[0] / a.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    y = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    H, W = 256, 480
    out = np.zeros((H * 2 + 6, W * 2 + 6, 4), np.uint8)
    out[..., 3] = 255
    out[..., :3] = 14

    def wave(ch: np.ndarray, w: int) -> np.ndarray:
        img = np.zeros((H, w), np.float32)
        xs = np.repeat(np.linspace(0, w - 1, ch.shape[1]).astype(int)[None], ch.shape[0], 0)
        ys = ((1 - np.clip(ch, 0, 1)) * (H - 1)).astype(int)
        np.add.at(img, (ys.ravel(), xs.ravel()), 1)
        return np.clip(np.log1p(img) / math.log(12), 0, 1)

    out[:H, :W, :3] = np.maximum(out[:H, :W, :3], (wave(y, W)[..., None] * np.array([170, 255, 190])).astype(np.uint8))
    pw = W // 3
    for i, col in enumerate(((255, 90, 90), (110, 255, 110), (110, 150, 255))):
        x = W + 6 + i * pw
        out[:H, x : x + pw - 2, :3] = np.maximum(14, (wave(small[..., i], pw - 2)[..., None] * np.array(col)).astype(np.uint8))
    cb, cr = (small[..., 2] - y) / 1.8556, (small[..., 0] - y) / 1.5748
    v = np.zeros((H, H), np.float32)
    np.add.at(v, (np.clip((0.5 - cr) * H, 0, H - 1).astype(int).ravel(), np.clip((cb + 0.5) * H, 0, H - 1).astype(int).ravel()), 1)
    v = np.clip(np.log1p(v) / math.log(20), 0, 1)
    ox = (W - H) // 2
    out[H + 6 :, ox : ox + H, :3] = np.maximum(14, (v[..., None] * 255).astype(np.uint8))
    for i, col in enumerate(((255, 80, 80), (80, 255, 80), (90, 130, 255))):
        hh = np.histogram(small[..., i], 120, (0, 1))[0].astype(np.float32)
        hh = hh / max(1, np.sort(hh)[-4])
        for b in range(120):
            t = int(min(1, hh[b]) * (H - 20))
            x = W + 6 + b * 4
            out[2 * H + 6 - t : 2 * H + 6, x : x + 3, i] = np.maximum(out[2 * H + 6 - t : 2 * H + 6, x : x + 3, i], max(col))
    out = np.ascontiguousarray(out)
    cvs = canvas(out).getCanvas()
    p = skia.Paint(Color=0x50FFFFFF, StrokeWidth=1)
    for q in (0, 0.25, 0.5, 0.75, 1):
        cvs.drawLine(0, (1 - q) * (H - 1), 2 * W + 6, (1 - q) * (H - 1), p)
        text(cvs, f"{int(q * 100)}", 2, (1 - q) * (H - 16), 10, bg=None)
    cx, cy = ox + H / 2, H + 6 + H / 2
    cvs.drawCircle(cx, cy, H * 0.45, skia.Paint(Color=0x50FFFFFF, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    ang = math.radians(123)  # skin tone line
    cvs.drawLine(cx, cy, cx + math.cos(ang) * H * 0.45, cy - math.sin(ang) * H * 0.45, skia.Paint(Color=0xA0FFB37A, StrokeWidth=1.5, AntiAlias=True))
    for nm, r, g, b in (("R", 1, 0, 0), ("Y", 1, 1, 0), ("G", 0, 1, 0), ("C", 0, 1, 1), ("B", 0, 0, 1), ("M", 1, 0, 1)):
        yy = 0.2126 * r + 0.7152 * g + 0.0722 * b
        text(cvs, nm, cx + (b - yy) / 1.8556 * H * 0.75 - 4, cy - (r - yy) / 1.5748 * H * 0.75 - 8, 11, bg=None)
    for s, x, yy in (("waveform", 4, 4), ("RGB parade", W + 10, 4), ("vectorscope", 4, H + 10), ("histogram", W + 10, H + 10)):
        text(cvs, s, x + (24 if yy == 4 and x == 4 else 0), yy, 11)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    pct = np.percentile(y, [1, 50, 99])
    means = small.reshape(-1, 3).mean(0)
    stats = {
        "black_point": round(float(pct[0]) * 100, 1), "median": round(float(pct[1]) * 100, 1), "white_point": round(float(pct[2]) * 100, 1),
        "mean_rgb": [round(float(m) * 100, 1) for m in means], "saturation": round(float(np.hypot(lab[..., 1], lab[..., 2]).mean()), 1),
        "clipped_white_pct": round(float((small.max(2) > 0.995).mean() * 100), 2), "crushed_black_pct": round(float((small.max(2) < 0.01).mean() * 100), 2),
        "cast": "warm" if lab[..., 2].mean() > 4 else "cool" if lab[..., 2].mean() < -4 else "neutral", "green_magenta": round(float(lab[..., 1].mean()), 1),
    }  # fmt: skip
    return out, stats


COL = {"video": 0xFF3B82F6, "image": 0xFF06B6D4, "audio": 0xFF22C55E, "text": 0xFFF59E0B, "captions": 0xFFEAB308, "shape": 0xFFEC4899, "adjustment": 0xFF8B5CF6, "sequence": 0xFF14B8A6, "html": 0xFFF97316}


def timeline_map(seq: Sequence, w: int = 1500, names: dict[str, str] | None = None) -> np.ndarray:
    """The whole timeline as a picture."""
    rows = list(reversed([t for t in seq.tracks if t.type == "video"])) + [t for t in seq.tracks if t.type == "audio"]
    rh, left, top = 34, 110, 26
    h = top + rh * max(1, len(rows)) + 8
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3], a[..., 3] = 22, 255
    s = canvas(a)
    cv = s.getCanvas()
    dur = max(0.1, seq.end())
    px = (w - left - 10) / dur
    step = next(q for q in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 1e9) if q * px > 70)
    t = 0.0
    while t <= dur:
        x = left + t * px
        cv.drawLine(x, top - 6, x, h, skia.Paint(Color=0x30FFFFFF))
        text(cv, fmt(t).removesuffix(".00"), x + 2, 4, 11, bg=None)
        t += step
    for i, tr in enumerate(rows):
        y = top + i * rh
        text(cv, f"{tr.id} {tr.name}"[:16], 4, y + 6, 12, bg=None, color=0xFFB0B0B0 if not (tr.hidden or tr.muted) else 0xFF606060)
        for c in tr.clips:
            r = skia.Rect.MakeXYWH(left + c.start * px, y + 2, max(2.0, c.duration * px - 1), rh - 5)
            cv.drawRoundRect(r, 4, 4, skia.Paint(Color=COL.get(c.kind, 0xFF64748B), AntiAlias=True, Alphaf=0.85 if c.enabled else 0.3))
            nm = c.name or (c.text.text if c.text else "") or (names or {}).get(c.asset or "", "") or c.kind
            cv.save()
            cv.clipRect(r)
            text(cv, f"{c.id} {nm}".replace("\n", " "), r.left() + 2, y + 6, 11, bg=None)
            cv.restore()
            if c.transition_in:
                d = c.transition_in.duration * px
                cv.drawRect(skia.Rect.MakeXYWH(r.left() - d * c.transition_in.align, y + 2, max(3.0, d), 5), skia.Paint(Color=0xFFFFFFFF))
    for m in seq.markers:
        cv.drawLine(left + m.t * px, top - 8, left + m.t * px, h, skia.Paint(Color=0xFFFF9F0A, StrokeWidth=1))
    return a


def waveform(master: np.ndarray, stems: dict[str, np.ndarray], sr: int, t0: float, words: list[tuple[float, float, str]], w: int = 1500, names: dict[str, str] | None = None) -> np.ndarray:
    """Mix and stems over time, with spectrogram and the spoken words."""
    rows = [("mix", master), *((names or {}).get(k, k) and ((names or {}).get(k, k), v) for k, v in stems.items())]
    rh, sh = 76, 120
    h = 24 + rh * len(rows) + sh + 26
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3], a[..., 3] = 18, 255
    n = len(master)
    dur = n / sr
    for i, (_, x) in enumerate(rows):
        m = np.abs(x).max(1) if len(x) else np.zeros(1)
        ed = np.linspace(0, len(m), w + 1).astype(int)
        pk = np.array([m[p:q].max() if q > p else 0 for p, q in zip(ed, ed[1:])])
        rms = np.array([np.sqrt((x[p:q] ** 2).mean()) if q > p else 0 for p, q in zip(ed, ed[1:])])
        mid = 24 + rh * i + rh // 2
        for c in range(w):
            p, r = int(min(1, pk[c]) * (rh / 2 - 3)), int(min(1, rms[c]) * (rh / 2 - 3))
            a[mid - p : mid + p + 1, c, :3] = (255, 80, 80) if pk[c] >= 0.98 else (50, 110, 190) if i else (60, 130, 90)
            a[mid - r : mid + r + 1, c, :3] = (120, 180, 255) if i else (130, 240, 170)
    mono = master.mean(1)
    nf = 1024
    hop = max(1, (n - nf) // w)
    if n > nf * 2:
        idx = (np.arange(w) * (n - nf) / max(1, w - 1)).astype(int)
        spec = np.stack([np.abs(np.fft.rfft(mono[j : j + nf] * np.hanning(nf))) for j in idx], 1)
        f = np.geomspace(60, 16000, sh)[::-1]
        rowsf = np.clip((f / (sr / 2) * (nf // 2)).astype(int), 0, nf // 2)
        img = np.clip((20 * np.log10(spec[rowsf] + 1e-4) + 40) / 80, 0, 1)
        y0 = 24 + rh * len(rows)
        a[y0 : y0 + sh, :, :3] = cv2.applyColorMap((img * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    del hop
    a = np.ascontiguousarray(a)
    cv = canvas(a).getCanvas()
    for i, (nm, _) in enumerate(rows):
        text(cv, nm, 4, 26 + rh * i, 11)
    step = next(q for q in (0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 300, 1e9) if q * w / dur > 70)
    t = math.ceil(t0 / step) * step
    while t < t0 + dur:
        x = (t - t0) / dur * w
        cv.drawLine(x, 18, x, h, skia.Paint(Color=0x40FFFFFF))
        text(cv, fmt(t), x + 2, 2, 11, bg=None)
        t += step
    last = -1e9
    for p, q, s in words:
        x = (p - t0) / dur * w
        if x > last + 3:
            last = x + text(cv, s, x, h - 22, 12, bg=None, color=0xFFFFE08A)
        cv.drawLine(x, h - 26, x + max(2, (q - p) / dur * w), h - 26, skia.Paint(Color=0xFFFFE08A, StrokeWidth=2))
    return a
