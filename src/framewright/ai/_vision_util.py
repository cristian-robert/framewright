"""Shared picture helpers: optical flow, cuts, edge-aware filtering, smoothing, shot lists."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.model import Asset
from .registry import Job


def gray(img: np.ndarray) -> np.ndarray:
    import cv2

    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def shrink(img: np.ndarray, side: int) -> np.ndarray:
    import cv2

    k = side / max(img.shape[:2])
    if k >= 1:
        return img
    return cv2.resize(img, (max(2, round(img.shape[1] * k)), max(2, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)


def resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    if a.shape[1] == w and a.shape[0] == h:
        return a
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if a.shape[1] > w else cv2.INTER_LINEAR)


class Flow:
    """Dense optical flow between small gray pictures; ``flow(a, b)`` says where each pixel of ``a`` is in ``b``."""

    def __init__(self, fine: bool = False):
        import cv2

        self.dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM if fine else cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setUseSpatialPropagation(True)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.dis.calc(a, b, None)  # type: ignore[call-overload]


_grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    g = _grids.get((w, h))
    if g is None:
        if len(_grids) > 4:
            _grids.clear()
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        g = _grids[w, h] = (x, y)
    return g


def warp(img: np.ndarray, flow: np.ndarray, border: int | None = None) -> np.ndarray:
    """Sample ``img`` at x + flow(x). The flow may be smaller than the picture."""
    import cv2

    h, w = img.shape[:2]
    fh, fw = flow.shape[:2]
    if (fw, fh) != (w, h):
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * np.array([w / fw, h / fh], np.float32)
    x, y = grid(w, h)
    return cv2.remap(img, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE if border is None else border)


CUTS_V = 2  # version of the scene_detect sidecar; older ones miss cuts near the ends


def scan_cuts(asset: Asset, a: float = 0.0, b: float | None = None, threshold: float = 0.28, min_length: float = 0.4, step: Callable[[float], None] | None = None) -> list[float]:
    """Times of the first frame of every new shot.

    The score is ffmpeg's scene score: a jump in the picture that is not part of steady motion. A jump that returns to the old
    picture within ``min_length`` is a flash or glitch, not a cut.
    """
    import cv2

    from ._vision_io import Source

    src = Source(asset)
    size = src.fit(320)
    ts: list[float] = []
    score: list[float] = []
    before: np.ndarray | None = None
    small: np.ndarray | None = None
    last = 0.0
    open_: list[dict[str, Any]] = []  # jumps whose aftermath is still being watched
    seen: dict[int, dict[str, Any]] = {}
    for f in src.frames(a, b, "gray", size):
        th = cv2.resize(f.img, (40, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
        d = 0.0 if before is None else float(cv2.absdiff(f.img, before).mean()) * 100 / 256
        s = min(d, abs(d - last))
        for c in open_:
            if c["back"] is None and float(np.abs(th - c["old"]).mean()) < 0.4 * c["jump"]:
                c["back"] = f.t
        open_ = [c for c in open_ if f.t - c["t"] < min_length]
        if s > threshold * 35 and small is not None:
            c = {"t": f.t, "old": small, "jump": float(np.abs(th - small).mean()), "back": None}
            open_.append(c)
            seen[len(ts)] = c
        ts.append(f.t)
        score.append(s)
        before, small, last = f.img, th, d
        if step and len(ts) % 50 == 0:
            step(f.t)
    v = np.array(score)
    out: list[float] = []
    quiet = -1.0  # until when a flash lasts; the jump back is no cut either
    for i, c in seen.items():
        if c["t"] <= quiet:
            continue
        if c["back"] is not None:
            quiet = c["back"]
            continue
        near = np.concatenate([v[max(0, i - 6) : i], v[i + 1 : i + 7]])
        if v[i] <= (float(np.median(near)) if len(near) else 0.0) * 2.2 + 2:
            continue
        if not out or c["t"] - out[-1] >= min_length - 1e-6:
            out.append(c["t"])
    return out


_scans: OrderedDict[tuple[Any, ...], list[float]] = OrderedDict()


def cuts_of(job: Job, asset: Asset, a: float = 0.0, b: float | None = None) -> list[float]:
    """The cuts that every tool works with: from the asset's scene_detect result, else found now in the part that is needed."""
    got = job.analysis.get("scene_detect")
    if isinstance(got, dict) and got.get("v") == CUTS_V:
        return [float(c) for c in got["cuts"]]
    whole = (asset.path, asset.mtime, None, None)
    key = whole if a <= 0 and b is None else (asset.path, asset.mtime, a, b)
    for k in (whole, key):
        if k in _scans:
            return _scans[k]
    # half a second more on each side lets jumps near the ends be judged against their surroundings
    r = _scans[key] = scan_cuts(asset, max(0.0, a - 0.5), None if b is None or b + 0.5 >= asset.duration else b + 0.5, step=lambda t: job.progress(0.0, "looking for cuts"))
    while len(_scans) > 24:
        _scans.popitem(last=False)
    return r


class Cuts:
    """Tells, frame by frame and in either direction, when a known cut has been crossed."""

    def __init__(self, times: list[float]):
        self.times = sorted(times)
        self.at: int | None = None

    def push(self, t: float) -> bool:
        now = bisect_right(self.times, t + 2e-3)
        crossed = self.at is not None and now != self.at
        self.at = now
        return crossed


def guided(alpha: np.ndarray, guide: np.ndarray, r: int, eps: float, sub: int = 1) -> np.ndarray:
    """Colour guided filter: pulls the edges of ``alpha`` onto the edges of ``guide`` (float BGR 0..1).

    ``sub`` computes the local model on a smaller picture, which is much faster and looks the same.
    """
    import cv2

    full = guide
    if sub > 1:
        w, h = max(2, guide.shape[1] // sub), max(2, guide.shape[0] // sub)
        guide, alpha = cv2.resize(guide, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        r = max(1, round(r / sub))
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mi = box(guide)
    mp = box(alpha)
    cov = box(guide * alpha[..., None]) - mi * mp[..., None]
    b, g, r_ = guide[..., 0], guide[..., 1], guide[..., 2]
    bb = box(b * b) - mi[..., 0] ** 2 + eps
    bg = box(b * g) - mi[..., 0] * mi[..., 1]
    br = box(b * r_) - mi[..., 0] * mi[..., 2]
    gg = box(g * g) - mi[..., 1] ** 2 + eps
    gr = box(g * r_) - mi[..., 1] * mi[..., 2]
    rr = box(r_ * r_) - mi[..., 2] ** 2 + eps
    ibb, ibg, ibr = gg * rr - gr * gr, br * gr - bg * rr, bg * gr - br * gg
    igg, igr, irr = bb * rr - br * br, br * bg - bb * gr, bb * gg - bg * bg
    det = np.maximum(bb * ibb + bg * ibg + br * ibr, 1e-12)
    c0, c1, c2 = cov[..., 0], cov[..., 1], cov[..., 2]
    a = np.stack([ibb * c0 + ibg * c1 + ibr * c2, ibg * c0 + igg * c1 + igr * c2, ibr * c0 + igr * c1 + irr * c2], -1) / det[..., None]
    m = np.dstack([box(a), box(mp - (a * mi).sum(-1))])
    if sub > 1:
        m = cv2.resize(m, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_LINEAR)
    return m[..., 0] * full[..., 0] + m[..., 1] * full[..., 1] + m[..., 2] * full[..., 2] + m[..., 3]


def foreground(img: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Colours of the subject without the old background bleeding through soft edges (blur-fusion estimate, float 0..1)."""
    import cv2

    a = alpha[..., None]
    side = max(img.shape[:2])
    f = img
    bg = img
    for r in (max(9, round(side * 0.045)) | 1, 7):
        k = (r, r)
        ba = cv2.blur(alpha, k)[..., None]
        fb = cv2.blur(f * a, k) / (ba + 1e-5)
        bb = cv2.blur(bg * (1 - a), k) / (1 - ba + 1e-5)
        f = np.clip(fb + a * (img - a * fb - (1 - a) * bb), 0, 1)
        bg = np.clip(bb, 0, 1)
    return f


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase smoothing along the first axis with honest ends."""
    from scipy.ndimage import gaussian_filter1d

    if sigma <= 0 or len(x) < 3:
        return x
    w = gaussian_filter1d(np.ones(len(x)), sigma, axis=0, mode="constant")
    y = gaussian_filter1d(np.asarray(x, float), sigma, axis=0, mode="constant")
    return y / (w if y.ndim == 1 else w[:, None])


def shots_of(job: Job, asset: Asset) -> list[tuple[float, float]]:
    """Every shot as (start, end)."""
    edges = [0.0, *cuts_of(job, asset), asset.duration]
    half = 0.5 / (asset.fps or 30)
    return [(p, q) for p, q in zip(edges, edges[1:]) if q - p > half] or [(0.0, asset.duration)]


def r3(v: Any) -> Any:
    """Round floats for JSON, recursively."""
    if isinstance(v, dict):
        return {k: r3(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [r3(x) for x in v]
    if isinstance(v, np.ndarray):
        return r3(v.tolist())
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def iou(a: Any, b: Any) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def clamp_box(b: Any) -> list[float]:
    return [float(np.clip(v, 0, 1)) for v in b]
