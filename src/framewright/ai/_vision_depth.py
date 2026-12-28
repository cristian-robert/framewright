"""Relative depth: one still, or a video whose depth does not flicker."""

from __future__ import annotations

import zlib
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import _vision_models as M
from ._vision_apple import coreml
from ._vision_util import Cuts, Flow, gray, guided, resize, smoothstep, warp

DW, DH = 518, 392


class Depth:
    def __init__(self, progress: M.Progress = None):
        self.net = coreml(M.package("depth-anything-v2-small", progress), "ane")

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Inverse depth (near = large) of a BGRA picture, at model size."""
        import cv2

        x = img if img.shape[:2] == (DH, DW) else cv2.resize(img, (DW, DH), interpolation=cv2.INTER_AREA if img.shape[1] > DW else cv2.INTER_LINEAR)
        return self.net.run(image=x)["depth"].astype(np.float32)


def fit(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Scale and shift that turn ``a`` into ``b`` (weighted, two rounds without outliers)."""
    a, b, w = a.ravel()[::3], b.ravel()[::3], w.ravel()[::3]
    s, o = 1.0, 0.0
    for _ in range(3):
        k = w.sum() + 1e-9
        ma, mb = (w * a).sum() / k, (w * b).sum() / k
        va = (w * (a - ma) ** 2).sum() / k
        if va < 1e-9:
            return 1.0, 0.0
        s = float((w * (a - ma) * (b - mb)).sum() / k / va)
        o = float(mb - s * ma)
        r = np.abs(s * a + o - b)
        w = w * (r < 2.5 * np.median(r) + 1e-6)
    return s, o


class Steady:
    """Aligns each depth map to the one before it, then blends along the motion."""

    def __init__(self, strength: float):
        self.k = strength
        self.flow = Flow()
        self.prev: tuple[np.ndarray, np.ndarray] | None = None
        self.scale = 1.0

    def push(self, g: np.ndarray, d: np.ndarray, cut: bool) -> np.ndarray:
        if self.prev is None or cut or self.k <= 0:
            out = d
        else:
            f = self.flow(g, self.prev[0])
            old = warp(self.prev[1], f)
            err = np.abs(warp(self.prev[0], f).astype(np.float32) - g.astype(np.float32))
            trust = 1 - smoothstep(err, 8, 28)
            s, o = fit(d, old, trust + 1e-3)
            if 0.6 < s < 1.7:
                # follow slow real changes of the scale, take out the frame-to-frame jumps
                keep = 0.97
                d = d * (s * keep + 1 - keep) + o * keep
            spread = float(np.percentile(old, 95) - np.percentile(old, 5)) + 1e-6
            same = 1 - smoothstep(np.abs(d - old) / spread, 0.08, 0.3)
            out = d + (old - d) * trust * same * 0.82 * self.k
        self.prev = (g, out)
        return out


def pack(d: np.ndarray) -> bytes:
    return zlib.compress(d.astype(np.float16).tobytes(), 1)


def unpack(b: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(b), np.float16).reshape(DH, DW).astype(np.float32)


def finish(d: np.ndarray, img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0..1 depth at picture size with its edges on the picture's edges."""
    h, w = img.shape[:2]
    d = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    d = resize(d, w, h)
    r = max(3, round(max(w, h) / 170))
    return np.clip(guided(d, img[..., :3].astype(np.float32) / 255, r, 1.5e-3, max(1, r // 3)), 0, 1)


def video(frames: Iterator[Any], strength: float, cut_times: list[float], progress: M.Progress = None) -> Iterator[tuple[Any, bytes, bool]]:
    """First pass: stable depth maps, compressed, with a flag at the start of each shot."""
    import cv2

    net, st, cuts = Depth(progress), Steady(strength), Cuts(cut_times)
    for f in frames:
        cut = cuts.push(f.t)
        d = net(f.img)
        g = gray(cv2.resize(f.img, (DW, DH), interpolation=cv2.INTER_AREA))
        yield f, pack(st.push(g, d, cut)), cut or f.i == 0
