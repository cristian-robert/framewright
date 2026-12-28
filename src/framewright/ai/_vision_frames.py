"""Whole-picture video processing in the file's own YUV planes: VTFrameProcessor sessions and flow-based stand-ins."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from typing import Any, Self

import numpy as np

from ..core.errors import UserError
from ._vision_apple import HelperError, apple, session_id
from ._vision_io import Fr, Sink, Source
from ._vision_util import Cuts, Flow, shrink, smoothstep, warp

Planes = tuple[np.ndarray, np.ndarray]


def luma8(p: Planes) -> np.ndarray:
    return p[0] if p[0].dtype == np.uint8 else (p[0] >> 8).astype(np.uint8)


def black(src: Source, w: int, h: int) -> Planes:
    lo = 0 if src.full else 16
    if src.deep:
        return np.full((h, w), lo << 8, np.uint16), np.full((h // 2, w // 2, 2), 128 << 8, np.uint16)
    return np.full((h, w), lo, np.uint8), np.full((h // 2, w // 2, 2), 128, np.uint8)


def to_bgr(p: Planes, src: Source) -> np.ndarray:
    """8-bit BGR of planes, in the source's own matrix and range."""
    import av

    y = p[0]
    h, w = y.shape
    f = av.VideoFrame(w, h, "p010le" if y.dtype == np.uint16 else "nv12")
    _put(f, p, src)
    a = f.reformat(format="bgr24")
    q = a.planes[0]
    return np.array(np.frombuffer(q, np.uint8).reshape(h, q.line_size)[:, : w * 3].reshape(h, w, 3))


def to_planes(bgr: np.ndarray, src: Source) -> Planes:
    """The reverse of ``to_bgr``. Float input (0..255) keeps its precision for 10-bit sources."""
    import av

    h, w = bgr.shape[:2]
    if bgr.dtype != np.uint8:
        f = av.VideoFrame.from_ndarray((np.clip(bgr[..., ::-1], 0, 255) * 257 + 0.5).astype(np.uint16), format="rgb48le")
    else:
        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")
    m = matrix(src)
    g = f.reformat(format="p010le" if src.deep else "nv12", dst_colorspace=m, dst_color_range=2 if src.full else 1)
    from ..media.decode import _plane

    return np.array(_plane(g, 0, w, h, 1, src.deep)), np.array(_plane(g, 1, (w + 1) // 2, (h + 1) // 2, 2, src.deep))


def matrix(src: Source) -> int:
    """Colour matrix number for swscale; untagged files follow the same size rule as the renderer."""
    c = int(src.color.get("colorspace") or 2)
    if c in (1, 5, 6, 9, 10):
        return {1: 1, 5: 5, 6: 5, 9: 9, 10: 9}[c]
    return 1 if src.sh >= 720 or src.sw >= 1280 else 5


def _put(f: Any, p: Planes, src: Source) -> None:
    from ._vision_io import _fill

    _fill(f.planes[0], p[0])
    _fill(f.planes[1], p[1])
    f.color_range = 2 if src.full else 1
    f.colorspace = matrix(src)


class VT:
    """One VTFrameProcessor session. ``push`` returns finished frames, which may lag behind the input."""

    def __init__(self, kind: str, src: Source, **kw: Any):
        self.id = session_id("v")
        w, h = src.size
        self.w, self.h = w // 2 * 2, h // 2 * 2
        self.info = apple().call("vt.open", id=self.id, kind=kind, w=self.w, h=self.h, deep=src.deep, full=src.full, **kw)

    def push(self, p: Planes, t: float, cut: bool = False, **kw: Any) -> list[Planes]:
        r = apple().call("vt.push", id=self.id, t=t, y=p[0][: self.h, : self.w], uv=p[1][: self.h // 2, : self.w // 2], cut=cut, **kw)
        return [(q["y"], q["uv"]) for q in r["frames"]]

    def flush(self) -> list[Planes]:
        return [(q["y"], q["uv"]) for q in apple().call("vt.flush", id=self.id)["frames"]]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        try:
            apple().call("vt.close", id=self.id)
        except (HelperError, UserError):
            pass


def write_picture(path: str, src: Source, items: Iterator[tuple[int, int, Any]], a: float, b: float | None, size: tuple[int, int] | None = None, rate: Fraction | None = None, tb: Fraction | None = None, grid: list[int] | None = None, quality: int = 88) -> int:
    """Processed video with the source's sound. Outside [a, b) the picture is black, so times stay those of the source."""
    n = 0
    times = grid if grid is not None else (src.times() if a > 0 or b is not None else [])
    with Sink(path, src, size=size, kind="picture", rate=rate, tb=tb, audio=True, quality=quality) as out:
        dark = black(src, out.w, out.h) if times else None
        first, last = True, -1
        for pts, dur, p in items:
            if first and dark is not None:
                for t in times:
                    if t < pts:
                        out.write(dark, t)
            first = False
            out.write(p, pts, dur)
            last = pts
            n += 1
        if dark is not None:
            for t in times:
                if t > last:
                    out.write(dark, t)
    return n


def with_cuts(frames: Iterator[Fr], cut_times: list[float]) -> Iterator[tuple[Fr, bool]]:
    c = Cuts(cut_times)
    for f in frames:
        yield f, c.push(f.t)


class Between:
    """In-between frames by bidirectional optical flow, for sizes VTFrameProcessor does not take."""

    def __init__(self) -> None:
        self.flow = Flow(fine=True)
        self.key: Any = None
        self.f01 = self.f10 = np.zeros((2, 2, 2), np.float32)

    def __call__(self, a: Planes, b: Planes, x: float) -> Planes:
        ga, gb = shrink(luma8(a), 960), shrink(luma8(b), 960)
        if self.key is None or self.key[0] is not a or self.key[1] is not b:
            self.f01, self.f10 = self.flow(ga, gb), self.flow(gb, ga)
            self.key = (a, b)
        ea = _miss(self.f01, self.f10)
        eb = _miss(self.f10, self.f01)
        out = []
        for i in (0, 1):
            pa, pb = a[i].astype(np.float32), b[i].astype(np.float32)
            wa, wb = warp(pa, -x * self.f01), warp(pb, -(1 - x) * self.f10)
            from ._vision_util import resize

            ca = resize(warp(ea, -x * self.f01), pa.shape[1], pa.shape[0]) + 1e-3
            cb = resize(warp(eb, -(1 - x) * self.f10), pa.shape[1], pa.shape[0]) + 1e-3
            k = (ca * (1 - x)) / (ca * (1 - x) + cb * x)
            k = k if pa.ndim == 2 else k[..., None]
            out.append(np.clip(wa * k + wb * (1 - k) + 0.5, 0, 65535 if a[i].dtype == np.uint16 else 255).astype(a[i].dtype))
        return out[0], out[1]


def _miss(f: np.ndarray, back: np.ndarray) -> np.ndarray:
    """1 where flow there and back agree, 0 where something is hidden in the other frame."""
    r = f + warp(back, f)
    return (1 - smoothstep(np.hypot(r[..., 0], r[..., 1]), 0.6, 2.5)).astype(np.float32)
