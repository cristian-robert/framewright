"""Frame-accurate video decoding. Each reader keeps its position so sequential reads never seek."""

from __future__ import annotations

import threading
from bisect import bisect_right
from collections import OrderedDict
from typing import Any

import av
import numpy as np
from av.codec.hwaccel import HWAccel

from ..core.errors import UserError

av.logging.set_level(av.logging.FATAL)

HW_CODECS = {"h264", "hevc", "prores", "vp9", "av1"}


class VideoReader:
    """``frame(t)`` returns the frame on screen at source time ``t`` (seconds from the first frame)."""

    def __init__(self, path: str, cache: int = 12, hw: bool | None = None, threads: int = 0):
        self.path = path
        self.keep = cache
        probe = av.open(path)
        try:
            s = probe.streams.video[0]
            cc = s.codec_context
            big = (cc.width or 0) * (cc.height or 0) >= 2_400_000
            heavy = cc.name in ("hevc", "prores", "av1")
            alpha = "a" in (cc.pix_fmt or "").replace("gray", "").replace("p10le", "") and (cc.pix_fmt or "").startswith(("yuva", "rgba", "bgra", "gbrap", "argb", "pal"))
        finally:
            probe.close()
        use_hw = (cc.name in HW_CODECS and (big or heavy) and not alpha) if hw is None else hw
        self.container: Any = None
        if use_hw:
            try:
                self.container = av.open(path, hwaccel=HWAccel(device_type="videotoolbox", allow_software_fallback=True))
            except Exception:
                self.container = None
        if self.container is None:
            # libvpx carries alpha that the native vp8/vp9 decoders drop
            self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.cc = self.stream.codec_context
        if not use_hw:
            self.cc.thread_type = "AUTO"
            if threads:
                self.cc.thread_count = threads
        self.tb = float(self.stream.time_base)
        self.start_pts = self.stream.start_time or 0
        if part := next((v for k, v in self.container.metadata.items() if k.lower() == "fw_from"), None):  # a working copy of a part, see small.py
            self.start_pts = -round(float(part) / self.tb)
        rate = self.stream.average_rate or self.stream.guessed_rate or 30
        self.fps = float(rate)
        self.eps = 0.25 / self.fps
        self.frames: OrderedDict[int, Any] = OrderedDict()  # pts -> frame
        self.pts: list[int] = []  # sorted keys
        self.iter: Any = None
        self.pos: float = -1.0  # time of the last decoded frame
        self.eof = False
        self.last: Any = None
        self.lock = threading.Lock()

    def close(self) -> None:
        self.frames.clear()
        self.pts.clear()
        self.iter = None
        self.container.close()

    def _time(self, f: Any) -> float:
        return ((f.pts if f.pts is not None else 0) - self.start_pts) * self.tb

    def _seek(self, t: float) -> None:
        target = int(max(0.0, t) / self.tb) + self.start_pts
        try:
            self.container.seek(target, stream=self.stream, backward=True, any_frame=False)
        except av.FFmpegError:
            self.container.seek(0)
        self.iter = self.container.decode(self.stream)
        self.pos = -1.0
        self.eof = False

    def _store(self, f: Any) -> None:
        p = f.pts if f.pts is not None else 0
        if p not in self.frames:
            self.frames[p] = f
            i = bisect_right(self.pts, p)
            self.pts.insert(i, p)
        while len(self.frames) > self.keep:
            old, _ = self.frames.popitem(last=False)
            self.pts.remove(old)

    def _lookup(self, t: float) -> Any | None:
        """The cached frame covering t, only when its successor is known (or it is the last one)."""
        key = (t + self.eps) / self.tb + self.start_pts
        i = bisect_right(self.pts, key) - 1
        if i < 0:
            return None
        f = self.frames[self.pts[i]]
        nxt = self.pts[i + 1] if i + 1 < len(self.pts) else None
        gap = key - self.pts[i]
        frame_len = 1.0 / self.fps / self.tb
        if nxt is not None and (nxt - self.pts[i]) <= frame_len * 1.6:
            return f
        if gap < frame_len:
            return f
        if self.eof and nxt is None:
            return f
        if nxt is not None and gap < (nxt - self.pts[i]) and self._contiguous(self.pts[i], nxt):
            return f
        return None

    def _contiguous(self, a: int, b: int) -> bool:
        return (a, b) in self._pairs if hasattr(self, "_pairs") else False

    def frame(self, t: float) -> Any:
        with self.lock:
            t = max(0.0, t)
            hit = self._lookup(t)
            if hit is not None:
                return hit
            if not hasattr(self, "_pairs"):
                self._pairs: set[tuple[int, int]] = set()
            ahead = t - self.pos
            if self.iter is None or ahead < -self.eps or ahead > 2.0:
                self._seek(t)
            prev = None
            first = True
            while True:
                try:
                    f = next(self.iter)
                except (StopIteration, av.EOFError):
                    self.eof = True
                    f = None
                except av.FFmpegError:
                    continue
                if f is None:
                    if prev is None and not self.pts:
                        if t > 0:
                            self._seek(0 if t < 1 else t - 1)
                            t2 = t
                            t = max(0.0, t - 1)
                            if t2 == t:
                                break
                            continue
                        break
                    return prev or self.frames[self.pts[-1]]
                ft = self._time(f)
                self._store(f)
                if prev is not None and prev.pts is not None and f.pts is not None:
                    self._pairs.add((prev.pts, f.pts))
                    if len(self._pairs) > 4000:
                        self._pairs.clear()
                self.pos = ft
                if ft > t + self.eps:
                    return prev if prev is not None else (f if first else prev)
                if ft + 1.0 / self.fps > t + self.eps and ft <= t + self.eps:
                    return f
                prev = f
                first = False
        raise UserError(f"No decodable video frame in {self.path}")


class ReaderPool:
    """Readers per (asset, user) with a cap, so many cuts from one file do not each hold a decoder."""

    def __init__(self, limit: int = 10):
        self.limit = limit
        self.readers: OrderedDict[tuple[str, str], VideoReader] = OrderedDict()

    def get(self, path: str, user: str, cache: int = 12) -> VideoReader:
        key = (path, user)
        r = self.readers.pop(key, None)
        if r is None:
            # A reader another clip has finished with is worth reusing: usually the next cut from the same take.
            r = VideoReader(path, cache=cache)
        r.keep = max(r.keep, cache)
        self.readers[key] = r
        while len(self.readers) > self.limit:
            _, old = self.readers.popitem(last=False)
            old.close()
        return r

    def close(self) -> None:
        for r in self.readers.values():
            r.close()
        self.readers.clear()


# --------------------------------------------------------------------------- planes

_MATRIX = {1: "709", 5: "601", 6: "601", 9: "2020", 10: "2020"}


class Planes:
    """Raw planes ready for upload, plus what the shader needs to turn them into RGB."""

    __slots__ = ("alpha", "bits", "full", "matrix", "msb", "planes", "rotation", "size", "trc", "prim", "kind")

    def __init__(self, f: Any):
        name = f.format.name
        w, h = f.width, f.height
        self.size = (w, h)
        self.rotation = int(getattr(f, "rotation", 0) or 0) % 360
        self.trc = int(f.color_trc) if getattr(f, "color_trc", None) is not None else 2
        self.prim = int(f.color_primaries) if getattr(f, "color_primaries", None) is not None else 2
        cs = int(f.colorspace) if f.colorspace is not None else 2
        self.matrix = _MATRIX.get(cs, "709" if h >= 720 or w >= 1280 else "601")
        self.full = int(f.color_range or 0) == 2 or name.startswith("yuvj")
        self.alpha = False
        self.msb = False
        self.bits = 8
        if name in ("nv12", "p010le"):
            ten = name == "p010le"
            self.bits, self.msb = (10, True) if ten else (8, False)
            self.kind = "nv"
            self.planes = [_plane(f, 0, w, h, 1, ten), _plane(f, 1, (w + 1) // 2, (h + 1) // 2, 2, ten)]
            return
        if name.startswith(("yuv", "yuvj")) and "p" in name and "be" not in name:
            comps = f.format.components
            self.bits = comps[0].bits
            two = self.bits > 8
            self.kind = "yuv"
            self.alpha = name.startswith("yuva")
            n = 4 if self.alpha else 3
            self.planes = []
            for i in range(n):
                pw, ph = (w, h) if i in (0, 3) else (f.format.chroma_width(w), f.format.chroma_height(h))
                self.planes.append(_plane(f, i, pw, ph, 1, two))
            return
        self.kind = "rgb"
        self.full = True
        deep = any(c.bits > 8 for c in f.format.components)
        self.alpha = any(c.is_alpha for c in f.format.components) or name == "pal8"
        fmt = "rgba64le" if deep else "rgba"
        g = f.reformat(format=fmt)
        self.bits = 16 if deep else 8
        self.planes = [_plane(g, 0, w, h, 4, deep)]


def _plane(f: Any, i: int, w: int, h: int, comps: int, two: bool) -> np.ndarray:
    p = f.planes[i]
    dt = np.uint16 if two else np.uint8
    a = np.frombuffer(p, dt)
    stride = p.line_size // (2 if two else 1)
    a = a[: stride * h].reshape(h, stride)[:, : w * comps]
    return a.reshape(h, w, comps) if comps > 1 else a
