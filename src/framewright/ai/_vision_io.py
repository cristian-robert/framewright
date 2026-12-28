"""Streaming frames in and out with the source's exact timing. Everything is in display orientation, and private places are covered, see media/shown.py."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Self

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset
from ..media.shown import need
from ..render.covers import paint, places

COPY_AUDIO = {"aac", "mp3", "mp3float", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be", "pcm_f32le", "pcm_s32le"}


@dataclass
class Fr:
    i: int  # index counted from the first frame that was asked for
    t: float  # seconds from the first frame of the file
    pts: int  # the same in the stream's time base
    dur: int
    img: Any  # H x W x C array, or (Y, UV) planes


class Source:
    def __init__(self, asset: Asset):
        import av

        self.asset = need(asset)
        self.covers = self.asset.covers
        self.path = asset.path
        c = av.open(asset.path)
        try:
            s = c.streams.video[0]
            cc = s.codec_context
            self.tb: Fraction = s.time_base or Fraction(1, 90000)
            self.start = s.start_time or 0
            rate: Any = s.average_rate or s.guessed_rate or 30
            self.rate = Fraction(rate)
            self.pix = cc.pix_fmt or "yuv420p"
            self.codec = cc.name
            self.color = {k: getattr(cc, k, None) for k in ("color_range", "colorspace", "color_primaries", "color_trc")}
            self.deep = any(x in self.pix for x in ("10", "12", "16"))
            self.sw, self.sh = cc.width, cc.height
            sar: Any = s.sample_aspect_ratio or 1
            self.sar = Fraction(sar)
        finally:
            c.close()
        self.rot = asset.rotation % 360
        self.w, self.h = asset.width, asset.height
        self.fps = float(self.rate)
        self.duration = asset.duration

    @property
    def size(self) -> tuple[int, int]:
        """Stored picture size turned upright (w, h), before any pixel aspect correction."""
        return (self.sh, self.sw) if self.rot in (90, 270) else (self.sw, self.sh)

    def _open(self) -> Any:
        import av
        from av.error import FFmpegError
        from av.codec.hwaccel import HWAccel

        heavy = self.codec in ("hevc", "prores", "av1", "vp9") or (self.codec == "h264" and self.sw * self.sh > 2_400_000)
        if heavy and "yuva" not in self.pix:
            try:
                return av.open(self.path, hwaccel=HWAccel(device_type="videotoolbox", allow_software_fallback=True))
            except (FFmpegError, RuntimeError, ValueError, NotImplementedError):
                pass  # software decoding below
        c = av.open(self.path)
        c.streams.video[0].codec_context.thread_type = "AUTO"
        return c

    def times(self) -> list[int]:
        """Presentation time of every frame in the file, read without decoding."""
        import av

        with av.open(self.path) as c:
            s = c.streams.video[0]
            out = {p.pts - self.start for p in c.demux(s) if p.pts is not None and p.size and not p.is_discard}
        return sorted(t for t in out if t >= 0)

    def _raw(self, start: float, end: float) -> Iterator[tuple[int, Any]]:
        """(pts from the first frame, av frame) for every frame in [start, end)."""
        from av.error import EOFError as AvEOF
        from av.error import FFmpegError

        c = self._open()
        try:
            s = c.streams.video[0]
            half = 0.25 / self.fps
            if start > 1:
                c.seek(int((start - 0.05) / self.tb) + self.start, stream=s, backward=True, any_frame=False)
            it = c.decode(s)
            last = -1
            while True:
                try:
                    f = next(it)
                except (StopIteration, AvEOF):
                    return
                except FFmpegError:
                    continue
                pts = (f.pts if f.pts is not None else last + 1) - self.start
                if pts < 0 or pts <= last:
                    continue
                last = pts
                t = float(pts * self.tb)
                if t < start - half:
                    continue
                if t >= end - half:
                    return
                yield pts, f
        finally:
            c.close()

    def frames(self, start: float = 0.0, end: float | None = None, fmt: str = "bgr24", size: tuple[int, int] | None = None, every: float = 0.0, ahead: int = 3) -> Iterator[Fr]:
        """Frames in order. ``fmt`` is a packed format, 'gray', or 'yuv' for (Y, UV) planes in the source's own colours.

        ``size`` is (w, h) upright; ``every`` keeps one frame per that many seconds.
        """
        stop = end if end is not None else float("inf")
        q: queue.Queue[Any] = queue.Queue(maxsize=max(1, ahead))
        quit_ = threading.Event()

        def put(x: Any) -> bool:
            while not quit_.is_set():
                try:
                    q.put(x, timeout=0.2)
                    return True
                except queue.Full:
                    continue
            return False

        def work() -> None:
            i = 0
            due = -1e9
            held: Any = None
            try:
                for pts, f in self._raw(start, stop):
                    if held is not None:
                        held.dur = pts - held.pts
                        if not put(held):
                            return
                        held = None
                    t = float(pts * self.tb)
                    if every and t < due - 0.5 / self.fps:
                        continue
                    due = max(due + every, t) if due > 0 else t + every
                    held = Fr(i, t, pts, 0, self._convert(f, fmt, size, t))
                    i += 1
                if held is not None:
                    held.dur = max(1, round(1 / self.rate / self.tb))
                    put(held)
                put(None)
            except BaseException as e:
                put(e)

        th = threading.Thread(target=work, daemon=True, name="fw-frames")
        th.start()
        n = 0
        try:
            while True:
                x = q.get()
                if x is None:
                    break
                if isinstance(x, BaseException):
                    raise x
                n += 1
                yield x
        finally:
            quit_.set()
            th.join(5)
        if n == 0:
            raise UserError(f"No video frames between {start:g} and {stop if end is not None else self.duration:g} s in {self.asset.name}", f"The file is {self.duration:.2f} s long.")

    def backwards(self, start: float, end: float, fmt: str, size: tuple[int, int] | None = None, chunk: int = 32) -> Iterator[Fr]:
        """Frames in [start, end) from last to first, holding one chunk at a time."""
        ts = [t for t in self.times() if start - 0.25 / self.fps <= float(t * self.tb) < end - 0.25 / self.fps]
        for i in range(len(ts), 0, -chunk):
            part = ts[max(0, i - chunk) : i]
            stop = float(ts[i] * self.tb) if i < len(ts) else end
            yield from reversed(list(self.frames(float(part[0] * self.tb), stop, fmt, size)))

    def _convert(self, f: Any, fmt: str, size: tuple[int, int] | None, t: float) -> Any:
        now = [(c, b) for c in self.covers for b in places(c, t)] if self.covers else []
        if now and fmt != "yuv":  # covered in full size and only then made smaller, so that nothing runs into the edges
            import cv2

            a = paint(self._convert_bare(f, "bgr24" if fmt == "gray" else fmt, self.size), self.covers, t, bgr=fmt in ("bgr24", "bgra", "gray"))
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if fmt == "gray" else a
            w, h = size or (self.w, self.h)
            return a if (a.shape[1], a.shape[0]) == (w, h) else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC)
        a = self._convert_bare(f, fmt, size)
        return self._covered(a, [b for _, b in now], t) if now else a

    def _covered(self, p: tuple[np.ndarray, np.ndarray], boxes: list[Any], t: float) -> tuple[np.ndarray, np.ndarray]:
        """Covers in the file's own colours; everything beside them keeps its exact values."""
        from ._vision_frames import to_bgr, to_planes

        h, w = p[0].shape
        a = paint(to_bgr(p, self), self.covers, t, bgr=True)
        q = to_planes(a.astype(np.float32) if self.deep else a, self)
        for x0, y0, x1, y1 in boxes:
            u0, v0, u1, v1 = max(0, int(x0 * w) // 2 * 2), max(0, int(y0 * h) // 2 * 2), min(w, -(-int(np.ceil(x1 * w)) // 2) * 2), min(h, -(-int(np.ceil(y1 * h)) // 2) * 2)
            if u1 > u0 and v1 > v0:
                p[0][v0:v1, u0:u1] = q[0][v0:v1, u0:u1]
                p[1][v0 // 2 : (v1 + 1) // 2, u0 // 2 : (u1 + 1) // 2] = q[1][v0 // 2 : (v1 + 1) // 2, u0 // 2 : (u1 + 1) // 2]
        return p

    def _convert_bare(self, f: Any, fmt: str, size: tuple[int, int] | None) -> Any:
        rot = self.rot
        if fmt == "yuv":
            return self.planes(f)
        w, h = size or (self.w, self.h)
        if rot in (90, 270):
            w, h = h, w
        kw: dict[str, Any] = {}
        if (w, h) != (f.width, f.height):
            kw = {"width": w, "height": h, "interpolation": "AREA" if w < f.width else "BICUBIC"}
        a = _packed(f.reformat(format=fmt, **kw))
        return np.ascontiguousarray(np.rot90(a, {90: 1, 180: 2, 270: 3}[rot])) if rot else a

    def planes(self, f: Any) -> tuple[np.ndarray, np.ndarray]:
        from ..media.decode import _plane

        two = self.deep
        want = "p010le" if two else "nv12"
        if f.format.name != want:
            f = f.reformat(format=want)
        w, h = f.width, f.height
        y = np.array(_plane(f, 0, w, h, 1, two))
        uv = np.array(_plane(f, 1, (w + 1) // 2, (h + 1) // 2, 2, two))
        if self.rot:
            k = {90: 1, 180: 2, 270: 3}[self.rot]
            y, uv = np.ascontiguousarray(np.rot90(y, k)), np.ascontiguousarray(np.rot90(uv, k))
        return y, uv

    @property
    def full(self) -> bool:
        return int(self.color.get("color_range") or 0) == 2 or self.pix.startswith("yuvj")

    def one(self, t: float, fmt: str = "bgr24", size: tuple[int, int] | None = None) -> np.ndarray:
        """The frame on screen at ``t``."""
        t = min(max(0.0, t), max(0.0, self.duration - 0.5 / self.fps))
        best: Any = None
        at = 0.0
        for pts, f in self._raw(max(0.0, t - 1.01 / self.fps - 0.05), float("inf")):
            if best is not None and float(pts * self.tb) > t + 0.25 / self.fps:
                break
            best, at = f, float(pts * self.tb)
        if best is None:
            raise UserError(f"No frame at {t:g} s in {self.asset.name}")
        return self._convert(best, fmt, size, at)

    def fit(self, side: int, even: bool = True) -> tuple[int, int]:
        """Size with the longer side at most ``side``."""
        k = min(1.0, side / max(self.w, self.h))
        w, h = max(2, round(self.w * k)), max(2, round(self.h * k))
        return (w // 2 * 2, h // 2 * 2) if even else (w, h)


def _packed(f: Any) -> np.ndarray:
    n = {"bgr24": 3, "rgb24": 3, "bgra": 4, "rgba": 4, "gray": 1}[f.format.name]
    p = f.planes[0]
    a = np.frombuffer(p, np.uint8).reshape(f.height, p.line_size)[:, : f.width * n]
    return np.array(a.reshape(f.height, f.width, n) if n > 1 else a)


class Sink:
    """Writes one processed video. ``matte`` files are full-range gray, near lossless; ``picture`` files are HEVC with the source's colour tags and sound."""

    def __init__(self, path: str, src: Source, size: tuple[int, int] | None = None, kind: str = "picture", rate: Fraction | None = None, tb: Fraction | None = None, audio: bool = False, start: float = 0.0, end: float | None = None, quality: int = 88):
        import av

        self.src, self.kind, self.path = src, kind, path
        w, h = size or (src.size if kind == "picture" else (src.w, src.h))
        self.w, self.h = w // 2 * 2, h // 2 * 2
        self.tb = tb or src.tb
        self.rate = rate or src.rate
        self.shift = round(start / self.tb)
        self.first: int | None = None
        self.n = 0
        self.last = -1
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.out: Any = av.open(path, "w", options={"video_track_timescale": str(self.tb.denominator), "movflags": "+faststart+write_colr"})
        self.deep = src.deep and kind == "picture"
        if kind == "matte":
            v = self.out.add_stream("libx264", rate=self.rate)
            v.codec_context.pix_fmt = "yuv420p"
            v.codec_context.options = {"crf": "5", "preset": "veryfast", "g": "24", "bf": "0", "aq-mode": "0", "x264-params": "psy=0:mbtree=0"}
        else:
            v = self._picture(quality)
        cc = v.codec_context
        cc.width, cc.height = self.w, self.h
        cc.time_base = self.tb
        if kind == "matte":
            cc.color_range, cc.colorspace, cc.color_primaries, cc.color_trc = 2, 1, 1, 1
        else:
            for k, x in src.color.items():
                if x is not None and int(x) != (0 if k == "color_range" else 2):
                    setattr(cc, k, x)
            if size and int(src.color.get("colorspace") or 2) == 2:
                # players guess the matrix of untagged video from its size, which has just changed
                from ._vision_frames import matrix

                cc.colorspace = matrix(src)
            if src.sar != 1 and size is None:
                cc.sample_aspect_ratio = src.sar if src.rot not in (90, 270) else 1 / src.sar
        self.v = v
        self.audio = self._audio(start, end) if audio and src.asset.has_audio else None
        self.pending: Any = None

    def _picture(self, quality: int) -> Any:
        from av.error import FFmpegError

        if min(self.w, self.h) >= 128:
            try:
                v = self.out.add_stream("hevc_videotoolbox", rate=self.rate)
                v.codec_context.pix_fmt = "p010le" if self.deep else "nv12"
                v.codec_context.options = {"allow_sw": "1", "profile": "main10" if self.deep else "main"}
                v.codec_context.flags |= 2  # AV_CODEC_FLAG_QSCALE
                v.codec_context.global_quality = quality  # 1 to 100; 100 is lossless
                v.codec_context.gop_size = max(6, round(self.src.fps / 2))
                v.codec_context.max_b_frames = 0
                v.codec_context.codec_tag = "hvc1"
                return v
            except (FFmpegError, ValueError):
                pass
        v = self.out.add_stream("libx264", rate=self.rate)
        v.codec_context.pix_fmt = "yuv420p10le" if self.deep else "yuv420p"
        v.codec_context.options = {"crf": "12", "preset": "fast", "g": "24", "bf": "0"}
        return v

    # ------------------------------------------------------------------ sound

    def _audio(self, start: float, end: float | None) -> Iterator[tuple[float, Any]] | None:
        import av

        c = av.open(self.src.path)
        a = c.streams.audio[0]
        copy = a.codec_context.name in COPY_AUDIO
        o = self.out.add_stream_from_template(a) if copy else self.out.add_stream("aac", rate=min(48000, a.codec_context.sample_rate))
        zero = float(self.src.start * self.src.tb) + start
        stop = (end - start) if end is not None else float("inf")
        early = -0.2 if start == 0 else -0.001  # the decoder needs the warm-up packets that sit before time 0

        def copied() -> Iterator[tuple[float, Any]]:
            with c:
                off = round(zero / a.time_base)
                for p in c.demux(a):
                    if p.dts is None or p.pts is None:
                        continue
                    t = float((p.pts - off) * a.time_base)
                    if t < early or t >= stop:
                        continue
                    p.pts -= off
                    p.dts -= off
                    p.stream = o
                    yield t, p

        def coded() -> Iterator[tuple[float, Any]]:
            with c:
                for f in c.decode(a):
                    if f.pts is None:
                        continue
                    t = float(f.pts * f.time_base) - zero
                    if t < -0.001 or t >= stop:
                        continue
                    f.pts = round(t / f.time_base)
                    for p in o.encode(f):
                        yield t, p
                for p in o.encode(None):
                    yield float("inf"), p

        return copied() if copy else coded()

    def _sound(self, upto: float) -> None:
        if self.audio is None:
            return
        while True:
            x = self.pending or next(self.audio, None)
            self.pending = None
            if x is None:
                self.audio = None
                return
            if x[0] > upto:
                self.pending = x
                return
            self.out.mux(x[1])

    # ------------------------------------------------------------------ frames

    def write(self, img: Any, pts: int, dur: int = 0) -> None:
        """``img``: gray or BGR array, or (Y, UV) planes; ``pts`` in ``tb`` from the start of the source."""
        import av

        pts -= self.shift
        pts = max(pts, 0)
        if pts <= self.last:
            raise ValueError(f"frame times must increase ({pts} after {self.last})")
        self.last = pts
        if isinstance(img, tuple):
            y, uv = img
            two = y.dtype == np.uint16
            f = av.VideoFrame(self.w, self.h, "p010le" if two else "nv12")
            _fill(f.planes[0], y[: self.h, : self.w])
            _fill(f.planes[1], uv[: self.h // 2, : self.w // 2])
            f.color_range = 2 if self.src.full else 1
        elif img.ndim == 2:
            f = av.VideoFrame(self.w, self.h, "yuv420p")
            if img.shape != (self.h, self.w):
                import cv2

                img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA if img.shape[0] > self.h else cv2.INTER_LINEAR)
            _fill(f.planes[0], img)
            for p in f.planes[1:]:
                _fill(p, np.full((self.h // 2, self.w // 2), 128, np.uint8))
            f.color_range = 2
        else:
            f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[: self.h, : self.w]), format="bgr24")
        if f.format.name != self.v.codec_context.pix_fmt:
            how: dict[str, Any] = {}
            if f.format.is_rgb:  # with the matrix and range the file says it has; left to itself this is always BT.601, limited
                from ._vision_frames import matrix

                how = {"dst_colorspace": matrix(self.src), "dst_color_range": 2 if self.src.full else 1}
            f = f.reformat(format=self.v.codec_context.pix_fmt, **how)
        f.pts = pts
        f.time_base = self.tb
        if dur:
            f.duration = dur
        for p in self.v.encode(f):
            self._mux(p, dur)
        self.n += 1

    def _mux(self, p: Any, dur: int = 0) -> None:
        if dur and not p.duration:
            p.duration = dur
        if p.pts is not None:
            self._sound(float(p.pts * p.time_base))
        self.out.mux(p)

    def close(self) -> None:
        for p in self.v.encode(None):
            self._mux(p)
        self._sound(float("inf"))
        self.out.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, et: Any, ev: Any, tb: Any) -> None:
        if et is None:
            self.close()
        else:
            try:
                self.out.close()
            except Exception:
                pass
            Path(self.path).unlink(missing_ok=True)


def _fill(p: Any, a: np.ndarray) -> None:
    b = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)
    raw = np.ascontiguousarray(a).view(np.uint8).reshape(a.shape[0], -1)
    b[:, : raw.shape[1]] = raw


def span(asset: Asset, p: dict[str, Any]) -> tuple[float, float | None]:
    """The start/end parameters as a checked range."""
    a = float(p.get("start") or 0.0)
    b = p.get("end")
    b = None if b is None or float(b) >= asset.duration - 0.25 / (asset.fps or 30) else float(b)
    if a < 0 or a >= asset.duration or (b is not None and b <= a):
        raise UserError(f"start={a:g} end={b} is not a range inside {asset.name}", f"It is {asset.duration:.2f} s long.")
    return a, b


def frame_total(src: Source, a: float, b: float | None) -> int:
    return max(1, round(((b if b is not None else src.duration) - a) * src.fps))
