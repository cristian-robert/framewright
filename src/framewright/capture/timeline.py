"""Pictures that arrive when the screen changes, put on an even grid: a video with a true constant frame rate."""

from __future__ import annotations

import bisect
import cmath
import itertools
import math
import queue
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..core.errors import UserError
from ..core.paths import ffmpeg


@dataclass
class Frames:
    """Pictures as they come, kept in one file, with the moment each was on screen."""

    path: Path
    items: list[tuple[float, int, int]] = field(default_factory=list)  # time, offset, length

    def __post_init__(self) -> None:
        if (left := shutil.disk_usage(self.path.parent).free) < 3 << 30:
            raise UserError(f"Only {left / 1e9:.1f} GB are free on the disk", "A web recording writes up to 60 MB a second until it is done; free at least 3 GB")
        self._at = 0
        self._one = threading.Lock()  # two cameras overlap for a moment when a new tab opens
        self._todo: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._error: OSError | None = None
        self._writer = threading.Thread(target=self._run, daemon=True)
        self._writer.start()

    def _run(self) -> None:
        try:
            with self.path.open("wb") as f:
                while (b := self._todo.get()) is not None:
                    f.write(b)
        except OSError as e:
            self._error = e

    def add(self, t: float, data: bytes) -> None:
        if self._error:  # nothing more can be kept, and waiting pictures would fill the memory instead
            return
        with self._one:
            self.items.append((t, self._at, len(data)))
            self._at += len(data)
            self._todo.put(data)

    def check(self) -> None:
        if self._error:
            raise UserError(f"The recording could not be written: {self._error}", "Free some disk space and record again")

    def close(self) -> None:
        self._todo.put(None)
        self._writer.join()
        self.check()
        self.items.sort()  # encoders run side by side, so pictures may arrive out of order


@dataclass
class Clock:
    """Which stretches of real time are in the film, and where."""

    fps: float = 60.0
    parts: list[list[float]] = field(default_factory=list)  # [start, end] in real time

    def roll(self, t: float) -> None:
        if not self.parts or self.parts[-1][1] != math.inf:
            self.parts.append([t, math.inf])

    def cut(self, t: float) -> None:
        if self.parts and self.parts[-1][1] == math.inf:
            a = self.parts[-1][0]
            n = round((t - a) * self.fps)
            if n < 1:
                self.parts.pop()
            else:
                self.parts[-1][1] = a + n / self.fps

    def leave_out(self, a: float, b: float) -> None:
        """Take a stretch of the running part out of the film again."""
        if self.rolling:
            self.cut(max(a, self.parts[-1][0]))
            self.roll(b)

    @property
    def rolling(self) -> bool:
        return bool(self.parts) and self.parts[-1][1] == math.inf

    @property
    def length(self) -> float:
        return sum(b - a for a, b in self.parts if b != math.inf)

    def film(self, t: float) -> float | None:
        """Film time of a real moment; None while the camera was off."""
        at = 0.0
        for a, b in self.parts:
            if a <= t <= b + 1 / self.fps:  # a part ends on a whole frame, which may be a little before the moment it was stopped
                return at + min(t, b) - a
            at += b - a
        return None

    def filmed_until(self, t: float) -> float:
        """How much was filmed before a real moment."""
        return sum(max(0.0, min(t, b) - a) for a, b in self.parts)


def grid(times: list[float], clock: Clock) -> list[int]:
    """For every frame of the film, the index of the picture that was on screen. times must be sorted."""
    out: list[int] = []
    f = clock.fps
    for a, b in clock.parts:
        lo, hi = bisect.bisect_left(times, a), bisect.bisect_right(times, b)
        # pictures come at the same rate with a phase of their own: centre the grid on it, or rounding doubles one and drops the next
        turn = sum(cmath.exp(2j * math.pi * ((t - a) * f % 1)) for t in times[lo:hi])
        phase = cmath.phase(turn) / (2 * math.pi) if abs(turn) > 1e-9 else 0.0
        for k in range(round((b - a) * f)):
            i = bisect.bisect_right(times, a + (k + phase + 0.5) / f) - 1
            out.append(max(0, i))
    return out


def distinct(picks: list[int], fps: float, *spans: tuple[float, float]) -> float:
    """Different pictures per second in some stretches of the film: those in which something is known to move."""
    parts = [picks[round(a * fps) : round(b * fps)] for a, b in spans]
    n = sum(map(len, parts))
    return sum(len(set(p)) for p in parts) / (n / fps) if n else 0.0


JPEG = ["-f", "image2pipe", "-c:v", "mjpeg"]


def tighten(times: list[float], clock: Clock, keep: float, busy: list[float]) -> float:
    """Shorten stretches in which nothing on screen changes to keep seconds; the moments in busy keep half a second around them. Returns
    the seconds left out."""
    out: list[list[float]] = []
    gone = 0.0
    for a, b in clock.parts:
        marks = sorted({a, b, *(t for t in times if a < t < b), *(q for t in busy for q in (t - 0.5, t, t + 0.5) if a < q < b)})
        at = a
        for x, y in itertools.pairwise(marks):
            if y - x > keep + 0.2:
                n = round((y - x - keep) * clock.fps)
                cut_from = x + keep / 2
                m = round((cut_from - at) * clock.fps)
                out.append([at, at + m / clock.fps])
                at = at + m / clock.fps + n / clock.fps
                gone += n / clock.fps
        out.append([at, at + round((b - at) * clock.fps) / clock.fps])
    clock.parts = [p for p in out if p[1] > p[0]]
    return gone


def stored(frames: Frames, picks: list[int]) -> Iterator[bytes]:
    """The picture for every frame of the film."""
    with frames.path.open("rb") as f:
        last, data = -1, b""
        for i in picks:
            if i != last:
                _, at, size = frames.items[i]
                f.seek(at)
                last, data = i, f.read(size)
            yield data


def encode(pictures: Iterable[bytes], count: int, fps: float, size: tuple[int, int], out: Path, source: list[str] = JPEG, crf: int = 14, tell: Callable[[float], None] | None = None) -> None:
    """Write pictures as H.264, cropped to size from the top left. source: how ffmpeg should read them."""
    w, h = size
    tmp = out.with_suffix(".part.mp4")
    convert = "scale=in_color_matrix=bt601:in_range=pc:out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int," if source is JPEG else ""
    p = subprocess.Popen(
        [ffmpeg(), "-y", "-v", "error", *source, "-framerate", f"{fps:g}", "-i", "-",
         "-vf", f"crop={w}:{h}:0:0,{convert}format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", str(round(fps)), "-bf", "2", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart", str(tmp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    assert p.stdin and p.stderr
    try:
        for n, data in enumerate(pictures):
            p.stdin.write(data)
            if tell and n % 60 == 0:
                tell(n / max(1, count))
        p.stdin.close()
        msg = p.stderr.read().decode(errors="replace")
        if p.wait() != 0:
            raise UserError(f"Encoding the recording failed: {msg[-300:]}")
        tmp.replace(out)
    except BrokenPipeError:
        raise UserError(f"Encoding the recording failed: {p.stderr.read().decode(errors='replace')[-300:]}") from None
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        tmp.unlink(missing_ok=True)


def video_times(path: Path) -> list[float]:
    """When each picture of a video begins."""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base or 1)
        return sorted(float(q.pts) * tb for q in c.demux(s) if q.pts is not None)


def replay(path: Path, picks: list[int]) -> Iterator[bytes]:
    """The pictures of a video with uneven times, repeated or dropped as picks says. picks must not go backwards."""
    import av

    with av.open(str(path)) as c:
        c.streams.video[0].codec_context.thread_type = "AUTO"
        it = enumerate(c.decode(video=0))
        at, data = -1, b""
        for i in picks:
            if at < i:
                for at, f in it:
                    if at >= i:
                        data = f.to_ndarray(format="yuv420p").tobytes()
                        break
            yield data
