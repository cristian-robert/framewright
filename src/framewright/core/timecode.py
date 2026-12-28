"""Time parsing. Everything is stored in seconds, snapped to the sequence's frame grid."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .errors import UserError

if TYPE_CHECKING:
    from .model import Asset


def parse_time(v: object, fps: float = 30.0, duration: float | None = None) -> float:
    """Accept 1.5, "1.5s", "1500ms", "45f", "00:01:02:12", "1:02.5", "50%", "end", "end-0.5"."""
    if isinstance(v, bool) or v is None:
        raise UserError(f"Not a time: {v!r}")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    m = re.fullmatch(r"end\s*(?:([+-])\s*(.+))?", s)
    if m:
        if duration is None:
            raise UserError(f"{v!r} needs a known duration here")
        off = parse_time(m.group(2), fps) if m.group(2) else 0.0
        return duration - off if m.group(1) == "-" else duration + off
    if re.fullmatch(r"[+-]\s*[\d.,]+\s*%", s):
        raise UserError(f"{v!r} is not a time here", 'A share of the length is "50%"; op set takes a relative duration: {"op": "set", "clip": "c_1", "duration": "+20%"}')
    if s.endswith("%"):
        if duration is None:
            raise UserError(f"{v!r} needs a known duration here")
        return float(s[:-1]) / 100 * duration
    for suffix, k in (("ms", 0.001), ("frames", 1 / fps), ("f", 1 / fps), ("s", 1.0)):
        if s.endswith(suffix):
            try:
                return float(s[: -len(suffix)]) * k
            except ValueError:
                break
    if ":" in s or ";" in s:
        parts = re.split(r"[:;]", s.replace(",", "."))
        try:
            if len(parts) == 4:
                h, mi, sec, fr = (float(p) for p in parts)
                return h * 3600 + mi * 60 + sec + fr / fps
            total = 0.0
            for p in parts:
                total = total * 60 + float(p)
            return total
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        raise UserError(f"Not a time: {v!r}", 'Use seconds (1.5), "45f", "00:01:02:12", "1:02.5", "50%" or "end-0.5".') from None


def snap(t: float, fps: float) -> float:
    return round(round(t * fps) / fps, 6)


def to_frame(t: float, fps: float) -> int:
    return int(round(t * fps))


def fmt(t: float) -> str:
    """Compact human time: 3.2 -> 0:03.20"""
    sign = "-" if t < 0 else ""
    t = abs(t)
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    return f"{sign}{h}:{m:02d}:{s:05.2f}" if h else f"{sign}{m}:{s:05.2f}"


def srt_time(t: float, sep: str = ",") -> str:
    ms = max(0, round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def smpte(t: float, fps: float) -> str:
    base = round(fps)
    f = to_frame(t, fps)
    h, f = divmod(f, 3600 * base)
    m, f = divmod(f, 60 * base)
    s, f = divmod(f, base)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def footage_rate(a: Asset) -> float:
    """Frames a second at which this footage is meant to play."""
    return float(a.interpret.get("fps") or a.fps or 0.0)


def even(src: float, seq: float) -> bool:
    """Whether every frame of the footage stays on screen equally long. Below 0.4 %, the odd frame comes once in ten seconds."""
    k = max(src, seq) / min(src, seq)
    return abs(k / round(k) - 1) < 0.004


def timeline_rate(src: float) -> float:
    """The timeline rate for footage at ``src``: 30 where that plays evenly, else the film or PAL rate that does, else 30."""
    if src <= 0 or even(src, 30.0):
        return 30.0
    fit = [r for r in (24000 / 1001, 24.0, 25.0) if even(src, r)]
    return min(fit, key=lambda r: abs(max(src, r) / min(src, r) / round(max(src, r) / min(src, r)) - 1), default=30.0)
