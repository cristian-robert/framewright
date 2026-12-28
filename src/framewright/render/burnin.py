"""Text that updates by itself: timecode, frame numbers, clip names and dates, read from the timeline at the moment of drawing."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, Sequence
from ..core.retime import source_time
from ..core.timecode import to_frame

FIELDS = {
    "timecode": "record timecode, counted along the sequence from 'start'", "frame": "frame number in the sequence", "elapsed": "m:ss since the start", "remaining": "m:ss to the end", "length": "m:ss of the whole sequence",
    "source_timecode": "timecode of the shown frame in its own file", "source_frame": "frame number in the file", "clip": "name of the shown clip", "file": "its file name",
    "date": "day it was filmed", "time": "time of day it was filmed, running", "sequence": "name of the sequence", "project": "name of the project",
}  # fmt: skip
OPTIONS = {"start", "drop", "track", "date_format", "time_format", "first_frame"}
_FIELD = re.compile(r"\{(\w+)\}")


def check(text: str, o: dict[str, Any]) -> None:
    bad = [k for k in o if k not in OPTIONS]
    if bad:
        raise UserError(f"text.live has no option {bad[0]!r}", f"Options: {', '.join(sorted(OPTIONS))}")
    odd = [k for k in _FIELD.findall(text) if k not in FIELDS]
    if odd:
        raise UserError(f"Unknown field {{{odd[0]}}} in a text that updates itself", f"Fields: {', '.join('{' + k + '}' for k in FIELDS)}")


def timecode(n: int, fps: float, drop: bool = False) -> str:
    """Frame count to HH:MM:SS:FF. Drop-frame leaves out numbers (never pictures) so that 29.97 keeps up with the clock."""
    base = round(fps)
    sign, n = ("-", -n) if n < 0 else ("", n)
    if drop:
        skip = round(base * 0.066666)
        ten = 600 * base - 9 * skip
        d, m = divmod(n, ten)
        n += 9 * skip * d + (skip * ((m - skip) // (60 * base - skip)) if m >= skip else 0)
    n %= 86400 * base
    s, f = divmod(n, base)
    return f"{sign}{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}{';' if drop else ':'}{f:0{len(str(base - 1))}d}"


def _shown(doc: Project, seq: Sequence, me: Clip, t: float, track: str | None) -> tuple[Clip, Asset | None] | None:
    """The topmost picture under the text at this moment."""
    for tr in reversed(seq.tracks):
        if tr.type != "video" or tr.hidden or (track and track not in (tr.id, tr.name)):
            continue
        for c in tr.clips:
            if c.enabled and c.id != me.id and c.kind in ("video", "image", "sequence", "html") and to_frame(c.start, seq.fps) <= to_frame(t, seq.fps) < to_frame(c.end, seq.fps):
                return c, doc.assets.get(c.asset or "")
    return None


def _filmed(a: Asset | None) -> datetime | None:
    if a is None:
        return None
    made = str(a.info.get("created") or "")
    try:
        return datetime.fromisoformat(made.replace("Z", "+00:00")).astimezone()
    except ValueError:
        p = Path(a.path)
        return datetime.fromtimestamp(a.mtime or p.stat().st_mtime) if a.mtime or p.exists() else None


def _clock(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def words(doc: Project, seq: Sequence, c: Clip, T: float) -> str:
    """The text of a clip at sequence time T with its fields filled in."""
    from ..interchange.dispatch import _tags, first_frame, parse_tc

    assert c.text and c.text.live is not None
    o, text = c.text.live, c.text.text
    check(text, o)
    want = set(_FIELD.findall(text))
    n = to_frame(T, seq.fps)
    drop = bool(o.get("drop", False))
    out: dict[str, str] = {}
    if want & {"timecode", "frame"}:
        start = parse_tc(str(o["start"]), round(seq.fps), drop) if o.get("start") else 0
        out |= {"timecode": timecode(start + n, seq.fps, drop), "frame": str(int(o.get("first_frame", 0)) + n)}
    out |= {"elapsed": _clock(T), "remaining": _clock(seq.end() - T + 0.999), "length": _clock(seq.end()), "sequence": seq.name, "project": doc.name}
    if want & {"source_timecode", "source_frame", "clip", "file", "date", "time"}:
        hit = _shown(doc, seq, c, T, o.get("track"))
        out |= dict.fromkeys(("source_timecode", "source_frame", "clip", "file", "date", "time"), "")
        if hit:
            q, a = hit
            out["clip"] = q.name or (Path(a.name).stem if a else doc.sequences[q.sequence].name if q.sequence in doc.sequences else "")
            out["file"] = a.name if a else ""
            when = _filmed(a)
            if a and a.duration > 0 and a.fps:
                st = source_time(q, T - q.start, a.duration, 1 / a.fps)
                f = first_frame(st, a.fps)
                tc = _tags(a.path, a.mtime)[0] if Path(a.path).exists() else None
                own = bool(tc and re.search(r"[;.]\d+$", tc))
                first = parse_tc(tc, round(a.fps)) if tc else 0
                out |= {"source_timecode": timecode(first + f, a.fps, own), "source_frame": str(f)}
                when = when + timedelta(seconds=st) if when else None
            if when:
                out |= {"date": when.strftime(str(o.get("date_format", "%Y-%m-%d"))), "time": when.strftime(str(o.get("time_format", "%H:%M:%S")))}
    return _FIELD.sub(lambda m: out.get(m[1], m[0]), text)


def stamp(doc: Project, seq: Sequence, a: float, b: float) -> list[Any]:
    """Names and dates a self-updating text may show between a and b, for the cache key."""
    seen = [[c.id, c.name, *([q.name, q.info.get("created"), q.mtime] if (q := doc.assets.get(c.asset or "")) else [])] for tr in seq.tracks for c in tr.clips if c.start < b and c.end > a]
    return [seq.name, doc.name, seq.end(), seen]
