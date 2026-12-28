"""Small working copies of the parts of a video that are on the timeline, so that looking at hundreds of frames is cheap.

Only for judging pictures at thumbnail size. A copy keeps the times of the original: it says where it starts, and the reader adds that.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core import timeline as tl
from ..core.model import Asset, Project, Sequence
from ..core.paths import cache_dir, ffmpeg
from .shown import shown

SIDE = 360  # short side of a copy
GRAIN = 2.0  # copies start and end on this grid, so a small trim finds the same one again
LONGEST = 45.0


def _usable(doc: Project, a: Asset, tracked: set[str]) -> bool:
    fmt = str(a.info.get("pix_fmt", ""))
    return (
        a.kind == "video" and min(a.width, a.height) >= 1.5 * SIDE and fmt in ("yuv420p", "yuvj420p", "nv12") and not a.has_alpha and not a.rotation
        and not a.color and not a.interpret and not a.info.get("sar") and a.id not in tracked and Path(a.path).exists()
    )  # fmt: skip


def _file(a: Asset, lo: float, hi: float) -> Path:
    key = hashlib.sha1(f"{a.path}|{a.mtime}|{lo}|{hi}|{SIDE}|1".encode()).hexdigest()[:24]
    return cache_dir("small") / f"{key}.mp4"


def _make(a: Asset, lo: float, hi: float) -> bool:
    out = _file(a, lo, hi)
    if out.exists():
        os.utime(out)
        return True
    tmp = out.with_suffix(f".{os.getpid()}.tmp.mp4")
    size = f"{SIDE}:-2" if a.width <= a.height else f"-2:{SIDE}"
    r = subprocess.run(
        [ffmpeg(), "-y", "-v", "error", "-nostdin", "-noautorotate", "-ss", f"{lo:.6f}", "-t", f"{hi - lo:.6f}", "-i", a.path, "-map", "0:v:0", "-an", "-sn", "-dn",
         "-vf", f"scale={size}:flags=area", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast", "-qp", "14", "-g", "15", "-bf", "0", "-video_track_timescale", "90000",
         "-movflags", "use_metadata_tags", "-metadata", f"fw_from={lo:.6f}", str(tmp)],
        capture_output=True, timeout=300,
    )  # fmt: skip
    if r.returncode or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, out)
    return True


def _late(a: Asset) -> bool:
    """The picture does not start where the file does, so a time in the file is not a time in the picture."""
    from .probe import ffprobe_json

    d = ffprobe_json(a.path)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), {})
    return abs(float(v.get("start_time") or 0) - float(d["format"].get("start_time") or 0)) > 0.004


def lighten(doc: Project, seq: Sequence) -> Project:
    """A copy of the project whose video clips play small copies where that shows the same picture."""
    from ..render.sound import wanted

    if wanted(doc, seq):
        return doc
    seqs, todo = [], [seq.id]
    while todo:
        s = doc.sequences.get(todo.pop())
        if s is None or s in seqs:
            continue
        seqs.append(s)
        todo += [c.sequence for t in s.tracks for c in t.clips if c.sequence]
    text = "".join(s.model_dump_json(exclude_defaults=True) for s in seqs) if doc.tracks_data else ""
    tracked = {str(q) for k, d in doc.tracks_data.items() if f'"{k}"' in text for q in (d.get("asset"), *d.get("copies", ()))}  # a follower looks for its asset by id
    parts: dict[str, list[list[float]]] = {}
    where: list[tuple[str, str, float, float]] = []
    for s in seqs:
        for t in s.tracks:
            for c in t.clips:
                a = doc.assets.get(c.asset or "")
                if t.type != "video" or c.kind != "video" or not c.enabled or a is None or c.retime.loop or c.retime.remap is not None or not _usable(doc, a, tracked):
                    continue
                lo, hi = tl.source_range(c)
                pad = 0.5 + max((x.duration for x in (c.transition_in, c.transition_out) if x), default=0.0) * max(1.0, c.retime.speed)
                nxt = tl.next_clip(t, c, s.fps)
                pad += nxt.transition_in.duration if nxt and nxt.transition_in else 0.0
                lo, hi = max(0.0, (lo - pad) // GRAIN * GRAIN), min(a.duration or 1e9, -(-(hi + pad) // GRAIN) * GRAIN)
                if hi - lo > LONGEST:
                    continue
                where.append((s.id, c.id, lo, hi))
                parts.setdefault(a.id, []).append([lo, hi])
    parts = {k: v for k, v in parts.items() if not _late(doc.assets[k])}
    ranges: dict[str, list[list[float]]] = {}
    for aid, rs in parts.items():
        out: list[list[float]] = []
        for lo, hi in sorted(rs):
            if out and lo <= out[-1][1] and max(hi, out[-1][1]) - out[-1][0] <= LONGEST:
                out[-1][1] = max(out[-1][1], hi)
            else:
                out.append([lo, hi])
        ranges[aid] = out
    jobs = [(aid, lo, hi) for aid, rs in ranges.items() for lo, hi in rs]
    if not jobs:
        return doc
    with ThreadPoolExecutor(4) as ex:
        ok = dict(zip([(j[0], j[1], j[2]) for j in jobs], ex.map(lambda j: _make(doc.assets[j[0]], j[1], j[2]), jobs)))
    light = doc.model_copy(deep=True)
    for sid, cid, lo, hi in where:
        hit = light.sequences[sid].find(cid)
        assert hit
        c = hit[1]
        a = light.assets[c.asset or ""]
        r = next((q for q in ranges.get(a.id, []) if q[0] <= lo and q[1] >= hi), None)
        if r and ok.get((a.id, r[0], r[1])):
            new = shown(light, a).model_copy(update={"id": f"{a.id}_{r[0]:g}", "path": str(_file(doc.assets[a.id], r[0], r[1]))})
            light.assets[new.id] = new
            c.asset = new.id
    prune()
    return light


def prune(limit: float = 1.5e9) -> None:
    fs = sorted(cache_dir("small").glob("*.mp4"), key=lambda f: f.stat().st_mtime)
    total = sum(f.stat().st_size for f in fs)
    for f in fs:
        if total <= limit:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)
