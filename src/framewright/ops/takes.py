"""A new take of a recording in the place of the old one: every named step stays where it is on the timeline."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from ..capture.log import matches
from ..core.errors import UserError
from ..core.model import Clip
from ..core.private import quiet
from ..core.retime import clip_time, source_time
from .clips import picture_box, place_of, refit
from .private import renew, settings
from .registry import Ed, op
from .smart import sidecar

Pair = tuple[float, float, str]  # old time, new time, label


def _middle(c: dict[str, Any]) -> tuple[float, float]:
    b = c.get("box")
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if b else (c["x"], c["y"])


def _moved(old: dict[str, Any], new: dict[str, Any], both: list[Pair]) -> list[tuple[float, float, float, str]]:
    """Taps whose place on the picture changed: (old time, dx, dy, label)."""
    out = []
    for a, b, label in both:
        p = next((c for c in old.get("clicks", []) if abs(c["t"] - a) < 1e-3), None)
        q = next((c for c in new.get("clicks", []) if abs(c["t"] - b) < 1e-3), None)
        if p and q:
            (px, py), (qx, qy) = _middle(p), _middle(q)
            if math.hypot(qx - px, qy - py) > 0.012:
                out.append((a, qx - px, qy - py, label))
    return out


def _in_one_go(hits: list[tuple[Ed, Clip]]) -> dict[str, tuple[float, float]]:
    """For every clip the part of the recording that is seen without a jump around it: pieces of a split recording go on from each other."""
    rows: list[tuple[str, list[tuple[Clip, float, float]]]] = []  # track, and the pieces: clip, first and last source time
    for e, c in sorted(hits, key=lambda h: h[1].start):
        r, where = c.retime, next(f"{e.seq.id}/{t.id}" for t in e.seq.tracks if any(q is c for q in t.clips))
        a, b = source_time(c, 0.0, None, 0.0), source_time(c, c.duration, None, 0.0)
        steady = r.freeze is None and not r.loop and not r.reverse
        row = next((q for on, q in rows if steady and on == where and abs(q[-1][0].end - c.start) < 1.5 / e.fps and abs(q[-1][2] - a) < 0.05), None)
        if row is None:
            rows.append((where, row := []))
        row.append((c, a, b))
    return {c.id: (min(min(a, b) for _, a, b in q), max(max(a, b) for _, a, b in q)) for _, q in rows for c, _, _ in q}


def _retime(ed: Ed, c: Clip, both: list[Pair], span: tuple[float, float], length: float) -> dict[str, Any]:
    """Move the source time of a clip so that the named moments in it stay where they are. span: what is seen in one go around it."""
    r = c.retime
    a, b = source_time(c, 0.0, None, 0.0), source_time(c, c.duration, None, 0.0)
    lo, hi = min(a, b), max(a, b)
    inside = [p for p in both if lo - 1e-3 <= p[0] <= hi + 1e-3]
    around = [p for p in both if span[0] - 1e-3 <= p[0] <= span[1] + 1e-3]
    old_t, new_t = np.array([p[0] for p in around]), np.array([p[1] for p in around])
    near = min(both, key=lambda p: abs(p[0] - (lo + hi) / 2))

    def new_time(t: float) -> float:
        """Between two named moments in proportion; outside them at the old speed."""
        use = around or [near]
        if t <= use[0][0]:
            return t + use[0][1] - use[0][0]
        if t >= use[-1][0]:
            return t + use[-1][1] - use[-1][0]
        return float(np.interp(t, old_t, new_t))

    if r.freeze is not None:
        r.freeze = min(max(0.0, new_time(r.freeze)), length)
        return {"clip": c.id, "steps": [p[2] for p in inside]}
    shifts = [new_time(t) - t for t in (*(p[0] for p in inside), lo, hi)]
    speeds: list[float] = []
    if max(shifts) - min(shifts) < 0.5 / ed.fps or r.loop or r.reverse:
        c.src_in = max(0.0, c.src_in + shifts[0])
        if max(shifts) - min(shifts) >= 0.5 / ed.fps:
            ed.warn(f"{c.id} is {'looped' if r.loop else 'reversed'}, so only \"{inside[0][2]}\" was lined up in it")
    else:
        if r.ramp or r.remap is not None:
            ts = [c.duration * i / max(1, round(c.duration / 0.1)) for i in range(max(1, round(c.duration / 0.1)) + 1)]
        else:
            ts = sorted({0.0, c.duration, *(t for p in inside if (t := clip_time(c, p[0])) is not None)})
        src = [new_time(source_time(c, t, None, 0.0)) for t in ts]
        speeds = [(s1 - s0) / (t1 - t0) for s0, s1, t0, t1 in zip(src, src[1:], ts, ts[1:], strict=False) if t1 - t0 > 0.05]
        c.src_in = max(0.0, min(src))
        r.ramp, r.speed = None, 1.0
        r.remap = {"kf": [{"t": round(t, 4), "v": round(max(0.0, s - c.src_in), 4), "ease": "linear"} for t, s in zip(ts, src, strict=True)]}
        odd = [v for v in speeds if not 0.4 <= v <= 2.5]
        if odd:
            ed.warn(f"{c.id} plays part of the new take at {odd[0]:.1f}x to keep the steps in place; cut the waiting out of it, or give the clip more time")
    last = max(source_time(c, 0.0, None, 0.0), source_time(c, c.duration, None, 0.0))
    if last > length + 0.05 and not r.loop:
        ed.warn(f"The new take ends {last - length:.1f} s before {c.id} does, so its last picture is held")
    return {"clip": c.id, "steps": [p[2] for p in inside], **({"speeds": f"{min(speeds):.2f}x to {max(speeds):.2f}x"} if speeds and max(speeds) - min(speeds) > 0.02 else {})}


def _keys(v: Any) -> list[dict[str, Any]]:
    """The keyframes of a value that has plain numbers in them."""
    return [k for k in v["kf"] if isinstance(k["v"], (int, float))] if isinstance(v, dict) and "kf" in v else []


def _follow(ed: Ed, c: Clip, moved: list[tuple[float, float, float, str]], taps: list[float]) -> list[str]:
    """Shift zooms and marks that point at an element which is somewhere else in the new take. Called before the clip is retimed."""
    done = []
    at = [(t, dx, dy, label) for q, dx, dy, label in moved if (t := clip_time(c, q)) is not None and 0 <= t <= c.duration]
    _, _, pw, ph = picture_box(ed, c)
    for owner, zoom in ((c.view, "zoom"), (c.transform, "scale")):
        z = getattr(owner, zoom, None) if owner is not None else None
        ks = _keys(z)
        if not ks or not isinstance(z, dict):
            continue
        rest = float(z.get("base", ks[0]["v"])) or 1.0
        grown = {k["t"]: k["v"] / rest for k in ks}
        used: set[float] = set()
        for t, dx, dy, label in at:
            before = max((q for q, g in grown.items() if q <= t and g <= 1.02), default=-1.0)  # wide before and after: one close-up
            after = min((q for q, g in grown.items() if q > t and g <= 1.02), default=math.inf)
            close = {q for q, g in grown.items() if before < q < after and g > 1.02} - used
            used |= close
            for name, d, size, pic in (("x", dx, ed.seq.width, pw), ("y", dy, ed.seq.height, ph)):
                for k in _keys(getattr(owner, name)):
                    if k["t"] not in close:
                        continue
                    g = grown[k["t"]]
                    if owner is c.view:
                        edge = min(0.5, 0.5 / g)
                        k["v"] = round(max(edge, min(1 - edge, k["v"] + d)), 4)
                    else:  # the clip itself moves, as far as its picture still covers the canvas
                        room = max(0.0, (pic * g - size) / 2)
                        k["v"] = round(max(size / 2 - room, min(size / 2 + room, k["v"] - d * pic * g)), 3)
            if close:
                done.append(label)
    for tr in ed.seq.tracks:
        for q in tr.clips:
            p = (q.follow or {}).get("point")
            if q.follow and q.follow.get("clip") == c.id and isinstance(p, list) and len(p) == 2 and all(0 <= v <= 1 for v in p):  # outside the picture: the name under a device
                # the tap this mark was made for: marks begin up to 0.3 s before it. A neighbour that moved is no reason to move this one.
                own = min(((abs(c.start + t - q.start - 0.15), s) for s in taps if (t := clip_time(c, s)) is not None), default=(9.0, 0.0))
                near = [m for m in moved if own[0] < 0.75 and abs(m[0] - own[1]) < 1e-3]
                if near:
                    _, dx, dy, label = near[0]
                    q.follow = {**q.follow, "point": [round(min(1.0, max(0.0, p[0] + dx)), 4), round(min(1.0, max(0.0, p[1] + dy)), 4)]}
                    if b := q.follow.get("box"):  # the element itself, which decides how close a later zoom may go
                        q.follow["box"] = [round(min(1.0, max(0.0, v + d)), 4) for v, d in zip(b, (dx, dy, dx, dy), strict=True)]
                    ed.touched.append(q.id)
                    done.append(label)
    return list(dict.fromkeys(done))


def _lead_pointer(ed: Ed, where: list[Ed], family: set[str], new: str) -> bool:
    """Drawn pointers go on along the path of the new take. False if something else still follows the old one."""
    tracks = ed.doc.tracks_data
    pointer = next((k for k, v in reversed(tracks.items()) if v.get("asset") == new and str(v.get("name", "")).endswith(" pointer")), None)
    done = True
    for q in (q for e in where for tr in e.seq.tracks for q in tr.clips):
        was = tracks.get((q.follow or {}).get("track") or "")
        if q.follow and was and was.get("asset") in family:
            if pointer and "pointer" in str(was.get("name", "")):
                q.follow = {**q.follow, "track": pointer}
                ed.touched.append(q.id)
            else:
                done = False
    return done


@op("clips")
def new_take(ed: Ed, asset: str, replaces: str | None = None, clip: str | list[str] = "all") -> dict[str, Any]:
    """Put a new take of a recording in the place of the old one, after record(what="again"). Clips keep their place and length, so voice,
    captions and music stay right: the source time is moved, or stretched between two steps, until every step with the same label happens
    at the same moment as before. Zooms, marks and a drawn pointer follow elements that sit somewhere else now. replaces: the old asset, found by itself
    when the take was made with what="again". Look at the result: steps the new take does not have are listed under missing."""
    new = ed.asset(asset)
    how = sidecar(ed, new.id, "recording") or {}
    old = ed.asset(replaces or how.get("take_of") or "") if replaces or how.get("take_of") else None
    if old is None:
        raise UserError(f"{new.id} is not known to be a new take of another recording", "Say which one with replaces=<old asset>")
    logs = [sidecar(ed, a.id, "taps") for a in (old, new)]
    if not logs[0] or not logs[1]:
        raise UserError(f"{old.id if not logs[0] else new.id} has no recording log", "This works for recordings made with the tool record. For other files use op replace")
    both, missing = matches(logs[0], logs[1])
    if not both:
        raise UserError("The two takes have no step in common", "Steps are matched by label; give the same labels, or use op replace")
    family = {old.id} | {a.id for a in ed.doc.assets.values() if a.derived_from == old.id and a.kind == "video"}
    # a recording shown in a window lives in a nested sequence
    where = [ed, *(replace(ed, seq=s) for s in ed.doc.sequences.values() if s is not ed.seq)] if clip == "all" else [ed]
    hits = [(e, c) for e in where for c in ([c for tr in e.seq.tracks for c in tr.clips] if clip == "all" else [c for _, c in e.select(clip)]) if c.asset in family]
    if not hits:
        raise UserError(f"{old.id} is not on this timeline", f"Add {new.id} instead")
    moved = _moved(logs[0], logs[1], both)
    spans = _in_one_go(hits)
    clips, followed = [], []
    for e, c in hits:
        followed += _follow(e, c, moved, [q["t"] for q in logs[0].get("clicks", [])])
        was = place_of(e, c)
        clips.append(_retime(e, c, both, spans[c.id], new.duration))
        c.asset = new.id
        if (new.width, new.height) != (old.width, old.height):
            refit(e, c, was)
        ed.touched.append(c.id)
    if not _lead_pointer(ed, where, family, new.id):
        ed.warn(f"Something still follows a motion track of {old.id}; a drawn pointer is made again by screen_polish, other tracks by media_tool track on {new.id}")
    hidden = renew(ed, old, new, both)
    unmoved = [m[3] for m in moved if m[3] not in followed]
    names = quiet({"lined_up": [p[2] for p in both], **({"missing": missing} if missing else {}), **({"zooms_moved_to": list(dict.fromkeys(followed))} if followed else {}), **({"now_elsewhere": list(dict.fromkeys(unmoved))} if unmoved else {})}, settings(ed.doc, new))
    return {"clips": clips, "asset": new.id, "instead_of": old.id, **names, **hidden}
