"""Dead time in screen recordings: found by media tool screen_activity, sped up or cut here, with everything else on the timeline kept in step."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Any, Literal

import numpy as np

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Clip, Retime, Track, new_id
from ..core.retime import clip_time
from ..core.timecode import snap
from .registry import Ed, linked_sound, op
from .smart import sidecar

Kind = Literal["still", "wait", "type", "scroll"]
Span = tuple[float, float]
SHOWN = 0.3  # a sped-up stretch stays on screen at least this long, or it reads as a glitch
WORTH = 0.25  # seconds a change must save


def _minus(spans: list[Span], away: list[Span]) -> list[Span]:
    """What is left of spans after taking away others."""
    for a, b in away:
        spans = [q for s, e in spans for q in ((s, min(e, a)), (max(s, b), e)) if q[1] > q[0] + 1e-6] if b > a else spans
    return spans


def _shared(xs: list[Span], ys: list[Span]) -> float:
    return sum(e - s for s, e in xs) - sum(e - s for s, e in _minus(list(xs), ys))


def _origins(ed: Ed, asset: str) -> list[str]:
    """The asset and the recordings it was made from: a copy without a pointer keeps the times of the original."""
    out: list[str] = []
    ref: str | None = asset
    while ref and ref in ed.doc.assets and ref not in out:
        out.append(ref)
        ref = ed.doc.assets[ref].derived_from
    return out


def _known(ed: Ed, asset: str, tool: str) -> Any | None:
    return next((d for a in _origins(ed, asset) if (d := sidecar(ed, a, tool)) is not None), None)


def _speeds(c: Clip) -> list[tuple[float, float, float]] | None:
    """(from, to, speed) in clip time when the clip plays in steady pieces, None for a curve, a freeze or a loop."""
    r = c.retime
    if r.freeze is not None or r.remap is not None or r.reverse or r.loop:
        return None
    if not r.ramp:
        return [(0.0, c.duration, r.speed)]
    if any(len(p) < 3 or p[2] != "hold" for p in r.ramp[:-1]):
        return None
    at = [float(p[0]) for p in r.ramp]
    ends = [*at[1:], c.duration]
    ends[-1] = c.duration
    got = [(0.0 if i == 0 else max(0.0, a), min(c.duration, b), float(p[1])) for i, (a, b, p) in enumerate(zip(at, ends, r.ramp))]
    return [q for q in got if q[1] > q[0] + 1e-6]


def _speech(ed: Ed) -> tuple[list[Span], set[str]]:
    """When somebody talks, and the clips it comes from: words where there is a transcript, a voice detector elsewhere."""
    from ..audio.source import load
    from .story import _heard_at

    out = [(w.t0 - 0.15, w.t1 + 0.15) for w in tx.timeline_words(ed.doc, ed.seq)]
    who: set[str] = set()
    for t, c in _heard_at(ed, 0.0, ed.seq.end()):
        if not c.asset:
            continue
        a = ed.asset(c.asset)
        if tx.path_for(ed.doc, a.id).exists():
            who.add(c.id)
            continue
        if t.bus in ("music", "sfx") or {"music", "sfx"} & {*a.tags} or not np.any(np.abs(load(a, c.audio.stream)[::50]) > 1e-3):
            continue
        from ..ai._speech_asr import mono16, speech_spans

        for s0, s1 in speech_spans(mono16(a, c.audio.stream)):
            lo, hi = tl.source_range(c)
            s0, s1 = max(s0, lo), min(s1, hi)
            if s1 - s0 > 0.1 and (p := clip_time(c, s0)) is not None and (q := clip_time(c, s1)) is not None:
                out.append((c.start + min(p, q) - 0.15, c.start + max(p, q) + 0.15))
                who.add(c.id)
    return sorted(out), who


def _dead(ed: Ed, c: Clip, hold: float) -> tuple[dict[str, list[Span]], list[Span], list[Span], str | None]:
    """In sequence time: the stretches by kind, what must stay as it is, the clicks, and where the clicks are known from."""
    act = _known(ed, c.asset or "", "screen_activity")
    assert act is not None
    lo, hi = tl.source_range(c)
    if lo < act["start"] - 0.1 or hi > act["end"] + 0.1:
        raise UserError(f"Only {act['start']:.1f}-{act['end']:.1f} s of {c.asset} were looked at, and {c.id} shows {lo:.1f}-{hi:.1f} s", f"Run media_tool(tool='screen_activity', asset='{c.asset}') without start and end")

    def at(a: float, b: float) -> Span | None:
        a, b = max(a, lo), min(b, hi)
        p, q = clip_time(c, a), clip_time(c, b)
        return (c.start + p, c.start + q) if b > a and p is not None and q is not None else None

    log = _known(ed, c.asset or "", "taps")
    source = "taps" if log else None
    if log is None and (log := _known(ed, c.asset or "", "detect_cursor")):
        source = "detect_cursor"
    segs = [(float(s["t0"]), float(s["t1"]), str(s["kind"])) for s in act["segments"]]
    events = [(float(e["t0"]), float(e["t1"]), float(e["share"])) for e in act["events"]]
    clicks = [(float(q["t"]), float(q["t"])) for q in (log or {}).get("clicks", [])]
    for q in (log or {}).get("actions", []):
        a, b, do = float(q["t"]), float(q.get("end", q["t"])), q.get("do")
        if do in ("type", "scroll") and b > a:  # known better than seen
            segs = [(s, e, k) for s0, e0, k in segs for s, e in _minus([(s0, e0)], [(a, b)])] + [(a, b, do)]
            events = [e for e in events if not (e[0] >= a - 0.1 and e[1] <= b + 0.1)]
        elif do == "wait":
            segs = [(s, e, "wait" if k == "still" and s >= a - 0.1 and e <= b + 0.1 else k) for s, e, k in segs]
        elif do == "tap" and all(abs(a - t) > 0.05 for t, _ in clicks):
            clicks.append((a, b))
    kinds: dict[str, list[Span]] = {}
    for a, b, k in segs:
        if r := at(a, b):
            kinds.setdefault(k, []).append(r)
    hits = [r for a, b in clicks if (r := at(a, max(b, a + 0.01)))]
    keep = [(a - 0.8, b + 0.5) for a, b in hits] + [(c.start, c.start + hold), (c.end - 0.4, c.end)]
    for a, b, share in events:
        if r := at(a, b):
            keep.append((r[0] - 0.4, r[1] + hold * (1 + min(1.0, share / 0.4))))  # a whole new page takes longer to take in than one line
    keep += [(b, b + 0.7 * hold) for k, rs in kinds.items() if k != "still" for _, b in rs]
    return kinds, keep, hits, source


def _agreed(clips: list[Span], free: list[dict[str, list[Span]]], speed: dict[str, float]) -> list[dict[str, list[Span]]]:
    """Of recordings that are on screen together: only the stretches in which all of them may run faster, each once, at the slowest of their speeds.
    clips: when each is on screen. free: its stretches by kind."""
    out = []
    for i, by in enumerate(free):
        mine: dict[str, list[Span]] = {}
        for kind, spans in by.items():
            for j, (on, other) in enumerate(zip(clips, free)):
                if j != i:
                    theirs = [q for k, qs in other.items() if (speed[kind], i) < (speed[k], j) for q in qs]
                    spans = _minus(spans, _minus([on], theirs))
            mine[kind] = spans
        out.append(mine)
    return out


def _mapper(cuts: list[tuple[float, float, float]]) -> Callable[[float], float]:
    """Old sequence time to new, when every (from, to) is squeezed into so many seconds."""
    old, new, t = [0.0], [0.0], 0.0
    gone = 0.0
    for a, b, d in cuts:
        old += [a, b]
        new += [a - gone, a - gone + d]
        gone += b - a - d
        t = b
    x, y = np.array(old), np.array(new)

    def f(v: float) -> float:
        if v >= t:
            return v - gone
        return float(np.interp(v, x, y)) if v > 0 else v

    return f


def _rekey(c: Clip, f: Callable[[float], float], start: float, end: float) -> Clip:
    """The clip from start to end, with everything timed inside it moved along."""
    was, zero = c.start, f(c.start)

    def move(t: float) -> float:
        return round(f(was + t) - zero, 6)

    d = tl._walk(c.model_dump(mode="json"), lambda q: {**q, "kf": [{**k, "t": move(k["t"])} for k in q["kf"]]})
    for e in d.get("effects", []):
        for k in ("start", "end"):
            if e.get(k) is not None:
                e[k] = move(e[k])
    if cap := d.get("captions"):
        for k in ("words", "cues"):
            cap[k] = [{**w, "t0": move(w["t0"]), "t1": move(w["t1"])} for w in cap[k]]
    d["start"], d["duration"] = start, round(end - start, 6)
    return Clip.model_validate(d)


def _ramped(c: Clip, cuts: list[tuple[float, float, float]], f: Callable[[float], float], fps: float) -> Clip:
    """The same source in one clip that runs faster inside the cuts."""
    pieces = _speeds(c)
    assert pieces is not None
    marks = sorted({0.0, c.duration, *(q for p in pieces for q in p[:2]), *(min(max(q - c.start, 0.0), c.duration) for a, b, _ in cuts for q in (a, b))})
    n = _rekey(c, f, snap(f(c.start), fps), snap(f(c.end), fps))
    ramp: list[list[Any]] = []
    for p, q in pairwise(marks):
        if q - p < 1e-6:
            continue
        t0, t1 = f(c.start + p) - n.start, f(c.start + q) - n.start
        v = next(s for a, b, s in pieces if a - 1e-6 <= (p + q) / 2 <= b + 1e-6) * (q - p) / max(1e-6, t1 - t0)
        if ramp and abs(ramp[-1][1] - v) < 1e-6:
            continue
        ramp.append([round(t0, 6), round(v, 6), "hold"])
    ramp.append([n.duration, ramp[-1][1], "hold"])
    n.retime = Retime(ramp=ramp, sampling=c.retime.sampling)
    return n


def _heard_inside(ed: Ed, c: Clip, depth: int = 0) -> bool:
    """Whether a nested sequence brings sound of its own."""
    if c.audio.mute or not c.enabled or depth > 4:
        return False
    s = ed.doc.seq(c.sequence)
    solo = any(t.solo for t in s.tracks)
    for t in s.tracks:
        for q in t.clips if not t.muted and (t.solo or not solo) else []:
            if q.kind == "sequence" and _heard_inside(ed, q, depth + 1):
                return True
            a = ed.doc.assets.get(q.asset or "") if q.enabled and not q.audio.mute and q.kind in ("video", "audio") else None
            if a and (a.has_audio or a.kind == "audio"):
                return True
    return False


def _in_pieces(ed: Ed, t: Track, c: Clip, cuts: list[tuple[float, float, float]]) -> list[tuple[Clip, bool]]:
    """A nested clip that can be heard, cut where the speed changes, so that everything outside keeps its sound untouched: (piece, runs faster)."""
    out: list[tuple[Clip, bool]] = []
    rest = c
    for a, b, _ in cuts:
        if a > rest.start + tl.EPS and a < rest.end - tl.EPS:
            first, rest = tl.split_clip(rest, a, ed.fps)
            out.append((first, False))
        if rest.start >= a - tl.EPS and rest.start < b - tl.EPS:
            if b < rest.end - tl.EPS:
                first, rest = tl.split_clip(rest, b, ed.fps)
                out.append((first, True))
            else:
                return [*out, (rest, True)]
    return [*out, (rest, False)]


def _squeeze(ed: Ed, cuts: list[tuple[float, float, float]], talking: set[str]) -> tuple[list[str], list[str]]:
    """Give every (from, to) only so many seconds. Pictures run faster; voices, which are silent there, lose that much silence.
    Returns the pictures that run faster and the sounds that were shortened."""
    from .audio import detach_audio

    f, fps = _mapper(cuts), ed.fps
    fast: list[str] = []
    cut_sound: list[str] = []
    notes: list[str] = []
    bed = ed.beds()
    silenced: list[str] = []

    def hit(c: Clip) -> bool:
        return any(a < c.end - 1e-6 and b > c.start + 1e-6 for a, b, _ in cuts)

    linked = {q.id for t in ed.seq.tracks if t.type == "video" for c in t.clips for _, q in linked_sound(ed, c)}
    for t in list(ed.seq.tracks):
        for c in list(t.clips):
            if t.type != "video" or t.locked or c.kind != "video" or not hit(c) or _speeds(c) is None or c.audio.mute or not c.asset or not ed.asset(c.asset).has_audio or not _audible(ed, c):
                continue
            talking.update(detach_audio(ed, c.id)["audio_clips"])  # its sound goes on at normal speed and is cut in the silence
    for t in ed.seq.tracks:
        if t.locked:
            if any(c.end > cuts[0][0] for c in t.clips):
                ed.warn(f"Track {t.id} is locked and stays as it was, so it no longer lines up")
            continue
        out: list[Clip] = []
        for c in t.clips:
            start, end = snap(f(c.start), fps), snap(f(c.end), fps)
            if not hit(c):
                c.start = start
                out.append(c)
            elif c.kind == "sequence" and not c.retime.ramp and _speeds(c) is not None and _heard_inside(ed, c):
                for q, quick in _in_pieces(ed, t, c, cuts):
                    if quick:
                        q = _ramped(q, cuts, f, fps)
                        q.audio.mute = True
                        fast.append(q.id)
                    else:
                        q.start = snap(_after(q.start, cuts, f), fps)
                    out.append(q)
                silenced.append(c.id)
            elif c.kind in ("video", "sequence") and _speeds(c) is not None:
                n = _ramped(c, cuts, f, fps)
                out.append(n)
                fast.append(n.id)
            elif c.kind == "audio" and (c.id in talking or c.id in linked or t.bus == "dialogue") and not c.retime.loop:
                rest = Track(id="_", type="audio", clips=[c])
                for a, b, d in reversed(cuts):
                    tl.carve(rest, a + d, b, fps)
                for q in rest.clips:
                    q.start = snap(f(q.start) if q.start == c.start else _after(q.start, cuts, f), fps)
                    if c.id in linked:
                        q.id = new_id("c")  # it no longer runs in step with the picture, which would be copied onto it
                out += rest.clips
                cut_sound += [q.id for q in rest.clips]
            elif c.kind == "audio" and (t.bus == "sfx" or c.duration < 3) and not c.retime.loop:
                c.start = start
                out.append(c)
            else:
                out.append(_rekey(c, f, start, max(end, start + 1 / fps)))
                if c.kind == "text" and c.text and end - start < max(0.7, len(c.text.text.split()) * 0.22):
                    ed.warn(f"{c.id} \"{c.text.text[:30]}\" is on screen for only {end - start:.1f} s now")
        t.clips = sorted(out, key=lambda c: c.start)
        tl.settle(t, fps, notes, bed)
    tl.move_moments(ed.seq, f)
    if silenced:
        ed.warn(f"{', '.join(silenced)}: the sound of this nested sequence is off where the picture runs faster and as before everywhere else; for that it was cut into pieces")
    if ed.seq.duration:
        ed.seq.duration = snap(f(ed.seq.duration), fps)
    for x in notes:
        ed.warn(x)
    return fast, cut_sound


def _after(t: float, cuts: list[tuple[float, float, float]], f: Callable[[float], float]) -> float:
    """Where a piece of sound goes that starts at the end of a cut."""
    return next((f(b) for _, b, _ in cuts if abs(b - t) < 1e-4), f(t))


def _audible(ed: Ed, c: Clip) -> bool:
    from ..audio.source import SR, load

    lo, hi = tl.source_range(c)
    x = load(ed.asset(c.asset or ""), c.audio.stream)[int(lo * SR) : int(hi * SR) : 20]
    return bool(np.any(np.abs(x) > (1e-3 if x.dtype != np.int16 else 33)))


@op("smart")
def speed_dead_time(
    ed: Ed, clip: str | list[str] = "main", mode: Literal["speed", "cut"] = "speed", max_speed: float = 8.0, typing: float = 4.0, scrolling: float = 2.5, hold: float = 0.8,
    min_length: float = 1.2, kinds: list[Kind] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Shorten the boring parts of a screen recording: stretches where nothing happens (still), something loads (wait), somebody types or
    scrolls. Needs media_tool screen_activity on the asset first. mode="speed" runs them faster, up to max_speed for still and wait,
    ``typing`` and ``scrolling`` times for the others, so that they can still be followed; mode="cut" takes still and wait out and only speeds
    up the other two. Never inside speech (also of a voice-over on another track), never around a click (sidecar taps, or detect_cursor;
    without either, whatever changes on screen is protected instead). Of several recordings shown together, only what is dead time in all of them. hold: seconds at normal speed after something new appeared, up to twice
    that for a whole new page. min_length: shorter stretches stay. kinds: only these, e.g. ["wait"]. Titles, markers, music, voice and other
    clips move along; the recording stays one clip, so run this before screen_polish. The reply lists every change and the seconds saved."""
    if max_speed < 1.1 or typing < 1 or scrolling < 1:
        raise UserError("Speeds must be 1 or more, and max_speed above 1.1", "max_speed=8 makes a wait of 8 s last one second")
    if min_length < 0.5 or hold < 0:
        raise UserError("min_length must be at least 0.5 and hold at least 0")
    picked = [(t, c) for t, c in ed.select(clip) if c.kind == "video" and c.asset]
    if not picked:
        raise UserError(f"{clip!r} has no video clip", "If the recording sits in a nested sequence (screen_polish frame=true), undo that, run speed_dead_time, then polish")
    todo = sorted({c.asset for _, c in picked if c.asset and _known(ed, c.asset, "screen_activity") is None})
    if todo:
        raise UserError(f"It is not known yet what happens in {', '.join(todo)}", "Run " + ", ".join(f"media_tool(tool='screen_activity', asset='{a}')" for a in todo))
    odd = [c.id for _, c in picked if _speeds(c) is None]
    if odd:
        raise UserError(f"{', '.join(odd)} already has a speed curve, a freeze, a loop or runs backwards", "Set a steady speed first: op speed")
    if any(t.locked for t, _ in picked):
        raise UserError("The track of the recording is locked")
    limit = {"still": max_speed, "wait": max_speed, "type": typing, "scroll": scrolling}
    talk, talking = _speech(ed)
    was, fps = ed.seq.end(), ed.fps
    plan: list[tuple[float, float, float, str]] = []
    quiet: dict[str, float] = {}
    clicks, sources, lost = 0, set(), 0.0
    loose: list[dict[str, list[Span]]] = []
    for _, c in picked:
        by, keep, hits, source = _dead(ed, c, hold)
        pieces = _speeds(c) or []
        base = min(v for _, _, v in pieces)
        done = [(c.start + a, c.start + b) for a, b, v in pieces if v > base * 1.05]  # an earlier run was here
        clicks += len(hits)
        sources.add(source)
        near = [(a - 0.8, b + 0.5) for a, b in hits]
        loose.append({})
        for kind, spans in by.items():
            if kinds and kind not in kinds:
                continue
            open_ = _minus(spans, done)
            quiet[kind] = quiet.get(kind, 0.0) + sum(b - a for a, b in open_)
            loose[-1][kind] = _minus(_minus(open_, keep), near)
    cut = {k: mode == "cut" and k in ("still", "wait") for k in limit}
    for by in _agreed([(c.start, c.end) for _, c in picked], loose, {k: np.inf if cut[k] else v for k, v in limit.items()}):
        for kind, free in by.items():
            lost += _shared([q for q in free if q[1] - q[0] >= min_length], talk)
            for a, b in _minus(free, talk):
                a, b = np.ceil(a * fps - 1e-6) / fps, np.floor(b * fps + 1e-6) / fps
                if b - a < min_length:
                    continue
                d = 0.0 if cut[kind] else max(snap((b - a) / limit[kind] + 0.499 / fps, fps), SHOWN)
                if b - a - d >= WORTH:
                    plan.append((round(float(a), 6), round(float(b), 6), round(d, 6), kind))
    plan.sort()
    known = next((s for s in ("taps", "detect_cursor") if s in sources), None)
    facts = {
        "found_seconds": {k: round(v, 1) for k, v in quiet.items() if v >= 0.05},
        "clicks_protected": clicks,
        **({"left_for_speech_seconds": round(lost, 1)} if lost > 0.05 else {}),
        **({} if known == "taps" else {"clicks_from": "detect_cursor, inferred from the picture: check them"} if known else {"note": "No click log for this recording. Screen changes were protected instead; for a mouse, media_tool detect_cursor finds the clicks"}),
    }
    if not plan:
        return {"saved_seconds": 0, "changed": [], **facts, "why": f"No stretch of {min_length:g} s or more is free of speech, clicks and new content"}
    soft = [(a, b, d) for a, b, d, _ in plan if d > 0]
    fast, sounds = _squeeze(ed, soft, talking) if soft else ([], [])
    f = _mapper(soft)
    gone = [(snap(f(a), fps), snap(f(b), fps)) for a, b, d, _ in plan if d == 0]
    if gone:
        mine = {c.id for _, c in picked}
        tracks = {t.id for t in ed.seq.tracks if not t.locked and (t.type == "audio" and t.bus == "dialogue" or any(q.id in mine or t.type == "video" and q.kind in ("video", "sequence") or q.kind == "audio" and q.id in talking for q in t.clips if q.end > gone[0][0]))}
        for a, b in reversed(gone):
            tl.remove_range(ed.seq, a, b, fps, tracks, bed=ed.beds())
    whole = _mapper([(a, b, d) for a, b, d, _ in plan])
    ed.touched += [*dict.fromkeys([*fast, *sounds, *(c.id for _, c in picked if ed.seq.find(c.id))])]
    changed = [{"at": round(whole(a), 2), "kind": k, "was": round(b - a, 2), "now": round(d, 2), "speed": f"{(b - a) / d:.1f}x" if d else "cut"} for a, b, d, k in plan]
    long = [q for q in changed if q["now"] > 2 and q["kind"] in ("still", "wait")]
    return {
        "saved_seconds": round(was - ed.seq.end(), 2), "was": round(was, 2), "duration": round(ed.seq.end(), 2), "changed": changed[:60], **({"more_changes": len(changed) - 60} if len(changed) > 60 else {}), **facts,
        **({"sound": f"The voice is cut in its pauses: {', '.join(sounds[:8])}"} if sounds else {}),
        **({"still_long": f"{len(long)} quiet stretches last over 2 s even at {max_speed:g}x; mode='cut' takes them out"} if long else {}),
    }  # fmt: skip
