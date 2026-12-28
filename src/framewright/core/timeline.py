"""Edit math on clips and sequences. No I/O, no validation messages beyond UserError."""

from __future__ import annotations

from collections.abc import Callable, Set
from typing import Any

from .errors import UserError
from .hosts import along, held, look, marks, part
from .model import Clip, Drawn, Project, Sequence, Track, new_id
from .retime import _forward, source_span, source_time
from .timecode import fmt, snap, to_frame

MEDIA = ("video", "audio", "sequence")
RUNS = (*MEDIA, "compare")  # kinds whose source has a clock
EPS = 1e-4


def _walk(o: Any, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    if isinstance(o, dict):
        if "kf" in o:
            return fn(o)
        return {k: _walk(v, fn) for k, v in o.items()}
    if isinstance(o, list):
        return [_walk(v, fn) for v in o]
    return o


def shift_keys(c: Clip, dt: float) -> Clip:
    """Move everything timed inside the clip by dt (used when its start changes)."""
    if abs(dt) < 1e-9:
        return c
    d = c.model_dump(mode="json")
    d = _walk(d, lambda k: {**k, "kf": [{**f, "t": round(f["t"] + dt, 6)} for f in k["kf"]]})
    for e in d.get("effects", []):
        for f in ("start", "end"):
            if e.get(f) is not None:
                e[f] = round(e[f] + dt, 6)
    if (d.get("slide") or {}).get("reveal"):
        d["slide"]["reveal"] = [round(t + dt, 6) for t in d["slide"]["reveal"]]
    if d["retime"].get("ramp"):
        d["retime"]["ramp"] = [[round(p[0] + dt, 6), *p[1:]] for p in d["retime"]["ramp"]]
    cap = d.get("captions")
    if cap:
        for key in ("words", "cues"):
            cap[key] = [{**w, "t0": round(w["t0"] + dt, 4), "t1": round(w["t1"] + dt, 4)} for w in cap[key] if w["t1"] + dt > 0]
    return Clip.model_validate(d)


def scale_keys(c: Clip, k: float) -> Clip:
    d = _walk(c.model_dump(mode="json"), lambda q: {**q, "kf": [{**f, "t": round(f["t"] * k, 6)} for f in q["kf"]]})
    if q := d["drawn"]:
        q["gone"], q["whole"] = round(q["gone"] * k, 6), round(q["whole"] * k, 6)
    return Clip.model_validate(d)


def head_cut(c: Clip, dt: float, fps: float) -> Clip:
    """Remove dt seconds from the start (negative reveals more). Start moves, end stays."""
    r = c.retime
    new_dur = c.duration - dt
    if c.kind in RUNS and r.freeze is None and r.remap is None:
        if r.reverse:
            src_in = c.src_in  # the reversed head comes off the far end of the source range
        else:
            src_in = c.src_in + _forward(r, dt)
    else:
        src_in = c.src_in
    out = shift_keys(c, -dt)
    out.src_in = round(src_in, 6)
    out.start = snap(c.start + dt, fps)
    out.duration = round(new_dur, 6)
    if out.drawn:
        out.drawn.gone = round(max(0.0, out.drawn.gone + dt), 6)
    return out


def tail_cut(c: Clip, dt: float) -> Clip:
    """Remove dt seconds from the end (negative extends)."""
    out = c.model_copy(deep=True)
    r = c.retime
    if r.reverse and r.freeze is None and r.remap is None:
        out.src_in = round(c.src_in + _forward(r, c.duration) - _forward(r, c.duration - dt), 6)
    out.duration = round(c.duration - dt, 6)
    return out


def _draws(c: Clip) -> bool:
    """Whether something in the clip runs by itself from its first frame on, without keyframes or a source."""
    typed = c.text is not None and bool(c.text.counter or c.text.typewriter)
    moving = c.shape is not None and bool(c.shape.wiggle or c.shape.sketch)
    return c.kind in ("chart", "slide", "compare", "generator", "html") or c.anim_loop is not None or typed or moving


def split_clip(c: Clip, at: float, fps: float) -> tuple[Clip, Clip]:
    at = snap(at, fps)
    if not (c.start + EPS < at < c.end - EPS):
        raise UserError(f"{fmt(at)} is not inside clip {c.id} ({fmt(c.start)}-{fmt(c.end)})")
    if _draws(c) and not c.drawn:  # a cut is no new beginning: both pieces are parts of one drawing
        c = c.model_copy(update={"drawn": Drawn(gone=0.0, whole=c.duration, of=c.id)})
    a = tail_cut(c, c.end - at)
    b = head_cut(c, at - c.start, fps)
    b.id = new_id("c")
    a.anim_out = None
    a.transition_out = None
    a.audio.fade_out, a.audio.tail = 0.0, 0.0
    b.anim_in = None
    b.transition_in = None
    b.audio.fade_in, b.audio.lead = 0.0, 0.0
    a.ties.pop("end", None)  # an edge made here is on no word yet
    b.ties.pop("start", None)
    return a, b


def handles(doc: Project, c: Clip) -> tuple[float, float]:
    """Unused clip-seconds of source before and after the clip."""
    if c.kind not in ("video", "audio") or not c.asset or c.retime.remap is not None or c.retime.freeze is not None:
        return float("inf"), float("inf")
    a = doc.asset(c.asset)
    if a.kind == "image" or a.duration <= 0 or c.retime.loop:
        return float("inf"), float("inf")
    v = max(0.01, c.retime.speed)
    head = c.src_in / v
    tail = (a.duration - c.src_in - source_span(c)) / v
    return (tail, head) if c.retime.reverse else (head, tail)


def stretch(doc: Project, c: Clip, dt: float, fps: float) -> float:
    """As much of dt as the recording has left after the clip, in whole frames. Without end when it repeats."""
    room = handles(doc, c)[1]
    return dt if room >= dt + 0.5 / fps else max(0.0, snap(room - 0.5 / fps, fps))


def max_duration(doc: Project, c: Clip) -> float:
    return c.duration + handles(doc, c)[1]


def overlaps(tr: Track, start: float, end: float, ignore: set[str] | None = None) -> list[Clip]:
    return [c for c in tr.clips if (not ignore or c.id not in ignore) and c.start < end - EPS and c.end > start + EPS]


def sort(tr: Track) -> None:
    tr.clips.sort(key=lambda c: (c.start, c.end))


def carve(tr: Track, start: float, end: float, fps: float, ignore: set[str] | None = None) -> None:
    """Make room by trimming, splitting or removing what is there (overwrite edit)."""
    out: list[Clip] = []
    for c in tr.clips:
        if (ignore and c.id in ignore) or c.end <= start + EPS or c.start >= end - EPS:
            out.append(c)
            continue
        if c.start < start - EPS and c.end > end + EPS:
            a, rest = split_clip(c, start, fps)
            out.append(a)
            out.append(head_cut(rest, end - rest.start, fps))
        elif c.start < start - EPS:
            out.append(tail_cut(c, c.end - start))
            out[-1].ties.pop("end", None)
        elif c.end > end + EPS:
            h = head_cut(c, end - c.start, fps)
            h.transition_in = None
            h.ties.pop("start", None)
            out.append(h)
    tr.clips = out
    sort(tr)


FILL = ("solid", "gradient", "generator")
FOOTAGE = ("video", "sequence", "compare")
STILLS = ("image", "html", "slide", "chart")


def _tells(tr: Track, fps: float) -> bool:
    """Whether the pictures on a track can be the story: footage, or stills with cuts between them. One still alone may be a logo."""
    if any(c.kind in FOOTAGE for c in tr.clips):
        return True
    cs = sorted((c for c in tr.clips if c.kind in STILLS), key=lambda c: c.start)
    return any(abs(b.start - a.end) < 1.5 / fps for a, b in zip(cs, cs[1:]))


def _backdrop(low: Track, above: list[Track], fps: float) -> bool:
    """Colours, gradients or patterns under the pictures of a story. Several in a row may also be cards with a picture on some of them: then
    pictures lie over less than half of their time."""
    if any(c.kind not in FILL for c in low.clips):
        return False
    story = [(q.start, q.end) for t in above if _tells(t, fps) for q in t.clips if q.kind in (*FOOTAGE, *STILLS)]
    if not story or len(low.clips) == 1:
        return bool(story)
    spans: list[list[float]] = []
    for a, b in sorted(story):
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    over = sum(max(0.0, min(c.end, b) - max(c.start, a)) for c in low.clips for a, b in spans)
    return over >= 0.5 * sum(c.duration for c in low.clips)


def main_track(seq: Sequence) -> Track | None:
    """The track that sets the timing: the lowest picture track in use, or the first sound track when there is no picture. Colours, gradients
    and patterns under the pictures are a backdrop, not the story."""
    used = [t for t in seq.tracks if t.type == "video" and t.clips]
    low = 0
    while low + 1 < len(used) and _backdrop(used[low], used[low + 1 :], seq.fps):
        low += 1
    if low:  # a title may lie between the backdrop and the pictures
        return next(t for t in used[low:] if _tells(t, seq.fps))
    return used[0] if used else next((t for t in seq.tracks if t.clips), None)


def append_track(seq: Sequence, kind: str) -> Track | None:
    """Where the next shot goes when nobody says where: behind the last one on the main track. While a backdrop laid out first still runs on
    under the last shot, that is the track of the shots."""
    main = main_track(seq)
    if main is None or main.type != "video" or main.locked:
        return next((t for t in seq.tracks if t.type == "video" and not t.locked), None)
    if all(c.kind in FILL for c in main.clips):
        n, end = next(i for i, t in enumerate(seq.tracks) if t is main), max(c.end for c in main.clips)
        for t in seq.tracks[n + 1 :]:
            last = max((c.end for c in t.clips if c.kind == kind), default=None)
            if t.type == "video" and not t.locked and last is not None and last < end - EPS:
                return t
    return main


NONE: frozenset[str] = frozenset()


def beds(seq: Sequence, voices: Set[str] = NONE) -> frozenset[str]:
    """Clips that run under or over the story and so get longer and shorter with it: captions, music, backdrops, and a colour or grade that
    covers at least one whole shot. A flash over a cut is none. voices: sounds that are none wherever they lie."""
    main, h = main_track(seq), 1.5 / seq.fps
    shots = [(c.start + h, c.end - h) for c in main.clips] if main else []
    under = main is not None and main.type == "video"
    out: set[str] = set()
    for tr in seq.tracks:
        if tr is main:
            under = False
        for c in tr.clips:
            if tr.type == "audio":
                bed = tr.bus == "music" and c.id not in voices
            elif c.kind == "captions":
                bed = True
            else:
                bed = tr is not main and c.kind in (*FILL, "adjustment") and (under or any(c.start <= a and c.end >= b for a, b in shots))
            if bed:
                out.add(c.id)
    return frozenset(out)


def _uncut(tr: Track, c: Clip, bed: Set[str]) -> bool:
    """Voices and effects: a shorter one is a damaged one."""
    return tr.type == "audio" and c.id not in bed


Clock = Callable[[float], float]


def move_moments(seq: Sequence, to: Clock, ends: Clock | None = None, follow: bool = False) -> None:
    """Bring along what is timed on the sequence and not inside a clip: markers, hidden captions and page breaks, the moves of the camera, of tracks
    and buses. to: from the old time to the new one. ends: the same for the end of something, where time was added right there.
    follow: this comes from edits that go after their words, so beats and what is tied to a word itself stay."""
    from .spoken import tracks_of_keys, whole_sequence

    till = ends or to
    for m in seq.markers:
        if not follow or (m.tie is None and m.kind != "beat"):
            end, now = m.t + m.duration, to(m.t)
            m.t = snap(now, seq.fps) if abs(now - m.t) > 1e-9 else m.t
            if m.duration:
                m.duration = round(max(0.0, snap(till(end), seq.fps) - m.t), 6)
    for tr in seq.tracks:
        for c in tr.clips:
            if c.captions and not tr.locked:
                cap, stays = c.captions, {*c.ties} if follow else NONE
                cap.hide = [[p if f"captions.hide.{i}.{j}" in stays else round((till if j else to)(p), 6) for j, p in enumerate(r)] for i, r in enumerate(cap.hide)]
                if not any(k.startswith("captions.hide.") for k in c.ties):  # ties count the entries
                    cap.hide = [r for r in cap.hide if r[1] - r[0] > EPS]
                cap.breaks = [p if f"captions.breaks.{i}" in stays else round(to(p), 6) for i, p in enumerate(cap.breaks)]
    for o in whole_sequence(seq):
        if isinstance(o, Track) and o.locked:
            continue
        for ks in tracks_of_keys(o):
            _move_keys(ks, to, till, follow)
        for e in o if o is seq.effects else o.effects if isinstance(o, Track) else []:
            e.start, e.end = None if e.start is None else round(to(e.start), 6), None if e.end is None else round(till(e.end), 6)


def _move_keys(ks: list[dict[str, Any]], to: Clock, till: Clock, follow: bool) -> None:
    """In place. Where time was added on a keyframe, the move before it ends there and the one after it starts later."""
    out: list[dict[str, Any]] = []
    for i, k in enumerate(ks):
        if follow and "word" in k:
            out.append(k)
            continue
        a, b = round(till(k["t"]), 6), round(to(k["t"]), 6)
        if i and b - a > EPS:
            out.append({**k, "t": a})
        if not i or i + 1 < len(ks) or b - a <= EPS:
            out.append({**k, "t": b})
    # of several that meet in one moment the first ends the move before and the last begins the next
    ks[:] = [k for i, k in enumerate(out) if "word" in k or not (0 < i < len(out) - 1 and abs(out[i - 1]["t"] - k["t"]) < 1e-6 and abs(out[i + 1]["t"] - k["t"]) < 1e-6)]


def _without(a: float, b: float) -> Clock:
    """The clock after the time a..b is gone."""
    return lambda t: t if t <= a else a if t < b - EPS else t - (b - a)


Spare = list[tuple[Track, Clip]]


def settle(tr: Track, fps: float, notes: list[str], bed: Set[str], spare: Spare | None = None) -> None:
    """Clips are in their intended order but may overlap. A picture gives up its end; a voice or effect is kept whole and what follows waits.
    spare: takes marks that would have to wait, for reseat(): they belong to a moment, so they get another track instead."""
    i = 0
    while i + 1 < len(tr.clips):
        x, y = tr.clips[i], tr.clips[i + 1]
        over = x.end - y.start
        left = x.duration - over
        if over > EPS and not _uncut(tr, x, bed) and left >= max(0.2, x.duration * 0.5) - EPS:
            x.duration = round(left, 6)
        elif over > EPS and spare is not None and marks(y):
            spare.append((tr, tr.clips.pop(i + 1)))
            continue
        elif over > EPS:
            y.start = snap(x.end, fps)
            notes.append(f"{y.id} on {tr.id} now starts {over:.2f}s later against the picture, because {x.id} before it was kept whole")
        i += 1


def reseat(seq: Sequence, spare: Spare, notes: list[str]) -> None:
    for tr, c in spare:
        notes.append(f"{c.id} is on {seat(seq, tr, c).id} now: {tr.id} is taken where it belongs")


def _give_way(tr: Track, a: float, b: float, fps: float, notes: list[str], drop: bool, bed: Set[str], spare: Spare) -> None:
    """Bring a track along after a..b went from the main track. The order of its clips never changes.
    drop: what lay completely in that time goes with it (the time was deleted, not just a clip made shorter)."""
    dt = b - a
    sort(tr)
    out: list[Clip] = []
    for c in tr.clips:
        lost = min(c.end, b) - max(c.start, a)
        if c.start >= b - EPS:
            c.start = snap(c.start - dt, fps)
        elif lost > EPS:
            keep, mark = c.duration - lost, drop and (marks(c) or c.beside is not None)
            if drop and keep <= 1 / fps and (tr.type == "audio" or c.id in bed or mark):
                notes.append(f"{c.id} on {tr.id} went with the removed time")
                continue
            if mark and c.start > a + EPS and c.end > b + EPS:  # the rest of a mark stays on the moment it marks
                c = head_cut(c, b - c.start, fps)
            c.start = min(c.start, a)
            if c.id in bed or (drop and not _uncut(tr, c, bed) and (mark or keep >= 0.2 or keep >= c.duration * 0.5)):
                c.duration = max(1 / fps, round(keep, 6))
        out.append(c)
    tr.clips = out
    settle(tr, fps, notes, bed, spare)


def close_time(seq: Sequence, own: Track, a: float, b: float, fps: float, keep: Set[str], notes: list[str], bed: Set[str]) -> None:
    """A clip on the main track lost the time a..b: everything later moves up on all unlocked tracks. keep: clips already in place.
    bed: beds() as it was before the clip changed."""
    a, b = snap(a, fps), snap(b, fps)
    spare: Spare = []
    was = look(seq)
    for tr in seq.tracks:
        if tr.locked:
            continue
        if tr is own:
            for c in tr.clips:
                if c.id not in keep and c.start >= b - EPS:
                    c.start = snap(c.start - (b - a), fps)
            continue
        still = [c for c in tr.clips if c.id in keep]
        tr.clips = [c for c in tr.clips if c.id not in keep]
        _give_way(tr, a, b, fps, notes, drop=False, bed=bed, spare=spare)
        if still:
            tr.clips += still
            sort(tr)
            settle(tr, fps, notes, bed, spare)
    reseat(seq, spare, notes)
    notes += along(seq, was, held(seq, was, keep), keep)[1]  # a clip that was kept whole keeps its marks
    move_moments(seq, _without(a, b))


def open_time(doc: Project, seq: Sequence, at: float, dt: float, fps: float, keep: Set[str], head: bool, bed: Set[str]) -> None:
    """A clip on the main track grew by dt at ``at``: later clips move on all unlocked tracks, beds grow, nothing is split.
    head: it grew at its start, so a bed that begins there too grows with it. bed: beds() as it was before the clip changed."""
    was = look(seq)
    for tr in seq.tracks:
        if tr.locked:
            continue
        for c in tr.clips:
            if c.id in keep:
                continue
            under = c.id in bed and (c.start <= at + EPS < c.end - EPS if head else c.start < at - EPS <= c.end)
            if under:  # music only as far as the recording goes
                c.duration = round(c.duration + (stretch(doc, c, dt, fps) if c.kind == "audio" else dt), 6)
            elif c.start >= at - EPS:
                c.start = snap(c.start + dt, fps)
        settle(tr, fps, [], bed)
        sort(tr)
    along(seq, was, held(seq, was, keep), keep)
    move_moments(seq, *_with(at, dt))


def _with(at: float, dt: float) -> tuple[Clock, Clock]:
    """The clocks after dt was added at a moment: for what begins there, and for what ends there."""
    return lambda t: t + dt if t >= at - EPS else t, lambda t: t + dt if t > at + EPS else t


def shift_track(tr: Track, at: float, dt: float, fps: float, keep: Set[str] = NONE) -> None:
    """Move the later clips of this one track; every other track stays as it is."""
    for c in tr.clips:
        if c.id not in keep and c.start >= at - EPS:
            c.start = snap(max(0.0, c.start + dt), fps)
    sort(tr)


def ripple_insert(seq: Sequence, at: float, dt: float, fps: float, tracks: list[str] | None = None, skip: set[str] | None = None, bed: Set[str] | None = None, into: Track | None = None) -> None:
    """Open a gap of dt seconds at ``at``. Beds stretch; a voice or effect in progress plays on; the rest splits or moves. into: the track that
    gets a clip there, on which everything has to make room."""
    mine = [tr for tr in seq.tracks if not tr.locked and (tracks is None or tr.id in tracks)]
    main = main_track(seq)
    bed = beds(seq) if bed is None else bed

    def grows(tr: Track, c: Clip) -> bool:
        return tr is not into and (c.id in bed or c.kind == "null" or (tr is main and c.kind in (*FILL, "adjustment")))

    # sound linked to a picture that is split here is split with it
    halves = {
        c.group: new_id("g") for tr in mine if tr.type == "video" for c in tr.clips
        if c.group and c.start < at - EPS and c.end > at + EPS and not grows(tr, c) and not (skip and c.id in skip)
    }  # fmt: skip
    for tr in mine:
        out: list[Clip] = []
        for c in tr.clips:
            if skip and c.id in skip:
                out.append(c)
            elif c.start >= at - EPS:
                c.start = snap(c.start + dt, fps)
                out.append(c)
            elif c.end > at + EPS:
                if grows(tr, c) and (tr.type == "video" or c.group not in halves):
                    c.duration = round(c.duration + dt, 6)
                    out.append(c)
                elif tr.type == "audio" and c.group not in halves and tr is not into:
                    out.append(c)
                else:
                    a, b = split_clip(c, at, fps)
                    b.start = snap(b.start + dt, fps)
                    b.group = halves.get(c.group or "")
                    out += [a, b]
            else:
                out.append(c)
        tr.clips = out
        sort(tr)
    if tracks is None or (main and main.id in tracks):
        move_moments(seq, *_with(at, dt))


def remove_range(seq: Sequence, a: float, b: float, fps: float, cut: Set[str], ripple: bool = True, notes: list[str] | None = None, bed: Set[str] | None = None) -> int:
    """Take a time range out. Tracks in ``cut`` lose that content; on the others clips are kept and re-timed so they stay in sync.
    When the main track is not among them, only the cut tracks close up."""
    a, b = snap(a, fps), snap(b, fps)
    dt = b - a
    if dt <= EPS:
        return 0
    said = notes if notes is not None else []
    main = main_track(seq)
    bed = beds(seq) if bed is None else bed
    leads = main is None or main.id in cut
    n = 0
    through: set[str] = set()
    spare: Spare = []
    was = look(seq)
    halves: list[Clip] = []
    for tr in seq.tracks:
        if tr.id in cut and not tr.locked:
            before = {c.id for c in tr.clips}
            through |= {c.id for c in tr.clips if c.start < a - EPS and c.end > b + EPS}
            carve(tr, a, b, fps)
            halves += [c for c in tr.clips if c.id not in before]
            n += abs(len(tr.clips) - len(before)) + 1
    part(seq, through, halves, a)
    for tr in seq.tracks if ripple else []:
        if tr.locked:
            continue
        if tr.id in cut:
            shift_track(tr, b, -dt, fps)
        elif leads:
            _give_way(tr, a, b, fps, said, drop=True, bed=bed, spare=spare)
    reseat(seq, spare, said)
    if ripple and leads:
        said += along(seq, was, held(seq, was, NONE), NONE)[1]
        move_moments(seq, _without(a, b))
    return n


def close_gaps(tr: Track, fps: float) -> float:
    sort(tr)
    t = 0.0
    moved = 0.0
    for c in tr.clips:
        if c.start > t + EPS:
            moved += c.start - t
            c.start = snap(t, fps)
        t = c.end
    return moved


def prev_clip(tr: Track, c: Clip, fps: float) -> Clip | None:
    return next((q for q in tr.clips if q is not c and abs(to_frame(q.end, fps) - to_frame(c.start, fps)) <= 1), None)


def next_clip(tr: Track, c: Clip, fps: float) -> Clip | None:
    return next((q for q in tr.clips if q is not c and abs(to_frame(q.start, fps) - to_frame(c.end, fps)) <= 1), None)


def free_track(seq: Sequence, start: float, end: float, kind: str, above: int = 0) -> Track:
    """Lowest suitable track with room, creating one when none is free."""
    want = "audio" if kind == "audio" else "video"
    for i, tr in enumerate(seq.tracks):
        if tr.type == want and i >= above and not tr.locked and not overlaps(tr, start, end):
            return tr
    n = sum(1 for t in seq.tracks if t.type == want) + 1
    ids = {t.id for t in seq.tracks}
    while f"{want[0]}{n}" in ids:
        n += 1
    tr = Track(id=f"{want[0]}{n}", type=want, name=f"{'Audio' if want == 'audio' else 'Overlay'} {n}")  # type: ignore[arg-type]
    if want == "video":
        last = max((i for i, t in enumerate(seq.tracks) if t.type == "video"), default=-1)
        seq.tracks.insert(last + 1, tr)
    else:
        seq.tracks.append(tr)
    return tr


def seat(seq: Sequence, tr: Track, c: Clip, over: Track | None = None) -> Track:
    """Put a clip on its track, or, where that is taken, on one like it with room. over: a track it has to lie above."""
    at = {id(t): i for i, t in enumerate(seq.tracks)}
    low = at[id(over)] + 1 if over else 0
    like = [t for t in seq.tracks if t.type == tr.type and t.bus == tr.bus and t.pinned == tr.pinned and not t.locked and at[id(t)] >= max(low, at[id(tr)])]
    to = next((t for t in like if not overlaps(t, c.start, c.end)), None)
    if to is None:
        to = free_track(seq, c.start, c.end, c.kind, len(seq.tracks))
        to.bus, to.pinned, to.gain_db = tr.bus, tr.pinned, tr.gain_db
        to.name = tr.name if tr.type == "audio" else to.name
    to.clips.append(c)
    sort(to)
    return to


def validate(doc: Project) -> list[str]:
    """Problems that would surprise at export."""
    out = []
    for seq in doc.sequences.values():
        ids: set[str] = set()
        for tr in seq.tracks:
            last = None
            for c in sorted(tr.clips, key=lambda c: c.start):
                if c.id in ids:
                    out.append(f"duplicate clip id {c.id}")
                ids.add(c.id)
                if c.duration <= 0:
                    out.append(f"clip {c.id} has no length")
                if last and c.start < last.end - EPS:
                    out.append(f"clips {last.id} and {c.id} overlap on {tr.id}")
                out += [f"clip {c.id} uses missing asset {q}" for q in c.files() if q not in doc.assets]
                last = c
        from .links import problems

        out += problems(seq)
    return out


def source_range(c: Clip) -> tuple[float, float]:
    if c.retime.freeze is not None:
        return c.retime.freeze, c.retime.freeze
    a, b = source_time(c, 0, None, 0.0), source_time(c, c.duration, None, 0.0)
    return min(a, b), max(a, b)


def at_rate(seq: Sequence, fps: float) -> None:
    """Give the sequence another frame rate and put its clips back on whole frames."""
    seq.fps = fps
    for t in seq.tracks:
        for c in t.clips:
            end = snap(c.end, fps)
            c.start = snap(c.start, fps)
            c.duration = round(max(1 / fps, end - c.start), 6)
