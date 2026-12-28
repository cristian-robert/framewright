"""Adding, cutting, trimming and moving clips."""

from __future__ import annotations

import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, Literal

from ..core import anim, hosts
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.links import reader
from ..core.hosts import marks, refs, unmark
from ..core.model import Clip, HtmlSpec, Retime, Track, View, new_id
from ..core.retime import clip_time, duration_for_ramp, source_span, source_time
from ..core.spoken import is_word, loosen
from ..core.timecode import fmt, parse_time, snap
from .fields import POSITIONS, expand_short, resolve_path, set_value, tidy
from .values import SEC, against, relative, settled
from .registry import Ed, bring_along, linked_sound, new_clip, op

Mode = Literal["error", "overwrite", "insert"]
Ref = str | list[str]


def _sound_track(ed: Ed, tags: list[str], at: float | None, dur: float) -> Any:
    """Voices, effects and music each go to a track on their own bus, so ducking and mixing work without extra steps."""
    bus = "dialogue" if "voice" in tags else "sfx" if "sfx" in tags else "music" if "music" in tags else None
    if bus is None:
        return None
    mine = [t for t in ed.seq.tracks if t.type == "audio" and t.bus == bus and not t.locked]
    for t in mine:
        if at is None or not tl.overlaps(t, at, at + dur):
            return t
    n = 1
    while any(t.id == f"a{n}" for t in ed.seq.tracks):
        n += 1
    t = Track(id=f"a{n}", type="audio", name={"dialogue": "Voice", "sfx": "SFX", "music": "Music"}[bus], bus=bus)
    ed.seq.tracks.append(t)
    return t


def sized(c: Clip, vals: dict[str, Any]) -> dict[str, Any]:
    """width and height, which every other program has, as the fields they are here."""
    if not any(k in vals for k in ("width", "height")):
        return vals
    out = {k: v for k, v in vals.items() if k not in ("width", "height")}
    given = {k: vals[k] for k in ("width", "height") if k in vals}
    if c.kind == "shape":
        return out | {{"width": "shape.w", "height": "shape.h"}[k]: v for k, v in given.items()}
    if c.kind == "text":
        return out | {{"width": "text.max_width", "height": "text.max_height"}[k]: v for k, v in given.items()} | ({"text.fit": True} if "height" in given else {})
    if any(relative(v) for v in given.values()):
        if len(given) > 1:
            raise UserError("Give a relative width or height, not both", 'One keeps the proportions: "width": "+20%"')
        return out | {"size" if c.size is not None else "scale": next(iter(given.values()))}
    return out | {"size": [given.get("width"), given.get("height")]}


def _page_opens(c: Clip) -> None:
    """A wrong address is a mistake of this edit, not of the next view."""
    h = c.html
    if h and h.path and not Path(h.path).expanduser().exists():
        raise UserError(f"No file {h.path}", "html.path must be an existing .html file")
    if h and h.url and not re.match(r"(https?|file)://|data:|about:", h.url):
        raise UserError(f"{h.url!r} is not an address a browser can open", "Use https://..., or html.path for a local file")


def _raw_start(ed: Ed, at: Any, track: str | None, kind: str) -> float:
    """Where a new clip will begin, for a length that is given as a word."""
    if at is not None:
        return ed.said(at).t if is_word(at) else ed.time(at)
    if kind not in ("video", "image", "audio", "sequence"):
        return 0.0
    tr = ed.track(track) if track else next((t for t in ed.seq.tracks if t.type == "audio" and not t.locked), None) if kind == "audio" else tl.append_track(ed.seq, kind)
    return max((c.end for c in tr.clips), default=0.0) if tr else 0.0


@op("clips")
def add(
    ed: Ed, asset: str | None = None, kind: str | None = None, track: str | None = None, at: Any = None, src_in: Any = None, src_out: Any = None,
    duration: Any = None, mode: Mode = "error", position: str | None = None, margin: float = 0.06, **fields: Any,
) -> dict[str, Any]:
    """Add a clip. Media: asset + optional src_in/src_out (seconds in the source). Everything else: give text, shape, color,
    gradient, generator, html, captions or sequence and the kind is inferred. Any clip field may be passed directly
    (scale, x, y, opacity, blend, effects, anim_in, transition_in, text={...}, ...). width or height: px, or "18%" of the canvas.
    at: time, or omitted = end of the track (media) / start of the sequence (overlays). track omitted = main track for the
    first/appended media, otherwise the lowest free track. position: center, top, bottom_left, lower_third, ... with margin.
    at="@publish" starts it on that spoken word, duration="@done.end" keeps it until that one (help("words"))."""
    if kind is None:
        if asset:
            a = ed.asset(asset)
            kind = {"video": "video", "matte": "video", "image": "image", "audio": "audio", "svg": "svg", "psd": "image", "lottie": "html"}.get(a.kind)
            if kind is None:
                raise UserError(f"Asset {a.id} is a {a.kind} file and cannot be a clip")
        else:
            for k in ("text", "captions", "shape", "chart", "compare", "generator", "html", "gradient", "sequence"):
                if k in fields:
                    kind = k
                    break
            else:
                kind = "solid" if "color" in fields else None
            if kind is None:
                raise UserError("Nothing to add: give asset, text, shape, color, gradient, generator, html, captions or sequence")
    if asset and kind == "video" and track and ed.track(track).type == "audio":  # only the sound of this video
        if not ed.asset(asset).has_audio:
            raise UserError(f"{ed.asset(asset).name} has no sound, and {track} is an audio track", "Leave track out, or name a video track")
        kind = "audio"
    if asset and kind == "video":
        ed.pace(ed.asset(asset))
    fps = ed.fps
    src0, dur = 0.0, None
    f = expand_short(sized(Clip.model_construct(kind=kind), fields), kind)  # type: ignore[arg-type] - only the kind counts here, and some kinds need content
    if asset and ed.asset(asset).kind == "lottie":
        f["html"] = {**f.get("html", {}), "lottie": {**(f.get("html", {}).get("lottie") or {}), "path": ed.asset(asset).path}}
        long = ed.length(duration, ed.time(at) if at is not None else 0.0) > ed.asset(asset).duration + 0.02 if duration is not None else False
        if long and "loop" not in f.get("retime", {}) and not f.get("retime"):
            f["retime"] = {"loop": True}
            ed.warn(f"{ed.asset(asset).name} is {ed.asset(asset).duration:.2f}s long and repeats to fill the time; loop=false holds its last frame")
    if asset and kind in ("video", "audio") and not f.get("retime") and (real := ed.asset(asset).interpret.get("fps")):  # footage meant to play at another rate
        f["retime"] = {"speed": round(real / (ed.asset(asset).fps or real), 6)}
        f["audio"] = {"keep_pitch": False, **(f.get("audio") or {})}
    rt = Retime.model_validate(f.get("retime", {}))
    if asset:
        a = ed.asset(asset)
        src0 = ed.source(src_in, a, a.fps or fps) if src_in is not None else 0.0
        if a.duration > 0:
            if src0 >= a.duration:
                raise UserError(f"src_in {src0:.2f}s is past the end of {a.name} ({a.duration:.2f}s)")
            end = ed.source(src_out, a, a.fps or fps) if src_out is not None else a.duration
            if end <= src0:
                raise UserError(f"src_out ({end:.2f}s) must be after src_in ({src0:.2f}s)")
            if end > a.duration + 0.05:
                ed.warn(f"{a.name} is only {a.duration:.2f}s long; src_out was clipped")
                end = a.duration
            span = end - src0
            dur = duration_for_ramp(rt.ramp, span) if rt.ramp else span / rt.speed
            if kind == "image":
                dur = None
    if kind == "sequence":
        s = ed.doc.seq(f.get("sequence"))
        if s.id == ed.seq.id:
            raise UserError("A sequence cannot contain itself")
        f["sequence"] = s.id
        dur = s.end() or 5.0
        if src_in is not None:
            src0 = parse_time(src_in, s.fps, s.end())
            dur -= src0
    if duration is not None:
        want = ed.length(duration, _raw_start(ed, at, track, kind))
        if dur is not None and want > dur + 0.02 and kind in ("video", "audio") and not rt.loop and rt.freeze is None:
            ed.warn(f"Only {dur:.2f}s of source is available; asked for {want:.2f}s. Use retime.loop, a slower speed or freeze to fill.")
        else:
            dur = want
    if dur is None:
        dur = max(1.0, ed.seq.end()) if kind in ("captions", "adjustment") else {"image": 4.0}.get(kind, 3.0)
    want_audio = kind == "audio"
    tr = ed.track(track) if track else None
    if tr is None and want_audio and asset:
        tr = _sound_track(ed, ed.asset(asset).tags, ed.time(at) if at is not None else None, dur)
    overlay = kind not in ("video", "image", "audio", "sequence")
    if tr is None and at is None and not overlay:
        tr = next((t for t in ed.seq.tracks if t.type == "audio" and not t.locked), None) if want_audio else tl.append_track(ed.seq, kind)
    if at is None:
        start = snap(max((c.end for c in tr.clips), default=0.0) if tr else 0.0, fps) if not overlay else 0.0
    else:
        start = ed.time(at)
    raw = start if at is None else ed.said(at).t if is_word(at) else parse_time(at, fps, ed.seq.end())  # the end is rounded, not the length: clips given back to back stay so
    dur = max(1 / fps, round(snap(raw + dur, fps) - start, 6))
    data = tidy({k: v for k, v in f.items() if k not in ("start", "src_in")}, fps, dur)
    if kind == "text" and (words := ed.doc.words_font()) and isinstance(data.get("text"), dict):
        data["text"].setdefault("font", words)
    if position:
        if position not in POSITIONS:
            raise UserError(f"Unknown position {position!r}", f"Positions: {', '.join(POSITIONS)}")
        px, py = POSITIONS[position]
        W, H = ed.seq.width, ed.seq.height
        m = margin * min(W, H)
        tf = data.setdefault("transform", {})
        third = position.endswith("_third")
        tf.setdefault("x", round(m + px * (W - 2 * m), 1) if px != 0.5 else "50%")
        tf.setdefault("y", round(py * H, 1) if third else round(m + py * (H - 2 * m), 1) if py != 0.5 else "50%")
        tf.setdefault("anchor", [px, 0.5 if third else py])
    c = new_clip(kind=kind, asset=ed.asset(asset).id if asset else None, start=start, duration=dur, src_in=round(src0, 6), **data)
    if c.html is None and kind == "html":
        raise UserError("An html clip needs html, a path or a url")
    _page_opens(c)
    if tr is None:
        first = 0
        if overlay or at is not None:
            used = [i for i, t in enumerate(ed.seq.tracks) if t.type == "video" and any(q.start < c.end and q.end > c.start for q in t.clips)]
            first = max(used) + 1 if used and not want_audio else 0
            if kind in ("text", "captions", "shape") and first == 0:
                first = min(1, sum(t.type == "video" for t in ed.seq.tracks) - 1)
        tr = tl.free_track(ed.seq, c.start, c.end, kind, first)
    ed.tie(c, "start", at)
    ed.tie(c, "end", duration)
    ed.put(tr, c, mode)
    ed.touched.append(c.id)
    return {"clip": c.id, "track": tr.id, "start": c.start, "end": round(c.end, 3)}


@op("clips")
def set(ed: Ed, clip: Ref, values: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:  # noqa: A001
    """Change any field of one or many clips: {"op":"set","clip":"logo","scale":"+30%"}, {"op":"set","clip":"headline","text":"New words"}.
    Relative to what is there, moving fields included: "+20%", "x1.5", "+40px", "-6 dB"; positions move by "+5%" of the canvas.
    width or height: size in px or "18%" of the canvas, one of them keeps the proportions. Dotted paths work: "text.color",
    "effects.glow.params.radius". Values may be constants, keyframes {"kf": [[t, v, ease], ...]} (t = seconds from the clip's start),
    {"from":..,"to":..,"ease":..} or {"expr": "value + wiggle(2, 10)", "value": 540}. clip accepts selectors such as "all", "track:v2",
    "kind:text", "name:logo"."""
    vals = {**(values or {}), **fields}
    if not vals:
        raise UserError("set needs at least one field")
    hits = ed.select(clip)
    if any(k in ("start", "duration") for k in vals):  # these two need the care that move and trim take
        if len(hits) != 1:
            raise UserError("start and duration can only be set on one clip at a time", "Use op move with by=... or op trim for each clip")
        cid = hits[0][1].id
        for k, now in (("start", hits[0][1].start), ("duration", hits[0][1].duration)):
            if relative(vals.get(k)):
                vals[k] = against(vals[k], now, SEC, k, ed.look)
        first = [k for k in vals if k.split(".")[0] in ("retime", "src_in", "asset")]
        if "duration" in vals and first:  # speed, remap and source decide how long the clip may be
            set(ed, cid, {k: vals.pop(k) for k in first})
        if "duration" in vals:
            trim(ed, cid, duration=vals.pop("duration"), ripple=False)
        if "start" in vals:
            move(ed, cid, at=vals.pop("start"))
        hits = [ed.find(cid)]
        if not vals:
            return {"clips": [cid], "set": ["start/duration"]}
    for tr, c in hits:
        n = c
        for k, v in sized(n, vals).items():
            path = resolve_path(k, n)
            n = set_value(n, path, settled(n, path, v, ed.look), ed.fps)
        if any(k.split(".")[0] == "html" for k in vals):
            _page_opens(n)
        tr.clips[tr.clips.index(c)] = n
        ed.touched.append(c.id)
    return {"clips": [c.id for _, c in hits], "set": list(vals)}


@op("clips")
def edit_html(ed: Ed, clip: str, replace: dict[str, str], count: int | None = None) -> dict[str, Any]:
    """Change parts of an html clip without sending the whole page again. replace: {"old text": "new text", ...}, applied in order; each
    old text must occur. count: how often it may occur (default 1 or more, all are changed)."""
    tr, c = ed.find(clip)
    if c.kind != "html" or not c.html or not c.html.html:
        raise UserError(f"{c.id} has no inline html", "For a clip made from a file, edit the file; for a url, change html.url")
    s, done = c.html.html, {}
    for old, new in replace.items():
        n = s.count(old) if old else 0
        if not n or (count is not None and n != count):
            raise UserError(f"{old[:80]!r} occurs {n} times in the page" + (f", expected {count}" if count is not None else ""), "Copy the text exactly, including spaces and line breaks")
        s = s.replace(old, new)
        done[old[:40]] = n
    c.html = c.html.model_copy(update={"html": s})
    ed.touched.append(c.id)
    del tr
    return {"clip": c.id, "replaced": done, "length": len(s)}


@op("clips")
def split(ed: Ed, at: Any, clip: Ref | None = None, all_tracks: bool = False) -> dict[str, Any]:
    """Cut clips at one or several sequence times. Without clip: every clip on the main video track (or all_tracks) at that time."""
    said = {ed.time(t): t for t in (at if isinstance(at, list) else [at])}
    made = []
    for t in sorted(said):
        if clip is not None:
            refs = clip if isinstance(clip, list) else [clip]
            targets = []
            for r in refs + made:
                hit = ed.seq.find(r) or (ed.select(r)[0] if r in refs else None)
                if hit and hit[1].start + 1e-6 < t < hit[1].end - 1e-6:
                    targets.append(hit)
        else:
            tracks = ed.seq.tracks if all_tracks else [ed.main()]
            targets = [(tr, c) for tr in tracks if not tr.locked for c in tr.clips if c.start + 1e-6 < t < c.end - 1e-6]
        if not targets:
            ed.warn(f"No clip to cut at {fmt(t)}")
        targets += [x for _, c in list(targets) for x in linked_sound(ed, c) if all(x[1] is not y[1] for y in targets) and not x[0].locked]
        ids = {c.id for _, c in targets}
        halves: list[Clip] = []
        for tr, c in targets:
            a, b = tl.split_clip(c, t, ed.fps)
            halves.append(b)
            if is_word(said[t]):
                ed.tie(a, "end", said[t])
                ed.tie(b, "start", said[t])
            i = tr.clips.index(c)
            tr.clips[i : i + 1] = [a, b]
            made.append(b.id)
            ed.touched += [a.id, b.id]
        hosts.part(ed.seq, ids, halves, t)
    return {"new_clips": made}


def _carry_linked(ed: Ed, was: Clip, now: Clip) -> list[str]:
    """Sound linked to a picture and the camera beside it take their new place at once, so others are not moved out of the way of the old one."""
    out = []
    beside = [(t, q) for t in ed.seq.tracks for q in t.clips if q.beside == was.id and abs(q.start - was.start) < 0.6 / ed.fps and abs(q.end - was.end) < 0.6 / ed.fps]
    for t, q in [*linked_sound(ed, was), *beside]:
        if not t.locked:
            q.start, q.duration = now.start, now.duration
            out.append(q.id)
            ed.touched.append(q.id)
    return out


def _retime_all(ed: Ed, tr: Track, at: float, gone: float, keep: AbstractSet[str], bed: AbstractSet[str], head: bool = False) -> None:
    """The main track lost (gone > 0) or won (gone < 0) time at ``at``, the end of a clip or (head) its start. bed: from before the change."""
    if gone > 1e-6:
        notes: list[str] = []
        tl.close_time(ed.seq, tr, at, at + gone, ed.fps, keep, notes, bed)
        for x in notes:
            ed.warn(x)
    elif gone < -1e-6:
        tl.open_time(ed.doc, ed.seq, at, -gone, ed.fps, keep, head, bed)


@op("clips")
def trim(ed: Ed, clip: str, start: Any = None, end: Any = None, duration: Any = None, src_in: Any = None, src_out: Any = None, ripple: bool | None = None) -> dict[str, Any]:
    """Change where a clip starts or ends. start/end are sequence times; src_in/src_out are source times. On the main video track later
    clips of every unlocked track move along, so no gap or overlap appears; ripple=false leaves them in place. On overlay and sound
    tracks nothing else moves; ripple=true moves the later clips of that same track.
    start, end or duration as a spoken word ("@publish"): the cut goes to that word. On the main track the voice then stays where it is and
    the pictures arrange themselves around it."""
    tr, c = ed.find(clip)
    fps = ed.fps
    if relative(duration):
        duration = against(duration, c.duration, SEC, "duration", ed.look)
    old_start, old_end = c.start, c.end
    leads = ed.leads(tr)
    if tr.type == "video" and leads and ripple is not False:
        if is_word(start) and tl.prev_clip(tr, c, fps):
            roll(ed, c.id, to=start)
            tr, c = ed.find(c.id)
            start, old_start = None, c.start
            if all(v is None for v in (end, duration, src_in, src_out)):
                return {"clip": c.id, "start": c.start, "end": round(c.end, 3), "src_in": round(c.src_in, 3)}
        if is_word(v := end if end is not None else duration) and src_out is None:
            return _end_on_word(ed, tr, c, v)
    head = tail = 0.0
    if src_in is not None:
        want = ed.source(src_in, ed.asset(c.asset), fps, 0.0) if is_word(src_in) and c.asset else parse_time(src_in, fps)
        head = (want - c.src_in) / c.retime.speed
    elif start is not None:
        head = ed.time(start) - c.start
    if src_out is not None:
        want = ed.source(src_out, ed.asset(c.asset), fps, 0.0) if is_word(src_out) and c.asset else parse_time(src_out, fps)
        tail = (c.src_in + source_span(c) - want) / c.retime.speed
    elif end is not None:
        tail = c.end - ed.time(end)
    elif duration is not None:
        tail = c.duration - head - ed.length(duration, c.start, c.duration)
    h, t = tl.handles(ed.doc, c)
    if -head > h + 1e-3:
        ed.warn(f"{c.id}: only {h:.2f}s of source before the clip; extended by that")
        head = -h
    if -tail > t + 1e-3:
        ed.warn(f"{c.id}: only {t:.2f}s of source after the clip; extended by that")
        tail = -t
    if c.start + head < -1e-6 and not (leads if ripple is None else ripple):
        ed.warn(f"{c.id} cannot begin before 0; it begins there")
        head = -c.start
    head, tail = snap(head, fps), snap(tail, fps)
    if c.duration - head - tail < 1 / fps:
        raise UserError(f"That trim leaves nothing of {c.id} ({c.duration:.2f}s long)")
    n, bed = tl.tail_cut(tl.head_cut(c, head, fps), tail) if head or tail else c, ed.beds()
    for x in unmark(ed.seq, {c.id}, old_start, old_start + head) + unmark(ed.seq, {c.id}, old_end - tail, old_end):
        ed.warn(x)
    tr.clips[tr.clips.index(c)] = n
    if leads if ripple is None else ripple:
        n.start = old_start
        if not leads:
            _carry_marks(ed, c, n, seat=True)
            tl.shift_track(tr, old_end, n.duration - c.duration, fps, {n.id})
        else:
            keep = {n.id, *_carry_linked(ed, c, n)}
            _retime_all(ed, tr, old_end - max(0.0, tail), tail, keep, bed)  # the later one first, so both are in old times
            _retime_all(ed, tr, old_start, head, keep, bed, head=True)
    else:
        hit = tl.overlaps(tr, n.start, n.end, {n.id})
        if hit:
            raise UserError(f"Extending {n.id} would cover {hit[0].id}", "Use ripple=true to move the later clips, or op roll to move the cut between two clips.")
    if start is not None and n.start != old_start:
        ed.tie(n, "start", start)
    if end is not None or duration is not None:
        ed.tie(n, "end", end if end is not None else duration)
    tl.sort(tr)
    ed.touched.append(n.id)
    return {"clip": n.id, "start": n.start, "end": round(n.end, 3), "src_in": round(n.src_in, 3)}


def _end_on_word(ed: Ed, tr: Track, c: Clip, v: str) -> dict[str, Any]:
    """Put the end of a main clip, and with it the cut to the next one, on a word. Speech is not pushed along: the word would run away."""
    from .words import follow

    if ed.time(v) < c.start + 2 / ed.fps:
        raise UserError(f"{v} is at {fmt(ed.time(v))}, before {c.id} starts ({fmt(c.start)})")
    nxt = tl.next_clip(tr, c, ed.fps)
    moved = {(c.id, "end")}
    ed.tie(c, "end", v)
    if nxt:
        ed.tie(nxt, "start", v)
        moved.add((nxt.id, "start"))
    for x in follow(ed, moved).get("notes", []):
        ed.warn(x)
    c = ed.find(c.id)[1]
    ed.touched.append(c.id)
    return {"clip": c.id, "start": c.start, "end": round(c.end, 3), "src_in": round(c.src_in, 3)}


@op("clips")
def roll(ed: Ed, clip: str, by: Any = None, to: Any = None) -> dict[str, Any]:
    """Move the cut between a clip and the one before it, without changing the total length. by: seconds (+ later); to: sequence time or a
    spoken word ("@publish")."""
    tr, c = ed.find(clip)
    p = tl.prev_clip(tr, c, ed.fps)
    if p is None:
        raise UserError(f"{c.id} has no clip directly before it on {tr.id}")
    d = ed.time(to) - c.start if to is not None else snap(parse_time(by or 0, ed.fps), ed.fps)
    lim_l = -min(tl.handles(ed.doc, c)[0], p.duration - 1 / ed.fps)
    lim_r = min(tl.handles(ed.doc, p)[1], c.duration - 1 / ed.fps)
    if not lim_l - 1e-6 <= d <= lim_r + 1e-6:
        ed.warn(f"Cut can only move between {lim_l:.2f}s and {lim_r:.2f}s; clamped")
        d = snap(max(lim_l, min(lim_r, d)), ed.fps)
    from .words import _rolls

    if not _rolls(p, c):  # else the same picture is there after the cut has moved
        for x in unmark(ed.seq, {p.id}, c.start + d, c.start) + unmark(ed.seq, {c.id}, c.start, c.start + d):
            ed.warn(x)
    tr.clips[tr.clips.index(p)] = tl.tail_cut(p, -d)
    tr.clips[tr.clips.index(c)] = tl.head_cut(c, d, ed.fps)
    if to is not None:
        for x, edge in ((p.id, "end"), (c.id, "start")):
            ed.tie(ed.find(x)[1], edge, to)
    ed.touched += [p.id, c.id]
    return {"cut_at": round(c.start + d, 3)}


@op("clips")
def slip(ed: Ed, clip: str, by: Any) -> dict[str, Any]:
    """Show a different part of the source without moving the clip. by: seconds of source (+ later)."""
    tr, c = ed.find(clip)
    d = parse_time(by, ed.fps)
    if not c.asset:
        raise UserError("Only media clips can slip")
    a = ed.asset(c.asset)
    new = max(0.0, min(c.src_in + d, a.duration - source_span(c)))
    if abs(new - c.src_in - d) > 1e-3:
        ed.warn(f"Slip limited by the source length: moved {new - c.src_in:.2f}s")
    for e in c.audio.fx:  # a sound repair belongs to a place in the recording, not in the clip
        if e.type == "spectral_repair" and "box" in e.params:
            e.params["box"] = anim.shift(e.params["box"], (c.src_in - new) / max(0.01, c.retime.speed))
    n = c.model_copy(update={"src_in": round(new, 6)})
    _carry_marks(ed, c, n, seat=True)
    tr.clips[tr.clips.index(c)] = n
    ed.touched.append(c.id)
    return {"clip": c.id, "src_in": n.src_in}


@op("clips")
def slide(ed: Ed, clip: str, by: Any) -> dict[str, Any]:
    """Move a clip between its neighbours, which are trimmed to make room."""
    tr, c = ed.find(clip)
    p, n = tl.prev_clip(tr, c, ed.fps), tl.next_clip(tr, c, ed.fps)
    d = snap(parse_time(by, ed.fps), ed.fps)
    if p is None or n is None:
        raise UserError(f"{c.id} needs clips directly before and after it to slide")
    lo = -min(p.duration - 1 / ed.fps, tl.handles(ed.doc, n)[0])
    hi = min(n.duration - 1 / ed.fps, tl.handles(ed.doc, p)[1])
    if not lo <= d <= hi:
        ed.warn(f"Slide limited to {lo:.2f}..{hi:.2f}s")
        d = snap(max(lo, min(hi, d)), ed.fps)
    for x in unmark(ed.seq, {n.id}, n.start, n.start + d) if d > 0 else unmark(ed.seq, {p.id}, p.end + d, p.end):
        ed.warn(x)
    tr.clips[tr.clips.index(p)] = tl.tail_cut(p, -d)
    tr.clips[tr.clips.index(n)] = tl.head_cut(n, d, ed.fps)
    c.start = snap(c.start + d, ed.fps)
    ed.touched += [p.id, c.id, n.id]
    return {"clip": c.id, "start": c.start}


@op("clips")
def move(ed: Ed, clip: Ref, at: Any = None, by: Any = None, track: str | None = None, mode: Mode = "error") -> dict[str, Any]:
    """Move clips in time and/or to another track. at: new start of the (first) clip, a time or a spoken word ("@publish"); by: shift in
    seconds. Grouped clips move together. What hangs on a clip goes along in time and stays above it: marks, pointers, labels, sounds of taps, the
    camera beside a screen recording. A clip you also move by name in the same edit goes only as far as you say, counted from where it was."""
    hits = ed.select(clip)
    was = hosts.look(ed.seq)
    named = {c.id for _, c in hits}
    back = {i: ed.rides.get(i) or 0.0 for i in named}  # it went along with another clip in this edit already
    groups = {c.group for _, c in hits if c.group and not back[c.id] and not any(r in was and was[r].group == c.group for r in hosts.refs(c).values())}
    hits += [(t, c) for t in ed.seq.tracks for c in t.clips if c.group in groups and c.id not in named and ed.rides.get(c.id, 0.0) is not None]
    first = min(c.start - back.get(c.id, 0.0) for _, c in hits)
    d = ed.time(at) - first if at is not None else snap(parse_time(by, ed.fps), ed.fps) if by is not None else 0.0
    if first + d < -1e-6:
        raise UserError(f"That would start before 0 ({fmt(first + d)})")
    dest = ed.track(track) if track else None
    own = {c.id for _, c in hits}
    free = own | {i for i, q in ed.rides.items() if q is None}
    late = hosts.riders(was, {i: [(was[i].start, was[i].end, d)] for i in own}, free)
    order = {id(t): i for i, t in enumerate(ed.seq.tracks)}
    rows = {c.id: order[id(t)] for t, c in hits}
    lifted = [(t, c) for t in ed.seq.tracks for c in t.clips if c.id in late and not t.locked]
    for t, c in [*hits, *lifted]:
        t.clips = [q for q in t.clips if q is not c]
    left = {id(t) for t, c in hits if c.id in named}
    for t, c in sorted(hits, key=lambda x: x[1].start):
        to = dest if dest and (c.id in named or id(t) in left) else t
        start = c.start - back.get(c.id, 0.0)
        if at is not None and (is_word(at) or start == first):
            ed.tie(c, "start", at, round(start - first, 6))
        c.start = snap(start + d, ed.fps)
        if dest and to is t and t.type == dest.type and _covered(rows[c.id], [rows[i] for i in named], order[id(dest)]):
            to = tl.seat(ed.seq, t, c, dest)
        else:
            ed.put(to, c, mode)
        ed.touched.append(c.id)
        ed.rides[c.id] = None if c.id in named else (ed.rides.get(c.id) or 0.0) + d
    for t, c in lifted:  # back to where they were, and from there along
        t.clips.append(c)
    over = {c.id: dest for t, c in lifted if dest and t.type == dest.type and _covered(order[id(t)], list(rows.values()), order[id(dest)])}
    here = {c.id: [(was[c.id].start, was[c.id].end, c.start - was[c.id].start)] for t in ed.seq.tracks for c in t.clips if c.id in own}
    went = bring_along(ed, was, here, free, over)
    return {"moved": [c.id for _, c in hits], "start": round(first + d, 3), **({"along": went} if went else {})}


def _covered(row: int, hosts_were: list[int], now: int) -> bool:
    """Whether a clip that lay above its host would be under it on the host's new track."""
    return row > min(hosts_were) and row <= now


@op("clips")
def remove(ed: Ed, clip: Ref, ripple: bool = False) -> dict[str, Any]:
    """Delete clips. ripple=true closes the hole: on the main video track everything later moves up on all tracks, on any other track only
    that track closes up. false leaves a gap. Marks, pointers and labels that follow a removed clip go with it."""
    hits = ed.select(clip)
    ids = [c.id for _, c in hits]
    lead = [tr for tr, _ in hits if ed.leads(tr)]
    notes: list[str] = []
    for tr, c in sorted(hits, key=lambda x: -x[1].start):
        if tr.locked:
            raise UserError(f"Track {tr.id} is locked")
        if ripple and lead and tr is lead[0]:
            tl.remove_range(ed.seq, c.start, c.end, ed.fps, {tr.id}, True, notes, ed.beds())
        elif ripple and not lead:  # an overlay removed together with a main clip leaves with that clip's time
            tl.shift_track(tr, c.end, -c.duration, ed.fps)
        tr.clips = [q for q in tr.clips if q.id != c.id]
    for x in notes:
        if not any(x.startswith(i) for i in ids):
            ed.warn(x)
    return {"removed": ids}


@op("clips")
def delete_range(ed: Ed, start: Any, end: Any, tracks: list[str] | None = None, ripple: bool = True) -> dict[str, Any]:
    """Cut a time range out. Default: removed from the main video track and every track with its own speech, later content closes up,
    overlays and music stay in sync. tracks: exact tracks to cut; without the main video track among them only those tracks close up."""
    a, b = ed.time(start), ed.time(end)
    if b <= a:
        raise UserError("end must be after start")
    cut = {ed.track(t).id for t in tracks} if tracks else main_tracks(ed)
    before = ed.seq.end()
    notes: list[str] = []
    tl.remove_range(ed.seq, a, b, ed.fps, cut, ripple, notes, ed.beds())
    for x in notes:
        ed.warn(x)
    return {"removed_seconds": round(b - a, 3), "duration": round(ed.seq.end(), 3), "was": round(before, 3)}


def main_tracks(ed: Ed) -> AbstractSet[str]:
    main = tl.main_track(ed.seq)
    out = {main.id} if main and main.type == "video" else {t.id for t in ed.seq.tracks if t.clips}
    for t in ed.seq.tracks:
        if t.type == "audio" and t.bus == "dialogue":
            out.add(t.id)
    return out


@op("clips")
def insert_gap(ed: Ed, at: Any, duration: Any, tracks: list[str] | None = None) -> dict[str, Any]:
    """Open empty time at a point; later content moves right on all unlocked tracks."""
    d = parse_time(duration, ed.fps)
    tl.ripple_insert(ed.seq, ed.time(at), snap(d, ed.fps), ed.fps, [ed.track(t).id for t in tracks] if tracks else None, bed=ed.beds())
    return {"duration": round(ed.seq.end(), 3)}


@op("clips")
def close_gaps(ed: Ed, track: str | None = None) -> dict[str, Any]:
    """Pull clips on a track (default: the main video track) together so nothing is empty between them."""
    tr = ed.main(track)
    return {"track": tr.id, "closed_seconds": round(tl.close_gaps(tr, ed.fps), 3)}


@op("clips")
def duplicate(ed: Ed, clip: Ref, at: Any = None, track: str | None = None, count: int = 1, mode: Mode = "error") -> dict[str, Any]:
    """Copy clips. Default: right after the original."""
    made = []
    hits = ed.select(clip)
    shared = [c.group for _, c in hits if c.group]
    new = {(g, i): new_id("g") if shared.count(g) > 1 else None for g in shared for i in range(max(1, count))}  # a copy does not move the original
    for tr, c in hits:
        t = ed.time(at) if at is not None else c.end
        for i in range(max(1, count)):
            n = loosen(c.model_copy(deep=True))
            n.id, n.group = new_id("c"), new[c.group, i] if c.group else None
            n.start = snap(t, ed.fps)
            if at is not None and n.start == ed.time(at):
                ed.tie(n, "start", at)
            dest = ed.track(track) if track else tr
            if track is None and at is not None and tl.overlaps(dest, n.start, n.end):
                dest = tl.free_track(ed.seq, n.start, n.end, n.kind, ed.seq.tracks.index(tr))
            ed.put(dest, n, mode)
            made.append(n.id)
            t = n.end
    ed.touched += made
    return {"new_clips": made}


@op("clips")
def reorder(ed: Ed, order: list[str], track: str | None = None) -> dict[str, Any]:
    """Put the clips of a track in this order, back to back. Clips not listed keep their order after the listed ones. What hangs on a clip goes
    along with it (see op move); titles and music that only lie there stay at their time."""
    tr = ed.track(track) if track else ed.find(order[0])[0]
    want = [ed.find(r)[1] for r in order]
    if any(c not in tr.clips for c in want):
        raise UserError(f"All clips must be on track {tr.id}")
    rest = [c for c in sorted(tr.clips, key=lambda c: c.start) if c not in want]
    t = min(c.start for c in tr.clips)
    for c in want + rest:
        c.start = snap(t, ed.fps)
        t = c.end
    tl.sort(tr)
    return {"order": [c.id for c in tr.clips], "duration": round(ed.seq.end(), 3)}


@op("clips")
def replace(ed: Ed, clip: Ref, asset: str, src_in: Any = None, ripple: bool | None = None) -> dict[str, Any]:
    """Swap the media of clips, keeping timing, effects and animation. A processed copy of the same recording (upscaled, denoised, cleaned)
    also keeps the source position, and brings along what was transcribed and corrected; other media start at src_in, or at their beginning.
    Another take of a voice line keeps its own speed: the clip says the same words and gets the new length, later lines on its track keep their
    pauses, and edits tied to words follow (help("words")). ripple=false leaves the later lines in place."""
    from .speech import captioned, carry_words, silent_captions
    from .words import is_voice, new_take

    a = ed.asset(asset)
    hits = sorted(ed.select(clip), key=lambda q: q[1].start)
    kept = 0
    takes: list[dict[str, Any]] = []
    spoke = captioned(ed)
    words = carry_words(ed, {c.asset for _, c in hits if c.asset}, a)
    for tr, c in hits:
        n = c.model_copy(deep=True)
        old = ed.doc.assets.get(c.asset or "")
        was = place_of(ed, c)
        same = old is not None and a.duration > 0 and (_origin(ed, a) == _origin(ed, old) or abs(old.duration - a.duration) < 0.1)
        kept += same and src_in is None
        if (not same or (old is not None and _origin(ed, a) != _origin(ed, old))) and is_voice(ed, tr, c, a):
            n = new_take(ed, tr, c, a, ed.source(src_in, a) if src_in is not None else None, ripple)
            takes.append({"clip": n.id, "start": round(n.start, 3), "was": round(c.duration, 2), "now": round(n.duration, 2)})
            ed.touched.append(n.id)
            continue
        n.asset = a.id
        n.kind = "image" if a.kind == "image" else "svg" if a.kind == "svg" else "audio" if a.kind == "audio" else "html" if a.kind == "lottie" else "video"
        if a.kind == "lottie":
            n.html = HtmlSpec(lottie={"path": a.path})
        n.src_in = ed.source(src_in, a) if src_in is not None else c.src_in if same and c.src_in < a.duration else 0.0
        if old is None or _origin(ed, a) != _origin(ed, old) or (a.width, a.height) != (old.width, old.height):
            refit(ed, n, was)
        if a.duration and n.kind != "image" and not n.retime.loop and source_span(n) > a.duration - n.src_in + 0.02:
            n.retime.speed = max(0.05, (a.duration - n.src_in) / c.duration)
            ed.warn(f"{a.name} is shorter than {c.id}; slowed to {n.retime.speed:.2f}x to fill")
        tr.clips[tr.clips.index(c)] = n
        ed.touched.append(n.id)
    silent_captions(ed, spoke, a)
    if len(takes) == len(hits):
        return {"clips": [c.id for _, c in hits], "asset": a.id, "new_take": takes, "duration": round(ed.seq.end(), 2)}
    return {"clips": [c.id for _, c in hits], "asset": a.id, **({"words": words} if words else {}), "source_position": "kept" if kept == len(hits) else "given" if src_in is not None else "starts at the beginning of the new media" if not kept else f"kept for {kept} of {len(hits)}"}


def _origin(ed: Ed, a: Any) -> str:
    """The recording an asset was made from, through any number of processing steps."""
    seen: list[str] = []
    while a.derived_from and a.derived_from in ed.doc.assets and a.id not in seen:
        seen.append(a.id)
        a = ed.doc.assets[a.derived_from]
    return str(a.id)


@op("clips")
def group(ed: Ed, clip: Ref, name: str | None = None) -> dict[str, Any]:
    """Group clips so they move together. name=null with an existing group name in clip="group:x" is fine; use ungroup to split."""
    g = name or new_id("g")
    hits = ed.select(clip)
    for _, c in hits:
        c.group = g
    return {"group": g, "clips": [c.id for _, c in hits]}


@op("clips")
def ungroup(ed: Ed, clip: Ref) -> dict[str, Any]:
    """Release clips from their group."""
    hits = ed.select(clip)
    for _, c in hits:
        c.group = None
    return {"clips": [c.id for _, c in hits]}


# --------------------------------------------------------------------------- speed


def _carry_marks(ed: Ed, c: Clip, n: Clip, seat: bool = False) -> list[str]:
    """Marks on moments of a clip that shows them at another time now (speed, slip, a new start) go to where these moments are; one that frames
    the whole clip still does. seat: nothing else is moved after this, so where their place is taken they get another track."""
    out = []
    moved: list[tuple[Track, Clip]] = []
    for t in ed.seq.tracks:
        for q in list(t.clips) if not t.locked else []:
            if marks(q) and c.id in refs(q).values() and c.start - 1e-4 <= q.start < c.end:
                a, b = (clip_time(n, source_time(c, x - c.start, None, 0.0)) for x in (q.start, min(q.end, c.end)))
                last = q.end >= c.end - 1.5 / ed.fps
                end = None  # it stays as long as it is
                if last and q.start <= c.start + 1.5 / ed.fps:  # it frames the whole clip
                    a, end = 0.0, n.duration
                elif a is None and b is None and c.retime.freeze is None:
                    t.clips = [x for x in t.clips if x is not q]
                    ed.warn(hosts.hidden(q))
                    continue
                elif a is None and b is None:  # the clip stands still
                    a, end = q.start - c.start, n.duration if last else None
                elif a is None:  # it began with a moment that is not shown any more
                    a, end = 0.0, b
                elif b is not None and b < a:  # the clip runs the other way now
                    a, end = b, a
                elif last or b is None:
                    end = n.duration if b is None else b
                q.start = snap(n.start + min(a, n.duration - 1 / ed.fps), ed.fps)
                if end is not None:
                    q.duration = max(1 / ed.fps, round(snap(n.start + end, ed.fps) - q.start, 6))
                out.append(q.id)
                moved.append((t, q))
    for t, q in moved:  # without seat only those that now meet each other
        if seat or any(x is not q and u is t and x.start <= q.start < x.end - 1e-4 for u, x in moved):
            t.clips = [x for x in t.clips if x is not q]
            tl.seat(ed.seq, t, q)
    return out


def _retimed(ed: Ed, tr: Track, c: Clip, n: Clip, new_dur: float, ripple: bool | None) -> None:
    old_end, leads, bed = c.end, ed.leads(tr), ed.beds()
    n.duration = max(1 / ed.fps, snap(new_dur, ed.fps))
    delta = round(n.duration - c.duration, 6)
    carried = _carry_marks(ed, c, n)
    tr.clips[tr.clips.index(c)] = n
    if (leads if ripple is None else ripple) and abs(delta) > 1e-6:
        if leads:
            _retime_all(ed, tr, old_end + min(0.0, delta), -delta, {n.id, *carried, *_carry_linked(ed, c, n)}, bed)
        else:
            tl.shift_track(tr, old_end, delta, ed.fps, {n.id})
    elif delta > 0:
        hit = tl.overlaps(tr, n.start, n.end, {n.id})
        if hit:
            n.duration = round(hit[0].start - n.start, 6)
            ed.warn(f"{n.id} now ends where {hit[0].id} starts; its last {delta - (n.duration - c.duration):.2f}s are cut")
    for t in ed.seq.tracks:
        tl.sort(t)
    ed.touched.append(n.id)


@op("speed")
def speed(ed: Ed, clip: Ref, speed: float | None = None, duration: Any = None, ripple: bool | None = None, keep_pitch: bool = True, smooth: Literal["nearest", "blend", "flow"] | None = None) -> dict[str, Any]:
    """Constant speed (2 = twice as fast, 0.5 = half), or fit the same source into a duration. smooth="flow" synthesises in-between
    frames for slow motion. ripple: as in op trim."""
    out = {}
    for tr, c in ed.select(clip):
        if c.kind not in tl.RUNS:
            raise UserError(f"{c.id} is a {c.kind} clip; only video, audio and nested sequences have speed")
        span = source_span(c)
        v = span / ed.length(duration, c.start, c.duration) if duration is not None else speed
        if not v or v <= 0:
            raise UserError("Give speed > 0 or a duration")
        n = tl.scale_keys(c, (span / v) / c.duration)
        n.retime.speed, n.retime.ramp, n.retime.remap, n.retime.freeze = float(v), None, None, None
        n.audio.keep_pitch = keep_pitch
        if smooth:
            n.retime.sampling = smooth
        elif v < 0.95 and n.kind == "video" and ed.asset(n.asset or "").fps * v < ed.fps * 0.9:
            ed.warn(f"{c.id}: {ed.asset(n.asset or '').fps * v:.0f} real frames per second at this speed; smooth='flow' avoids stutter")
        _retimed(ed, tr, c, n, span / v, ripple)
        out[n.id] = {"speed": round(v, 3), "duration": n.duration}
    return out


RAMPS: dict[str, list[list[float]]] = {
    # [position 0..1, speed] in the CapCut spirit, own values
    "montage": [[0, 1], [0.18, 5], [0.36, 0.5], [0.58, 5], [0.78, 0.5], [1, 1]],
    "hero": [[0, 4], [0.32, 4], [0.45, 0.4], [0.7, 0.4], [0.84, 4], [1, 4]],
    "bullet": [[0, 5], [0.35, 5], [0.46, 0.25], [0.6, 0.25], [0.72, 5], [1, 5]],
    "jump_cut": [[0, 1], [0.35, 1], [0.45, 6], [0.55, 6], [0.65, 1], [1, 1]],
    "flash_in": [[0, 6], [0.3, 5], [0.55, 1], [1, 0.8]],
    "flash_out": [[0, 0.8], [0.45, 1], [0.7, 5], [1, 6]],
    "ease_in": [[0, 0.5], [1, 2]],
    "ease_out": [[0, 2.5], [1, 0.6]],
    "slow_middle": [[0, 1.5], [0.35, 0.4], [0.65, 0.4], [1, 1.5]],
    "fast_middle": [[0, 1], [0.35, 4], [0.65, 4], [1, 1]],
    "impact": [[0, 3], [0.48, 3], [0.5, 0.2], [0.75, 0.2], [1, 1]],
    "heartbeat": [[0, 1], [0.15, 3], [0.3, 0.6], [0.45, 3], [0.6, 0.6], [0.8, 1], [1, 1]],
}


@op("speed")
def speed_ramp(ed: Ed, clip: str, preset: str | None = None, points: list[list[Any]] | None = None, ripple: bool | None = None, smooth: Literal["nearest", "blend", "flow"] = "flow", keep_pitch: bool = True) -> dict[str, Any]:
    """Speed that changes over the clip while it still plays the same source range. preset: montage, hero, bullet, jump_cut, flash_in,
    flash_out, ease_in, ease_out, slow_middle, fast_middle, impact, heartbeat. points: [[position 0..1, speed], ...]."""
    tr, c = ed.find(clip)
    if points is None:
        if preset not in RAMPS:
            raise UserError(f"Unknown ramp {preset!r}", f"Presets: {', '.join(RAMPS)}, or give points")
        points = RAMPS[preset]
    span = source_span(c)
    ps = sorted([[float(p[0]), max(0.05, float(p[1])), *(p[2:] or [])] for p in points], key=lambda p: p[0])
    # positions are fractions of clip time: find the length at which the ramp consumes the same source
    lo, hi = span / 50, span * 50
    for _ in range(60):
        mid = (lo + hi) / 2
        if source_span(c.model_copy(update={"duration": mid, "retime": Retime(ramp=[[p[0] * mid, *p[1:]] for p in ps])})) < span:
            lo = mid
        else:
            hi = mid
    dur = snap((lo + hi) / 2, ed.fps)
    n = tl.scale_keys(c, dur / c.duration)
    n.retime = Retime(ramp=[[round(p[0] * dur, 4), *p[1:]] for p in ps], sampling=smooth, reverse=c.retime.reverse)
    n.audio.keep_pitch = keep_pitch
    _retimed(ed, tr, c, n, dur, ripple)
    return {"clip": n.id, "duration": n.duration, "ramp": n.retime.ramp}


@op("speed")
def reverse(ed: Ed, clip: Ref) -> dict[str, Any]:
    """Play clips backwards (or forwards again)."""
    hits = ed.select(clip)
    for _, c in hits:
        if c.kind not in tl.RUNS:
            raise UserError(f"{c.id} is a {c.kind} clip and cannot be reversed")
        was = c.model_copy(deep=True)
        c.retime.reverse = not c.retime.reverse
        _carry_marks(ed, was, c, seat=True)
        ed.touched.append(c.id)
    return {c.id: {"reversed": c.retime.reverse} for _, c in hits}


@op("speed")
def freeze_frame(ed: Ed, clip: str, at: Any, duration: Any = 1.5, mode: Literal["insert", "hold_end", "whole"] = "insert") -> dict[str, Any]:
    """Freeze the picture at a sequence time. insert: play, hold, continue; hold_end: replace the rest of the clip by the still;
    whole: the entire clip becomes that still."""
    tr, c = ed.find(clip)
    if c.kind != "video":
        raise UserError("Only video clips can freeze")
    t = ed.time(at)
    if not c.start - 1e-6 <= t < c.end:
        raise UserError(f"{fmt(t)} is outside {c.id}")
    a = ed.asset(c.asset or "")
    src = source_time(c, t - c.start, a.duration, 1 / (a.fps or 30))
    if mode == "whole":
        c.retime = Retime(freeze=src)
        ed.touched.append(c.id)
        return {"clip": c.id, "source_time": round(src, 3)}
    d = snap(parse_time(duration, ed.fps), ed.fps)
    if t <= c.start + 1e-6:
        first, rest = None, c
    else:
        first, rest = tl.split_clip(c, t, ed.fps)
        i = tr.clips.index(c)
        tr.clips[i : i + 1] = [first, rest]
    hold = rest.model_copy(deep=True)
    hold.id = new_id("c")
    hold.retime = Retime(freeze=src)
    hold.anim_in = hold.anim_out = None
    if mode == "insert":  # the clip that goes on after it keeps its words
        loosen(hold)
    hold.transition_in = hold.transition_out = None
    if mode == "hold_end":
        hold.start, hold.duration = rest.start, rest.duration
        tr.clips.remove(rest)
        tr.clips.append(hold)
    else:
        hold.start, hold.duration = t, d
        tl.ripple_insert(ed.seq, t, d, ed.fps, None if ed.leads(tr) else [tr.id], skip={first.id} if first else None, bed=ed.beds(), into=tr)
        tr.clips.append(hold)
    tl.sort(tr)
    ed.tie(hold, "start", at)
    ed.touched.append(hold.id)
    return {"still": hold.id, "at": hold.start, "duration": hold.duration}


# --------------------------------------------------------------------------- keyframes


@op("animation")
def keyframe(ed: Ed, clip: str, field: str, keys: list[list[Any]] | None = None, t: Any = None, v: Any = None, ease: str | None = None, loop: Literal["none", "loop", "pingpong", "offset"] | None = None, interp: Literal["linear", "spline"] | None = None, clear: bool | None = None) -> dict[str, Any]:
    """Animate one field. keys: [[t, value, ease], ...] becomes the whole animation of that field (clear=false adds to what is there);
    or one t + v, which adds a single keyframe.
    Times are seconds from the clip's start ("50%", "end-0.5" work), or spoken words ("@publish"). ease shapes the move to the next key: linear, hold, smooth,
    in_/out_/in_out_ + sine|quad|cubic|quart|quint|expo|circ|back|elastic|bounce, spring(170,18,1), cubic-bezier(...)."""
    from .fields import get_path

    tr, c = ed.find(clip)
    path = resolve_path(field, c)
    cur = get_path(c, path)
    if clear is None:
        clear = keys is not None
    old = list(cur["kf"]) if isinstance(cur, dict) and "kf" in cur else []
    have = [] if clear else old
    new = keys if keys is not None else ([[t, v, ease]] if t is not None and v is not None else None)
    if new is None:
        raise UserError("Give keys=[[t, value, ease], ...] or t and v")
    spec: dict[str, Any] = {"kf": [k if isinstance(k, dict) else {"t": k[0], "v": k[1], **({"ease": k[2]} if len(k) > 2 and k[2] else {})} for k in new]}
    spec["kf"] = [{**k, **ed.on_word(k["t"], c.start), "t": ed.local(k["t"], c)} if is_word(k.get("t")) else k for k in spec["kf"]]
    spec = settled(c, path, spec, ed.look)
    fresh = anim.normalise(spec, ed.fps, c.duration)["kf"]
    if not have and len(fresh) == 1 and cur is not None and not isinstance(cur, dict) and fresh[0]["t"] > 0:
        have = [{"t": 0.0, "v": cur, "ease": fresh[0].get("ease", "smooth")}]
    merged = {k["t"]: k for k in have} | {k["t"]: k for k in fresh}
    val: dict[str, Any] = {"kf": [merged[k] for k in sorted(merged)]}
    if loop:
        val["loop"] = loop
    elif isinstance(cur, dict) and cur.get("loop"):
        val["loop"] = cur["loop"]
    if interp:
        val["interp"] = interp
    late = [k["t"] for k in val["kf"] if k["t"] > c.duration + 1e-6]
    if late:
        ed.warn(f"{c.id}: keyframes at {late} are past the clip's end ({c.duration:.2f}s)")
    tr.clips[tr.clips.index(c)] = set_value(c, path, val, ed.fps)
    ed.touched.append(c.id)
    return {"clip": c.id, "field": path, "keys": len(val["kf"]), **({"replaced": len(old)} if clear and old else {})}


@op("animation")
def animate(ed: Ed, clip: Ref, intro: Any = None, outro: Any = None, loop: Any = None, unit: Literal["all", "line", "word", "char"] | None = None, duration: float | None = None) -> dict[str, Any]:
    """Preset animations from the library: intro (how it arrives), outro (how it leaves), loop (while it is there).
    Each is an id ("pop", "word_rise", "float") or {type, duration, ease, delay, stagger, order, unit, params}. "none" clears it."""
    from ..library.animations import preset

    hits = ed.select(clip)
    for tr, c in hits:
        d = c.model_dump(mode="json")
        for slot, val in (("in", intro), ("out", outro), ("loop", loop)):
            if val is None:
                continue
            if val == "none":
                d[f"anim_{slot}"] = None
                continue
            a: dict[str, Any] = {"type": val} if isinstance(val, str) else dict(val)
            pr = preset(a.get("type", ""), slot)
            a.setdefault("duration", min(duration or pr["dur"], c.duration * 0.5) if slot != "loop" else 1.0)
            if unit:
                a["unit"] = unit
            if c.kind != "text" and pr["unit"] != "all":
                raise UserError(f"{a['type']!r} animates letters or words, and {c.id} is a {c.kind} clip")
            d[f"anim_{slot}"] = a
        tr.clips[tr.clips.index(c)] = Clip.model_validate(d)
        ed.touched.append(c.id)
    return {"clips": [c.id for _, c in hits]}


def _still(v: Any, t: float, base: float) -> float:
    """A number, a percentage of base, or an animated value at one moment."""
    return float(anim.num(v, t if isinstance(t, anim.EvalCtx) else anim.EvalCtx(t=t), base))


def picture_box(ed: Ed, c: Clip, t: float = 0.0) -> tuple[float, float, float, float]:
    """Where the clip's whole picture lies on the canvas at a clip time, without rotation: x, y, w, h."""
    ctx = anim.EvalCtx(t=t, dur=c.duration, T=c.start + t, fps=ed.fps, w=ed.seq.width, h=ed.seq.height, clip=reader(ed.seq))
    W, H = ed.seq.width, ed.seq.height
    if isinstance(c.size, list) and len(c.size) == 2 and None not in c.size:  # then the picture itself does not matter, and may be gone
        mw, mh = float(W), float(H)
    elif c.asset:
        a = ed.asset(c.asset)
        mw, mh = float(a.width or W), float(a.height or H)
    elif c.kind == "sequence":
        s = ed.doc.seq(c.sequence)
        mw, mh = float(s.width), float(s.height)
    else:
        mw, mh = float(W), float(H)
    size = anim.evaluate(c.size, ctx) if c.size is not None else None
    if size is not None:
        v = list(size) if isinstance(size, (list, tuple)) else [size]
        w = None if v[0] is None else _still(v[0], ctx, W)
        h = None if len(v) < 2 or v[1] is None else _still(v[1], ctx, H)
        w, h = (mw, mh) if w is None and h is None else (w if w is not None else (h or 1) * mw / mh, h if h is not None else (w or 1) * mh / mw)
    elif c.fit in ("none", "fill"):
        w, h = (mw, mh) if c.fit == "none" else (W, H)
    else:
        f = (min if c.fit == "contain" else max)(W / mw, H / mh)
        w, h = mw * f, mh * f
    tf = c.transform
    (sx, sy), (ax, ay) = anim.vec2(tf.scale, ctx), anim.vec2(tf.anchor, ctx)
    w, h = w * sx, h * sy
    return _still(tf.x, ctx, W) - ax * w, _still(tf.y, ctx, H) - ay * h, w, h


Place = tuple[float, tuple[float, float, float, float]]  # width over height of the picture; x, y, w, h of what shows of it, with its device


def place_of(ed: Ed, c: Clip) -> Place | None:
    """The place a clip with a fixed size of its own has on the canvas. None when it is laid out by ``fit``, moves, or is stretched on purpose."""
    from .devices import outline

    tf, size = c.transform, c.size
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, (int, float)) and v > 0 for v in size)) or any(isinstance(v, dict) for v in (tf.x, tf.y, tf.scale)):
        return None
    a = ed.doc.assets.get(c.asset or "")
    ratio = size[0] / size[1]
    if a and a.width and a.height and abs(ratio * a.height / a.width - 1) > 0.02:
        return None
    return ratio, outline(ed, c)


def refit(ed: Ed, c: Clip, was: Place | None) -> None:
    """The clip shows another picture now: it goes into the place the old one had, never stretched. A device takes the new shape; a window stays
    and is filled."""
    from ._screen import media_size
    from .devices import another_screen

    if was is None:
        return
    ratio, (x, y, w, h) = was
    if c.device:
        another_screen(ed, c, (x, y, w, h))
        return
    mw, mh = media_size(ed, c)
    if abs(mw / mh / ratio - 1) < 0.005:
        return
    k = max(w / mw, h / mh)
    side, over = (1 - w / (mw * k)) / 2, (1 - h / (mh * k)) / 2
    c.crop.left = c.crop.right = round(max(0.0, side), 5)
    c.crop.top = c.crop.bottom = round(max(0.0, over), 5)
    (sx, sy), (ax, ay) = anim.vec2(c.transform.scale, anim.EvalCtx()), anim.vec2(c.transform.anchor, anim.EvalCtx())
    c.size = [round(mw * k / sx, 3), round(mh * k / sy, 3)]
    c.transform.x, c.transform.y = round(x + w / 2 + (ax - 0.5) * mw * k, 3), round(y + h / 2 + (ay - 0.5) * mh * k, 3)


def in_window(ed: Ed, c: Clip) -> bool:
    """Whether the clip shows as an area of its own on the canvas, with an edge that a zoom should leave alone."""
    if c.kind not in ("video", "image", "svg", "html", "sequence", "generator", "gradient", "solid"):
        return False
    tf = c.transform
    if c.view is not None or c.device is not None or c.border is not None or c.radius != 0 or any(v != 0 for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom)):
        return True
    if tf.corners is not None or any(v != 0 for v in (tf.rotation, tf.rotate_x, tf.rotate_y, tf.skew_x, tf.skew_y)):
        return True
    x, y, w, h = picture_box(ed, c)
    W, H = ed.seq.width, ed.seq.height
    across, down = x <= 1.5 and x + w >= W - 1.5, y <= 1.5 and y + h >= H - 1.5
    bars = c.size is None and (across or abs(x + w / 2 - W / 2) < 1.5) and (down or abs(y + h / 2 - H / 2) < 1.5) and (across or down)
    return not (across and down or bars)


def window_of(ed: Ed, c: Clip, t: float = 0.0) -> tuple[float, float, float, float]:
    """The part of a clip's box in which its picture shows and moves: left, top, right, bottom in 0..1 of the box. Without what is cropped,
    what a pinned bar takes, and what lies beyond the edge of the canvas."""
    cl, ct, cr, cb = (_still(q, t, 1.0) for q in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom))
    out = [cl, max(ct, c.view.top if c.view else 0.0), 1 - cr, 1 - max(cb, c.view.bottom if c.view else 0.0)]
    tf = c.transform
    if tf.corners is None and not any(v != 0 for v in (tf.rotation, tf.rotate_x, tf.rotate_y, tf.skew_x, tf.skew_y)) and not any(isinstance(v, dict) for v in (tf.x, tf.y, tf.scale)):
        x, y, w, h = picture_box(ed, c)
        seen = [max(out[0], -x / w), max(out[1], -y / h), min(out[2], (ed.seq.width - x) / w), min(out[3], (ed.seq.height - y) / h)]
        for i in (0, 1):
            if seen[i + 2] - seen[i] > 0.2:
                out[i], out[i + 2] = seen[i], seen[i + 2]
    return out[0], out[1], out[2], out[3]


def resting(v: Any, default: Any) -> Any:
    """What a field was before a zoom animated it."""
    if isinstance(v, dict) and "kf" in v:
        return v.get("base", v["kf"][0]["v"] if v["kf"] else default)
    return default if isinstance(v, dict) else v


Framed = tuple[tuple[Any, str, float], ...]  # owner, field, value at rest


def framing(ed: Ed, c: Clip, t: float = 0.0) -> tuple[Framed, Callable[[float, float, float], tuple[float, float, float]]]:
    """The three fields that zoom this clip, and a function from (zoom, x, y) to their values. x, y: the point of the whole source picture
    (0..1) that should come to the middle, as near as the picture allows without showing its edge."""
    W, H = ed.seq.width, ed.seq.height
    if in_window(ed, c):
        if c.view is None:
            c.view = View()
        v = c.view
        left, top, right, low = window_of(ed, c, t)
        z0, x0, y0 = (float(resting(q, d)) for q, d in ((v.zoom, 1.0), (v.x, 0.5), (v.y, 0.5)))

        def centre(f: float, a: float, b: float, lo: float, hi: float, z: float) -> float:
            """Picture point for the middle of the box that brings f to the middle of the window."""
            half = max(1e-3, b - a) / 2 / z
            return (max(lo + half, min(hi - half, f)) if 2 * half < hi - lo else (lo + hi) / 2) - ((a + b) / 2 - 0.5) / z

        def inner(to: float, fx: float, fy: float) -> tuple[float, float, float]:
            z = z0 * to
            return z, centre(fx, left, right, 0.0, 1.0, z), centre(fy, top, low, v.top, 1 - v.bottom, z)

        return ((v, "zoom", z0), (v, "x", x0), (v, "y", y0)), inner
    tf = c.transform
    base = resting(tf.scale, 1.0)
    base = float(base) if isinstance(base, (int, float)) else 1.0
    bx, by = (_still("50%" if (q := resting(p, "50%")) is None else q, 0.0, r) for p, r in ((tf.x, W), (tf.y, H)))
    px, py, pw, ph = bx - W / 2, by - H / 2, float(W), float(H)  # a text or shape grows where it is
    ox, oy, ow, oh = 0.0, 0.0, float(W), float(H)  # what x and y are shares of
    if c.kind not in ("text", "shape", "captions", "null"):
        px, py, pw, ph = ox, oy, ow, oh = picture_box(ed, c.model_copy(update={"transform": tf.model_copy(update={"scale": base, "x": bx, "y": by})}))

    def shift(b: float, f: float, p: float, n: float, size: float, to: float) -> float:
        """New position that brings canvas point f (px) to the middle, as far as the picture still covers the canvas."""
        goal = b + 0.5 * size - f + (b - f) * (to - 1)
        lo, hi = size - (b + (p + n - b) * to), -(b + (p - b) * to)  # how far the grown picture may move before an edge shows
        return b + max(min(goal - b, hi), lo) if lo <= hi else b

    def outer(to: float, fx: float, fy: float) -> tuple[float, float, float]:
        return base * to, shift(bx, ox + fx * ow, px, pw, W, to), shift(by, oy + fy * oh, py, ph, H, to)

    return ((tf, "scale", base), (tf, "x", bx), (tf, "y", by)), outer


@op("animation")
def zoom(ed: Ed, clip: str, to: float = 1.25, start: Any = 0, end: Any = None, focus: list[float] | None = None, ease: str = "in_out_cubic", move: float = 0.6, hold: bool = True, style: Literal["smooth", "punch", "ken_burns"] = "smooth", of: Literal["frame", "picture"] = "frame") -> dict[str, Any]:
    """Zoom into a point of the picture. start/end: clip seconds, or spoken words ("@publish"), when the zoom begins and is released. focus: [x, y] 0..1 of the frame,
    or with of="picture" 0..1 of the whole source picture (what detect_cursor, find_text and taps report). A clip that sits in a window (own
    size, corners, border, crop) zooms inside it and the window stays; to enlarge the clip itself, animate scale.
    smooth: glides in and back out; punch: instant cut-in; ken_burns: slow continuous move over the whole range."""
    tr, c = ed.find(clip)
    t0 = ed.local(start, c)
    t1 = ed.local(end, c) if end is not None else c.duration
    if t1 <= t0:
        raise UserError(f"The zoom would end ({t1:.2f}s in the clip) before it starts ({t0:.2f}s)")
    fx, fy = focus or [0.5, 0.5]
    inside = in_window(ed, c)
    rest, aim = framing(ed, c, t0)
    if inside and of == "frame":  # a point of the window, to the picture point it shows
        (_, _, z0), (_, _, x0), (_, _, y0) = rest
        left, top, right, low = window_of(ed, c, t0)
        fx, fy = (left + fx * (right - left) - 0.5) / z0 + x0, (top + fy * (low - top) - 0.5) / z0 + y0
    elif of == "frame" and c.kind not in ("text", "shape", "captions", "null"):
        W, H = ed.seq.width, ed.seq.height
        tf = c.transform
        px, py, pw, ph = picture_box(ed, c.model_copy(update={"transform": tf.model_copy(update={n: q for _, n, q in rest})}))
        fx, fy = (fx * W - px) / pw, (fy * H - py) / ph
    fields = [(owner, name, a, b) for (owner, name, a), b in zip(rest, aim(to, fx, fy))]
    move = min(move, max(1 / ed.fps, (t1 - t0) / 2))
    if style == "punch":
        ks = [(t0, 1, "hold"), (t1, 0, "hold")] if t1 < c.duration - 1e-6 else [(t0, 1, "hold")]
        if t0 > 1e-6:
            ks = [(0.0, 0, "hold"), *ks]
    elif style == "ken_burns":
        ks = [(t0, 0, ease if ease != "in_out_cubic" else "in_out_sine"), (t1, 1, "linear")]
    else:
        ks = [(t0, 0, ease), (t0 + move, 1, "linear")]
        if t1 < c.duration - 1e-6 or not hold:
            ks += [(max(t0 + move, t1 - move), 1, ease), (t1, 0, "linear")]

    def word(t: float) -> dict[str, Any]:
        v, base = (start, t0) if t - t0 <= t1 - t else (end, t1)
        return ed.on_word(v, c.start, t - base) if t >= t0 - 1e-6 else {}

    def key(a: float, b: float) -> dict[str, Any]:
        return {"kf": [{"v": round(a + (b - a) * k, 5), "ease": e, **word(t), "t": round(t, 4)} for t, k, e in ks], "base": round(a, 5)}

    for owner, name, a, b in fields:
        new = key(a, b)
        old = getattr(owner, name)
        if isinstance(old, dict) and "kf" in old:  # add to earlier zooms on the same clip
            keep = [k for k in old["kf"] if k["t"] < t0 - 1e-6 or k["t"] > t1 + 1e-6]
            new["kf"] = sorted(keep + new["kf"], key=lambda k: k["t"])
        setattr(owner, name, new)
    ed.touched.append(c.id)
    del tr
    return {"clip": c.id, "zoom": to, "from": round(t0, 2), "until": round(t1, 2), **({"inside": "its window, which stays in place"} if inside else {})}
