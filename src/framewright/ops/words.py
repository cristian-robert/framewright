"""Edits that stay on their spoken words: put them back after the voice changed, tie finished edits to the speech, let them go again."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from ..core import hosts, spoken
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.model import Asset, Clip, Project, Sequence, Tie, Track
from ..core.retime import source_span
from ..core.spoken import Heard, Link, Spot
from ..core.timecode import snap
from .clips import Ref
from .registry import Ed, _follow_picture, _keep_step, bring_along, in_step, linked_pairs, linked_sound, op

Warp = Callable[[float], float]
Want = dict[str, dict[str, float]]


@dataclass
class Trip:
    """One pass over a sequence: where everything has to go, and what was said about it."""

    ed: Ed
    want: Want
    notes: list[str] = field(default_factory=list)

    @property
    def h(self) -> float:
        return 1 / self.ed.fps

    def say(self, s: str) -> None:
        if s not in self.notes:
            self.notes.append(s)


def _rolls(p: Clip, c: Clip) -> bool:
    """c goes on in the same recording where p stops: the cut between them can move without a jump in the picture."""
    r, q = p.retime, c.retime
    plain = all(x.ramp is None and x.remap is None and x.freeze is None and not x.reverse and not x.loop for x in (r, q))
    same = p.kind == c.kind and p.kind in tl.MEDIA and p.asset == c.asset and p.sequence == c.sequence
    return same and plain and abs(r.speed - q.speed) < 1e-6 and abs(p.src_in + p.duration * r.speed - c.src_in) < 0.02 * r.speed


def _room(ed: Ed, c: Clip) -> float:
    """Clip seconds of material left after the clip's end."""
    if c.kind == "sequence" and c.retime.freeze is None and c.retime.remap is None and not c.retime.loop:
        return max(0.0, (ed.doc.seq(c.sequence).end() - c.src_in - source_span(c)) / c.retime.speed)
    return tl.handles(ed.doc, c)[1]


def _lengthen(tr: Trip, c: Clip, new: float) -> None:
    """Give a clip a new length at its end. When the recording is too short it plays a little slower."""
    old = c.duration
    if abs(new - old) < 1e-6:
        return
    if c.kind in tl.MEDIA and new - old > (room := _room(tr.ed, c)) + tr.h / 2:
        have = old + room
        if c.retime.ramp or c.retime.remap or c.retime.reverse:
            tr.say(f"{c.id} has only {have:.2f}s of material for {new:.2f}s: its last frame holds, or choose another shot")
        else:
            c.retime.speed = round(c.retime.speed * have / new, 6)
            tr.say(f"{c.id} has only {have:.2f}s of material for {new:.2f}s, so it now plays at {c.retime.speed:.2f}x")
    elif new < old or c.kind in tl.MEDIA:
        c.src_in = tl.tail_cut(c, old - new).src_in  # a reversed clip loses the other end of its source
    c.duration = round(new, 6)
    for ks in spoken.tracks_of_keys(c):  # a move that ran to the end of the clip still does
        if len(ks) > 1 and "word" not in ks[-1] and abs(ks[-1]["t"] - old) < 1.5 * tr.h and new > ks[-2]["t"]:
            ks[-1]["t"] = round(new, 6)


def _chains(clips: list[Clip], h: float) -> list[list[Clip]]:
    out: list[list[Clip]] = []
    for c in sorted(clips, key=lambda q: q.start):
        if out and abs(c.start - out[-1][-1].end) < 0.6 * h:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _points(tr: Trip, chain: list[Clip], base: float, lead: bool, warp: Warp, edges: list[float], floor: float) -> list[float]:
    """New places for the edges of clips that touch each other: tied ones on their word, the others in proportion between them."""
    n, h = len(chain), tr.h
    old = [*(c.start for c in chain), chain[-1].end]
    roll = [False, *(_rolls(a, b) for a, b in zip(chain, chain[1:])), False]
    goal: dict[int, float] = {}
    for i, c in enumerate(chain):
        if "start" in tr.want.get(c.id, {}):
            goal[i] = tr.want[c.id]["start"]
    for i, c in enumerate(chain, 1):
        if i not in goal and "end" in tr.want.get(c.id, {}):
            goal[i] = tr.want[c.id]["end"]
    last = -1.0
    for i in sorted(goal):
        if goal[i] <= last + h / 2:
            c = chain[min(i, n - 1)]
            tr.say(f"{c.id} stays between its neighbours: its word is now said before the word of the cut in front of it")
            del goal[i]
        else:
            last = goal[i]
    new: list[float | None] = [None] * (n + 1)
    if 0 not in goal:
        new[0] = base
        if goal and (k := min(goal)) and goal[k] - base < max(2 * h, 0.35 * (old[k] - old[0])) and not (lead and old[0] < h):
            new[0] = max(floor, goal[k] - (old[k] - old[0]))  # no room to squeeze it into: it comes earlier as a whole
    for i, t in goal.items():
        new[i] = t
    known = [i for i, t in enumerate(new) if t is not None]
    if not goal and not lead:  # nothing here has a word: it goes where the picture under it goes
        for i in range(1, n):
            new[i] = warp(old[i])
        known = [*range(n)]
    k = known[-1]
    shift = (new[k] or 0.0) - old[k]
    if k < n and roll[k]:  # a cut inside one recording: the shot around it stays as long as it was
        s = next(i for i in range(k, -1, -1) if not roll[i])
        e = next(i for i in range(k + 1, n + 1) if not roll[i])
        at = (new[s] if new[s] is not None else old[s]) + old[e] - old[s]  # type: ignore[operator]
        new[e] = at if at > (new[k] or 0.0) + 2 * h else (new[k] or 0.0) + old[e] - old[k]
        known.append(e)
        k, shift = e, (new[e] or 0.0) - old[e]
    for i in range(k + 1, n + 1):
        new[i] = old[i] + shift
        known.append(i)
    if not lead and n not in goal and any(abs(old[n] - q) < 2 * h for q in edges) and warp(old[n]) > (new[n - 1] or 0.0) + 2 * h:
        new[n] = warp(old[n])  # it ended on a cut of the main track
    known = sorted({i for i, t in enumerate(new) if t is not None})
    for a, b in zip(known, known[1:]):
        span = max(1e-6, old[b] - old[a])
        for i in range(a + 1, b):
            new[i] = new[a] + (old[i] - old[a]) / span * (new[b] - new[a])  # type: ignore[operator]
    out = [snap(max(0.0, t or 0.0), tr.ed.fps) for t in new]
    for i in range(1, n + 1):
        out[i] = max(out[i], snap(out[i - 1] + h, tr.ed.fps))
    return out


def _put(tr: Trip, track: Track, chain: list[Clip], new: list[float]) -> None:
    """Move and trim the clips of a chain to their new edges."""
    was: Clip | None = None
    for c, a, b in zip(chain, new, new[1:]):
        i = next(k for k, q in enumerate(track.clips) if q is c)
        before = c.model_copy(deep=True)
        if was is not None and _rolls(was, before):  # the picture stays, only the cut moves
            now = track.clips[i - 1]
            src = now.src_in + now.duration * now.retime.speed
            c = tl.shift_keys(c, (c.src_in - src) / c.retime.speed)
            c.src_in = round(max(0.0, src), 6)
            track.clips[i] = c
        c.start = a
        _lengthen(tr, c, round(b - a, 6))
        for t in (c.transition_in, c.transition_out):
            if t and t.duration > c.duration * 0.9:
                t.duration = max(tr.h, snap(c.duration * 0.9, tr.ed.fps))
        was = before


def _untangle(tr: Trip, track: Track) -> None:
    """Clips that now meet on one track: the earlier picture ends sooner; a sound, or a picture with too little left, gets a track of its own."""
    tl.sort(track)
    i = 0
    while i + 1 < len(track.clips):
        a, b = track.clips[i], track.clips[i + 1]
        left = b.start - a.start
        if a.end <= b.start + 1e-4:
            i += 1
            continue
        if track.type == "video" and left >= max(0.3, 0.4 * a.duration):
            _lengthen(tr, a, round(left, 6))
            i += 1
            continue
        c = a if track.type == "video" else b
        track.clips.pop(i if c is a else i + 1)  # and the next one may meet the same neighbour
        i = max(0, i - 1)
        to = next((t for t in tr.ed.seq.tracks if t.type == track.type and t is not track and t.bus == track.bus and not t.locked and track.type == "audio" and not tl.overlaps(t, c.start, c.end)), None)
        if to is None:
            tracks = tr.ed.seq.tracks  # a sound gets a new track: the free one may be the music
            to = tl.free_track(tr.ed.seq, c.start, c.end, c.kind, len(tracks) if track.type == "audio" else tracks.index(track) + 1)
            if not to.clips and track.type == "audio":
                to.bus, to.name, to.gain_db = track.bus, track.name, track.gain_db
        to.clips.append(c)
        tl.sort(to)
        tr.say(f"{c.id} is on {to.id} now, because it would lie on {(b if c is a else a).id}")


def _pass(ed: Ed, want: Want, carriers: set[str], notes: list[str]) -> tuple[Warp, float, float]:
    """Put every clip where its words want it. Returns how the time of the main track changed, and the end before and after."""
    seq, h = ed.seq, 1 / ed.fps
    trip = Trip(ed, want, notes)
    main = tl.main_track(seq)
    was_end = seq.end()
    linked = {q.id for t in seq.tracks if t.type == "video" for c in t.clips for _, q in linked_sound(ed, c)}
    for t in seq.tracks:  # clips grouped with a tied one go with it
        for c in t.clips:
            if c.group and c.id not in linked and "start" not in want.get(c.id, {}) and c.id not in carriers:
                mate = next((q for u in seq.tracks for q in u.clips if q.group == c.group and "start" in want.get(q.id, {})), None)
                if mate:
                    want.setdefault(c.id, {})["start"] = max(0.0, c.start + want[mate.id]["start"] - mate.start)
    under = ed.beds()
    pts: list[tuple[float, float]] = []
    if main and main.type == "video" and not main.locked:
        carry = floor = 0.0
        for chain in _chains(main.clips, h):
            old = [*(c.start for c in chain), chain[-1].end]
            new = _points(trip, chain, snap(chain[0].start + carry, ed.fps), True, lambda t: t, [], floor)
            _put(trip, main, chain, new)
            pts += list(zip(old, new))
            carry, floor = new[-1] - old[-1], new[-1]
        _untangle(trip, main)
    changed = any(abs(a - b) > h / 2 for a, b in pts)

    def warp(t: float) -> float:
        """Where the picture that was seen at t is now. Just before a cut counts as belonging to the cut."""
        if not changed:
            return t
        if t <= pts[0][0]:
            return t + pts[0][1] - pts[0][0]
        for (a, x), (b, y) in zip(pts, pts[1:]):
            if a <= t < b:
                return max(x, y - (b - t)) if b - t < min(0.35, (b - a) / 2) else min(x + t - a, y)
        return t + pts[-1][1] - pts[-1][0]

    edges = [a for a, _ in pts] if changed else []
    beds: list[Clip] = []
    for t in list(seq.tracks):
        if t is main or t.locked:
            continue
        mine = [c for c in t.clips if c.id not in linked and c.id not in carriers]
        beds += [c for c in mine if c.id in under]
        mine = [c for c in mine if c.id not in under]
        if t.type == "audio":
            for c in mine:
                c.start = snap(max(0.0, want.get(c.id, {}).get("start", warp(c.start))), ed.fps)
                if "end" in want.get(c.id, {}):
                    _lengthen(trip, c, max(h, round(snap(want[c.id]["end"], ed.fps) - c.start, 6)))
        else:
            for chain in _chains(mine, h):
                new = _points(trip, chain, snap(warp(chain[0].start), ed.fps), False, warp, edges, 0.0)
                _put(trip, t, chain, new)
        _untangle(trip, t)
    end = max((c.end for t in seq.tracks for c in t.clips if c.enabled and c.id not in under), default=0.0)
    for c in beds:
        w = want.get(c.id, {})
        a = snap(w.get("start", warp(c.start) if c.start > h else c.start), ed.fps)
        b = w.get("end", end if abs(c.end - was_end) < 2.5 * h else warp(c.end))
        c.start = a
        size = max(h, round(snap(b, ed.fps) - a, 6))
        if c.kind == "audio" and size > c.duration:  # music only as far as the recording goes
            size = c.duration + tl.stretch(ed.doc, c, size - c.duration, ed.fps)
        c.duration = round(size, 6)
    for t in seq.tracks[:]:
        if any(c.id in under for c in t.clips) and not t.locked:
            tl.sort(t)
            for a, b in zip(t.clips, t.clips[1:]):  # a bed ends where the next clip on its track begins
                if a.id in under and a.end > b.start + 1e-4 and b.start - a.start >= h - 1e-6:
                    a.duration = round(b.start - a.start, 6)
            _untangle(trip, t)
    return warp, was_end, end


def _spots(ed: Ed, ls: list[Link]) -> tuple[list[Heard], dict[int, Spot]]:
    words = spoken.heard(ed.doc, ed.seq)
    return words, {n: s for n, q in enumerate(ls) if (s := spoken.again(words, q.tie, ed.fps, q.pos))}


def _off(q: Link, s: Spot) -> float:
    """Distance from the word. Up to half a frame of it is the frame grid."""
    return round(q.pos - max(0.0, s.t), 4)


def follow(ed: Ed, only: set[tuple[str, str]] | None = None) -> dict[str, Any]:
    """Bring tied moments back onto their words. only: just these; of the others, those that are on their word now stay on it and the
    rest count as plain times."""
    ed.followed = True
    seq, tol = ed.seq, 0.6 / ed.fps
    if only is not None:
        ls = spoken.links(seq)
        _, spots = _spots(ed, ls)
        only = only | {q.id for n, q in enumerate(ls) if n in spots and abs(_off(q, spots[n])) <= tol}
    pairs, cams, had = linked_pairs(ed), in_step(ed), hosts.look(seq)
    first: dict[tuple[str, str], float] = {}
    for q in spoken.links(seq):
        first.setdefault(q.id, q.pos)
    where = {c.id: (c.start, c.end) for t in seq.tracks for c in t.clips}
    notes: list[str] = []
    mine = lambda q: only is None or q.id in only  # noqa: E731
    for n in range(8):  # voice lines that wait for the words of another voice line
        words = spoken.heard(ed.doc, seq)
        carriers = {w.clip for w in words}
        late = None
        for q in spoken.links(seq, keys=False):
            if q.what == "start" and q.clip and q.clip.id in carriers and mine(q) and (tr := _track(seq, q.clip)).type == "audio" and not tr.locked:
                s = spoken.again(words, q.tie, ed.fps, q.pos)
                if s and s.clip != q.clip.id and abs(_off(q, s)) > tol:
                    late = (tr, q.clip, s)
                    break
        if late is None:
            break
        if n == 7:
            notes.append(f"{late[1].id} and the line it waits for are tied to each other in a circle; give one of them a plain time")
            break
        late[1].start = snap(max(0.0, late[2].t), ed.fps)
        tl.sort(late[0])
        tl.settle(late[0], ed.fps, notes, ed.beds())
    for _ in range(3):
        ls = spoken.links(seq)
        words, spots = _spots(ed, ls)
        carriers = {w.clip for w in words}
        want: Want = {}
        off = False
        for n, q in enumerate(ls):
            s = spots.get(n)
            if not s or not mine(q) or not q.clip or q.what not in ("start", "end"):
                continue
            if q.clip.id in carriers and (s.clip == q.clip.id or _track(seq, q.clip).type == "audio") and not _inside(seq, q.clip):
                continue
            here = abs(_off(q, s)) <= tol  # half a frame of rounding is no reason to move
            want.setdefault(q.clip.id, {})[q.what] = q.pos if here else snap(max(0.0, s.t), ed.fps)
            off = off or not here
        if not off:
            break
        warp, _, _ = _pass(ed, want, carriers, notes)
        tl.move_moments(seq, warp, follow=True)
    bring_along(ed, had, hosts.went(seq, had), {c.id for t in seq.tracks for c in t.clips if "start" in c.ties})
    _follow_picture(ed, pairs, None)
    _keep_step(ed, cams, had)
    _keys(ed, mine)
    return _report(ed, first, where, notes, mine)


def _track(seq: Sequence, c: Clip) -> Track:
    return next(t for t in seq.tracks if any(q is c for q in t.clips))


def _inside(seq: Sequence, c: Clip) -> bool:
    """A cut within one recording may move over its own words, because they do not move with it."""
    p = tl.prev_clip(_track(seq, c), c, seq.fps)
    return p is not None and _rolls(p, c)


def _keys(ed: Ed, mine: Callable[[Link], bool]) -> None:
    """Tied keyframes, fields and markers, once the clips are in place."""
    ls = spoken.links(ed.seq)
    _, spots = _spots(ed, ls)
    moved: set[int] = set()
    for n, q in enumerate(ls):
        s = spots.get(n)
        if not s or not mine(q):
            continue
        t = max(0.0, s.t)
        if q.key is not None:
            local = round(t - (q.clip.start if q.clip else 0.0), 6)
            if abs(local - q.key["t"]) > 1e-4:
                q.key["t"] = local
                moved.add(id(q.key))
        elif q.marker:
            q.marker.t = snap(t, ed.fps)
        elif q.clip and q.what not in ("start", "end"):
            spoken.field(q.clip, q.what, t)
    if moved:
        for o in [*spoken.whole_sequence(ed.seq), *(c for t in ed.seq.tracks for c in t.clips)]:
            for ks in spoken.tracks_of_keys(o):
                if any(id(k) in moved for k in ks):
                    _in_order(ks, 1 / ed.fps)


def _in_order(ks: list[dict[str, Any]], h: float) -> None:
    """Keyframes keep their order. Where a pair of words came so close that a move in and a move out would cross, they meet half way."""
    for i in range(1, len(ks)):
        if ks[i]["t"] <= ks[i - 1]["t"]:
            low = ks[i - 2]["t"] if i > 1 else ks[i]["t"] - h
            mid = max(low + h, (ks[i]["t"] + ks[i - 1]["t"]) / 2)
            ks[i - 1]["t"], ks[i]["t"] = round(mid, 6), round(mid + 1e-3, 6)


def _name(q: Link) -> dict[str, str]:
    if q.clip:
        c = q.clip
        says = (c.text.text if c.text else c.name or "").replace("\n", " ")[:32]
        return {"clip": c.id, **({"is": says} if says else {})}
    return {"marker": q.marker.name or q.marker.id} if q.marker else {"sequence": "animation"}


def _report(ed: Ed, first: dict[tuple[str, str], float], where: dict[str, tuple[float, float]], notes: list[str], mine: Callable[[Link], bool]) -> dict[str, Any]:
    ls = spoken.links(ed.seq)
    words, spots = _spots(ed, ls)
    moved, lost, off = [], [], []
    seen: set[tuple[str, str]] = set()
    still = 0
    for n, q in enumerate(ls):
        if q.id in seen or not mine(q):
            continue
        seen.add(q.id)
        s, was = spots.get(n), first.get(q.id, q.pos)
        what, word = ("keyframes", q.what[4:]) if q.key is not None else (q.what, q.tie.at)
        if not s:
            near = spoken.close(words, spoken.parse(q.tie.at).text)
            lost.append({**_name(q), "what": what, "word": word, "stays_at": round(q.pos, 2), **({"close": near[:2]} if near else {})})
            continue
        if abs(q.pos - was) > 0.5 / ed.fps:
            moved.append({**_name(q), "what": what, "word": word, "from": round(was, 2), "to": round(q.pos, 2), "by": round(q.pos - was, 2)})
        else:
            still += 1
        if abs(d := _off(q, s)) > 1.1 / ed.fps and not (q.clip and s.clip == q.clip.id):
            off.append({**_name(q), "what": what, "word": word, "is_at": round(q.pos, 2), "word_at": round(s.t, 2), "by": round(d, 2)})
        _refresh(q, s)
    tied = {q.clip.id for q in ls if q.clip and q.what in ("start", "end")}
    along = [c.id for t in ed.seq.tracks for c in t.clips if c.id not in tied and c.id in where and max(abs(c.start - where[c.id][0]), abs(c.end - where[c.id][1])) > 0.5 / ed.fps]
    ed.touched += [m["clip"] for m in moved if "clip" in m]
    out: dict[str, Any] = {"moved": moved[:60] if moved else "nothing: every tied edit is on its word" if still and not lost else "nothing"}
    if len(moved) > 60:
        out["more_moved"] = len(moved) - 60
    if still:
        out["already_in_place"] = still
    if along:
        out["moved_along"] = along if len(along) <= 20 else f"{len(along)} clips without a word of their own"
    for k, v in (("lost", lost), ("not_on_word", off)):
        if v:
            out[k] = v[:30]
    if notes:
        out["notes"] = notes[:12]
    return out


def _refresh(q: Link, s: Spot) -> None:
    """The tie remembers its new surroundings, and which one of several it is."""
    t = spoken.tie_of(s)
    if q.key is not None:
        q.key["word"], q.key["near"] = t.at, t.near
    else:
        q.tie.at, q.tie.near = t.at, t.near


# --------------------------------------------------------------------------- after every edit


Seen = dict[str, dict[tuple[str, str], tuple[float, float, float | None, str, tuple[float, float]]]]


def _where(doc: Project, seq: Sequence) -> dict[tuple[str, str], tuple[float, float, float | None, str, tuple[float, float]]]:
    """(place, distance from the word, place of the word, what is said) of each tie."""
    ls = spoken.links(seq)
    if not ls:
        return {}
    ed = Ed(doc, seq)
    _, spots = _spots(ed, ls)
    return {q.id: (q.pos, _off(q, s), s.t - s.ref.off, s.said, s.span) if (s := spots.get(n)) else (q.pos, 0.0, None, "", (0.0, 0.0)) for n, q in enumerate(ls)}


def whereabouts(doc: Project) -> Seen:
    """Where all ties and their words are, to compare with after a change."""
    return {s.id: w for s in doc.sequences.values() if (w := _where(doc, s))}


def _parents_first(doc: Project) -> list[Sequence]:
    inside = {c.sequence for s in doc.sequences.values() for t in s.tracks for c in t.clips if c.sequence}
    return sorted(doc.sequences.values(), key=lambda s: s.id in inside)


def catch_up(doc: Project, was: Seen, grab: Any = None) -> tuple[dict[str, Any], list[str]]:
    """After a change: edits whose word has moved go with it. A clip that was moved away from a word that stayed is only
    reported; markers, camera moves and hidden captions go back to it."""
    out: dict[str, Any] = {}
    warn: list[str] = []
    for seq in _parents_first(doc):
        now, tol = _where(doc, seq), 0.6 / seq.fps
        if not now:
            continue
        old = was.get(seq.id, {})
        go, away, gone = set(), [], []
        loose = {"sequence", *(m.id for m in seq.markers)}
        for k, (pos, off, word, text, span) in now.items():
            # the second half of a clip that was cut has a new id and the tie of the first: its word did not move
            before = old.get(k) or next((v for q, v in old.items() if q not in now and q[1] == k[1] and v[3] == text and abs(v[4][0] - span[0]) <= tol), None)
            if word is None:
                if before is None or before[2] is not None:
                    gone.append(k)
                continue
            if abs(off) <= tol:
                continue
            if before is None or before[2] is None or abs(before[2] - word) > tol:
                go.add(k)
            elif abs(before[1]) <= tol:
                if k[0] in loose or k[1].startswith("captions."):  # nobody moved it by hand: a cut took it along
                    go.add(k)
                else:
                    away.append((k, off, pos))
        name = "" if len(doc.sequences) == 1 else f" in {seq.id}"
        if go:
            ed = Ed(doc, seq, grab=grab)
            r = follow(ed, go)
            r.pop("already_in_place", None)
            if isinstance(r["moved"], list) or "lost" in r or "not_on_word" in r:
                out[seq.id] = r
            warn += ed.warnings
        for (who, what), off, _ in away[:6]:
            warn.append(f"{who}{name}: its {what if not what.startswith('key') else 'keyframe'} is now {abs(off):.2f}s {'after' if off > 0 else 'before'} the word it is tied to. op follow_words puts it back, op untie_words lets it go")
        if gone:
            said = sorted({_tie_text(seq, k) for k in gone})
            warn.append(f"{len(gone)} tied edits{name} have lost their word ({', '.join(said[:6])}): it is no longer spoken. They stay where they are and follow again when it is back")
    return (out[next(iter(out))] if len(out) == 1 and len(doc.sequences) == 1 else out), warn


def _tie_text(seq: Sequence, k: tuple[str, str]) -> str:
    return next((q.tie.at for q in spoken.links(seq) if q.id == k), "?")


@contextlib.contextmanager
def kept(st: Any, label: str) -> Iterator[dict[str, Any]]:
    """Around a change of transcripts: ties learn corrected spellings, and edits follow words that got other times."""
    was = whereabouts(st.doc)
    out: dict[str, Any] = {}
    yield out
    if not was:
        return
    with st.edit(label) as doc:
        for seq in doc.sequences.values():
            if seq.id in was:
                _respell(doc, seq, was[seq.id])
        moved, warn = catch_up(doc, was)
    if moved:
        out["followed"] = moved
    if warn:
        out["warnings"] = warn


def _respell(doc: Project, seq: Sequence, was: dict[tuple[str, str], tuple[float, float, float | None, str, tuple[float, float]]]) -> None:
    """The recording is the same, only the text of its transcript changed: what is now written at that moment is the same word."""
    words = spoken.heard(doc, seq)
    for q in spoken.links(seq):
        old = was.get(q.id)
        if not old or old[2] is None or spoken.again(words, q.tie, seq.fps, q.pos):
            continue
        a, b = old[4]
        here = [n for n, w in enumerate(words) if a - 0.02 <= (w.t0 + w.t1) / 2 <= b + 0.02]
        if here:
            r = spoken.parse(q.tie.at, seq.fps)
            text = " ".join(words[n].text for n in here).strip(".,!?;:…\"“”„ ")
            _refresh_to(q, words, spoken.Ref(text, None, r.edge, r.off), here[0], here[-1] + 1)


def _refresh_to(q: Link, words: list[Heard], r: spoken.Ref, i: int, j: int) -> None:
    hits = spoken._hits(words, r.text)
    n = hits.index((i, j)) + 1 if (i, j) in hits else 1
    _refresh(q, spoken._spot(words, r, i, j, n, len(hits)))


# --------------------------------------------------------------------------- another take of a voice


def is_voice(ed: Ed, t: Track, c: Clip, a: Asset) -> bool:
    """A sound clip that says something, about to say it from another recording."""
    old = ed.doc.assets.get(c.asset or "")
    said = lambda x: x is not None and ("voice" in x.tags or tx.path_for(ed.doc, x.id).exists())  # noqa: E731
    return t.type == "audio" and c.kind == "audio" and t.bus != "music" and not c.retime.loop and a.duration > 0 and not {"sfx", "music"} & {*a.tags} and (said(a) or said(old))


def _same_words(ed: Ed, c: Clip, a: Asset) -> tuple[float, float] | None:
    """The part of the new recording that says what this clip says now."""
    old, new = tx.load(ed.doc, c.asset or ""), tx.load(ed.doc, a.id)
    if not new or not new["words"]:
        return None
    nw = new["words"]
    lo, hi = tl.source_range(c)
    ow = old["words"] if old else []
    mine = [n for n, w in enumerate(ow) if lo <= (w["t0"] + w["t1"]) / 2 <= hi]
    first, last = 0, len(nw) - 1
    before = after = 0.12
    if mine:
        blocks = SequenceMatcher(None, [spoken.plain(w["text"]) for w in ow], [spoken.plain(w["text"]) for w in nw], autojunk=False).get_matching_blocks()
        pair = {m.a + k: m.b + k for m in blocks for k in range(m.size)}
        got = [n for n in mine if n in pair]
        if not got:
            if len(mine) < len(ow):
                return None
        else:  # words that were said differently lie between or beside those that match
            first = max(0, pair[got[0]] - (got[0] - mine[0])) if mine[0] else 0
            last = min(len(nw) - 1, pair[got[-1]] + (mine[-1] - got[-1])) if mine[-1] < len(ow) - 1 else len(nw) - 1
        before, after = max(0.0, ow[mine[0]]["t0"] - lo), max(0.0, hi - ow[mine[-1]]["t1"])
    p = nw[first - 1]["t1"] if first else 0.0
    q = nw[last + 1]["t0"] if last + 1 < len(nw) else a.duration
    s = max(p if first else 0.0, nw[first]["t0"] - min(0.3, before))
    e = min(q, nw[last]["t1"] + min(0.5, max(0.03, after)))
    return s, max(e, s + 0.05)


def new_take(ed: Ed, t: Track, c: Clip, a: Asset, src: float | None, ripple: bool | None) -> Clip:
    """Put another recording of a line in place of the old one, at its own speed: the clip becomes as long as the new take."""
    span = _same_words(ed, c, a)
    s, e = (src, a.duration) if src is not None else span or (0.0, a.duration)
    n = c.model_copy(deep=True)
    n.asset, n.src_in, n.name = a.id, round(s, 6), c.name if c.name and c.name != getattr(ed.doc.assets.get(c.asset or ""), "name", None) else a.name
    n.retime.ramp = n.retime.remap = n.retime.freeze = None
    n.duration = max(1 / ed.fps, snap((e - s) / n.retime.speed, ed.fps))
    if n.duration * n.retime.speed > a.duration - s + 1e-6:
        n.duration = max(1 / ed.fps, round(n.duration - 1 / ed.fps, 6))
    n.audio.fade_in, n.audio.fade_out = min(n.audio.fade_in, n.duration / 3), min(n.audio.fade_out, n.duration / 3)
    t.clips[next(i for i, q in enumerate(t.clips) if q is c)] = n
    later = [q for q in t.clips if q.start >= c.end - 1e-4 and q is not n]
    by = round(n.duration - c.duration, 6)
    tied = any(spoken.links(s2, keys=False) for s2 in (ed.seq,))
    if later and abs(by) > 1e-6 and (tied if ripple is None else ripple):
        tl.shift_track(t, c.end - 1e-4, by, ed.fps, {n.id})
    elif later and n.end > (nxt := min(q.start for q in later)) + 1e-4:
        tl.shift_track(t, c.end - 1e-4, round(n.end - nxt, 6), ed.fps, {n.id})
        ed.warn(f"The new take is {by:.2f}s longer, so the later lines on {t.id} start {n.end - nxt:.2f}s later")
    elif later and abs(by) > 0.15 and ripple is None:
        ed.warn(f"The new take is {abs(by):.2f}s {'shorter' if by < 0 else 'longer'}; the later lines on {t.id} stay where they are, because no edit here is tied to a word. Undo, run op tie_to_words, and replace again: then lines and pictures move along")
    tl.sort(t)
    return n


# --------------------------------------------------------------------------- operations


@op("words")
def follow_words(ed: Ed, clip: Ref | None = None) -> dict[str, Any]:
    """Put every edit that was timed with a spoken word ("@publish") back on that word: cuts, clips, zooms, keyframes, sounds, titles, markers.
    Happens by itself after an edit that changes the speech; run it after moving things away by hand. The voice sets the clock and stays.
    Clips without a word of their own go with the picture under them. Answers what moved by how much and which words are gone.
    clip: only these."""
    ids = {c.id for _, c in ed.select(clip)} if clip is not None else None
    if not spoken.links(ed.seq):
        ed.warn('Nothing here is tied to a word. Give times as "@word", or tie what is there with op tie_to_words')
    return follow(ed, {q.id for q in spoken.links(ed.seq) if q.clip and q.clip.id in ids} if ids is not None else None)


@op("words")
def tie_to_words(ed: Ed, clip: Ref = "all", reach: float = 1.0, keys: bool = True) -> dict[str, Any]:
    """Tie finished edits to the speech without moving anything: every start gets the nearest spoken word and its distance to it, overlays also
    their end, and with keys=true the zooms inside clips. Sounds and short marks stay with the title or picture they belong to, so a click stays on the
    click. Do this before replacing or shortening a voice in a video that was timed in seconds. reach: how many seconds away a word may be."""
    from ..core.errors import UserError

    words = spoken.heard(ed.doc, ed.seq)
    if not words:
        spoken.seq_time(ed.doc, ed.seq, "@speech")
    if not 0 < reach <= 10:
        raise UserError("reach must be between 0 and 10 seconds")
    carriers = {w.clip for w in words}
    main = tl.main_track(ed.seq)
    under = ed.beds()
    linked = {q.id for t in ed.seq.tracks if t.type == "video" for c in t.clips for _, q in linked_sound(ed, c)}
    ends = [(w.t0, "start", n) for n, w in enumerate(words)] + [(w.t1, "end", n) for n, w in enumerate(words)]

    def nearest(t: float, far: float) -> Tie | None:
        d, at, edge, n = min((abs(p - t) + (0.03 if e == "end" else 0.0), p, e, n) for p, e, n in ends)
        if abs(at - t) > far:
            return None
        text = words[n].text.strip(".,!?;:…\"“”„ ")
        hits = spoken._hits(words, text)
        if (n, n + 1) not in hits:
            return None
        s = spoken._spot(words, spoken.Ref(text, None, edge), n, n + 1, hits.index((n, n + 1)) + 1, len(hits))
        return spoken.tie_of(s, round(t - at, 6))

    done, along, left, moves = 0, 0, [], 0
    brief = lambda t, c: t is not main and (t.type == "audio" or c.duration < 0.8)  # noqa: E731
    picked = sorted(ed.select(clip), key=lambda q: 0 if q[0] is main else 2 if brief(*q) else 1)
    for t, c in picked:
        if c.id in carriers or c.id in linked or c.id in under:
            continue
        if brief(t, c) and not c.ties and main and any("start" in q.ties for q in main.clips):
            shown = [q for u in ed.seq.tracks if u.type == "video" and u is not main for q in u.clips if q is not c and "start" in q.ties and abs(q.start - c.start) < 0.15]
            if shown:  # the pop of a title belongs to the title
                q = min(shown, key=lambda q: abs(q.start - c.start))
                c.ties["start"] = Tie(at=spoken.nudge(q.ties["start"].at, c.start - q.start, ed.fps), near=q.ties["start"].near)
                done += 1
            else:
                along += 1
            continue
        hit = c.ties.get("start") or (nearest(c.start, reach) if c.start > 0.5 / ed.fps else None)
        if hit:
            c.ties["start"] = hit
            done += 1
        elif c.start > 0.5 / ed.fps:
            left.append(c.id)
        last = t is main and c.end >= max(q.end for q in t.clips) - 1e-6
        if t.type == "video" and (t is not main or last) and "end" not in c.ties and (e := nearest(c.end, max(reach, 3.0) if last else reach)):
            c.ties["end"] = e
        if keys and c.kind in (*tl.MEDIA, "image") and t.type == "video":
            moves += _tie_moves(c, lambda q: nearest(q, reach), ed.fps)
        ed.touched.append(c.id)
    for m in ed.seq.markers:
        if clip == "all" and m.kind != "beat" and not m.tie:
            m.tie = nearest(m.t, reach)
    if not done and not moves:
        raise UserError("No edit has a spoken word near enough", f"The nearest must be within reach={reach:g} s")
    return {"tied": done, "zooms": moves, **({"go_with_the_picture": along} if along else {}), **({"no_word_near": left[:20]} if left else {}), "next": "Change the voice; the edits follow by themselves, op follow_words does it by hand"}


def _tie_moves(c: Clip, nearest: Callable[[float], Tie | None], fps: float) -> int:
    """Camera moves inside a clip: keyframes close together are one move and get one word, so the move keeps its speed."""
    n = 0
    owners = [c.transform, *([c.view] if c.view else [])]
    lists = [ks for o in owners for ks in spoken.tracks_of_keys(o)]
    times = sorted({k["t"] for ks in lists for k in ks if "word" not in k and 0.3 < k["t"] < c.duration - 1.5 / fps})
    groups: list[list[float]] = []
    for t in times:
        if groups and t - groups[-1][0] <= 0.95:
            groups[-1].append(t)
        else:
            groups.append([t])
    for g in groups:
        tie = nearest(c.start + g[0])
        if not tie:
            continue
        n += 1
        for ks in lists:
            for k in ks:
                if "word" not in k and k["t"] in g:
                    k["word"], k["near"] = spoken.nudge(tie.at, k["t"] - g[0], fps), tie.near
    return n


@op("words")
def untie_words(ed: Ed, clip: Ref = "all") -> dict[str, Any]:
    """Let edits go from their words: they keep the time they have now and no longer follow the voice."""
    n = 0
    for _, c in ed.select(clip):
        n += len(c.ties) + sum(1 for _ in spoken.keys_in(c))
        spoken.loosen(c)
        ed.touched.append(c.id)
    if clip == "all":
        for m in ed.seq.markers:
            n += m.tie is not None
            m.tie = None
        for o in spoken.whole_sequence(ed.seq):
            for k in list(spoken.keys_in(o)):
                k.pop("word", None)
                k.pop("near", None)
                n += 1
    return {"untied": n}

