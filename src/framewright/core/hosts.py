"""Clips that hang on another clip: a mark drawn on a recording, a child of a controller, an overlay told to travel with a shot, a clip cut out by
another one, the sound of a tap, the camera beside a screen recording. Who hangs on whom, and what becomes of them when the other clip is moved, split,
copied or taken away."""

from __future__ import annotations

import re
from collections.abc import Iterable, Set
from dataclasses import dataclass
from typing import Any

from .errors import UserError
from .model import Clip, Sequence, Track, new_id

EPS = 1e-4
SOUND = "clicks of "  # the note of a sound that belongs to what happens in a clip


def refs(c: Clip) -> dict[str, str]:
    """The clips this one hangs on: {how: id}."""
    out: dict[str, str] = {}
    if c.follow and c.follow.get("clip"):
        out["follow"] = str(c.follow["clip"])
    if c.parent:
        out["parent"] = c.parent
    if c.shot and c.shot != "none":
        out["shot"] = c.shot
    if c.matte and c.matte.clip:
        out["matte"] = c.matte.clip
    if c.beside:
        out["beside"] = c.beside
    if c.note and c.note.startswith(SOUND):
        out["sound"] = c.note[len(SOUND) :]
    return out


def hang(c: Clip, how: str, on: str) -> None:
    if how == "follow":
        c.follow = {**(c.follow or {}), "clip": on}
    elif how == "matte":
        assert c.matte
        c.matte.clip = on
    elif how == "sound":
        c.note = SOUND + on
    else:
        setattr(c, how, on)


def marks(c: Clip) -> bool:
    """Whether the clip marks a moment of another clip: without that moment there is nothing to mark."""
    return not {"follow", "sound"}.isdisjoint(refs(c))


def _alike(a: Clip, b: Clip) -> bool:
    """Two pieces of one clip, or two clips that show the same recording."""
    same = a.kind == b.kind and a.asset == b.asset and a.sequence == b.sequence
    return same and (bool(a.asset or a.sequence) or bool(a.name) and a.name == b.name)


def shown(seq: Sequence, ref: str, c: Clip, T: float) -> tuple[Track, Clip] | None:
    """The clip that ``c`` hangs on, at sequence time T. When that was cut in pieces, the piece on screen."""
    hit = seq.find(ref)
    if hit is None or on_screen(hit[1], T) or not c.start - EPS <= T < c.end - EPS:
        return hit
    piece = next((q for q in hit[0].clips if on_screen(q, T) and q.enabled and _alike(hit[1], q)), None)
    return (hit[0], piece) if piece else hit


def on_screen(c: Clip, T: float) -> bool:
    return c.start - EPS <= T < c.end - EPS


def family(seq: Sequence, ids: Iterable[str]) -> set[str]:
    """These clips, all that hang on them, and all they hang on."""
    out = {*ids}
    pairs = [(c.id, ref) for t in seq.tracks for c in t.clips for ref in refs(c).values() if seq.find(ref)]
    while more := {x for p in pairs for x in p if not out.isdisjoint(p)} - out:
        out |= more
    return out


def renamed(seq: Sequence, names: dict[str, str]) -> Sequence:
    """The sequence with other clip ids, everywhere one is named: on the clip, on what hangs on it, in expressions."""
    if not names:
        return seq.model_copy(deep=True)
    said = re.compile(r"(clip\(\s*[\"'])(" + "|".join(map(re.escape, names)) + r")(?=[\"'])")

    def walk(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: said.sub(lambda m: m[1] + names[m[2]], v) if k == "expr" and isinstance(v, str) else walk(v) for k, v in o.items()}
        return [walk(v) for v in o] if isinstance(o, list) else o

    s = Sequence.model_validate(walk(seq.model_dump(mode="json")))
    for t in s.tracks:
        for c in t.clips:
            c.id = names.get(c.id, c.id)
            for how, ref in refs(c).items():
                if ref in names:
                    hang(c, how, names[ref])
    return s


# --------------------------------------------------------------------------- after an edit


@dataclass(frozen=True)
class Seen:
    """What has to be known about a clip once it is gone."""

    track: str
    row: int
    kind: str
    asset: str | None
    sequence: str | None
    name: str | None
    start: float
    end: float
    refs: dict[str, str]
    group: str | None
    first: tuple[Any, ...]

    def like(self, c: Clip) -> bool:
        return (self.kind, self.asset, self.sequence, self.name) == (c.kind, c.asset, c.sequence, c.name)


    def shows(self, c: Clip, T: float, at: float) -> bool:
        """Whether a clip shows at a time what this one showed at another."""
        a = _first(c)
        return len(a) == len(self.first) == 3 and a[1:] == self.first[1:] and abs(a[0] + (T - c.start) * a[1] - self.first[0] - (at - self.start) * a[1]) < 0.02 * a[1]

    def rest(self, x: Clip, c: Clip, at: float) -> bool:
        """Whether c is what this clip showed from ``at`` on, now that x is left of it."""
        lost = at - self.start - x.duration  # so much went from between the two
        return lost > -EPS and self.shows(c, c.start, at) if len(self.first) == 3 else abs(lost) < EPS and len(_first(c)) == 1


def _first(c: Clip) -> tuple[Any, ...]:
    """The same before and after an edit when the clip still begins with the same moment of what it shows."""
    r = c.retime
    runs = c.kind in ("video", "audio", "sequence", "compare") and r.freeze is None and r.remap is None and not r.reverse
    return (round(c.src_in, 4), r.speed, bool(r.ramp)) if runs else (round(c.duration, 4),)


def _seen(t: Track, c: Clip, row: int = 0) -> Seen:
    return Seen(t.id, row, c.kind, c.asset, c.sequence, c.name, c.start, c.end, refs(c), c.group, _first(c))


def look(seq: Sequence) -> dict[str, Seen]:
    return {c.id: _seen(t, c, i) for i, t in enumerate(seq.tracks) for c in t.clips}


Far = dict[str, list[tuple[float, float, float]]]  # clip: what was seen of it from .. to went so far


def went(seq: Sequence, was: dict[str, Seen]) -> Far:
    """The clips that are at another time now, and how far that is. One that was only cut at its start stayed where it was; of one that was cut in two
    the later part may have gone alone."""
    out: Far = {}
    here = {c.id: c for t in seq.tracks for c in t.clips}
    for i, s in was.items():
        c = here.get(i)
        if c and abs(c.start - s.start) > EPS and _first(c) == s.first:
            out[i] = [(s.start, s.end, c.start - s.start)]
    for t in seq.tracks:
        for c in t.clips if any(q.id not in was for q in t.clips) else []:
            for i, s in was.items() if c.id not in was else []:
                x, at = here.get(i), s.end - c.duration  # where the later part began before
                if x and s.track == t.id and s.like(c) and at > s.start + EPS and abs(c.start - at) > EPS and s.rest(x, c, at):
                    out.setdefault(i, []).append((at, s.end, c.start - at))
                    if len(out[i]) > 1:
                        a, _, d = out[i][0]
                        out[i][0] = a, at, d
    return out


def held(seq: Sequence, was: dict[str, Seen], but: Set[str]) -> Far:
    """The clips that are whole after time went away around them, and how far they went, which may be nowhere."""
    now = ((c, was[c.id]) for t in seq.tracks for c in t.clips if c.id in was and c.id not in but)
    return {c.id: [(s.start, s.end, c.start - s.start)] for c, s in now if _first(c) == s.first and abs(c.duration - s.end + s.start) < EPS}


def riders(was: dict[str, Seen], far: Far, but: Set[str] = frozenset()) -> dict[str, float]:
    """Who goes along with clips that go so far: what hangs on them, or is grouped with them and lies above them or is their sound, and begins while they are on screen.
    What only lies there by chance stays, and so does what a controller (kind null) moves. but: clips with a place of their own."""
    out: dict[str, float] = {}
    host_of = lambda i: next((ref for how, ref in was[i].refs.items() if how in ("follow", "sound")), None)  # noqa: E731
    todo = far = {i: d for i, d in far.items() if i in but or host_of(i) not in far}  # a mark goes as far as its clip, whatever moved it
    while todo:
        more: dict[str, float] = {}
        mates: dict[str, list[str]] = {}
        for k in todo:
            if g := was[k].group:
                mates.setdefault(g, []).append(k)
        for i, s in was.items():
            if i in far or i in out or i in but:
                continue
            on = [ref for how, ref in s.refs.items() if ref in todo and not (how == "parent" and was[ref].kind == "null")]
            on += [k for k in mates.get(s.group or "", []) if was[k].row < s.row]
            d = next((d for k in on for a, b, d in todo[k] if a - EPS <= s.start < b - EPS), None)
            if d is not None:
                more[i] = d
        out |= more
        todo = {i: [(was[i].start, was[i].end, d)] for i, d in more.items()}
    return out


def along(seq: Sequence, was: dict[str, Seen], far: Far, but: Set[str] = frozenset(), over: dict[str, Track] | None = None) -> tuple[dict[str, float], list[str]]:
    """After clips went so far: bring along who goes with them and is still where it was; a whole mark also when something else moved it, because it
    belongs to a moment of its clip. over: tracks that some have to be above from now on. Returns who went how far, and what the user should know."""
    from .timeline import seat
    from .timecode import snap

    here = {c.id: (t, c) for t in seq.tracks for c in t.clips}
    notes: list[str] = []
    go: list[tuple[Track, Clip, float]] = []
    for i, d in riders(was, far, but).items():
        if i not in here:
            continue
        t, c = here[i]
        off = abs(c.start - was[i].start - d) > 0.5 / seq.fps and abs(c.duration - was[i].end + was[i].start) < EPS
        if abs(c.start - was[i].start) > EPS and not (marks(c) and off) or abs(d) < EPS and not off and c.id not in (over or {}):
            continue
        if t.locked:
            notes.append(f"{_who(c)} stays on the locked track {t.id}, and the clip it belongs to went {d:+.2f}s")
        else:
            go.append((t, c, d))
    for t, c, d in go:
        t.clips = [q for q in t.clips if q is not c]
        c.start = snap(max(0.0, was[c.id].start + d), seq.fps)
    out: dict[str, float] = {}
    for t, c, d in sorted(go, key=lambda x: x[1].start):
        on = [hit for how, ref in refs(c).items() if how in ("follow", "sound") and (hit := seq.find(ref))]
        if any(c.start >= q.end - EPS and not any(on_screen(x, c.start) and _alike(q, x) for x in u.clips) for u, q in on):
            notes.append(hidden(c))
            continue
        to = seat(seq, t, c, (over or {}).get(c.id))
        if to is not t and not (over or {}).get(c.id):
            notes.append(f"{_who(c)} is on {to.id} now: it went along with its clip, and {t.id} is taken there")
        out[c.id] = d
    return out, notes


def unmark(seq: Sequence, on: set[str], a: float, b: float) -> list[str]:
    """The clips ``on`` are about to be hidden from a to b: marks on moments in that time go with them. One that is seen before or after
    that keeps this part. Returns what the user should know."""
    from .timeline import head_cut

    notes = []
    last = {c.id: c.end for t in seq.tracks for c in t.clips if c.id in on}
    for t in seq.tracks:
        for c in [] if t.locked or b - a <= EPS else list(t.clips):
            end = max((last.get(ref, 0.0) for ref in refs(c).values()), default=0.0) if marks(c) else 0.0  # a mark may last a little longer than its clip
            if a - EPS <= c.start < end - EPS and min(c.end, end) <= b + EPS:
                t.clips = [q for q in t.clips if q is not c]
                notes.append(hidden(c))
            elif a - EPS <= c.start < b - EPS and b < end - EPS:
                t.clips[t.clips.index(c)] = head_cut(c, b - c.start, seq.fps)
            elif c.start < a - EPS and a + EPS < min(c.end, end) <= b + EPS:
                c.duration = round(a - c.start, 6)
    return notes


def part(seq: Sequence, cut: Set[str], halves: list[Clip], t: float) -> None:
    """Grouped clips were cut at t: the later halves become a group of their own, with what hangs on them from there on. A group that has other
    members too stays one."""
    every = [c for tr in seq.tracks for c in tr.clips]
    ids = cut | {c.id for c in halves}
    for g in {c.group for c in halves if c.group}:
        rest = [c for c in every if c.group == g and c.id not in ids]
        if all(not ids.isdisjoint(refs(c).values()) for c in rest):
            new = new_id("g")
            for c in [*(h for h in halves if h.group == g), *(c for c in rest if c.start >= t - EPS)]:
                c.group = new


def _who(c: Clip) -> str:
    return f"{c.id} ({c.name})" if c.name else c.id


def hidden(c: Clip) -> str:
    return f"{_who(c)} marked a moment that is not shown any more, and went with it"


def settle(seq: Sequence, was: dict[str, Seen]) -> list[str]:
    """After an edit: what hung on a clip that was split hangs on the piece under it, and what hung on a clip that is gone goes with it.
    was: look() before the edit. Returns what the user should know."""
    from .timeline import head_cut

    notes: list[str] = []
    left: set[str] = set()  # nothing can be done about these: their track is locked
    while True:
        here = {c.id: (t, c) for t in seq.tracks for c in t.clips}
        lost: list[tuple[Track, Clip, str]] = []
        for t, c in here.values():
            for how, ref in refs(c).items():
                if c.id in left or ref in here and on_screen(here[ref][1], c.start):
                    continue
                if ref not in here and ref not in was:
                    if c.id in was and was[c.id].refs.get(how) == ref:  # it hung on nothing already before
                        continue
                    if len(named := [q for _, q in here.values() if q.name == ref and q is not c]) == 1:
                        hang(c, how, named[0].id)
                        continue
                    raise UserError(f"{c.id} is to hang on {ref!r}, and there is no such clip here", f"{how} takes the id or the name of a clip in the same sequence" + (f"; {len(named)} are called that" if named else ""))
                host = was.get(ref) or _seen(*here[ref])
                near = [q for u in seq.tracks if u.id == host.track for q in u.clips if q.id != ref and host.like(q) and (how != "beside" or q.id not in was)]  # a camera runs with one piece
                if ref in here:  # a piece that was cut off it just now, or another part of the recording that took over this moment
                    old = was.get(c.id)
                    went = old is not None and host.start - EPS <= old.start < host.end - EPS and bool(host.asset or host.sequence)
                    new = next((q for q in near if (went or q.id not in was) and on_screen(q, c.start)), None)
                else:
                    if marks(c):  # over an older part of the same recording it only stays when that shows the same moment
                        near = [q for q in near if q.id not in was or host.shows(q, max(q.start, c.start), max(q.start, c.start))]
                    new = max((q for q in near if min(q.end, c.end) - max(q.start, c.start) > EPS), key=lambda q: min(q.end, c.end) - max(q.start, c.start), default=None)
                if new:
                    hang(c, how, new.id)
                    if ref not in here and marks(c) and new.start > c.start + EPS:
                        t.clips[t.clips.index(c)] = head_cut(c, new.start - c.start, seq.fps)
                elif ref not in here:
                    lost.append((t, c, how))
        if not lost:
            return notes
        for t, c, how in lost:
            who = _who(c)
            if how == "parent":
                c.parent = None
                notes.append(f"{who} lost its parent")
            elif how == "matte":
                c.matte = None
                notes.append(f"{who} lost its matte")
            elif how == "shot":
                c.shot = None
            elif t.locked:
                left.add(c.id)
                notes.append(f"{who} stays on the locked track {t.id}, but the clip it belongs to is gone")
            else:
                t.clips = [q for q in t.clips if q is not c]
                notes.append(f"{who} went with the clip it belonged to")


def missing(seq: Sequence) -> list[tuple[Clip, str]]:
    """Clips drawn on a clip that does not exist, and its id."""
    have = {c.id for t in seq.tracks for c in t.clips}
    return [(c, ref) for t in seq.tracks for c in t.clips for how, ref in refs(c).items() if how == "follow" and ref not in have]
