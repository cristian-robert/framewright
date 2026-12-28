"""Edit operations. Each is one function; its signature and docstring are the agent-facing contract."""

from __future__ import annotations

import inspect
import difflib
import json
import traceback
import types
import typing
from collections.abc import Callable, Collection, Set
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, ValidationError, create_model

from ..core import hosts, spoken
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Asset, Clip, Marker, Project, Sequence, TextSpec, Track, explain, new_id
from ..core.retime import clip_time, source_span, source_time
from ..core.timecode import even, fmt, footage_rate, parse_time, snap, timeline_rate
from . import values


MAIN = "main"  # selector for the clips of the main track
SELECTORS = ("track", "kind", "at", "group", "asset", "label", "name", "from", "to")


@dataclass
class Ed:
    """What an operation works with."""

    doc: Project
    seq: Sequence
    warnings: list[str] = field(default_factory=list)
    touched: list[str] = field(default_factory=list)
    grab: Callable[[Project, str, list[float], int], list[Any]] | None = None  # renders frames, for operations that must look
    spots: dict[str, spoken.Spot] = field(default_factory=dict)  # the words this operation was given, where they were when it began
    followed: bool = False  # it put tied edits back on their words
    known: Callable[[], set[tuple[str, str]]] = lambda: set()  # wrong values that were in the project before this edit
    last: list[Callable[[Ed], None]] = field(default_factory=list)  # done once, when every operation of the batch has run
    files: dict[Path, str | None] = field(default_factory=dict)  # written, or deleted where None, only when the whole edit is kept
    made: list[Path] = field(default_factory=list)  # written already, and taken away again when the edit is not kept
    rides: dict[str, float | None] = field(default_factory=dict)  # how far clips went along with others in this edit; None: moved by name, and nothing else moves them

    @property
    def fps(self) -> float:
        return self.seq.fps

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    @property
    def look(self) -> values.Look:
        return values.Look(self.doc, self.seq.width, self.seq.height, max(0.05, self.seq.end()), self.fps)

    def time(self, v: Any, dur: float | None = None) -> float:
        """A moment on the sequence, on a frame."""
        if spoken.is_word(v):
            return snap(max(0.0, self.said(v).t), self.fps)
        return snap(parse_time(v, self.fps, self.seq.end() if dur is None else dur), self.fps)

    def said(self, v: str) -> spoken.Spot:
        """The spoken word a time names."""
        if v not in self.spots:
            words = spoken.heard(self.doc, self.seq)
            if not words:
                spoken.seq_time(self.doc, self.seq, v)
            self.spots[v] = spoken.find(words, v, self.fps, "on this timeline")
        return self.spots[v]

    def local(self, v: Any, c: Clip) -> float:
        """A moment inside a clip, in clip seconds. A word is looked up on the timeline."""
        if not spoken.is_word(v):
            return parse_time(v, self.fps, c.duration)
        t = self.said(v).t
        if not c.start - 0.05 <= t <= c.end + 0.05:
            raise UserError(f"{v} is said at {fmt(t)}, when {c.id} is not on screen ({fmt(c.start)}-{fmt(c.end)})", "Name a word spoken during the clip, or the clip that is there: clip=\"at:" + str(v) + "\"")
        return round(t - c.start, 6)

    def on_word(self, v: Any, base: float, off: float = 0.0) -> dict[str, Any]:
        """The time fields of a keyframe: its time, and the word it is tied to. base: where the keyframe's time counts from."""
        if not spoken.is_word(v):
            return {}
        s = self.said(v)
        return {"t": round(max(0.0, s.t) + off - base, 6), "word": spoken.tie_of(s, off).at, "near": s.near}

    def length(self, v: Any, start: float, dur: float | None = None) -> float:
        """A length in seconds. A word as length means: until that word, and "end" (also "end-0.5") until the end of the film."""
        if dur is None and isinstance(v, str) and v.strip().lower().startswith("end"):
            d = parse_time(v.strip().lower(), self.fps, self.seq.end()) - start
            if d <= 0:
                raise UserError(f"{v} is at {fmt(d + start)}, before the clip starts ({fmt(start)})", "As a length, end means: until the end of the film")
            return d
        if not spoken.is_word(v):
            return parse_time(v, self.fps, self.seq.end() if dur is None else dur)
        d = self.said(v).t - start
        if d <= 0:
            raise UserError(f"{v} is at {fmt(self.said(v).t)}, before the clip starts ({fmt(start)})", "As a length, a word means: until that word is said")
        return d

    def source(self, v: Any, a: Asset, fps: float | None = None, dur: float | None = None) -> float:
        """A moment in a media file. A word is looked up in that file's own transcript."""
        if spoken.is_word(v):
            return max(0.0, spoken.find(spoken.source_words(self.doc, a.id), v, a.fps or self.fps, f"in {a.name}").t)
        return parse_time(v, fps or a.fps or self.fps, a.duration if dur is None else dur)

    def tie(self, o: Clip | Marker, what: str, v: Any, off: float = 0.0) -> None:
        """Remember that this edge was put on a word (off: how far beside it). A plain time ends an earlier tie."""
        tie = spoken.tie_of(self.said(v), off) if spoken.is_word(v) else None
        if isinstance(o, Marker):
            o.tie = tie
        elif tie:
            o.ties[what] = tie
        else:
            o.ties.pop(what, None)

    def track(self, ref: str) -> Track:
        for t in self.seq.tracks:
            if ref in (t.id, t.name):
                return t
        low = [t for t in self.seq.tracks if t.name.lower() == str(ref).lower()]
        if low:
            return low[0]
        raise UserError(f"No track {ref!r}", f"Tracks: {', '.join(f'{t.id} ({t.name})' for t in self.seq.tracks)}. Create one with op add_track.")

    def find(self, ref: str) -> tuple[Track, Clip]:
        hit = self.seq.find(ref)
        if hit:
            return hit
        named = [(t, c) for t in self.seq.tracks for c in t.clips if c.name == ref]
        if len(named) == 1:
            return named[0]
        if not named and (str(ref).split(",")[0].strip() in ("last", MAIN) or str(ref).split(":")[0] in SELECTORS):
            some = self.select(ref)
            if len(some) == 1:
                return some[0]
            raise UserError(f"{ref!r} matches {len(some)} clips, and this needs one", f"They are {', '.join(f'{c.id} on {t.id}' for t, c in some[:12])}. Narrow it, for example with a comma: {ref},track:{some[0][0].id}")
        for s in self.doc.sequences.values():
            if s is not self.seq and (there := s.find(ref)):
                n = there[1].name
                raise UserError(f"Clip {ref} is in sequence {s.id!r}, not {self.seq.id!r}", f"Pass sequence={s.id!r}" + (f", or name the clip {n!r}, which works in every version that has one" if n else ""))
        have = [f"{c.id} ({c.name or c.kind} @{fmt(c.start)})" for t in self.seq.tracks for c in t.clips]
        raise UserError(f"No clip {ref!r}" if not named else f"{len(named)} clips are called {ref!r}, and this needs one", (f'clip="name:{ref}" takes them all. ' if named else "") + f"Clips: {', '.join(have[:30]) or 'none'}")

    def select(self, ref: Any) -> list[tuple[Track, Clip]]:
        """id | name | [ids] | "all" | "main" (the main track) | "track:v1" | "kind:text" | "at:3.5" | "group:g1" | "name:logo" | "last" | "asset:a_1", comma = and."""
        if isinstance(ref, list):
            if not ref:
                raise UserError("The list of clips is empty", 'Give clip ids, or a selector such as "all", "track:v1", "kind:text"')
            out: list[tuple[Track, Clip]] = []
            for r in ref:
                out += [x for x in self.select(r) if all(x[1] is not y[1] for y in out)]
            return out
        s = str(ref)
        every = [(t, c) for t in self.seq.tracks for c in t.clips]
        if s in ("all", "last") or s.split(":")[0] in SELECTORS or (s.split(",")[0].strip() == MAIN and not any(c.name == MAIN for _, c in every)):
            cur = every
            for part in s.split(","):
                k, _, v = part.strip().partition(":")
                if k == "all":
                    continue
                if k == MAIN and not v:
                    lead = self.main()
                    cur = [x for x in cur if x[0] is lead]
                    continue
                if k == "last":
                    cur = [max(cur, key=lambda x: x[1].end)] if cur else []
                elif k == "track":
                    tid = self.track(v).id
                    cur = [x for x in cur if x[0].id == tid]
                elif k == "kind":
                    cur = [x for x in cur if x[1].kind == v]
                elif k == "at":
                    p = self.time(v)
                    cur = [x for x in cur if x[1].start - 1e-6 <= p < x[1].end - 1e-6]
                elif k == "from":
                    p = self.time(v)
                    cur = [x for x in cur if x[1].end > p + 1e-6]
                elif k == "to":
                    p = self.time(v)
                    cur = [x for x in cur if x[1].start < p - 1e-6]
                elif k == "group":
                    cur = [x for x in cur if x[1].group == v]
                elif k == "label":
                    cur = [x for x in cur if x[1].label == v]
                elif k == "name":
                    cur = [x for x in cur if x[1].name == v]
                elif k == "asset":
                    aid = self.doc.asset(v).id
                    cur = [x for x in cur if x[1].asset == aid]
                else:
                    raise UserError(f"Unknown selector {part!r}", "Use all, main, last, track:, kind:, at:, from:, to:, group:, label:, name:, asset:")
            if not cur:
                raise UserError(f"Nothing matches {s!r}")
            return cur
        return [self.find(s)]

    def asset(self, ref: str) -> Asset:
        return self.doc.asset(ref)

    def leads(self, tr: Track) -> bool:
        """Whether this is the main track, whose changes in length move everything that comes later."""
        main = tl.main_track(self.seq)
        return main is None or main is tr

    def main(self, track: str | None = None) -> Track:
        """The picture track an operation works on: the one that was named, else the main track, else the lowest one."""
        if track:
            return self.track(track)
        main = tl.main_track(self.seq)
        tr = main if main and main.type == "video" else next((t for t in self.seq.tracks if t.type == "video"), None)
        if tr is None:
            raise UserError("This sequence has no video track", "Create one with op add_track")
        return tr

    def pace(self, a: Asset) -> None:
        """The first footage decides the frame rate of a timeline for which nobody chose one."""
        if self.seq.own_rate or a.kind != "video":
            return
        self.seq.own_rate = True
        fps = timeline_rate(footage_rate(a))
        if not even(fps, self.seq.fps):
            tl.at_rate(self.seq, fps)
            self.warn(f"The timeline now runs at {self.seq.fps:g} fps, so that every frame of {a.name} is shown equally long. For another rate: op set_sequence fps=30")

    def beds(self) -> frozenset[str]:
        """Clips that get longer and shorter with the story, as it is now. Take it before a change, and use it for all of that change."""
        return tl.beds(self.seq, self.voices())

    def voices(self) -> set[str]:
        """Sounds with words in them, and effects: they are moved, never shortened, when time goes away around them."""
        from ..core import transcript as tx

        out: set[str] = set()
        for t in self.seq.tracks:
            for c in t.clips:
                if t.type == "audio" and c.asset and (a := self.doc.assets.get(c.asset)) and ({"voice", "sfx"} & {*a.tags} or tx.path_for(self.doc, a.id).exists()):
                    out.add(c.id)
        return out

    def same_as(self, one: str, other: str) -> bool:
        """Whether two assets show the same recording: one was made from the other, or is a copy of it (enlarged, cleaned) that took its place."""

        def root(i: str) -> str:
            seen: list[str] = []
            while (a := self.doc.assets.get(i)) and i not in seen and (up := a.derived_from or a.info.get("copy_of")):
                seen.append(i)
                i = up
            return i

        return root(one) == root(other)

    def put(self, tr: Track, c: Clip, mode: str) -> None:
        """Place a clip on a track. mode: error | overwrite | insert"""
        if tr.locked:
            raise UserError(f"Track {tr.id} is locked")
        if (c.kind == "audio") != (tr.type == "audio"):
            raise UserError(f"A {c.kind} clip cannot go on {tr.type} track {tr.id}")
        hit = tl.overlaps(tr, c.start, c.end, {c.id})
        if hit and mode == "error":  # times that fall between two frames may round into each other by one frame
            before = max(hit, key=lambda q: q.start)
            late = before.end - c.start
            if before.start < c.start and late < 1.01 / self.fps < c.duration / 2:
                c.start, c.duration = before.end, round(c.duration - late, 6)
                hit = tl.overlaps(tr, c.start, c.end, {c.id})
        if hit:
            if mode == "overwrite":
                for x in hosts.unmark(self.seq, {q.id for q in hit}, c.start, c.end):
                    self.warn(x)
                tl.carve(tr, c.start, c.end, self.fps, {c.id})
            elif mode == "insert":
                tl.ripple_insert(self.seq, c.start, c.duration, self.fps, None if self.leads(tr) else [tr.id], skip={c.id}, bed=self.beds(), into=tr)
            else:
                h = hit[0]
                raise UserError(
                    f"Track {tr.id} is occupied from {fmt(h.start)} to {fmt(h.end)} by {h.id}",
                    'Use mode="insert" (push later clips), mode="overwrite", another track, or leave track out to get a free one.',
                )
        if all(q is not c for q in tr.clips):
            tr.clips.append(c)
        tl.sort(tr)


@dataclass
class Op:
    id: str
    fn: Callable[..., Any]
    doc: str
    group: str
    model: Any
    loose: bool

    def signature(self) -> str:
        parts = []
        for n, f in self.model.model_fields.items():
            t = _tname(f.annotation)
            parts.append(f"{f.alias or n}: {t}" + ("" if f.is_required() else f" = {f.default!r}"))
        return f"{self.id}({', '.join(parts)}{', **clip fields' if self.loose else ''})"


OPS: dict[str, Op] = {}


def _tname(t: Any) -> str:
    if t is Any:
        return "any"
    if t is type(None):
        return "null"
    o = typing.get_origin(t)
    if o in (typing.Union, types.UnionType):
        return "|".join(_tname(a) for a in typing.get_args(t))
    if o is typing.Literal:
        return "|".join(repr(a) for a in typing.get_args(t))
    if o in (list, dict):
        a = typing.get_args(t)
        return f"{o.__name__}[{', '.join(_tname(x) for x in a)}]" if a else o.__name__
    return getattr(t, "__name__", str(t)).replace("str", "string") if t is str else getattr(t, "__name__", str(t))


def op(group: str, id: str | None = None) -> Callable[[Any], Any]:
    def deco(fn: Any) -> Any:
        oid = id or fn.__name__
        sig = inspect.signature(fn, eval_str=True)
        fields: dict[str, Any] = {}
        loose = False
        for n, p in list(sig.parameters.items())[1:]:
            if p.kind is inspect.Parameter.VAR_KEYWORD:
                loose = True
                continue
            ann = p.annotation if p.annotation is not inspect.Parameter.empty else Any
            fields[n] = (ann, ... if p.default is inspect.Parameter.empty else p.default)
        model = create_model(oid, __config__=ConfigDict(extra="allow" if loose else "forbid", arbitrary_types_allowed=True), **fields)
        OPS[oid] = Op(oid, fn, inspect.cleandoc(fn.__doc__ or ""), group, model, loose)
        return fn

    return deco


def all_ops() -> dict[str, Op]:
    from . import audio, private, charts, clips, colour, devices, facecam, frames, looks, loops, compare, motion, pace, qr, slides, smart, story, structure, text, textswap, three, templates, screen, marks, takes, words  # noqa: F401 - registers

    return OPS


ALIASES = {
    "kind": "type", "in": "src_in", "out": "src_out", "volume": "gain_db", "time": "at", "start": "at", "clips": "clip", "id": "clip",
}  # fmt: skip


def linked_sound(ed: Ed, c: Clip) -> list[tuple[Track, Clip]]:
    """Separate sound clips that belong to a picture clip: same group, same moment, same speed (op replace_audio, detach_audio)."""
    if not c.group or c.kind not in ("video", "compare"):
        return []
    h = 0.6 / ed.fps
    return [
        (t, q) for t in ed.seq.tracks if t.type == "audio" for q in t.clips
        if q.group == c.group and abs(q.start - c.start) < h and abs(q.duration - c.duration) < h and q.retime == c.retime
    ]  # fmt: skip


def linked_pairs(ed: Ed) -> list[tuple[Clip, str, float]]:
    return [(c.model_copy(deep=True), q.id, q.src_in - c.src_in) for t in ed.seq.tracks if t.type == "video" for c in t.clips for _, q in linked_sound(ed, c)]


def bring_along(ed: Ed, was: dict[str, hosts.Seen], far: hosts.Far, but: Set[str] = frozenset(), over: dict[str, Track] | None = None) -> list[str]:
    """What hangs on clips that went to another time goes with them, except where this edit moved it by name."""
    got, notes = hosts.along(ed.seq, was, far, {*but, *(i for i, d in ed.rides.items() if d is None)}, over)
    for i, d in got.items():
        ed.rides[i] = (ed.rides.get(i) or 0.0) + d
        ed.touched.append(i)
    for x in notes:
        ed.warn(x)
    return [i for i, d in got.items() if d]


@dataclass
class Step:
    """A camera picture and the recording it runs in step with, as they were."""

    host: Clip
    cam: Clip


def in_step(ed: Ed) -> list[Step]:
    here = {c.id: c for t in ed.seq.tracks for c in t.clips}
    return [Step(here[c.beside].model_copy(deep=True), c.model_copy(deep=True)) for c in here.values() if c.beside in here and here[c.beside].start < c.end and c.start < here[c.beside].end]


def _keep_step(ed: Ed, steps: list[Step], had: Collection[str]) -> None:
    """After an op changed a recording: cut, trim and time the camera picture beside it in the same places."""
    for s in steps:
        every = [(t, c) for t in ed.seq.tracks for c in t.clips]
        now = next((c for _, c in every if c.id == s.host.id), None)
        cam = next((c for _, c in every if c.id == s.cam.id), None)
        if now is None or _timed(now) == _timed(s.host) and (cam is None or s.cam.id in ed.touched or _timed(cam) == _timed(s.cam)):
            continue
        parts = [now]
        lo, hi = _shows(s.host)
        for _, c in sorted(every, key=lambda x: x[1].start):  # the rest of a recording that was cut. A copy shows the same part again and is none
            a, b = _shows(c)
            if c.id not in had and c.start > now.start and c.kind == now.kind and c.asset == now.asset and a >= lo - 1e-3 and b <= hi + 1e-3 and all(b <= x + 1e-3 or a >= y - 1e-3 for x, y in map(_shows, parts)):
                parts.append(c)
        ids = {c.id for c in parts}
        mine = sorted(((t, c) for t, c in every if c.id == s.cam.id or (c.id not in had and c.asset == s.cam.asset and c.beside in ids)), key=lambda x: x[1].start)
        if not mine:
            continue
        want = [q for p in sorted(parts, key=lambda c: c.start) if (q := _camera(ed, s, p))]
        if len(want) == len(mine) and all(_same_moments(q, c, ed.fps) for q, (_, c) in zip(want, mine)):
            for q, (_, c) in zip(want, mine):
                c.beside, c.group = q.beside, q.group
        elif at := next((t for t, _ in mine if t.locked), None):
            ed.warn(f"{s.cam.id} is on the locked track {at.id} and no longer in step with {now.id}")
        else:
            at = mine[0][0]
            for t, c in mine:
                t.clips = [q for q in t.clips if q is not c]
            for i, q in enumerate(want):
                q.id = s.cam.id if i == 0 else new_id("c")
                tl.seat(ed.seq, at, q)
                ed.touched.append(q.id)


def _timed(c: Clip) -> tuple[Any, ...]:
    return c.start, c.duration, c.src_in, c.retime


def _shows(c: Clip) -> tuple[float, float]:
    """The part of its source a clip plays."""
    return c.src_in, c.src_in + source_span(c)


def _same_moments(a: Clip, b: Clip, fps: float) -> bool:
    edges = abs(a.start - b.start) < 1e-3 and abs(a.duration - b.duration) < 1e-3
    return edges and all(abs(source_time(a, a.duration * x) - source_time(b, a.duration * x)) < 0.5 / fps for x in (0, 0.25, 0.5, 0.75, 1))


def _camera(ed: Ed, s: Step, p: Clip) -> Clip | None:
    """The camera picture for one piece of its recording; None where the camera was not running. Times are seconds of the recording."""
    was, cam, h = s.host, s.cam.model_copy(deep=True), 1.5 / ed.fps
    first, last = abs(cam.start - was.start) < h, abs(cam.end - was.end) < h  # from edge to edge, also when these edges move
    lead = source_time(was, max(0.0, cam.start - was.start), None, 0.0)
    if all(r.freeze is None and r.remap is None and not r.ramp and not r.reverse for r in (was.retime, p.retime)):
        v, off = p.retime.speed, cam.src_in - lead  # off: how much later the same moment is in the camera's file
        a, b = _shows(p)
        x = max(a, -off, a if first else lead)
        y = min(b, b if last else lead + cam.duration * was.retime.speed, ed.asset(cam.asset or "").duration - off)
        q = tl.head_cut(tl.scale_keys(cam, was.retime.speed / v), (x - lead) / was.retime.speed, ed.fps)
        q.start, q.duration, q.src_in = p.start + (x - a) / v, (y - x) / v, x + off
    else:
        off = cam.src_in - (was.src_in if first else lead)
        if not (first and last) and p.retime.freeze is None:
            ed.warn(f"{cam.id} covers only a part of {was.id}, whose speed changes: run facecam again")
        whole = abs(source_span(p) - source_span(was)) < h
        q = tl.scale_keys(cam, p.duration / was.duration) if whole else tl.head_cut(cam, clip_time(was, source_time(p, 0.0, None, 0.0)) or 0.0, ed.fps)
        q.start, q.duration, q.src_in = p.start, p.duration, p.src_in + off
    q.retime = p.retime.model_copy(update={"freeze": None if p.retime.freeze is None else p.retime.freeze + off})
    end = snap(q.start + q.duration, ed.fps)
    q.start, q.src_in = snap(q.start, ed.fps), round(max(0.0, q.src_in), 6)
    q.duration = round(end - q.start, 6)
    if q.duration < 1 / ed.fps - 1e-6:
        return None
    if p.id != was.id:
        q.anim_in = q.transition_in = None
    q.beside, q.group = p.id, p.group if cam.group == was.group else cam.group
    return q


def _on_words(ed: Ed) -> dict[tuple[str, str], tuple[str, float, float]]:
    """Tied edges and their words: (tie, place of the edge, place of the word)."""
    ls = spoken.links(ed.seq, keys=False)
    if not ls:
        return {}
    words = spoken.heard(ed.doc, ed.seq)
    return {q.id: (q.tie.at, q.pos, s.t) for q in ls if (s := spoken.again(words, q.tie, ed.fps, q.pos))}


def _keep_distance(ed: Ed, was: dict[tuple[str, str], tuple[str, float, float]]) -> None:
    """An edge that this operation moved on purpose, while its word stayed, keeps its new distance to the word. Far away it is let go."""
    if not was or ed.followed:
        return
    now = _on_words(ed)
    for q in spoken.links(ed.seq, keys=False):
        a, b = was.get(q.id), now.get(q.id)
        if not a or not b or a[0] != b[0] or q.clip is None or q.clip.id not in ed.touched:
            continue
        by = b[1] - a[1]
        if abs(by) < 0.6 / ed.fps or abs(b[2] - a[2]) > 0.6 / ed.fps:
            continue
        if abs(b[1] - b[2]) > 2:
            del q.clip.ties[q.what]
        else:
            q.tie.at = spoken.nudge(q.tie.at, by, ed.fps)


def _follow_picture(ed: Ed, pairs: list[tuple[Clip, str, float]], said: Any) -> None:
    """After an op changed a picture clip, give its linked sound the same start, length, source range and speed."""
    named = {str(x) for x in (said if isinstance(said, list) else [said])}
    moved: list[str] = []
    for was, sid, off in pairs:
        now, snd = ed.seq.find(was.id), ed.seq.find(sid)
        if not now or not snd or sid in named:
            continue
        c, q = now[1], snd[1]
        if (c.start, c.duration, c.src_in, c.retime) == (was.start, was.duration, was.src_in, was.retime) or snd[0].locked:
            continue
        want = (c.start, c.duration, max(0.0, round(c.src_in + off, 6)), c.retime)
        if (q.start, q.duration, q.src_in, q.retime) != want:
            v = max(0.01, c.retime.speed)  # volume automation and repairs stay on the sound they were made for
            q.audio = tl.shift_keys(tl.scale_keys(q, was.retime.speed / v), (q.src_in - want[2]) / v).audio
            q.start, q.duration, q.src_in = want[:3]
            q.retime = c.retime.model_copy(deep=True)
            ed.touched.append(q.id)
            moved.append(q.id)
    for sid in moved:  # a longer sound may now meet its neighbour: give it a track of its own on the same bus
        hit = ed.seq.find(sid)
        if hit and tl.overlaps(hit[0], hit[1].start, hit[1].end, {sid}):
            tr, q = hit
            tr.clips.remove(q)
            new = tl.free_track(ed.seq, q.start, q.end, "audio", ed.seq.tracks.index(tr) + 1)
            if not new.clips:
                new.bus, new.name = tr.bus, tr.name
            new.clips.append(q)
            new.clips.sort(key=lambda x: x.start)


def run_op(ed: Ed, spec: dict[str, Any]) -> Any:
    ops = all_ops()
    d = dict(spec)
    name = d.pop("op", None)
    if not name:
        raise UserError(f"Operation without 'op': {spec!r}", f"Operations: {', '.join(ops)}")
    if name not in ops:  # both spellings work: auto_color and auto_colour
        name = next((o for o in ops if o.replace("colour", "color") == str(name).replace("colour", "color")), name)
    if name not in ops:
        near = [o for o in ops if any(w in o for w in str(name).split("_") if len(w) > 2)]
        raise UserError(f"Unknown operation {name!r}", f"Close: {', '.join(near[:8]) or 'none'}. All: {', '.join(ops)}")
    o = ops[name]
    known = set(o.model.model_fields)
    for a, b in ALIASES.items():
        if a in d and a not in known and b in known and b not in d:
            d[b] = d.pop(a)
    try:
        m = o.model.model_validate(d)
    except ValidationError as e:
        raise UserError(f"{name}: {explain(e)}", o.signature()) from None
    args = {n: getattr(m, n) for n in o.model.model_fields}
    if o.loose:
        args |= m.model_extra or {}
    pairs, cams = linked_pairs(ed), in_step(ed)
    seq = ed.seq
    was, had = _on_words(ed), hosts.look(seq)
    try:
        out = o.fn(ed, **args)
        if '"@' in json.dumps(spec, default=str):
            for s in ed.doc.sequences.values():
                for w in spoken.settle_keys(ed.doc, s):
                    ed.warn(w)
        if ed.seq is seq:
            bring_along(ed, had, hosts.went(seq, had))
            for w in hosts.settle(seq, had):
                ed.warn(w)
            _follow_picture(ed, pairs, args.get("clip"))
            _keep_step(ed, cams, had)
            _keep_distance(ed, was)
        refuse_bad(ed)
        return out
    except ValidationError as e:
        raise UserError(f"{name}: {explain(e)}", _close(e)) from None
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ArithmeticError) as e:
        for where, _, q in values.everything(ed.doc, ed.seq.id):  # it stumbled over a wrong value, from this operation or an older one
            old = " It was there before this edit: put it right first, then repeat." if q.key in ed.known() else ""
            raise UserError(f"{where}: {q.what}.{old}", q.hint) from None
        traceback.print_exc()
        raise UserError(f"{name} cannot work with these values: {type(e).__name__}: {e}", o.signature()) from None


def _close(e: ValidationError) -> str | None:
    """Names near the ones that do not exist."""
    from .fields import SHORT

    odd = [str(q["loc"][-1]) for q in e.errors() if q["type"] == "extra_forbidden"]
    if not odd:
        return None
    known = [*Clip.model_fields, *SHORT, "width", "height", *(f"text.{k}" for k in TextSpec.model_fields)]
    near = [k for w in odd for k in known if (r := difflib.SequenceMatcher(None, w, k.rsplit(".", 1)[-1]).ratio()) > 0.6 or (len(w) > 3 and w in k and r > 0.3)]
    return (f"Close: {', '.join(dict.fromkeys(near[:8]))}. " if near else "") + 'help("clip_fields") lists every field'


def refuse_bad(ed: Ed) -> None:
    """Values that could not be drawn or heard later never get into the project. What was wrong before this edit may stay, so it can be repaired."""
    found = [("sequence " + ed.seq.id, q) for q in values.of_sequence(ed.doc, ed.seq)]
    for t in ed.seq.tracks:
        found += [(f"track {t.id}", q) for q in values.of_track(ed.doc, ed.seq, t)]
        found += [(f"clip {values.called(c)}", q) for c in t.clips if c.id in ed.touched for q in values.of_clip(ed.doc, ed.seq, c)]
    for where, q in found:
        if q.key not in ed.known():
            raise values.refuse(where, q)


def new_clip(**kw: Any) -> Clip:
    return Clip.model_validate(kw)
