"""Designed titles made again with other words, so that their boxes, lines and sizes fit the new text instead of the old one."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Tie
from ..core.spoken import parse, show
from ..core.timecode import snap
from .fields import tidy


@dataclass
class Group:
    """A title on the timeline that is still exactly as op title made it."""

    made: dict[str, Any]
    clips: list[Clip]  # in the order the title lists them
    start: float
    words: dict[int, Tie] = field(default_factory=dict)  # the spoken word each word of the title stands on

    @property
    def fields(self) -> dict[str, Any]:
        return dict(self.made["text"])


def _bare(o: Any) -> Any:
    """Without ids and numbers finer than anyone sees."""
    if isinstance(o, dict):
        return {k: _bare(v) for k, v in o.items() if k != "id"}
    if isinstance(o, list):
        return [_bare(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o


def fresh(doc: Project, seq: Sequence, made: dict[str, Any], text: dict[str, Any], start: float) -> list[tuple[Clip, int, int | None]]:
    """The clips of a title, the layer of each, and the word of the title it arrives with."""
    from ..library.titles import build

    parts, info = build(made["title"], doc, seq, text, made["duration"], list(made["colors"]), made.get("position"), made.get("scale", 1.0), dict(made.get("params", {})))
    out = []
    for d, word in zip(parts, info["on"]):
        layer = d.pop("layer", 0)
        c = Clip.model_validate(tidy(d, seq.fps, d["duration"]))
        stop = snap(start + c.start + c.duration, seq.fps)
        c.start = snap(start + c.start, seq.fps) if word is None else math.floor((start + c.start) * seq.fps + 0.02) / seq.fps
        c.duration = max(1 / seq.fps, snap(c.duration, seq.fps) if word is None else round(stop - c.start, 6))
        out.append((c, layer, word))
    return out


def groups(doc: Project, seq: Sequence) -> list[Group]:
    """Titles nobody has touched since: only those can be made again without losing work."""
    out = []
    for tr in seq.tracks:
        for c in tr.clips:
            if not c.made or not c.group or c.made.get("size") != [seq.width, seq.height]:
                continue
            start = c.start - float(c.made.get("offset", 0))
            mine = [q for t in seq.tracks for q in t.clips if q.group == c.group]
            try:
                want = fresh(doc, seq, c.made, c.made["text"], start)
            except UserError:
                continue
            spoken = bool(c.made.get("params", {}).get("when"))  # its parts go where their words go, and leave with a cut: that changes nothing about it
            apart = {"ties", "made", "group", "shot", "id", *(("start", "duration", "anim_out") if spoken else ())}
            left = {q.id: _bare(q.model_dump(mode="json", exclude=apart)) for q in mine}
            order, words = [], {}
            for w, _, n in want:
                bare = _bare(w.model_dump(mode="json", exclude=apart))
                hit = next((k for k, v in left.items() if v == bare), None)
                if hit is None:
                    break
                del left[hit]
                order.append(next(q for q in mine if q.id == hit))
                if n is not None and "start" in order[-1].ties:
                    words.setdefault(n, order[-1].ties["start"])
            if not left and len(order) == len(want):
                made = c.made
                if spoken:
                    now = {n: q.start - parse(q.ties["start"].at, seq.fps).off - start for q, (_, _, n) in zip(order, want) if n is not None and "start" in q.ties}
                    made = {**made, "duration": round(max(q.end for q in order) - start, 4), "params": {**made["params"], "when": [round(now.get(n, t), 4) for n, t in enumerate(made["params"]["when"])]}}
                out.append(Group(made, order, start, words))
    return out


def pieces(fields: dict[str, Any]) -> list[str]:
    """The single texts in a title's fields: a list gives one each, "name=value" two."""
    out: list[str] = []
    for v in fields.values():
        for q in v if isinstance(v, list) else [v]:
            out += [p.strip() for p in str(q).split("=")] if isinstance(v, list) and isinstance(q, str) and q.count("=") == 1 else [str(p) for p in q] if isinstance(q, (list, tuple)) else [str(q)]
    return [q for q in out if q]


def swap(fields: dict[str, Any], change: Any) -> dict[str, Any]:
    """The fields with every piece passed through ``change(text, field)``."""
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if isinstance(v, list):
            out[k] = ["=".join(change(p.strip(), k) if p.strip() else p for p in q.split("=")) if isinstance(q, str) and q.count("=") == 1 else [change(str(p), k) for p in q] if isinstance(q, (list, tuple)) else change(str(q), k) for q in v]
        elif isinstance(v, str) and v:
            out[k] = change(v, k)
        else:
            out[k] = v
    return out


def _other_words(g: Group, text: dict[str, Any]) -> tuple[dict[str, Any], list[int]]:
    """A translation has more or fewer words than the title it replaces: each new one takes the moment of the old one at the same place of its line."""
    from ..library.titles import TEMPLATES, units

    t = TEMPLATES[g.made["title"]]
    old, new = units(t, g.made["text"]), units(t, text)
    when, take = g.made["params"]["when"], []
    for i, (f, n, _) in enumerate(new):
        there = [k for k, q in enumerate(old) if q[:2] == (f, n)] or [min(i, len(old) - 1)]
        here = [k for k, q in enumerate(new) if q[:2] == (f, n)]
        at = here.index(i) / max(1, len(here) - 1)
        take.append(there[round(at * (len(there) - 1))])
    return {**g.made, "params": {**g.made["params"], "when": [when[k] for k in take]}}, take


def remake(doc: Project, seq: Sequence, g: Group, text: dict[str, Any]) -> list[Clip]:
    """Put the title with new words where the old one was: same time, same tracks, same ids while the parts are the same."""
    made, take = _other_words(g, text) if g.made.get("params", {}).get("when") else (g.made, [])
    new = fresh(doc, seq, made, text, g.start)
    group = g.clips[0].group
    old = {c.id: next(t for t in seq.tracks if any(q is c for q in t.clips)) for c in g.clips}
    same = len(new) == len(g.clips) and all(a.kind == b.kind and a.name == b.name for (a, _, _), b in zip(new, g.clips))
    low = min(seq.tracks.index(t) for t in old.values())
    for c in g.clips:
        old[c.id].clips = [q for q in old[c.id].clips if q is not c]
    out = []
    cut = bool(take) and not any(q.anim_out for q in g.clips if q.kind == "text")
    for i, (c, layer, word) in enumerate(new):
        c.group = group
        if cut:  # it leaves with its shot
            c.anim_out = None
        if same:
            c.id, c.ties, c.shot = g.clips[i].id, g.clips[i].ties, g.clips[i].shot
            tr = old[c.id]
        else:
            tr = tl.free_track(seq, c.start, c.end, c.kind, low + layer)
            if word is not None and take and (tie := g.words.get(take[word])):
                off = c.start - g.start - made["params"]["when"][word]
                c.ties["start"] = Tie(at=show(replace(parse(tie.at, seq.fps), off=round(off, 6))), near=tie.near)
            if take and (last := g.clips[0].ties.get("end")) and abs(c.end - g.clips[0].end) < 1.5 / seq.fps:
                c.ties["end"] = last
        if i == 0:
            c.made = {**made, "text": text, "offset": round(c.start - g.start, 6)}
        tr.clips.append(c)
        tl.sort(tr)
        out.append(c)
    return out


def smallest(clips: list[Clip]) -> float:
    """Size of the smallest text of a title, px."""
    from ..core.anim import EvalCtx
    from ..render.text import layout_text

    return min((layout_text(c.text, EvalCtx(t=c.duration * 0.6, dur=c.duration)).size for c in clips if c.kind == "text" and c.text and c.text.text.strip()), default=0.0)
