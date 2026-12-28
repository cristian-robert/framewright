"""Expressions that read another clip: clip("title").x. Which clip is meant, what depends on what, and loops explained before they hang."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .anim import EvalCtx, links, num, vec2
from .errors import UserError
from .model import Clip, Sequence, Track

FIELDS = {"x": "transform.x", "y": "transform.y", "scale": "transform.scale", "rotation": "transform.rotation", "z": "transform.z", "opacity": "opacity"}


def named(seq: Sequence, ref: str, t: float) -> tuple[Track, Clip]:
    """The clip with this id or name. Of several with one name (the halves of a split clip) the one on screen, else the nearest."""
    hit = seq.find(ref)
    if hit:
        return hit
    got = [(tr, c) for tr in seq.tracks for c in tr.clips if c.name == ref] or [(tr, c) for tr in seq.tracks for c in tr.clips if (c.name or "").lower() == ref.lower() and ref]
    if not got:
        have = ", ".join(f"{c.name or c.kind} ({c.id})" for tr in seq.tracks for c in tr.clips)
        raise UserError(f'clip("{ref}"): no clip with that name or id in this sequence', f"Clips: {have[:600]}")
    return min(got, key=lambda q: 0.0 if q[1].start <= t < q[1].end else min(abs(q[1].start - t), abs(q[1].end - t)))


def said(o: Any) -> list[tuple[str, str]]:
    """Every (clip, field) read by the expressions inside a value."""
    if isinstance(o, dict):
        return (links(o["expr"]) if isinstance(o.get("expr"), str) else []) + [r for k, v in o.items() if k != "expr" for r in said(v)]
    return [r for v in o for r in said(v)] if isinstance(o, list) else []


def linked(seq: Sequence, text: str) -> list[Any]:
    """Everything the clips read by ``text`` (JSON with expressions) contain, and those they read in turn; for cache keys."""
    out: dict[str, str] = {}
    todo = [text]
    while todo:
        for ref, _ in said(json.loads(todo.pop())):
            for tr in seq.tracks:
                for c in tr.clips:
                    if (c.id == ref or (c.name or "").lower() == ref.lower()) and c.id not in out:
                        out[c.id] = c.model_dump_json(exclude={"audio", "note", "label"}, exclude_defaults=True)
                        todo.append(out[c.id])
                        if c.parent and (up := seq.find(c.parent)):
                            todo.append(json.dumps({"expr": f'clip("{up[1].id}").x'}))
    return [json.loads(out[k]) for k in sorted(out)]


def problems(seq: Sequence) -> list[str]:
    """Names that do not exist and expressions that go round in circles."""
    out: list[str] = []
    reads: dict[tuple[str, str], list[tuple[str, str]]] = {}
    label = {c.id: c.name or c.id for tr in seq.tracks for c in tr.clips}
    for tr in seq.tracks:
        for c in tr.clips:
            d = c.model_dump(mode="json", exclude_defaults=True)
            if "clip(" not in json.dumps(d):
                continue
            for ref, _ in said(d):
                try:
                    named(seq, ref, c.start)
                except UserError as e:
                    out.append(f"{label[c.id]}: {e.message}. {e.hint or ''}")
            if out:
                continue
            for f, path in FIELDS.items():
                v: Any = d
                for p in path.split("."):
                    v = (v or {}).get(p) if isinstance(v, dict) else None
                reads[c.id, f] = [(named(seq, r, c.start)[1].id, a) for r, a in said(v)]
    if out:
        return out[:3]
    state: dict[tuple[str, str], int] = {}

    def walk(n: tuple[str, str], way: list[tuple[str, str]]) -> str | None:
        if state.get(n) == 2:
            return None
        if n in way:
            return " reads ".join(f"{label[a]}.{f}" for a, f in [*way[way.index(n) :], n])
        for m in reads.get(n, []):
            if bad := walk(m, [*way, n]):
                return bad
        state[n] = 2
        return None

    for n in reads:
        if bad := walk(n, []):
            return [f"expressions go round in a circle: {bad}. Give one of them a value or keyframes of its own"]
    return out


def reader(seq: Sequence) -> Callable[[str, str, float], float]:
    """Answers clip("title").x away from the renderer (check, interchange): the field with its own keyframes and expressions, without
    preset animations, parents and motion tracks."""
    busy: list[tuple[str, str]] = []

    def ask(ref: str, what: str, T: float) -> float:
        c = named(seq, ref, T)[1]
        if (c.id, what) in busy:
            raise UserError(f'clip("{ref}").{what} reads itself through other clips', "Break the circle: one of them needs a plain value")
        busy.append((c.id, what))
        try:
            ctx = EvalCtx(t=T - c.start, dur=c.duration, T=T, fps=seq.fps, w=seq.width, h=seq.height, clip=ask)
            tf = c.transform
            if what == "scale":
                return vec2(tf.scale, ctx)[0]
            if what == "opacity":
                return num(c.opacity, ctx)
            return num(getattr(tf, what), ctx, {"x": seq.width, "y": seq.height}.get(what))
        finally:
            busy.pop()

    return ask
