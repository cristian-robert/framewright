"""Private data that shows on the timeline: in recordings nobody searched yet, and beside or outside the covers of those that were."""

from __future__ import annotations

import json
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import numpy as np

from ..core import private as pv
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, Sequence
from ..core.paths import projects_dir, reading_file, write_private
from ..core.store import ProjectStore
from ..media.shown import alike, covers_for, doubts, facts, mark, ranges, refusal, shown, way_out
from ..ops.private import join, said
from ..render.covers import places
from .pace import Add, Strip
from .smalltext import _evenness, _known_screen, _lines, _shots

LOOKS = 6  # pictures read per check
SAY = {"email": "e-mail address", "phone": "phone number", "card": "card number", "iban": "bank account", "id": "personal or company number", "key": "key or password", "address": "address", "name": "name"}


def _still(doc: Project, asset: Asset) -> list[dict[str, Any]]:
    """Lines of text in a picture, without what is covered. Kept, so the next check does not read again."""
    a = shown(doc, asset)
    f = reading_file(f"{json.dumps(facts(a))}|still|2")
    if f.exists():
        return json.loads(f.read_text())
    from ..ai._vision_private import recognise
    from ..ai._vision_util import shrink
    from ..ai.tools_vision import bgra8

    out = [{"text": q.text, "box": list(q.box)} for q in recognise(np.ascontiguousarray(shrink(bgra8(a)[0], 2600)))]
    write_private(f, json.dumps(out, ensure_ascii=False))
    return out


def _even(doc: Project, a: Asset) -> bool:
    """A screenshot or a drawn page has large areas of one colour, a photo has hardly any."""
    from ..ai._vision_util import gray, shrink
    from ..ai.tools_vision import bgra8

    g = gray(shrink(bgra8(shown(doc, a))[0], 800)).astype(np.int16)
    e = np.maximum(np.abs(np.diff(g, axis=1))[:-1], np.abs(np.diff(g, axis=0))[:, :-1])
    return float((e <= 1).mean()) > 0.4


def loose(doc: Project, needed: set[str], add: Add) -> bool:
    """Files whose covers cannot be relied on. They are not drawn at all, so nothing else can be checked before that is settled."""
    found = doubts(doc, needed)
    for a in (doc.assets[i] for i in sorted(needed) if i in doc.assets):
        when = next((q.private.get("mtime") for q in alike(doc, a) if q.private.get("mtime")), None)
        if when and covers_for(doc, a) and Path(a.path).exists() and abs(Path(a.path).stat().st_mtime - when) > 1:
            at = next(((c.start, c.id) for s in doc.sequences.values() for t in s.tracks for c in t.clips if a.id in c.files()), (None, None))
            add("error", f"{a.name} was changed on the disk after it was searched for private data: its covers may be in the wrong places", at[0], at[1], f"media_tool hide_private on {a.id}")
    for a, by, hand in found:
        at = next(((c.start, c.id) for s in doc.sequences.values() for t in s.tracks for c in t.clips if a.id in c.files()), (None, None))
        add("error", refusal(a, by), at[0], at[1], way_out(a, by, hand))
    return bool(found)


def originals(files: str | list[str]) -> dict[str, str]:
    """photo and quick work on files, not on projects, so they know no covers. Says so when a project covers something in one of these files."""
    import os

    named = {os.path.realpath(os.path.expanduser(str(f))) for f in ([files] if isinstance(files, str) else files)}
    out = []
    for f in projects_dir().glob("*/project.json"):
        text = f.read_text()
        if '"covers"' not in text:
            continue
        d = json.loads(text)
        out += [f"{a.get('name', a['id'])} in project {d['id']}" for a in d.get("assets", {}).values() if a.get("covers") and any(os.path.realpath(a["path"]) == n or n in Path(os.path.realpath(a["path"])).parents or any(c in n for c in "*?[") and fnmatch(os.path.realpath(a["path"]), n) for n in named)]
    if not out:
        return {}
    return {"private": f"Private places are covered in {', '.join(out[:6])}, but this worked on the original file, which shows them. Work in the project instead, or put the photo step hide_private first"}


def opened(was: Project, now: Project) -> dict[str, Any]:
    """Places that were covered before a step through the history and are not any more."""
    out = []
    for a in now.assets.values():
        if b := was.assets.get(a.id):
            have = {mark(c) for c in covers_for(now, a)}
            out += [f"{a.id}: {q}" for q in said([c for c in covers_for(was, b) if mark(c) not in have])]
    return {"open_again": out} if out else {}


def keep(st: ProjectStore, was: Project) -> dict[str, Any]:
    """After an older state of the project came back: what has been covered since stays covered."""
    lost = opened(was, st.doc)
    if not lost:
        return {}
    with st.edit("covers of private places stay") as doc:
        for a in doc.assets.values():
            if b := was.assets.get(a.id):
                a.covers, _, _ = join([*covers_for(doc, a), *(c for c in covers_for(was, b) if c.id not in {q.id for q in a.covers})], [])
                a.private = b.private or a.private
    return {"kept_covered": lost["open_again"], "note": "These places were covered after the snapshot was made and stay covered. op cover with remove opens them"}


def run(engine: Any, doc: Project, seq: Sequence, strip: Strip | None, add: Add) -> None:
    del engine
    told: set[str] = set()
    todo: list[tuple[float, Asset, float, Clip, float]] = []  # seconds on screen, file, moment in it, clip, moment on the timeline

    def searched(a: Asset, c: Clip, at: float) -> bool:
        """Whether this file was searched; says so when the timeline shows more of it than that."""
        known = next((q for q in alike(doc, a) if q.private), None)
        if known is None:
            return False
        if a.kind == "video" and a.id not in told:
            u, v = tl.source_range(c)
            parts = ranges(known.private) or [[0.0, a.duration]]
            if not any(lo - 0.1 <= u and min(v, a.duration) <= hi + 0.1 for lo, hi in parts):
                told.add(a.id)
                add("warning", f"{a.name}: only {' and '.join(f'{lo:.1f}-{hi:.1f}' for lo, hi in parts)} s were searched for private data, and {c.id} shows {u:.1f}-{v:.1f} s", at, c.id, f"media_tool hide_private on {a.id} without start and end")
        return True

    if strip is not None:
        for c, shots in _shots(doc, seq):
            a, inner = shots[0].asset, shots[0].inner
            if searched(a, inner, c.start):
                continue
            if not (_known_screen(doc, a) or _evenness(seq, strip, shots) >= 0.3):
                continue
            some = [shots[len(shots) // 4], shots[3 * len(shots) // 4]] if len(shots) > 3 else shots[:1]
            todo += [(c.duration, a, s.src, c, s.at) for s in some]
    for tr in seq.tracks:
        for c in tr.clips:
            if tr.type == "video" and not tr.hidden and c.enabled and c.kind == "image" and c.asset in doc.assets and not searched(doc.assets[c.asset], c, c.start) and (p2 := doc.assets[c.asset]).kind == "image" and Path(p2.path).exists() and min(p2.width, p2.height) >= 300:
                todo.append((c.duration, p2, 0.0, c, c.start))
    seen: list[tuple[str, float]] = []
    found: dict[str, tuple[float, str, dict[str, set[str]], str]] = {}
    for _, a, src, c, at in sorted(todo, key=lambda q: -q[0]):
        if len(seen) >= LOOKS:
            break
        if any(p == a.path and abs(t - src) < 2 for p, t in seen):
            continue
        try:
            if a.kind == "image" and not _even(doc, a):
                continue
            seen.append((a.path, src))
            lines = [pv.Line(q["text"], tuple(q["box"])) for q in (_still(doc, a) if a.kind == "image" else _lines(doc, a, src))]
        except UserError:  # no reader on this Mac: nothing is claimed
            return
        over = [b for k in covers_for(doc, a) for b in places(k, src)]
        for i, h, maybe in pv.page(lines, a.width / max(1, a.height)):
            x0, y0, x1, y1 = lines[i].box
            y = (y0 + y1) / 2
            if maybe or not h.sure or any(b[1] <= y <= b[3] and min(b[2], x1) - max(b[0], x0) > 0.3 * (x1 - x0) for b in over):
                continue
            _, _, kinds, _ = found.setdefault(a.id, (at, c.id, {}, a.name))
            kinds.setdefault(h.kind, set()).add(pv.hint(h.kind, lines[i].text[h.a : h.b]))
    for aid, (at, cid, kinds, name) in found.items():
        some_ = ", ".join(f"{SAY.get(k, k)} {sorted(v)[0]}" + (f" and {len(v) - 1} more" if len(v) > 1 else "") for k, v in sorted(kinds.items()))
        only = set(kinds) <= {"name"}
        add("info" if only else "warning", f"{name[:40]} seems to show private data: {some_}", at, cid, f"media_tool hide_private on {aid} finds and covers all of it" + ("; ignore this if these are public" if only else ""))
