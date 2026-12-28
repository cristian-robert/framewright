"""Covers of private places: their look, taking one away, adding one. Finding them is media_tool hide_private.

Covers only ever grow by themselves. A second search, another take or a new style adds to what is there. A place is open again only when
somebody names it, and then the reply says which one."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Cover, Project
from ..core.paths import cache_dir, projects_dir
from ..core.private import quiet
from ..media.shown import alike, bare, covers_for, doubt, mark, ranges, way_out
from ..render.covers import holds
from .registry import Ed, op

CAN = ("video", "image", "svg")  # what a cover can be drawn on
READ = ("ocr", "burned_text", "find_text", "describe_shots")  # results that repeat what stands in the picture


def said(cs: Sequence[Cover]) -> list[str]:
    """Which places, in words that give nothing away."""
    return [" ".join(q for q in (c.id, c.what, c.hint) if q) for c in cs]


# --------------------------------------------------------------------------- putting covers together


def join(old: Sequence[Cover], new: Sequence[Cover], open_: Sequence[Cover] = ()) -> tuple[list[Cover], list[Cover], list[Cover]]:
    """(all covers from now on, those of before that the new search did not find and that stay, those that are open again). open_: places
    somebody wants to see. What is found again keeps its id, and its look unless another one was asked for."""
    out = [c.model_copy(deep=True) for c in new]
    stay: list[Cover] = []
    freed: list[Cover] = []
    known = {c.id for c in old}
    for c in old:
        if c.what != "place" and any(holds([q], c, 0.01) for q in open_):
            freed.append(c)
            continue
        twin = next((q for q in out if q.what == c.what and q.id not in known and holds([q], c) and holds([c], q)), None)
        if twin is not None:
            twin.id = c.id
            if twin.style == "blur" and twin.color is None:
                twin.style, twin.color, twin.say = c.style, c.color, c.say
        elif not holds([q for q in out if c.what == "face" or q.what != "face"], c):
            stay.append(c.model_copy(deep=True))
    return [*stay, *out], stay, freed


def _many(v: Any) -> list[str]:
    return [str(q) for q in ([v] if isinstance(v, str) else v or [])]


def _together(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """What was looked for in two searches of one file."""
    if not a or not b:
        return dict(b or a)
    out = {**a, **b}
    hide = {w.casefold() for w in _many(b.get("words"))}
    see = {w.casefold() for w in _many(b.get("keep"))}
    out["words"] = [w for w in dict.fromkeys([*_many(a.get("words")), *_many(b.get("words"))]) if w.casefold() not in see - hide]
    out["keep"] = [w for w in dict.fromkeys([*_many(a.get("keep")), *_many(b.get("keep"))]) if w.casefold() not in hide]
    out["what"] = list(dict.fromkeys([*_many(a["what"]), *_many(b["what"])])) if a.get("what") and b.get("what") else None
    parts: list[list[float]] = []
    for u, v in sorted([*ranges(a), *ranges(b)]):
        if parts and u <= parts[-1][1] + 0.1:
            parts[-1][1] = max(parts[-1][1], v)
        else:
            parts.append([u, v])
    if parts:
        out["range"], out["ranges"] = [parts[0][0], parts[-1][1]], parts
    return {k: v for k, v in out.items() if v not in (None, [], "")}


def spread(doc: Project, a: Asset, covers: Sequence[Cover], private: dict[str, Any]) -> None:
    """The same covers for all files that show the same: none of them depends on the others being there."""
    for q in alike(doc, a):
        q.covers, q.private = [c.model_copy(deep=True) for c in covers], dict(private)
        q.note = quiet(q.note, private)


def outdated(doc: Project, a: Asset) -> list[Path]:
    """Files of the project that show or repeat what has just been covered, and can be made again: low-resolution previews and the words
    that were read before."""
    f = projects_dir() / doc.id
    same = [*alike(doc, a), *(q for q in doc.assets.values() if doubt(doc, q))]
    return [q for q in [*(f / "preview").glob("*.mp4"), *(f / "analysis" / p.id / f"{k}.json" for p in same for k in READ)] if q.exists()]


def standing(doc: Project, a: Asset, grew: bool) -> dict[str, Any]:
    """What is not settled by covering this file: copies that show things elsewhere, and files that were given out before."""
    out: dict[str, Any] = {}
    if open_ := [f"{q.id} {q.name}: {way_out(q, *d)}" for q in doc.assets.values() if (d := doubt(doc, q))]:
        out["not_shown_until_settled"] = open_
    if grew and (made := sorted(q.name for q in (projects_dir() / doc.id / "exports").glob("*") if not q.name.startswith("."))):
        out["exported_before"] = f"{', '.join(made[:8])}{f' and {len(made) - 8} more' if len(made) > 8 else ''}: made before these covers, so they may show what is covered now. Export again and delete them"
    return out


def put(doc: Project, a: Asset, new: Sequence[Cover], private: dict[str, Any], open_: Sequence[Cover] = ()) -> tuple[dict[str, Any], dict[str, str]]:
    """Give a file the covers of a search, on top of those it has. Returns what the caller has to know, and which new covers took over an old id."""
    group = alike(doc, a)
    old = {c.id: c for q in group for c in q.covers}
    had = {mark(c) for c in old.values()}
    cs, stay, freed = join(list(old.values()), new, open_)
    was = next((q.private for q in group if q.private), {})
    spread(doc, a, cs, _together(was, private))
    out: dict[str, Any] = {}
    if stay:
        out["still_covered_from_before"] = said(stay)[:20]
    if freed:
        out["open_again"] = said(freed)
    return {**out, **standing(doc, a, any(mark(c) not in had for c in cs))}, {n.id: c.id for n, c in zip(new, cs[len(stay) :], strict=True) if n.id != c.id}


def settings(doc: Project, a: Asset) -> dict[str, Any]:
    """What was looked for in a file with covers; empty when nothing of it is hidden."""
    if not covers_for(doc, a):
        return {}
    return next((q.private for q in alike(doc, a) if q.private), {}) or {"range": [0.0, a.duration]}


# --------------------------------------------------------------------------- by hand


def covered(ed: Ed, clip: str | None, asset: str | None) -> Asset:
    if asset or clip:
        aid = asset
        if clip and not asset:
            _, c = ed.find(clip)
            if not c.asset:
                raise UserError(f"{c.id} is a {c.kind} clip without a recording or picture")
            aid = c.asset
        return ed.asset(aid or "")
    have = [a for a in ed.doc.assets.values() if a.covers]
    if not have or len({q.id for q in have} - {q.id for q in alike(ed.doc, have[0])}) > 0:
        raise UserError("Which recording?", "Give clip=<id> or asset=<id>" + (f"; with covers: {', '.join(a.id for a in have)}" if have else ""))
    return have[0]


@op("screens")
def cover(
    ed: Ed, clip: str | None = None, asset: str | None = None, only: list[str] | None = None, style: Literal["blur", "pixels", "bar", "text"] | None = None, color: str | None = None, remove: list[str] | str | None = None,
    add: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Change the covers of private places in a recording or picture (media_tool hide_private finds them). They belong to the file, so every clip of it
    changes. style: blur, pixels, bar (the colour of the page, or color), text (invented words). only: these cover ids or kinds ("email").
    remove: ids, kinds or "all": what is below can be seen again. add: [{"box":[x0,y0,x1,y1],"start":2,"end":5}] in shares of the picture and
    seconds of the recording, always there without start and end, in the style and color given; for a place that moves with its page use hide_private add=[{"box":[...],"t":3.2}]."""
    a = covered(ed, clip, asset)
    if a.kind not in CAN:
        raise UserError(f"{a.id} ({a.name}) is {a.kind}: no cover can be drawn on it", "Covers go on videos, pictures and SVG drawings. Export this once as a video or picture, import that and cover it")
    group = alike(ed.doc, a)
    cs = {c.id: c.model_copy(deep=True) for q in group for c in q.covers}
    had = {mark(c) for c in cs.values()}
    names = {*cs, *(c.what for c in cs.values())}

    def named(v: list[str] | str | None, what: str) -> list[Cover]:
        want = [v] if isinstance(v, str) else list(v or [])
        if want == ["all"] or what == "only" and not want:
            return list(cs.values())
        if bad := [w for w in want if w not in names]:
            raise UserError(f"{what}: no cover {', '.join(map(repr, bad))} on {a.id}", f"Covers: {', '.join(f'{c.id} ({c.what} {c.hint})' for c in list(cs.values())[:20]) or 'none, run media_tool hide_private'}")
        return [c for c in cs.values() if c.id in want or c.what in want]

    gone = named(remove, "remove") if remove else []
    for c in gone:
        del cs[c.id]
    if (style or color) and not add:
        for c in named(only, "only"):
            c.style = style or ("bar" if color else c.style)
            c.color = color if color else c.color
            if c.what == "face" and c.style == "text":
                c.style = "blur"
    for q in add or []:
        from ..ai._vision_cover import by_hand
        from ..ai._vision_private import Reading

        still = a.kind != "video"
        if "t" in q and not still:
            raise UserError("A cover that follows its page needs a look at the recording", f'media_tool hide_private asset={a.id} params={{"add":[{{"box":[...],"t":{q["t"]}}}]}} does that')
        n = Cover(**by_hand(Reading((a.width, a.height), [0.0], [], []), q, style or ("bar" if color else "blur"), color, still, a.duration))
        cs[n.id] = n
    spread(ed.doc, a, list(cs.values()), next((q.private for q in group if q.private), {}))
    for f in outdated(ed.doc, a) if any(mark(c) not in had for c in cs.values()) else []:
        ed.files[f] = None
    out: dict[str, Any] = {}
    if gone:
        out["open_again"] = said(gone)
        copies = [q.id for q in ed.doc.assets.values() if q.derived_from in {p.id for p in group} and set(q.drawn) & {mark(c) for c in gone}]
        ed.warn(f"{len(gone)} place{'s' if len(gone) > 1 else ''} of {a.id} can be seen again: {', '.join(said(gone)[:8])}. A new search covers them once more, unless their words are in keep" + (f". {', '.join(copies)} was made with them covered and stays so" if copies else ""))
    clips = [c.id for tr in ed.seq.tracks for c in tr.clips if c.asset in {q.id for q in group}]
    ed.touched += clips
    return {
        "asset": a.id, "covers": [{"id": c.id, "what": c.what, **({"hint": c.hint} if c.hint else {}), "style": c.style} for c in list(cs.values())[:40]], "count": len(cs), "clips": clips, **out,
        **standing(ed.doc, a, any(mark(c) not in had for c in cs.values())),
    }  # fmt: skip


# --------------------------------------------------------------------------- the same thing filmed or photographed again


def search(doc: Project, old: Asset, new: Asset) -> tuple[list[Cover], dict[str, Any], list[Any]]:
    """What was looked for in one file, looked for in a newer one of the same thing: (covers, what was looked for, uncertain places)."""
    from ..ai.registry import Job, check_params, get

    t = get("hide_private")
    was = next((q.private for q in alike(doc, old) if q.private), {})
    if not was and not any(c.what != "place" for c in covers_for(doc, old)):
        return [], {}, []
    p = {k: v for k, v in was.items() if k in t.params}
    res = t.fn(Job(out=cache_dir("tools") / f"private-{new.id}"), bare(new, "the search itself"), check_params(t, p))
    return [Cover(**c) for c in res.covers or []], res.private, res.data.get("uncertain") or []


def not_there(before: Sequence[Cover], now: Sequence[Cover]) -> list[str]:
    """What was covered in the old file and was not found in the new one."""
    left = [(c.what, c.hint) for c in now]
    out = []
    for c in before:
        if (k := (c.what, c.hint)) in left:
            left.remove(k)
        elif c.what != "place":
            out.append(f"{c.what} {c.hint}".strip())
    return list(dict.fromkeys(out))


def renew(ed: Ed, old: Asset, new: Asset, both: list[tuple[float, float, str]]) -> dict[str, Any]:
    """The covers of a recording for a new take of it: searched again there, because everything may stand somewhere else."""
    before = covers_for(ed.doc, old)
    was = next((q.private for q in alike(ed.doc, old) if q.private), {})
    if not before and not was:
        return {}
    mine = next((q.private for q in alike(ed.doc, new) if q.private), {})
    found, private, unsure = search(ed.doc, old, new)
    hand = [] if any(c.what == "place" for c in new.covers) else [c.model_copy(deep=True) for c in before if c.what == "place"]
    a, b = np.array([q[0] for q in both]), np.array([q[1] for q in both])
    for c in hand:
        for path in c.paths:
            for key in path:
                x = key[0]
                key[0] = x if x < 0 or x > 5e4 else round(float(x + b[0] - a[0] if x <= a[0] else x + b[-1] - a[-1] if x >= a[-1] else np.interp(x, a, b)), 4)
    new.take_of = old.id
    cs, _, _ = join(covers_for(ed.doc, new), [*found, *hand])
    spread(ed.doc, new, cs, _together(mine, private))
    if hand:
        ed.warn(f"{len(hand)} place{'s' if len(hand) > 1 else ''} covered by hand kept {'their' if len(hand) > 1 else 'its'} position in the picture of {new.id}: look whether that is still right")
    if unsure:
        ed.warn(f"{len(unsure)} uncertain moments in the new take: media_tool hide_private on {new.id} shows them")
    if lost := not_there(before, cs):
        ed.warn(f"Covered in {old.id} and not found in {new.id}: {', '.join(lost[:12])}. Look whether {new.id} still shows them somewhere")
    return {"private_places_covered": len(cs)}
