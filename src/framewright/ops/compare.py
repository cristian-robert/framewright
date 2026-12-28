"""Before and after: two pictures or two clips in one clip that wipes, stands side by side or fades from one to the other."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Asset, Clip, CompareSpec, Project, Sequence, Side, Track
from ..core.timecode import fmt, snap
from .registry import Ed, op

LABELS = {
    "en": ("Before", "After"), "ro": ("Înainte", "După"), "de": ("Vorher", "Nachher"), "fr": ("Avant", "Après"), "es": ("Antes", "Después"), "it": ("Prima", "Dopo"), "pt": ("Antes", "Depois"),
    "nl": ("Voor", "Na"), "pl": ("Przed", "Po"), "hu": ("Előtte", "Utána"),
}  # fmt: skip


def _look(ed: Ed, a: Asset, t: float) -> np.ndarray:
    """One whole frame of a file, as the renderer reads it."""
    assert ed.grab
    k = min(1.0, 1400 / max(a.width, a.height))
    w, h = max(2, round(a.width * k)), max(2, round(a.height * k))
    d = Project(id=ed.doc.id, name="", active="s", assets={a.id: a})
    kind = "image" if a.kind == "image" else "video"
    d.sequences["s"] = Sequence(id="s", width=w, height=h, fps=30, tracks=[Track(id="v", clips=[Clip(kind=kind, asset=a.id, src_in=0 if kind == "image" else max(0.0, min(t, a.duration - 0.05)), duration=1, fit="fill")])])  # type: ignore[arg-type]
    return ed.grab(d, "s", [0.0], w)[0][..., :3]


def line_up(ed: Ed, s: CompareSpec, dur: float, force: bool = False) -> dict[str, Any]:
    """Lay the after picture on the before picture and keep the part both show. Returns what was found."""
    from ..library import align

    a, b = ed.asset(s.before.asset), ed.asset(s.after.asset)
    s.warp, s.area = None, [0.0, 0.0, 1.0, 1.0]
    shape = abs(a.width / a.height / (b.width / b.height) - 1) > 0.004
    if ed.grab is None:
        return {"aligned": "not looked at"}
    try:
        found = align.fit(_look(ed, a, s.before.src_in + dur / 2), _look(ed, b, s.after.src_in + dur / 2))
    except Exception as e:
        if force:
            raise
        ed.warn(f"The two could not be compared for alignment: {e}")
        found = None
    if found is None:
        if force:
            raise UserError("The two pictures have too little in common to be aligned", "They must show the same thing from about the same place. align=\"off\" lays them over each other as they are")
        if shape:
            ed.warn(f"{a.name} and {b.name} have different shapes ({a.width}x{a.height}, {b.width}x{b.height}) and no common details; the second is cut to the shape of the first")
        return {"aligned": "no", "why": "they do not show the same thing from about the same place"}
    if found.model == "same":
        s.warp = None if not shape else [[round(float(q), 9) for q in r] for r in found.warp]
        return {"aligned": "they already lie exactly on each other", "agree": f"{found.share:.0%} of the details"}
    area = align.shared(found.warp)
    share = (area[2] - area[0]) * (area[3] - area[1])
    if share < 0.4 and not force:
        ed.warn(f"The two overlap in only {share:.0%} of the picture, so they were not aligned; align=\"force\" does it all the same")
        return {"aligned": "no", "why": f"they overlap in only {share:.0%}"}
    s.warp, s.area = [[round(float(q), 9) for q in r] for r in found.warp], area
    if a.kind == "video" and b.kind == "video" and dur > 1:  # one fit serves the whole clip only when neither camera moves
        late = align.fit(_look(ed, a, s.before.src_in + dur * 0.92), _look(ed, b, s.after.src_in + dur * 0.92))
        if late is None or np.abs(late.warp @ [0.5, 0.5, 1] / (late.warp @ [0.5, 0.5, 1])[2] - found.warp @ [0.5, 0.5, 1] / (found.warp @ [0.5, 0.5, 1])[2]).max() > 0.012:
            ed.warn("The cameras of the two clips move differently: they match in the middle of the clip and drift apart towards its ends. Run media_tool stabilize on both first, or use style=\"side\"")
    how = {"move": "moved and scaled", "turn": "moved, scaled and turned", "tilt": "moved and tilted"}[found.model]
    return {"aligned": f"{how}, up to {found.moved * 100:.1f} % of the picture", "left_over_px": round(found.off * max(ed.seq.width, ed.seq.height), 2), "agree": f"{found.share:.0%} of the details", "shown": f"{share:.0%} of the before picture"}


def _side(ed: Ed, v: Any, what: str, label: str) -> Side:
    """An asset, {"asset":..., "src_in":...} or a clip of this sequence."""
    d = dict(v) if isinstance(v, dict) else {"asset": v}
    ref = str(d.get("asset") or d.get("clip") or "")
    hit = ed.seq.find(ref) if ref else None
    if hit and hit[1].asset:
        d = {"asset": hit[1].asset, "src_in": d.get("src_in", hit[1].src_in)}
        ref = hit[1].asset or ""
    if not ref:
        raise UserError(f"{what} is missing", "Give the asset ids of two pictures or two videos: before=\"a_1\", after=\"a_2\"")
    a = ed.asset(ref)
    if a.kind not in ("image", "video") or not a.width:
        raise UserError(f"{a.name} is {a.kind}, not a picture or a video", "Export or render it first, then import that file")
    t = ed.source(d["src_in"], a) if d.get("src_in") else 0.0
    if a.kind == "video" and t >= a.duration:
        raise UserError(f"src_in {t:.2f}s is past the end of {a.name} ({a.duration:.2f}s)")
    return Side(asset=a.id, src_in=round(t, 6) if a.kind == "video" else 0.0, label=str(d.get("label", label)))


@op("clips")
def before_after(
    ed: Ed, before: Any = None, after: Any = None, style: Literal["slide", "side", "cross"] | None = None, at: Any = None, duration: Any = None, labels: list[str] | bool | None = None, motion: Literal["sweep", "reveal", "loop", "still"] | None = None,
    direction: Literal["horizontal", "vertical"] | None = None, align: Literal["auto", "off", "force"] | None = None, focus: list[float] | None = None, sound: Literal["none", "before", "after"] = "none", clip: str | None = None,
    track: str | None = None, name: str | None = None, **more: Any,
) -> dict[str, Any]:  # fmt: skip
    """Compare two pictures or two videos: before and after, old and new. before, after: asset ids, or {"asset":"a_1","src_in":2}.
    style: slide (a divider wipes over: shows before, sweeps to after, comes back to the middle), side (next to each other, on a vertical
    canvas above each other), cross (one fades into the other). Both sides are laid on each other point by point by themselves when they differ a
    little in place, size or angle; the reply says how far they were apart. align="off" leaves them as they are. One clip draws both sides,
    divider, handle and labels, so nothing runs out of step, in every canvas shape and at every speed.
    motion: sweep, reveal (ends on after), loop (starts and ends alike), still; or position={"kf":[[0,1],[2,0.3]]} for the divider (1 = all before).
    direction: vertical = the divider moves up and down, or the two are stacked. labels: ["Old","New"], false = none. focus: [x, y] 0..1 that stays
    in view when the shape crops. sound: whose sound is heard. clip=<id> changes one: give only what is new. More fields: line, line_color,
    handle, colors (label grounds), label_size, font, size, radius, fit="contain" (nothing is cropped)."""
    from . import clips as cl
    from .charts import brand_look, spoken_here

    given: dict[str, Any] = {k: v for k, v in {"style": style, "motion": motion, "focus": focus}.items() if v is not None}
    given |= {k: more.pop(k) for k in list(more) if k in CompareSpec.model_fields and k not in ("before", "after", "warp", "area")}
    if direction:
        given["upright"] = direction == "horizontal"
    if focus and not (len(focus) == 2 and all(0 <= q <= 1 for q in focus)):
        raise UserError("focus is [x, y], each 0..1 of the picture")
    names = ["", ""] if labels is False else list(labels) if isinstance(labels, list) else None
    if names is not None and len(names) != 2:
        raise UserError("labels are two words", '["Before", "After"], or false for none')
    if clip:
        return _change(ed, clip, before, after, given, names, align, at, duration, name, more)
    words = LABELS[spoken_here(ed).split("-")[0]] if names is None else names
    one, two = _side(ed, before, "before", words[0]), _side(ed, after, "after", words[1])
    s = CompareSpec.model_validate({"before": one.model_dump(), "after": two.model_dump(), "motion": "reveal" if style == "cross" else "sweep", **given})
    brand, body, _ = brand_look(ed.doc)
    if "colors" not in given and brand:
        s.colors = [s.colors[0], brand[0]]
    if "font" not in given and body:
        s.font = body
    main = tl.append_track(ed.seq, "compare")
    t0 = ed.time(at) if at is not None else max((c.end for c in main.clips), default=0.0) if main and main.type == "video" else 0.0
    left = [ed.asset(q.asset).duration - q.src_in for q in (s.before, s.after) if ed.asset(q.asset).kind == "video"]
    dur = ed.length(duration, t0) if duration is not None else min([*left, 12.0]) if left else 5.0
    if left and dur > min(left) + 0.05:
        ed.warn(f"The shorter video lasts {min(left):.2f} s; its last frame stays for the other {dur - min(left):.2f} s")
    if dur < 2 and s.position is None and s.motion in ("sweep", "loop"):
        ed.warn(f"{dur:.1f} s is short for a sweep; 3 to 6 s let people see both")
    look = {"aligned": "off"} if align == "off" else line_up(ed, s, dur, align == "force")
    a = ed.asset(s.before.asset)
    ratio = (s.area[2] - s.area[0]) * a.width / ((s.area[3] - s.area[1]) * a.height) / (ed.seq.width / ed.seq.height)
    if s.style != "side" and "size" not in more and more.get("fit", "cover") == "cover" and min(ratio, 1 / ratio) < 0.5 and focus is None:
        ed.warn(f"Only {min(ratio, 1 / ratio):.0%} of the pictures fits this shape, cut around the middle. focus=[x, y] chooses the part, style=\"side\" or fit=\"contain\" shows more")
    if track is None and main and main.type == "video" and not main.locked and not tl.overlaps(main, snap(t0, ed.fps), snap(t0 + dur, ed.fps)):
        track = main.id
    fit = more.pop("fit", "cover")
    r = cl.add(ed, kind="compare", track=track, at=t0 if at is None else at, duration=dur if duration is None else duration, name=name or "Before and after", compare=s.model_dump(mode="json"), fit=fit, **more)
    out = {**r, "style": s.style, **look}
    if sound != "none":
        q = s.before if sound == "before" else s.after
        a = ed.asset(q.asset)
        if not a.has_audio:
            raise UserError(f"{a.name} has no sound", "sound=\"none\", or the other one")
        c = ed.find(r["clip"])[1]
        got = cl.add(ed, asset=a.id, kind="audio", at=c.start, src_in=q.src_in, duration=min(c.duration, a.duration - q.src_in), name=f"Sound of {sound}")
        c.group = c.group or f"g_{c.id[2:]}"
        ed.find(got["clip"])[1].group = c.group
        out["sound"] = got["clip"]
    return out


def _change(ed: Ed, ref: str, before: Any, after: Any, given: dict[str, Any], names: list[str] | None, align: str | None, at: Any, duration: Any, name: str | None, more: dict[str, Any]) -> dict[str, Any]:
    from . import clips as cl

    _, c = ed.find(ref)
    if not c.compare:
        raise UserError(f"{c.id} is a {c.kind} clip, not a comparison", "Leave clip out to make one from before and after")
    was = c.compare
    s = CompareSpec.model_validate({**was.model_dump(mode="json"), **given})
    if before is not None:
        s.before = _side(ed, before, "before", was.before.label)
    if after is not None:
        s.after = _side(ed, after, "after", was.after.label)
    if names is not None:
        s.before.label, s.after.label = names
    look: dict[str, Any] = {}
    if align == "off":
        s.warp, s.area = None, [0.0, 0.0, 1.0, 1.0]
        look = {"aligned": "off"}
    elif before is not None or after is not None or align:
        look = line_up(ed, s, c.duration, align == "force")
    c.compare = s
    if name:
        c.name = name
    ed.touched.append(c.id)
    rest = {**more, **({"start": at} if at is not None else {}), **({"duration": duration} if duration is not None else {})}
    if rest:
        cl.set(ed, c.id, rest)
    return {"clip": c.id, "style": s.style, **look}


def refill(ed: Ed, c: Clip, side: str, a: Asset, src_in: float) -> list[str]:
    """Another picture on one side of a saved comparison."""
    s = c.compare
    assert s
    q = s.before if side == "before" else s.after
    q.asset, q.src_in = a.id, src_in if a.kind == "video" else 0.0
    if a.kind == "video" and a.duration - src_in < c.duration - 0.05:
        return [f"{side}: {a.name} is short, its last frame stays from {fmt(a.duration - src_in)}"]
    return []

