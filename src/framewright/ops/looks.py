"""Effects, transitions, masks, copying looks."""

from __future__ import annotations

from typing import Any, Literal

from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Clip, Effect, Mask, Transition
from ..core.spoken import loosen
from ..core.timecode import fmt, snap
from ..render.registry import registry, resolve_params
from .clips import Ref
from .fields import tidy
from .registry import Ed, op
from .values import settled


def make_effect(e: Any, fps: float, dur: float) -> Effect:
    d = {"type": e} if isinstance(e, str) else dict(e)
    fx = Effect.model_validate(tidy(d, fps, dur))
    if fx.type != "glsl":
        spec = registry().get("effect", fx.type)
        fx.params = _baked(spec, fx.params)
    return fx


def _span(ed: Ed, h: Any, e: Effect, start: Any, end: Any) -> None:
    """When an effect is on, in clip seconds. Given as spoken words it stays with them."""
    for k, v in (("start", start), ("end", end)):
        if v is not None:
            setattr(e, k, ed.local(v, h) if isinstance(h, Clip) else ed.time(v))
            if isinstance(h, Clip):
                ed.tie(h, f"effects.{e.id}.{k}", v)


def _baked(spec: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Check names and options now, so mistakes surface at edit time. Presets are expanded to real values."""
    full = resolve_params(spec, params)
    for k, v in full.items():
        p = spec.params[k]
        if p["type"] == "enum" and isinstance(v, str) and v not in p["options"]:
            raise UserError(f"{spec.id}.{k}: {v!r} is not an option", f"Options: {', '.join(p['options'])}")
        if p["type"] == "color" and isinstance(v, str):
            from ..core.color import parse_color

            parse_color(v)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and "min" in p and not (p["min"] - 1e-9 <= v <= p["max"] + 1e-9):
            raise UserError(f"{spec.id}.{k} = {v} is outside {p['min']}..{p['max']}")
    base = spec.defaults()
    return {k: v for k, v in full.items() if v != base.get(k)}


def _hosts(ed: Ed, clip: Ref | None, track: str | None, sequence: bool) -> list[tuple[str, Any]]:
    if sequence:
        return [("sequence", ed.seq)]
    if track:
        return [(track, ed.track(track))]
    if clip is None:
        raise UserError("Say where: clip, track or sequence=true")
    return [(c.id, c) for _, c in ed.select(clip)]


@op("looks")
def add_effect(ed: Ed, effect: Any, clip: Ref | None = None, track: str | None = None, sequence: bool = False, params: dict[str, Any] | None = None, mix: Any = None, index: int | None = None) -> dict[str, Any]:
    """Add an effect to clips, a track or the whole picture. effect: an id from catalog(kind="effects") or
    {type, params, mix, masks, start, end, post}. params may include "preset". type "glsl" takes params.code with
    "vec4 effect(vec2 uv)" for a custom shader."""
    made, kind = {}, ""
    span = [effect.get(k) for k in ("start", "end")] if isinstance(effect, dict) else [None, None]
    if isinstance(effect, dict):
        effect = {k: v for k, v in effect.items() if k not in ("start", "end")}
    for name, h in _hosts(ed, clip, track, sequence):
        dur = h.duration if isinstance(h, Clip) else ed.seq.end() or 1
        e = make_effect(effect, ed.fps, dur)
        _span(ed, h, e, *span)
        if params:
            merged = make_effect({"type": e.type, "params": {**e.params, **params}}, ed.fps, dur)
            e.params = merged.params
        if mix is not None:
            e.mix = tidy(mix, ed.fps, dur)
        h.effects.insert(len(h.effects) if index is None else index, e)
        made[name], kind = e.id, e.type
        if isinstance(h, Clip):
            ed.touched.append(h.id)
    return {"effect": kind, "ids": made}


def _find_fx(ed: Ed, effect: str, clip: Ref | None, track: str | None, sequence: bool) -> list[tuple[Any, Effect]]:
    out = []
    hosts = _hosts(ed, clip, track, sequence) if clip or track or sequence else [("", h) for h in [ed.seq, *ed.seq.tracks, *[c for t in ed.seq.tracks for c in t.clips]]]
    for _, h in hosts:
        for e in h.effects:
            if effect in (e.id, e.type) or effect == "all":
                out.append((h, e))
    if not out:
        have = sorted({f"{e.type} ({e.id})" for _, h in hosts for e in h.effects})
        raise UserError(f"No effect {effect!r} there", f"Present: {', '.join(have) or 'none'}")
    return out


@op("looks")
def set_effect(ed: Ed, effect: str, clip: Ref | None = None, track: str | None = None, sequence: bool = False, params: dict[str, Any] | None = None, mix: Any = None, enabled: bool | None = None, masks: list[Any] | None = None, start: Any = None, end: Any = None, post: bool | None = None) -> dict[str, Any]:
    """Change an effect in place (by effect id or type). Only the given params change; they may be keyframed, or relative ("+20%", "x2"). start/end: clip seconds, or
    spoken words, between which it is on."""
    hits = _find_fx(ed, effect, clip, track, sequence)
    for h, e in hits:
        dur = h.duration if isinstance(h, Clip) else ed.seq.end() or 1
        if params:
            now = {k: settled(e, f"params.{k}", v, ed.look) for k, v in params.items()}
            e.params = make_effect({"type": e.type, "params": {**e.params, **now}}, ed.fps, dur).params
        if mix is not None:
            e.mix = tidy(settled(e, "mix", mix, ed.look), ed.fps, dur)
        if enabled is not None:
            e.enabled = enabled
        if masks is not None:
            e.masks = [Mask.model_validate(tidy(m, ed.fps, dur)) for m in masks]
        _span(ed, h, e, start, end)
        if post is not None:
            e.post = post
        if isinstance(h, Clip):
            ed.touched.append(h.id)
    return {"changed": [e.id for _, e in hits]}


@op("looks")
def remove_effect(ed: Ed, effect: str, clip: Ref | None = None, track: str | None = None, sequence: bool = False) -> dict[str, Any]:
    """Remove effects by id, type or "all"."""
    hits = _find_fx(ed, effect, clip, track, sequence)
    for h, e in hits:
        h.effects = [q for q in h.effects if q is not e]
        if isinstance(h, Clip):
            ed.touched.append(h.id)
    return {"removed": [e.id for _, e in hits]}


@op("looks")
def look(ed: Ed, name: str, clip: Ref | None = None, amount: float = 1.0, sequence: bool = False) -> dict[str, Any]:
    """Apply a colour look (LUT) by id from catalog(kind="luts"), a .cube asset or path. Replaces an earlier look. name="none" removes it."""
    from ..library.luts import lut_table

    if name != "none":
        lut_table(name, ed.doc)
    ids = []
    for n, h in _hosts(ed, clip, None, sequence):
        h.effects = [e for e in h.effects if not (e.type == "lut" and e.params.get("lut"))]
        if name != "none":
            h.effects.append(Effect(type="lut", params={"lut": name, **({"amount": amount} if amount != 1 else {})}))
        ids.append(n)
        if isinstance(h, Clip):
            ed.touched.append(h.id)
    return {"look": name, "on": ids}


@op("looks")
def transition(ed: Ed, type: str = "crossfade", clip: Ref | None = None, duration: float | None = None, all_cuts: bool = False, track: str | None = None, side: Literal["in", "out"] = "in", align: float = 0.5, ease: str = "linear", params: dict[str, Any] | None = None, audio: bool = True) -> dict[str, Any]:
    """Put a transition at the start of clips (against the previous clip, or from nothing), or with side="out" at the end.
    all_cuts=true does every cut on the track (default: the main video track). type: id from catalog(kind="transitions"); params may include "preset".
    "none" removes transitions."""
    p, d = {}, 0.0
    if type != "none":
        spec = registry().get("transition", type)
        p = _baked(spec, params or {})
        d = duration if duration is not None else spec.dur
    done = []
    if all_cuts:
        tr = ed.main(track)
        hits = [(tr, c) for c in tr.clips if tl.prev_clip(tr, c, ed.fps)]
        if not hits:
            raise UserError(f"Track {tr.id} has no cuts between touching clips")
    elif clip is not None:
        hits = ed.select(clip)
    else:
        raise UserError("Give clip or all_cuts=true")
    for tr, c in hits:
        if type == "none":
            if side == "in" or all_cuts:
                c.transition_in = None
            if side == "out" or all_cuts:
                c.transition_out = None
            done.append(c.id)
            continue
        prev = tl.prev_clip(tr, c, ed.fps) if side == "in" else None
        room = min(c.duration, prev.duration) if prev else c.duration
        dd = snap(min(d, room * 0.9), ed.fps)
        if dd < d - 1e-3:
            ed.warn(f"{c.id}: transition shortened to {dd:.2f}s, the clips are short")
        dd = max(dd, 1 / ed.fps)
        t = Transition(type=type, duration=dd, align=align, ease=ease, params=p, audio=audio)
        if side == "in":
            c.transition_in = t
            if prev:
                need_a, need_b = dd * (1 - align), dd * align
                ha, hb = tl.handles(ed.doc, prev)[1], tl.handles(ed.doc, c)[0]
                if ha + 0.02 < need_a or hb + 0.02 < need_b:
                    ed.warn(f"Cut at {fmt(c.start)}: not enough unused source around it, edge frames will hold for up to {max(need_a - ha, need_b - hb):.2f}s")
        else:
            c.transition_out = t
        ed.touched.append(c.id)
        done.append(c.id)
    return {"type": type, "clips": done}


@op("looks")
def add_mask(ed: Ed, clip: Ref, mask: dict[str, Any], effect: str | None = None) -> dict[str, Any]:
    """Mask a clip, or one of its effects (effect = id or type). Positions and sizes are 0..1 of the clip, feather/expand in px.
    types: rect, ellipse, path (points or d), linear, radial, split, star, heart, brush, text, luma, color, asset (AI matte).
    mode: add, subtract, intersect. track: follow motion-track data."""
    ids = []
    for _, c in ed.select(clip):
        m = Mask.model_validate(tidy(mask, ed.fps, c.duration))
        if m.type == "asset":
            m.asset = ed.asset(m.asset or "").id
        if m.track and m.track not in ed.doc.tracks_data:
            raise UserError(f"No motion track {m.track!r}", f"Tracks: {', '.join(ed.doc.tracks_data) or 'none'}")
        if effect:
            e = next((q for q in c.effects if effect in (q.id, q.type)), None)
            if e is None:
                raise UserError(f"{c.id} has no effect {effect!r}")
            e.masks.append(m)
        else:
            c.masks.append(m)
        ids.append(m.id)
        ed.touched.append(c.id)
    return {"masks": ids}


@op("looks")
def remove_mask(ed: Ed, clip: Ref, mask: str = "all") -> dict[str, Any]:
    """Remove masks by id or type, or all, from clips and their effects."""
    n = 0
    for _, c in ed.select(clip):
        for h in [c, *c.effects]:
            keep = [m for m in h.masks if mask != "all" and mask not in (m.id, m.type)]
            n += len(h.masks) - len(keep)
            h.masks = keep
        ed.touched.append(c.id)
    if not n:
        raise UserError(f"No mask {mask!r} there")
    return {"removed": n}


COPY = {
    "effects": ["effects"], "transform": ["transform", "size", "fit", "crop"], "animation": ["anim_in", "anim_out", "anim_loop"], "masks": ["masks"],
    "style": ["opacity", "blend", "radius", "border", "device", "background", "motion_blur"], "audio": ["audio"], "text": ["text"], "captions": ["captions"], "speed": ["retime"],
}  # fmt: skip


@op("looks")
def copy_attributes(ed: Ed, source: str, clip: Ref, what: list[str] | None = None) -> dict[str, Any]:
    """Paste attributes from one clip onto others. what: effects, transform, animation, masks, style, audio, text (style only), captions, speed.
    Default: effects + style."""
    _, s = ed.find(source)
    what = what or ["effects", "style"]
    bad = [w for w in what if w not in COPY]
    if bad:
        raise UserError(f"Cannot copy {bad[0]!r}", f"Choose from {', '.join(COPY)}")
    hits = [x for x in ed.select(clip) if x[1] is not s]
    for tr, c in hits:
        d = c.model_dump(mode="json")
        sd = loosen(s.model_copy(deep=True)).model_dump(mode="json")
        for w in what:
            for f in COPY[w]:
                if f == "text" and c.text:
                    d["text"] = {**(sd["text"] or {}), "text": c.text.text}
                else:
                    d[f] = sd[f]
        for e in d["effects"]:
            e.pop("id", None)
        tr.clips[tr.clips.index(c)] = Clip.model_validate(d)
        ed.touched.append(c.id)
    return {"clips": [c.id for _, c in hits], "copied": what}


@op("looks")
def matte(ed: Ed, clip: str, by: str | None = None, mode: Literal["auto", "alpha", "luma"] = "auto", invert: bool = False) -> dict[str, Any]:
    """Track matte: show the clip only where another clip (or matte asset) is. That clip is then hidden. by=null removes it."""
    from ..core.model import Matte

    _, c = ed.find(clip)
    if by is None:
        c.matte = None
        return {"clip": c.id, "matte": None}
    hit = ed.seq.find(by)
    c.matte = Matte(clip=hit[1].id, mode=mode, invert=invert) if hit else Matte(asset=ed.asset(by).id, mode=mode, invert=invert)
    ed.touched.append(c.id)
    return {"clip": c.id, "matte": by}


@op("looks")
def behind_subject(ed: Ed, clip: Ref, matte: str | None = None, subject: str | None = None) -> dict[str, Any]:
    """Put a clip (usually big text), or several such as a whole title (clip="group:g_1"), behind the person: the footage lies above it once more, cut
    out with a matte asset made by media_tool remove_background. matte: that asset, default the one made from the footage below. subject = footage
    clip (default: found under it, every shot that shows it)."""
    from ..core.model import new_id

    els = ed.select(clip)
    row = max(ed.seq.tracks.index(t) for t, _ in els)
    lo, hi = min(c.start for _, c in els), max(c.end for _, c in els)
    own = {c.id for _, c in els}
    if matte is None:
        under = {c.asset for t in ed.seq.tracks for c in t.clips if c.kind == "video" and c.start < hi and c.end > lo and c.id not in own}
        made = [a for a in ed.doc.assets.values() if "matte" in a.tags and a.derived_from and any(ed.same_as(a.derived_from, u) for u in under if u)]
        if not made:
            raise UserError("There is no matte of the footage below", 'media_tool(tool="remove_background", asset=<the footage>, used_only=true) makes it, then again')
        m = made[-1]
    else:
        m = ed.asset(matte)
    if subject:
        where, one = ed.find(subject)
        cand = [(where, one)]
    else:
        cand = [(t, c) for t in ed.seq.tracks for c in t.clips if c.asset and m.derived_from and ed.same_as(m.derived_from, c.asset) and c.start < hi and c.end > lo and not any(k.type == "asset" for k in c.masks)]
        if not cand:
            raise UserError("Could not find the footage this matte belongs to under the clip", "Pass subject=<clip id>")
        cand = [(t, c) for t, c in cand if t is cand[0][0]]
    made_ids, host = [], None
    for _, s in cand:
        a, b = max(s.start, lo), min(s.end, hi)
        if b - a < 0.5 / ed.fps:
            continue
        top = s
        if a > s.start + 1e-6 or b < s.end - 1e-6:
            top = tl.tail_cut(tl.head_cut(s, a - s.start, ed.fps), s.end - b)
        top = top.model_copy(deep=True)
        top.id = new_id("c")
        top.audio.mute = True
        top.background = None
        top.transition_in = top.transition_out = None
        top.name = "Subject cut-out"
        top.masks = [Mask(type="asset", asset=m.id), *top.masks]
        host = tl.free_track(ed.seq, a, b, "video", row + 1)
        ed.put(host, top, "error")
        ed.touched.append(top.id)
        made_ids.append(top.id)
    if host is None:
        raise UserError("The footage and the clip are never on screen together")
    return {"cutout": made_ids[0] if len(made_ids) == 1 else made_ids, "track": host.id, "from": fmt(lo), "to": fmt(hi)}
