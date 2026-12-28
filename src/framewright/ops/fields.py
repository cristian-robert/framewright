"""Dotted-path access to clip fields, with the short names agents reach for."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ..core import anim
from ..core.errors import UserError
from ..core.model import Clip, TextSpec

SHORT = {
    "x": "transform.x", "y": "transform.y", "scale": "transform.scale", "rotation": "transform.rotation", "anchor": "transform.anchor",
    "rotate_x": "transform.rotate_x", "rotate_y": "transform.rotate_y", "z": "transform.z", "perspective": "transform.perspective",
    "skew_x": "transform.skew_x", "skew_y": "transform.skew_y", "flip_h": "transform.flip_h", "flip_v": "transform.flip_v", "corners": "transform.corners",
    "gain_db": "audio.gain_db", "volume": "audio.gain_db", "pan": "audio.pan", "mute": "audio.mute", "fade_in": "audio.fade_in", "fade_out": "audio.fade_out", "pitch": "audio.pitch",
    "speed": "retime.speed", "reverse": "retime.reverse", "freeze": "retime.freeze", "sampling": "retime.sampling", "loop": "retime.loop", "blend_mode": "blend",
    "font": "text.font", "size_px": "text.size", "font_size": "text.size", "align": "text.align", "style": "captions.style",
}  # fmt: skip

# On these kinds the plain word means the kind's own field, not the clip-level one.
OWN: dict[str, dict[str, str]] = {
    "text": {"size": "text.size", "color": "text.color", "gradient": "text.gradient"},
    "shape": {"color": "shape.fill", "gradient": "shape.gradient", "radius": "shape.radius"},
    "captions": {"size": "captions.overrides.size", "color": "captions.overrides.color", "gradient": "captions.overrides.gradient"},
}

POSITIONS = {
    "center": (0.5, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0), "left": (0.0, 0.5), "right": (1.0, 0.5),
    "top_left": (0.0, 0.0), "top_right": (1.0, 0.0), "bottom_left": (0.0, 1.0), "bottom_right": (1.0, 1.0),
    "lower_third": (0.5, 0.78), "upper_third": (0.5, 0.22),
}  # fmt: skip


# A plain word for these means the part everybody means, as it does in op add
WORDED = {"text": ("text.text", ("text",)), "captions": ("captions.style", ("captions",)), "shape": ("shape.shape", ("shape",)), "generator": ("generator.type", ("generator",))}


def resolve_path(path: str, c: Clip) -> str:
    head = path.split(".")[0]
    if path in OWN.get(c.kind, {}):
        return OWN[c.kind][path]
    if path in SHORT and not (path in Clip.model_fields):
        return SHORT[path]
    if head in Clip.model_fields:
        return path
    if c.kind == "text" and head in TextSpec.model_fields:
        return "text." + path
    if c.kind == "shape" and c.shape and head in type(c.shape).model_fields:
        return "shape." + path
    if c.kind == "compare" and c.compare and head in type(c.compare).model_fields:
        return "compare." + path
    if c.kind == "slide" and c.slide and head in type(c.slide).model_fields:
        return "slide." + path
    if c.kind == "chart" and c.chart and head in type(c.chart).model_fields:
        return "chart." + path
    if c.kind == "captions" and c.captions and head in type(c.captions).model_fields:
        return "captions." + path
    if c.kind == "captions":
        return "captions.overrides." + path
    raise UserError(f"Clip {c.id} ({c.kind}) has no field {path!r}", f"Top-level fields: {', '.join(Clip.model_fields)}. Short names: {', '.join(SHORT)}.")


def get_path(o: Any, path: str) -> Any:
    for p in path.split("."):
        if o is None:
            return None
        if isinstance(o, list):
            o = _item(o, p)
        elif isinstance(o, dict):
            o = o.get(p)
        else:
            o = getattr(o, p, None)
    return o


def _item(lst: list[Any], key: str) -> Any:
    """List items by index, id or type: effects.0, effects.fx_ab12, effects.glow"""
    if key.lstrip("-").isdigit():
        i = int(key)
        if -len(lst) <= i < len(lst):
            return lst[i]
        raise UserError(f"Index {i} is out of range (0..{len(lst) - 1})")
    for it in lst:
        g = it.get if isinstance(it, dict) else lambda k, it=it: getattr(it, k, None)
        if key in (g("id"), g("type")):
            return it
    raise UserError(f"No item {key!r} in the list")


def set_value(c: Clip, path: str, value: Any, fps: float) -> Clip:
    """A new clip with one field changed, revalidated."""
    path = resolve_path(path, c)
    if isinstance(value, str) and path in WORDED:
        if c.kind not in WORDED[path][1]:
            raise UserError(f"Clip {c.id} is a {c.kind} clip and has no {path}", f'Texts: clip="kind:{WORDED[path][1][0]}"')
        path = WORDED[path][0]
    elif isinstance(value, str) and path in ("anim_in", "anim_out", "anim_loop", "transition_in", "transition_out"):
        value = {"type": value}
    if not path.endswith("counter"):  # whose from and to are numbers to count, not a move
        value = tidy(value, fps, c.duration)
    d = c.model_dump(mode="json")
    parts = path.split(".")
    o: Any = d
    for i, p in enumerate(parts[:-1]):
        nxt = _item(o, p) if isinstance(o, list) else o.get(p)
        if nxt is None and isinstance(o, dict):
            nxt = {}
            o[p] = nxt
        if not isinstance(nxt, (dict, list)):
            raise UserError(f"{'.'.join(parts[: i + 1])} is not an object")
        o = nxt
    last = parts[-1]
    if isinstance(o, list):
        it = _item(o, last)
        o[o.index(it)] = value
    elif isinstance(value, dict) and isinstance(o.get(last), dict) and not anim.is_animated(value) and not anim.is_animated(o[last]):
        o[last] = _merge(o[last], value)
    else:
        o[last] = value
    return Clip.model_validate(d)


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) and not anim.is_animated(v) and not anim.is_animated(out[k]) else v
    return out


def tidy(v: Any, fps: float, dur: float) -> Any:
    """Normalise keyframe shorthands anywhere inside a value."""
    if isinstance(v, BaseModel):
        v = v.model_dump(mode="json")
    if isinstance(v, dict):
        if "kf" in v or "expr" in v or ("from" in v and "to" in v and set(v) <= {"from", "to", "start", "end", "duration", "ease"}):
            return anim.normalise(v, fps, dur)
        return {k: x if k == "counter" else tidy(x, fps, dur) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x, fps, dur) for x in v]
    return v


def expand_short(fields: dict[str, Any], kind: str) -> dict[str, Any]:
    """Nest short names for a new clip: {"scale": 1.2} -> {"transform": {"scale": 1.2}}"""
    out: dict[str, Any] = {}

    def put(path: str, v: Any) -> None:
        o = out
        ps = path.split(".")
        for p in ps[:-1]:
            o = o.setdefault(p, {})
        if isinstance(v, dict) and isinstance(o.get(ps[-1]), dict) and not anim.is_animated(v):
            o[ps[-1]] = _merge(o[ps[-1]], v)
        else:
            o[ps[-1]] = v

    for k, v in fields.items():
        if k in ("text",) and isinstance(v, str):
            put("text.text", v)
        elif k == "captions" and isinstance(v, str):
            put("captions.style", v)
        elif k == "shape" and isinstance(v, str):
            put("shape.shape", v)
        elif k == "generator" and isinstance(v, str):
            put("generator.type", v)
        elif k == "html" and isinstance(v, str):
            put("html.html" if "<" in v else ("html.url" if v.startswith("http") else "html.path"), v)
        elif k in ("anim_in", "anim_out", "anim_loop") and isinstance(v, str):
            put(k, {"type": v})
        elif k in ("transition_in", "transition_out") and isinstance(v, str):
            put(k, {"type": v})
        elif k == "effects" and isinstance(v, list):
            put(k, [{"type": e} if isinstance(e, str) else e for e in v])
        elif k == "fit" and isinstance(v, bool) and kind == "text":  # shrink to max_width; the clip's own fit is contain, cover...
            put("text.fit", v)
        elif k in OWN.get(kind, {}):
            put(OWN[kind][k], v)
        elif k.split(".")[0] in Clip.model_fields:
            put(k, v)
        elif k in SHORT:
            put(SHORT[k], v)
        elif kind == "text" and k.split(".")[0] in TextSpec.model_fields:
            put("text." + k, v)
        elif kind == "shape":
            put("shape." + k, v)
        elif kind == "captions":
            from ..core.model import CaptionSpec

            put(("captions." if k in CaptionSpec.model_fields else "captions.overrides.") + k, v)
        else:
            out[k] = v
    return out
