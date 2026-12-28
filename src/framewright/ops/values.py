"""What every field may hold, checked when it is written, and values given relative to what is there ("+20%", "-6 dB", "x1.2").

The ranges are wide. They catch a wrong unit (150 for 150 %, pixels where a share belongs), never a matter of taste. The project model
itself stays loose, so that a project with an old mistake in it still opens and can be repaired.
"""

from __future__ import annotations

import math
import re
import types
import typing
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ..core import anim
from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import AnimPreset, AudioFx, CaptionSpec, ChartSpec, Clip, Effect, GeneratorSpec, Mask, Project, Sequence, Track, Transition, Word
from .fields import SHORT, _item

BIG = 1e6


@dataclass(frozen=True)
class Rule:
    kind: Literal["number", "pair", "size", "color", "colors", "numbers", "corners", "points", "trim", "ease", "ramp", "ranges", "option", "yes", "any"]
    lo: float = -BIG
    hi: float = BIG
    eg: Any = 12
    say: str = ""  # what the number means
    of: str = ""  # "w" or "h": "50%" is a share of this side of the canvas
    share: bool = False  # 1 means 100 %
    db: bool = False
    place: bool = False  # a point on the canvas: relative percentages are shares of the canvas
    null: bool = False
    still: bool = False  # cannot be animated
    options: tuple[str, ...] = ()


class Bad(Exception):
    def __init__(self, what: str, hint: str = "", range: bool = False):
        self.what, self.hint, self.range = what, hint, range


@dataclass
class Trouble:
    path: str
    value: Any
    what: str
    hint: str
    range: bool  # it can be drawn, but the number makes no sense

    @property
    def key(self) -> tuple[str, str]:
        return self.path, repr(self.value)


@dataclass
class Look:
    """Where a value lives: what an expression may ask for, and what 100 % means."""

    doc: Project | None = None
    w: float = 1920
    h: float = 1080
    dur: float = 3.0
    fps: float = 30.0


def _n(lo: float = -BIG, hi: float = BIG, eg: Any = 12, say: str = "", **k: Any) -> Rule:
    return Rule("number", lo, hi, eg, say, **k)


SEC = _n(0, 360000, 0.5, "seconds")
MOMENT = _n(-360000, 360000, 0.5, "seconds in the clip")  # a cut leaves what lay before it at times below 0
SHARE = _n(0, 1, 0.5, "0 to 1", share=True)
PX = _n(0, 100000, 24, "px")
MOVE = _n(-100000, 100000, 40, "px")
DEG = _n(-360000, 360000, 15, "degrees")
DB = _n(-150, 60, -6, "dB", db=True)
PAN = _n(-1, 1, -0.5, "-1 left to 1 right")
COLOR = Rule("color", eg="#FFD60A")
NOCOLOR = replace(COLOR, null=True)
COLORS = Rule("colors", eg=["#FF9F0A", "#FF375F"])
EASE = Rule("ease", eg="out_cubic", null=True)
SCALE = Rule("pair", -100, 100, 1.5, "1 = the fitted size", share=True)
ZOOM = _n(0.01, 100, 1.3, "1 = no zoom", share=True)
WEIGHT = _n(1, 1000, 700, "400 regular, 700 bold")
AT_X = _n(-100000, 100000, 540, 'canvas px, or "50%" of the width', of="w", place=True)
AT_Y = replace(AT_X, say='canvas px, or "50%" of the height', of="h")
WIDE = _n(0, 100000, 400, 'px, or "40%" of the canvas width', of="w")
HIGH = replace(WIDE, say='px, or "40%" of the canvas height', of="h")

RULES: dict[str, dict[str, Rule]] = {
    "Effect": {"mix": SHARE, "start": MOMENT, "end": MOMENT},
    "Mask": {
        "x": _n(-10, 11, 0.5, "middle of the mask, a share of the clip: 0 left, 1 right", share=True), "y": _n(-10, 11, 0.5, "middle of the mask, a share of the clip: 0 top, 1 bottom", share=True),
        "w": _n(0, 20, 0.5, "a share of the clip: 1 = its whole width", share=True), "h": _n(0, 20, 0.5, "a share of the clip: 1 = its whole height", share=True),
        "rotation": DEG, "radius": SHARE, "points": Rule("points", eg=[[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], null=True), "feather": PX, "expand": MOVE, "opacity": SHARE,
        "low": SHARE, "high": SHARE, "softness": SHARE, "tolerance": SHARE, "color": NOCOLOR,
    },
    "Transition": {"duration": _n(0, 600, 0.5, "seconds"), "align": SHARE, "ease": EASE},
    "AnimPreset": {"duration": SEC, "delay": SEC, "stagger": SEC, "ease": EASE},
    "AudioFx": {"mix": SHARE},
    "AudioProps": {"gain_db": DB, "pan": PAN, "fade_in": SEC, "fade_out": SEC, "lead": SEC, "tail": SEC, "pitch": _n(-60, 60, -2, "semitones"), "stream": _n(0, 64, 0)},
    "Transform": {
        "x": AT_X, "y": AT_Y, "scale": SCALE, "rotation": DEG, "anchor": Rule("pair", -20, 21, [0.5, 0.5], "a share of the clip"), "rotate_x": DEG, "rotate_y": DEG, "z": MOVE,
        "perspective": _n(1, BIG, 1200, "px"), "skew_x": _n(-89, 89, 10, "degrees"), "skew_y": _n(-89, 89, 10, "degrees"),
        "corners": Rule("corners", eg=[[0, 0], [1080, 0], [1080, 1920], [0, 1920]], null=True),
    },
    "Crop": dict.fromkeys(("left", "top", "right", "bottom"), _n(0, 1, 0.1, "a share of the picture", share=True)),
    "View": {"zoom": ZOOM, "x": _n(-10, 11, 0.5, "0 left to 1 right", share=True), "y": _n(-10, 11, 0.5, "0 top to 1 bottom", share=True), "top": SHARE, "bottom": SHARE},
    "Device": {"color": Rule("any"), "top": SHARE, "bottom": SHARE, "side": SHARE, "top_color": COLOR, "bottom_color": COLOR},
    "Border": {"width": PX, "color": COLOR},
    "MotionBlur": {"samples": _n(2, 32, 16), "shutter": _n(1, 720, 180, "degrees")},
    "Background": {"amount": PX, "color": COLOR, "colors": replace(COLORS, null=True), "angle": DEG, "dim": SHARE},
    "Retime": {"speed": _n(0, 1000, 2, "1 = normal speed", share=True), "ramp": Rule("ramp", eg=[[0, 1], [1, 4]], null=True), "remap": _n(-1, 360000, 2.5, "seconds in the source"), "freeze": SEC},
    "Stroke": {"color": COLOR, "width": PX, "blur": PX, "dx": MOVE, "dy": MOVE},
    "Shadow": {"color": COLOR, "blur": PX, "dx": MOVE, "dy": MOVE, "spread": MOVE},
    "Gradient": {"colors": COLORS, "stops": Rule("numbers", -1, 2, [0, 0.4, 1], null=True), "angle": DEG, "center": Rule("numbers", -10, 11, [0.5, 0.5]), "radius": _n(0, 100, 0.7, share=True)},
    "TextBox": {"color": COLOR, "pad_x": MOVE, "pad_y": MOVE, "radius": PX, "skew": _n(-89, 89, 10, "degrees"), "dx": MOVE, "dy": MOVE},
    "Span": {"start": _n(0, BIG, 0), "end": _n(0, BIG, 5), "color": NOCOLOR, "weight": WEIGHT, "size": _n(0.01, 100, 1.4, "times the size of the text", share=True), "highlight": NOCOLOR, "baseline": _n(-100, 100, 0.3)},
    "TextSpec": {
        "weight": WEIGHT, "size": _n(0, 20000, 110, "px", of="h"), "color": COLOR, "line_height": _n(0, 20, 1.1, "times the size"), "letter_spacing": _n(-2, 20, 0.05, "em: 1 = the size of the text"),
        "word_spacing": _n(-2, 20, 0.1, "em"), "max_width": replace(WIDE, eg="86%", null=True), "max_lines": _n(1, 1000, 2), "max_height": replace(HIGH, null=True), "curve": _n(-3600, 3600, 40, "degrees"),
    },
    "Word": {"t0": MOMENT, "t1": MOMENT},
    "CaptionSpec": {
        "max_words": _n(1, 100, 3), "max_chars": _n(1, 1000, 28), "max_lines": _n(1, 20, 2), "min_gap": SEC, "breaks": Rule("numbers", 0, 360000, [3.2, 7.5]), "hide": Rule("ranges", 0, 360000, [[3, 5.5]]),
    },
    "PathOp": {"amount": _n(-100000, 100000, 20, null=True), "x": replace(MOVE, of="w"), "y": replace(MOVE, of="h"), "rotation": DEG, "scale": SCALE, "ridges": _n(0, 10000, 4)},
    "ShapeSpec": {
        "w": WIDE, "h": HIGH, "fill": NOCOLOR, "stroke": NOCOLOR, "stroke_width": PX, "radius": PX, "sides": _n(1, 1000, 6), "inner": SHARE,
        "trim": Rule("trim", -100, 100, [0, 0.5], "from and to, 0 to 1"), "trim_offset": _n(-1000, 1000, 0.25), "dash": Rule("numbers", 0, 100000, [20, 12], null=True), "dash_offset": MOVE,
        "head": _n(0, 1000, 4, "times the stroke width"), "progress": _n(-1, 2, 0.5, "0 to 1", share=True), "start_angle": DEG, "sweep": DEG, "sketch": PX,
    },
    "ChartSpec": {
        "colors": replace(COLORS, null=True), "panel": NOCOLOR, "ground": NOCOLOR, "text_scale": _n(0.3, 3, 1.2, "1 = the normal size", share=True, still=True), "intro": _n(0, 20, 1.4, "seconds", still=True),
        "goal": _n(-1e15, 1e15, 150, null=True, still=True), "base": _n(-1e15, 1e15, 0, null=True, still=True), "previous": _n(-1e15, 1e15, 120, null=True, still=True), "top": _n(1, 1000, 5, null=True, still=True),
    },
    "SlideSpec": {
        "colors": replace(COLORS, null=True), "ground": NOCOLOR, "text_scale": _n(0.3, 3, 1.2, "1 = the normal size", share=True, still=True), "intro": _n(0, 20, 0.9, "seconds", still=True),
        "reveal": Rule("numbers", -360000, 360000, [0.5, 1.5, 2.5], "seconds in the clip"),
    },
    "Side": {"src_in": _n(-1, 360000, 2.5, "seconds in the source", still=True)},
    "CompareSpec": {
        "position": _n(0, 1, 0.5, "1 = all before, 0 = all after", share=True, null=True), "area": Rule("numbers", -1, 2, [0, 0, 1, 1], "a share of the picture"), "focus": Rule("numbers", -1, 2, [0.5, 0.5], "a share of the picture"),
        "line": _n(0, 80, 7, "px on a 1080 canvas", still=True), "line_color": COLOR, "colors": COLORS, "label_size": _n(8, 300, 46, "px on a 1080 canvas", still=True), "gap": replace(PX, still=True),
    },
    "HtmlSpec": {"width": _n(1, 16384, 1080, "px"), "height": _n(1, 16384, 1920, "px"), "fps": _n(1, 240, 30)},
    "Clip": {
        "start": SEC, "duration": SEC, "src_in": _n(-1, 360000, 2.5, "seconds in the source"), "size": Rule("size", 0, 100000, [300, None], '[width, height] in px or "%" of the canvas, null keeps the proportions', null=True),
        "radius": PX, "opacity": SHARE, "color": NOCOLOR,
    },
    "Drawn": {"gone": SEC, "whole": SEC},
    "Track": {"opacity": SHARE, "gain_db": DB, "pan": PAN},
    "Bus": {"gain_db": DB},
    "Marker": {"t": SEC, "duration": SEC, "color": COLOR},
    "Camera": {
        "x": AT_X, "y": AT_Y, "zoom": ZOOM, "rotation": DEG, "shake": PX, "rotate_x": DEG, "rotate_y": DEG, "perspective": _n(1, BIG, 1200, "px"), "aperture": PX, "focus": MOVE,
    },
    "Sequence": {
        "width": _n(16, 8192, 1080, "px"), "height": _n(16, 8192, 1920, "px"), "fps": _n(1, 240, 30), "background": COLOR, "duration": replace(SEC, null=True), "master_gain_db": DB,
        "loudness": _n(-70, 0, -14, "LUFS", null=True), "true_peak": _n(-60, 0, -1, "dBTP"),
    },
}  # fmt: skip

# Fields that are names, texts or links, or are checked by the code that uses them. test_values.py keeps this list complete.
FREE: dict[str, set[str]] = {
    "Effect": {"id", "type", "params"}, "Mask": {"id", "d", "asset", "text", "font", "track"}, "Transition": {"type", "params"}, "AnimPreset": {"type", "params"}, "Matte": {"clip", "asset"},
    "AudioFx": {"id", "type", "params"}, "Device": {"address", "status"}, "Background": {"asset"}, "Span": {"match", "font"},
    "TextSpec": {"text", "font", "path", "features", "texture", "extrude", "counter", "typewriter", "live"}, "Word": {"text", "speaker", "emoji"},
    "CaptionSpec": {"tracks", "lang", "style", "overrides", "keywords", "keep", "speaker_colors", "censor"}, "ShapeSpec": {"d", "points", "repeat", "wiggle"}, "GeneratorSpec": {"type", "params", "code"},
    "HtmlSpec": {"html", "path", "url", "vars", "scene", "lottie"}, "Tie": {"at", "near"}, "Drawn": {"of"}, "Clip": {"id", "name", "note", "label", "group", "asset", "sequence", "blend", "parent", "follow", "beside", "shot", "made"},
    "ChartSpec": {"title", "note", "source", "columns", "rows", "formats", "format", "file", "lang", "highlight", "goal_label", "versus", "font", "head_font"},
    "SlideSpec": {"heading", "kicker", "text", "number", "author", "items", "columns", "page", "font", "head_font"}, "Side": {"asset", "label"}, "CompareSpec": {"warp", "font"},
    "Cover": {"id", "what", "hint", "color", "ink", "say", "size", "paths"},  # written by op cover and hide_private only, which refuse a box or colour that would leave something uncovered
    "Track": {"id", "name", "blend", "bus", "sends", "surround", "duck"}, "Bus": {"name"}, "Marker": {"id", "name", "note"}, "Sequence": {"id", "name", "version_of"},
}  # fmt: skip

ANY = Rule("any")
YES = Rule("yes", eg=True)
_still = lambda r: replace(r, still=True)  # noqa: E731
# Settings that are kept as plain objects: (model, field) -> what each may hold
INNER: dict[tuple[str, str], dict[str, Rule]] = {
    ("TextSpec", "counter"): {
        "from": _still(_n(-1e15, 1e15, 0)), "to": _still(_n(-1e15, 1e15, 48200)), "duration": _still(SEC), "start": _still(MOMENT), "decimals": _still(_n(0, 12, 1)), "roll": YES, "prefix": ANY, "suffix": ANY,
        "sep": ANY, "point": ANY, "ease": EASE,
    },
    ("TextSpec", "typewriter"): {"cps": _still(_n(0.01, 10000, 18, "letters a second")), "cursor": YES, "start": _still(MOMENT)},
    ("TextSpec", "extrude"): {"depth": _still(PX), "angle": _still(DEG), "color": _still(COLOR)},
    ("ShapeSpec", "repeat"): {"count": _still(_n(0, 10000, 5)), "dx": _still(MOVE), "dy": _still(MOVE), "rotation": _still(DEG), "scale": _still(_n(-100, 100, 0.9, share=True)), "opacity": _still(SHARE)},
    ("ShapeSpec", "wiggle"): {"amount": _still(PX), "detail": _still(_n(0.01, 100000, 30)), "speed": _still(_n(0, 1000, 2))},
    ("Clip", "follow"): {
        "track": ANY, "clip": ANY, "offset": _still(Rule("pair", -100000, 100000, [0, -120], "px")), "point": Rule("pair", -10, 11, [0.5, 0.3], "a share of the picture"), "scale": YES, "rotation": YES, "inside": YES, "zoom": ANY, "smooth": ANY,
    },
    ("Track", "duck"): {
        "under": ANY, "target_db": _still(_n(0, 100, 17, "dB under the voice")), "amount_db": _still(_n(-100, 100, 12, "dB")), "attack": _still(SEC), "release": _still(SEC), "hold": _still(SEC), "threshold_db": _still(DB),
    },
}  # fmt: skip


# --------------------------------------------------------------------------- one value


def show(v: Any) -> str:
    s = repr(v) if isinstance(v, str) else f"{v:g}" if isinstance(v, float) else str(v)
    return s if len(s) <= 90 else s[:87] + "..."


def _json(v: Any) -> str:
    import json

    return json.dumps(v, ensure_ascii=False)


def advice(r: Rule, name: str, v: Any = None) -> str:
    """How to write this field, with an example that works."""
    if r.kind == "color":
        return f'Write {name} as "#FFD60A", "#00000080", "rgba(0,0,0,0.5)" or a basic name such as "white"'
    if r.kind == "option":
        return f"Options: {', '.join(r.options)}"
    out = []
    pct = float(m.group(1)) if isinstance(v, str) and (m := re.fullmatch(r"\s*[+-]?(\d+(?:\.\d+)?)\s*%\s*", v)) else v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    if r.share and pct is not None and r.lo <= pct / 100 <= r.hi and (isinstance(v, str) or not r.lo <= pct <= r.hi):
        out.append(f"{pct:g} % is written {pct / 100:g}")
    if isinstance(v, str) and re.fullmatch(r"\s*-\s*\d+([.,]\d+)?\s*", v):
        out.append(f"As text it could mean two things: write {v.strip()} without quotes for exactly that, or \"{v.strip()}{' dB' if r.db else ' px'}\" to go down by as much")
    out.append(f"For example {name}: {_json(r.eg)}" + (f" ({r.say})" if r.say else ""))
    if r.kind in ("number", "pair", "size") and not r.still:
        out.append("relative to now: " + ('"-6 dB"' if r.db else '"+40px", "+5%" of the canvas' if r.place else '"+20%", "x1.5"'))
        one = r.eg if isinstance(r.eg, (int, float)) else 1
        out.append(f'moving: {{"kf": [[0, {_json(one)}], [1, {_json(r.lo if one == r.hi else one * 2 if one * 2 <= r.hi else r.hi)}]]}}')
    return "; ".join(out)


def _bad(r: Rule, name: str, v: Any, what: str) -> Bad:
    return Bad(f"{name}: {show(v)} {what}", advice(r, name, v))


def _number(r: Rule, v: Any, name: str) -> Any:
    if isinstance(v, str):
        s = v.strip()
        if r.of and re.fullmatch(r"-?\d+(\.\d+)?%", s):
            if (r.lo >= 0 and float(s[:-1]) < 0) or abs(float(s[:-1])) > 10000:
                raise _off(_bad(r, name, v, "is outside what makes sense here"))
            return s
        if re.fullmatch(r"\d+", s):
            v = int(s)
        elif re.fullmatch(r"\d*\.\d+", s):
            v = float(s)
    if relative(v):
        raise Bad(f"{name}: {show(v)} is relative, and there is nothing here yet for it to be relative to", advice(r, name).split("; relative")[0])
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _bad(r, name, v, "is not a number")
    if not math.isfinite(v):
        raise _bad(r, name, v, "is not a number that can be used")
    if not r.lo - 1e-9 <= v <= r.hi + 1e-9:
        raise _off(_bad(r, name, v, f"is outside {r.lo:g} to {r.hi:g}"))
    return v


def _off(b: Bad) -> Bad:
    b.range = True
    return b


def _numbers(r: Rule, v: Any, name: str, sizes: tuple[int, ...] = ()) -> list[Any]:
    if not isinstance(v, (list, tuple)) or (sizes and len(v) not in sizes):
        raise _bad(r, name, v, "does not fit: a list of " + (" or ".join(map(str, sizes)) + " " if sizes else "") + "numbers is needed")
    return [_number(r, x, name) for x in v]


def _points(r: Rule, v: Any, name: str) -> Any:
    if not isinstance(v, (list, tuple)):
        raise _bad(r, name, v, "is not a list of points")
    for q in v:
        if isinstance(q, dict):  # a brush stroke
            if not isinstance(q.get("points"), (list, tuple)) or not q["points"]:
                raise Bad(f"{name}: a brush stroke needs points", '{"points": [[0.2, 0.3], [0.6, 0.4]], "size": 0.08, "soft": 0.5}')
            for x in q["points"]:
                _numbers(_n(-100, 100, 0.5), x, f"{name}.points", (2,))
            for k in ("size", "soft", "flow"):
                if k in q:
                    _number(_n(0, 100, 0.5), q[k], f"{name}.{k}")
        else:
            _numbers(replace(r, lo=-100, hi=100), q, name, (2, 6))
    return v


def _constant(r: Rule, v: Any, name: str) -> Any:
    """The value as it is stored, or Bad."""
    k = r.kind
    if k == "number":
        return _number(r, v, name)
    if k == "any":
        return v
    if k == "yes":
        if not isinstance(v, bool) and v not in (0, 1):
            raise _bad(r, name, v, "is not true or false")
        return v
    if k == "color":
        try:
            parse_color(v)
        except (UserError, ValueError):
            raise _bad(r, name, v, "is not a colour") from None
        return v
    if k == "colors":
        if not isinstance(v, (list, tuple)) or not v and not r.null:
            raise _bad(r, name, v, "is not a list of colours")
        return [_constant(COLOR, x, name) for x in v]
    if k == "ease":
        try:
            anim.ease_fn(v)
        except (UserError, AttributeError) as e:
            raise Bad(f"{name}: {show(v)} is not an easing", getattr(e, "hint", None) or 'For example "out_cubic"') from None
        return v
    if k == "option":
        if v not in r.options and str(v) not in r.options and not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < len(r.options)):
            raise Bad(f"{name}: {show(v)} is not an option", advice(r, name))
        return v
    if k == "pair":
        return _numbers(r, v, name, (1, 2)) if isinstance(v, (list, tuple)) else _number(r, v, name)
    if k == "size":
        if not isinstance(v, (list, tuple)):
            return _number(replace(r, of="w"), v, name)
        if len(v) not in (1, 2):
            raise _bad(r, name, v, "does not fit: [width, height] is needed")
        return [None if x is None else _number(replace(r, of="w"), x, name) for x in v]
    if k == "trim":
        return _numbers(r, v, name, (2,)) if isinstance(v, (list, tuple)) else _number(r, v, name)
    if k == "numbers":
        return _numbers(r, v, name)
    if k == "corners":
        if not isinstance(v, (list, tuple)) or len(v) != 4:
            raise _bad(r, name, v, "does not fit: four points are needed, top left, top right, bottom right, bottom left")
        return [_numbers(MOVE, q, name, (2,)) for q in v]
    if k == "points":
        return _points(r, v, name)
    if k == "ranges":
        if not isinstance(v, (list, tuple)):
            raise _bad(r, name, v, "is not a list of [start, end]")
        return [_numbers(r, q, name, (2,)) for q in v]
    if not isinstance(v, (list, tuple)) or not v:  # ramp
        raise _bad(r, name, v, "is not a list of [time, speed]")
    for q in v:
        t, s = (q.get("t"), q.get("v")) if isinstance(q, dict) else (q[0], q[1]) if isinstance(q, (list, tuple)) and len(q) >= 2 else (None, None)
        _number(MOMENT, t, name)
        _number(_n(0, 1000, 2, "1 = normal speed"), s, name)
    return v


def _moving(r: Rule, v: dict[str, Any], name: str, at: Look) -> Any:
    if r.still:
        raise _bad(r, name, v, "cannot be animated")
    if "kf" not in v and "expr" not in v:
        raise _bad(r, name, v, "is not a value")
    out = dict(v)
    if "kf" in v:
        if not isinstance(v["kf"], list) or not v["kf"]:
            raise _bad(r, name, v, "has no keyframes")
        out["kf"] = []
        for k in v["kf"]:
            if not isinstance(k, dict) or not isinstance(k.get("t"), (int, float)) or isinstance(k["t"], bool) or "v" not in k:
                raise _bad(r, name, k, "is not a keyframe")
            if k.get("ease"):
                _constant(EASE, k["ease"], f"{name} ease")
            out["kf"].append({**k, "v": _constant(r, k["v"], f"{name} at {k['t']:g}s")})
    if "expr" in v:
        _expression(r, v, name, at)
    return out if out != v else v


def _expression(r: Rule, v: dict[str, Any], name: str, at: Look) -> None:
    """Work it out at a few moments: unknown names and wrong results show now and not in the picture."""
    if not isinstance(v["expr"], str):
        raise _bad(r, name, v, "is not an expression")
    base = v.get("value", 0)
    if base is not None and "value" in v and not isinstance(base, dict):
        base = _constant(replace(r, null=True), base, f"{name} value")
    seen, linked = [], bool(anim.links(v["expr"])) or "audio(" in v["expr"]
    for i in range(7):
        t = at.dur * i / 6
        ctx = anim.EvalCtx(t=t, dur=at.dur, T=t, fps=at.fps, w=at.w, h=at.h, audio=lambda band, T: 0.5, clip=lambda ref, what, T: 1.0)
        try:
            b = anim.evaluate({k: q for k, q in v.items() if k != "expr"} if "kf" in v else base, ctx, at.w if r.of == "w" else at.h if r.of else None)
            x = anim.eval_expr(v["expr"], ctx, b)
        except UserError as e:
            if isinstance(e.__context__, ArithmeticError):  # a division by zero at one moment, or by a stand-in
                continue
            raise Bad(f"{name}: {e.message}", e.hint or "") from None
        try:
            seen.append(_constant(replace(r, lo=-math.inf, hi=math.inf), x, name))
        except Bad:
            raise _bad(r, name, v["expr"], f"gives {show(x)}, which does not fit") from None
    nums = [x for x in seen if isinstance(x, (int, float))]
    if nums and not linked and all(not r.lo <= x <= r.hi for x in nums):
        raise _off(_bad(r, name, v["expr"], f"gives {nums[0]:g}, outside {r.lo:g} to {r.hi:g}"))


def checked(r: Rule, v: Any, name: str, at: Look) -> Any:
    if v is None:
        if r.null or r.kind == "any":
            return v
        raise _bad(r, name, "null", "cannot be used here")
    if r.kind == "any":
        return v
    return _moving(r, v, name, at) if isinstance(v, dict) else _constant(r, v, name)


# --------------------------------------------------------------------------- settings of effects, transitions, generators, sounds


def param_rule(p: dict[str, Any]) -> Rule:
    """The rule for one entry of a parameter table (shader headers, audio effects)."""
    t, d = p.get("type"), p.get("default")
    lo, hi = float(p.get("min", -BIG * 1000)), float(p.get("max", BIG * 1000))
    say = p.get("unit") or ""
    if t in ("float", "int", "angle"):
        if isinstance(d, dict):  # a pair of keyframes that marks a stretch of time
            return Rule("number", lo, hi, d["kf"][0]["v"])
        return Rule("number", lo, hi, d if isinstance(d, (int, float)) else 1, say or (f"{lo:g} to {hi:g}" if "min" in p else ""))
    if t == "color":
        return NOCOLOR
    if t == "bool":
        return YES
    if t == "enum":
        return Rule("option", options=tuple(map(str, p["options"])), eg=d)
    if t == "vec2":
        return Rule("pair", lo, hi, d or [0.5, 0.5], say)
    return Rule("any")


def _asset(ref: Any, name: str, at: Look) -> None:
    if ref in (None, "") or at.doc is None:
        return
    if not isinstance(ref, str) or not (ref in at.doc.assets or any(a.name == ref for a in at.doc.assets.values()) or Path(ref).expanduser().exists()):
        raise Bad(f"{name}: there is no asset or file {show(ref)}", f"Assets: {', '.join(f'{a.id} ({a.name})' for a in list(at.doc.assets.values())[:12]) or 'none yet, media_import first'}")


def _params(table: dict[str, dict[str, Any]], given: dict[str, Any], path: str, at: Look) -> Iterator[Trouble]:
    for k, v in given.items():
        p = table.get(k)
        if p is None:
            continue  # unknown names were refused by the caller
        name = f"{path}{k}"
        try:
            if p["type"] == "asset" and not p.get("raw"):
                _asset(v, name, at)
            elif p["type"] == "curve" and v:
                pts = v["kf"][0]["v"] if isinstance(v, dict) and v.get("kf") else v
                if not isinstance(pts, (list, tuple)) or not all(isinstance(q, (list, tuple)) and len(q) == 2 for q in pts):
                    raise Bad(f"{name}: {show(v)} is not a curve", "A list of [x, y] points in 0..1: [[0, 0], [0.5, 0.6], [1, 1]]")
            elif k == "colors" and p.get("raw") and isinstance(v, list):
                _constant(COLORS, v, name)
            else:
                new = checked(replace(param_rule(p), null=p.get("default") is None or p["type"] == "color"), v, name, at)
                if new is not v:
                    given[k] = new
        except Bad as e:
            yield Trouble(name, v, e.what, e.hint, e.range)


def _schema(o: BaseModel) -> tuple[dict[str, dict[str, Any]], dict[str, Any]] | None:
    """Parameter table and the values given, for anything that takes its settings from the library."""
    from ..audio import registry as sound
    from ..render.registry import registry, resolve_params

    if isinstance(o, AudioFx):
        spec: Any = sound.get(o.type)
        sound.resolve(spec, o.params)
        return spec.params, o.params
    if isinstance(o, (Effect, Transition, GeneratorSpec)):
        if o.type == "glsl":
            return (o.params.get("uniforms") or {} if isinstance(o, Effect) else {}), o.params
        spec = registry().get({"Effect": "effect", "Transition": "transition", "GeneratorSpec": "generator"}[type(o).__name__], o.type)
        resolve_params(spec, o.params)
        return spec.params, o.params
    return None


def _trial(o: BaseModel, path: str, at: Look) -> Iterator[Trouble]:
    """Settings with a grammar of their own are tried out, on almost nothing."""
    try:
        if isinstance(o, AudioFx) and o.type not in ("vst3", "au"):
            import numpy as np

            from ..audio import registry as sound

            if any(sound.get(o.type).params[k]["type"] == "string" for k in o.params if k in sound.get(o.type).params):
                sound.apply_chain(np.zeros((9600, 2), np.float32), 48000, [o.model_copy(update={"enabled": True, "mix": 1.0})], anim.EvalCtx(dur=0.2))
        if isinstance(o, AnimPreset) and o.params:
            from ..library.animations import edge_mod, loop_mod

            slot = path.rstrip(".").rsplit("_", 1)[-1]
            if slot == "loop":
                loop_mod(o, anim.EvalCtx(t=0.4, dur=at.dur))
            else:
                edge_mod(o, slot, o.delay + o.duration / 2 if slot == "in" else at.dur - o.delay - o.duration / 2, at.dur)
        if isinstance(o, CaptionSpec) and o.overrides:
            _try_captions(o, at)
        if isinstance(o, ChartSpec):
            from .charts import check_rows, check_spec

            rows = [o.type, o.columns, o.rows]
            try:
                check_rows(o)
            except UserError as e:
                yield Trouble(f"{path}rows", rows, e.message, e.hint or "", False)
                return
            try:
                check_spec(o)
            except UserError as e:  # it can be drawn, and would mislead
                yield Trouble(f"{path}type", [*rows, o.base, o.goal, o.stacked, o.ring, o.highlight, o.format], e.message, e.hint or "", True)
    except UserError as e:
        yield Trouble(f"{path}params", getattr(o, "params", None) or getattr(o, "overrides", None), f"{path.rstrip('.')}: {e.message}", e.hint or "", False)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ZeroDivisionError) as e:
        what = getattr(o, "params", None) or getattr(o, "overrides", None)
        yield Trouble(f"{path}params", what, f"{path.rstrip('.')}: {show(what)} cannot be used ({e})", "catalog(kind=..., id=...) shows the settings with their usual values", False)


def _try_captions(o: CaptionSpec, at: Look) -> None:
    from ..library.captions import BASE, render_captions, resolve_style, style_y

    for k, v in resolve_style(o, at.doc).items():
        d = BASE.get(k)
        if isinstance(d, (int, float)) and not isinstance(d, bool) and not (k in ("y", "y_wide") and isinstance(v, str) and v.strip().endswith("%")):
            _numeric(k, v, d)
    c = Clip(kind="captions", duration=1.0, captions=o.model_copy(update={"source": "words", "words": [Word(t0=0, t1=0.5, text="One"), Word(t0=0.5, t1=1, text="two", emph=True)], "hide": []}))
    seq = Sequence(width=108, height=192)
    style_y(c, seq)
    for t in (0.02, 0.6):
        render_captions(at.doc or Project(id="x", name="x"), seq, c, anim.EvalCtx(t=t, T=t, dur=1.0, w=108, h=192), 0.5)


def _numeric(k: str, v: Any, d: Any) -> None:
    try:
        _number(_n(eg=d), v, k)
    except Bad as e:
        raise UserError(e.what, e.hint) from None


# --------------------------------------------------------------------------- whole clips, tracks, sequences


def _label(items: list[Any], i: int) -> str:
    """glow, or its id when there are two of them, or a number: what a dotted path understands."""
    t = getattr(items[i], "type", None)
    if t and isinstance(items[i], (Effect, AudioFx, Mask)):
        return t if sum(getattr(q, "type", None) == t for q in items) == 1 else items[i].id
    return str(i)


def _walk(o: BaseModel, path: str, at: Look, skip: tuple[str, ...] = ()) -> Iterator[Trouble]:
    kind = type(o).__name__
    rules = RULES.get(kind, {})
    for k, f in type(o).model_fields.items():
        if k in skip:
            continue
        v, name = getattr(o, k), f"{path}{k}"
        if isinstance(v, BaseModel):
            yield from _walk(v, name + ".", at)
        elif isinstance(v, list) and v and isinstance(v[0], BaseModel):
            for i, x in enumerate(v):
                yield from _walk(x, f"{name}.{_label(v, i)}.", at)
        elif (r := rules.get(k)) and not (v is None and f.default is None):
            try:
                new = checked(r, v, short_name(name), at)
                if new is not v:
                    setattr(o, k, new)
            except Bad as e:
                yield Trouble(name, v, e.what, e.hint, e.range)
        elif (inner := INNER.get((kind, k))) and v:
            yield from _inner(inner, v, name, at)
    if kind == "Track":
        for bus, v in o.sends.items():  # type: ignore[attr-defined]
            yield from _inner({bus: DB}, {bus: v}, f"{path}sends", at)
    if kind == "CaptionSpec":
        yield from _inner(dict.fromkeys(o.speaker_colors, COLOR), o.speaker_colors, f"{path}speaker_colors", at)  # type: ignore[attr-defined]
    if kind == "TextSpec" and getattr(o, "live", None) is not None:
        from ..render.burnin import check

        try:
            check(o.text, o.live)  # type: ignore[attr-defined]
        except UserError as e:
            yield Trouble(f"{path}live", o.live, e.message, e.hint or "", False)  # type: ignore[attr-defined]
    bad = False
    try:
        if got := _schema(o):
            for t in _params(got[0], got[1], f"{path}params.", at):
                bad = True
                yield t
    except UserError as e:
        bad = True
        yield Trouble(f"{path}params", getattr(o, "params", None), e.message, e.hint or "", False)
    if not bad:
        yield from _trial(o, path, at)


def _inner(table: dict[str, Rule], given: Any, name: str, at: Look) -> Iterator[Trouble]:
    if not isinstance(given, dict):
        return
    for k, v in given.items():
        if k not in table:
            if not name.endswith("follow"):  # which also carries what the operations that made it need
                yield Trouble(f"{name}.{k}", v, f"{name} has no setting {k!r}", f"Settings: {', '.join(table)}", False)
            continue
        try:
            new = checked(replace(table[k], null=True), v, f"{name}.{k}", at)
            if new is not v:
                given[k] = new
        except Bad as e:
            yield Trouble(f"{name}.{k}", v, e.what, e.hint, e.range)


_NAMES = {v: k for k, v in SHORT.items() if v.rsplit(".", 1)[-1] == k}


def short_name(path: str) -> str:
    """transform.scale is called scale by everybody who uses it."""
    return _NAMES.get(path, path)


def of_clip(doc: Project | None, seq: Sequence, c: Clip) -> list[Trouble]:
    """What is wrong with the values of a clip. Numbers that were given as text become numbers on the way."""
    return list(_walk(c, "", Look(doc, seq.width, seq.height, max(0.05, c.duration), seq.fps)))


def of_track(doc: Project | None, seq: Sequence, t: Track) -> list[Trouble]:
    return list(_walk(t, "", Look(doc, seq.width, seq.height, max(0.05, seq.end()), seq.fps), ("clips",)))


def of_sequence(doc: Project | None, seq: Sequence) -> list[Trouble]:
    return list(_walk(seq, "", Look(doc, seq.width, seq.height, 3.0, seq.fps), ("tracks",)))


def called(c: Clip) -> str:
    return f"{c.name} ({c.id})" if c.name else c.id


def everything(doc: Project, only: str | None = None) -> Iterator[tuple[str, Clip | None, Trouble]]:
    """(where, the clip if it is one, what is wrong) for a project, or for one of its sequences."""
    for s in doc.sequences.values():
        if only and s.id != only:
            continue
        for q in of_sequence(doc, s):
            yield f"sequence {s.id}", None, q
        for t in s.tracks:
            for q in of_track(doc, s, t):
                yield f"track {t.id}", None, q
            for c in t.clips:
                for q in of_clip(doc, s, c):
                    yield f"clip {called(c)}", c, q


def refuse(where: str, q: Trouble) -> UserError:
    return UserError(f"{where}: {q.what}", q.hint)


# --------------------------------------------------------------------------- relative to what is there

_NUM = r"(\d+(?:[.,]\d+)?|[.,]\d+)"


def relative(v: Any) -> tuple[str, float, str] | None:
    """("times", 1.2, "%"), ("times", 1.2, "x") or ("plus", -6, "db") for "+20%", "x1.2", "-6 dB". None for anything else."""
    if not isinstance(v, str):
        return None
    s = v.strip().lower().replace("\u2212", "-").replace("\u00d7", "x")
    if m := re.fullmatch(rf"([+-])\s*{_NUM}\s*%", s):
        return "times", 1 + float(m[2].replace(",", ".")) / 100 * (1 if m[1] == "+" else -1), "%"
    if m := re.fullmatch(rf"(?:[x*]\s*{_NUM}|{_NUM}\s*x)", s):
        return "times", float((m[1] or m[2]).replace(",", ".")), "x"
    if m := re.fullmatch(rf"([+-])\s*{_NUM}\s*(db|px|deg|°|s|em|)", s):
        if m[1] == "-" and not m[3]:
            return None  # "-6" may just be a number in quotes
        return "plus", float(m[2].replace(",", ".")) * (1 if m[1] == "+" else -1), m[3]
    return None


def _neat(x: float, like: Any) -> float | int:
    x = round(x, 4)
    return int(x) if x == int(x) and not isinstance(like, float) else x


def _map(old: Any, f: Callable[[Any], Any], wrap: str) -> Any:
    if isinstance(old, dict):
        if "expr" in old:
            return {**old, "expr": wrap.format(old["expr"])}
        return {**old, "kf": [{**k, "v": _map(k["v"], f, wrap)} for k in old["kf"]], **({"base": _map(old["base"], f, wrap)} if "base" in old else {})}
    if isinstance(old, (list, tuple)):
        return [_map(x, f, wrap) for x in old]
    return None if old is None else f(old)


def _flat(v: Any) -> list[Any]:
    if isinstance(v, dict):
        return [x for k in v.get("kf", []) for x in _flat(k["v"])]
    return [x for q in v for x in _flat(q)] if isinstance(v, (list, tuple)) else [] if v is None else [v]


def _fits(unit: str, r: Rule) -> bool:
    if unit in ("", "%", "x"):
        return True
    if unit == "db" or r.db:
        return unit == "db" and r.db
    return r.say.startswith({"px": ("px", "canvas px", "[width"), "deg": "degrees", "°": "degrees", "s": "seconds", "em": "em"}[unit])


def against(v: str, old: Any, r: Rule, name: str, at: Look) -> Any:
    """``v`` relative to ``old``, for a field that no path leads to."""
    try:
        return settle(v, old, r, name, at)
    except Bad as e:
        raise UserError(e.what, e.hint) from None


def settle(v: str, old: Any, r: Rule, name: str, at: Look) -> Any:
    """The value that "+20%" and the like stand for, with whatever moves there kept moving."""
    how, k, unit = relative(v) or ("", 0.0, "")
    if old is None or (isinstance(old, (list, tuple)) and not _flat(old)):
        raise Bad(f"{name}: nothing is set yet that {v!r} could be relative to", advice(r, name))
    if not _fits(unit, r):
        raise Bad(f"{name}: {v!r} does not fit, {name} is given in {r.say or 'plain numbers'}", advice(r, name))
    if r.db:
        if how == "times" and k <= 0:
            raise Bad(f"{name}: {v!r} leaves no sound at all", "Use mute: true")
        n = 20 * math.log10(k) if how == "times" else k  # 20 % louder is +1.6 dB
        out = _map(old, lambda x: _neat(float(x) + n, 0.0 if how == "times" else x), f"({{}})+({n:.4f})")
        return _limit(out, old, v, r, name, at)
    side = at.w if r.of == "w" else at.h
    if r.place:
        if unit == "x":
            raise Bad(f"{name}: {v!r} does not fit a position", advice(r, name))
        px = (k - 1) * side if unit == "%" else k

        def move(x: Any) -> Any:
            if isinstance(x, str):
                return f"{round(float(x.strip()[:-1]) + (k - 1) * 100, 4):g}%" if unit == "%" else _neat(float(x.strip()[:-1]) / 100 * side + px, 0)
            return _neat(x + px, 0)

        return _limit(_map(old, move, f"({{}})+({px:.4f})"), old, v, r, name, at)

    def one(x: Any) -> Any:
        pct = isinstance(x, str)
        y = float(x.strip()[:-1]) if pct else float(x)
        if how == "times":
            return f"{round(y * k, 4):g}%" if pct else _neat(y * k, 0)
        return _neat((y / 100 * side if pct else y) + k, 0)

    if how == "times" and not (isinstance(old, dict) and "expr" in old) and all(float(str(x).rstrip("%")) == 0 for x in _flat(old)):
        raise Bad(f"{name} is 0, so {v!r} changes nothing", advice(r, name))
    return _limit(_map(old, one, f"({{}})*{k:.5f}" if how == "times" else f"({{}})+({k:.4f})"), old, v, r, name, at)


def _limit(new: Any, old: Any, v: str, r: Rule, name: str, at: Look) -> Any:
    try:
        return checked(r, new, name, at)
    except Bad as e:
        if e.range:
            nums = [x for x in _flat(new) if isinstance(x, (int, float)) and not r.lo <= x <= r.hi]
            raise Bad(f"{name}: {v!r} would make it {nums[0]:g}" + ("" if isinstance(old, dict) else f" from {show(old)}") + f", outside {r.lo:g} to {r.hi:g}", advice(r, name)) from None
        raise


def _model_of(ann: Any) -> type[BaseModel] | None:
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return ann
    if typing.get_origin(ann) in (typing.Union, types.UnionType):
        return next((m for a in typing.get_args(ann) if (m := _model_of(a))), None)
    return None


def rule_at(o: Any, path: str, doc: Project | None = None) -> tuple[Rule | None, Any]:
    """The rule for a dotted path and what is there now. doc: for the caption styles of its brand."""
    parts = path.split(".")
    cls: type[BaseModel] | None = type(o)
    for i, p in enumerate(parts):
        if isinstance(o, list):
            o = _item(o, p)
            cls = type(o) if isinstance(o, BaseModel) else None
            continue
        if cls is None or p not in cls.model_fields:
            return None, None
        rest = parts[i + 1 :]
        if o is not None and p == "params" and len(rest) == 1:
            if isinstance(o, AnimPreset):
                return _n(0.01, 100, 1.2, "1 = as designed"), o.params.get(rest[0], 1.0)
            table = (_schema(o) or ({}, {}))[0]
            return (param_rule(table[rest[0]]), o.params.get(rest[0], table[rest[0]].get("default"))) if rest[0] in table else (None, None)
        if o is not None and p == "overrides" and len(rest) == 1:
            from ..library.captions import BASE, resolve_style

            d = BASE.get(rest[0])
            return (_n(-BIG, BIG, d), resolve_style(o, doc)[rest[0]]) if isinstance(d, (int, float)) and not isinstance(d, bool) else (None, None)
        now = getattr(o, p) if o is not None else cls.model_fields[p].default
        if (inner := INNER.get((cls.__name__, p))) and len(rest) == 1:
            return inner.get(rest[0]), (now or {}).get(rest[0])
        if p == "sends" and len(rest) == 1:
            return DB, (now or {}).get(rest[0])
        if not rest:
            return RULES.get(cls.__name__, {}).get(p), now
        cls = type(now) if isinstance(now, BaseModel) else _model_of(cls.model_fields[p].annotation)
        o = now
    return None, None


def _has(v: Any) -> bool:
    return any(_has(x) for x in (v.values() if isinstance(v, dict) else v)) if isinstance(v, (dict, list, tuple)) else relative(v) is not None


def settled(o: BaseModel, path: str, v: Any, at: Look) -> Any:
    """``v`` with everything relative worked out against what the field holds now. Texts are left alone: "+20%" is also a headline."""
    if not _has(v):
        return v
    r, old = rule_at(o, path, at.doc)
    if r is None:
        return {k: settled(o, f"{path}.{k}", x, at) for k, x in v.items()} if isinstance(v, dict) and not anim.is_animated(v) else v
    if r.kind not in ("number", "pair", "size"):
        return v
    name = short_name(path)
    try:
        if isinstance(v, str):
            return settle(v, old, r, name, at)
        rest = old["base"] if isinstance(old, dict) and "base" in old else old

        def key(x: Any) -> Any:
            if relative(x) is None:
                return x
            if isinstance(rest, dict):
                raise Bad(f"{name} is already moving, so {x!r} in a keyframe has nothing fixed to be relative to", f'"{x}" as the whole value changes all its keyframes; or write the keyframes with plain numbers')
            return settle(x, rest, r, name, at)

        if isinstance(v, dict):
            if "from" in v or "to" in v:
                return {k: key(x) if k in ("from", "to") else x for k, x in v.items()}
            if "kf" in v:
                return {**v, "kf": [{**k, "v": key(k.get("v"))} if isinstance(k, dict) else [k[0], key(k[1]), *k[2:]] if isinstance(k, (list, tuple)) and len(k) > 1 else k for k in v["kf"]]}
            return v
        now = list(rest) if isinstance(rest, (list, tuple)) else [rest] * len(v)
        return [settle(x, now[i] if i < len(now) else None, r, name, at) if relative(x) else x for i, x in enumerate(v)]
    except Bad as e:
        raise UserError(e.what, e.hint) from None
