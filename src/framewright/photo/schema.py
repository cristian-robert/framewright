"""Declaring and checking edit steps: {"do": "crop", "aspect": "4:5"}.

    @step("crop", "geometry", "Cut to a shape", {"aspect": T("any", desc="4:5, 1.5 or 'original'")})
    def crop(p: Pic, o: dict) -> str: ...

A step changes the picture and returns one line about what it did, with measured numbers.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.color import parse_color
from ..core.errors import UserError

REQUIRED = object()


def T(type: str, default: Any = None, lo: float | None = None, hi: float | None = None, desc: str = "", options: list[str] | None = None) -> dict[str, Any]:
    """One parameter. type: num, int, bool, str, enum, color, point, box, points, list, obj, any."""
    d: dict[str, Any] = {"type": type, "default": default}
    for k, v in (("min", lo), ("max", hi), ("options", options)):
        if v is not None:
            d[k] = v
    return d | ({"desc": desc} if desc else {})


def N(default: float | None, lo: float, hi: float, desc: str = "") -> dict[str, Any]:
    return T("num", default, lo, hi, desc)


def E(default: str | None, options: list[str], desc: str = "") -> dict[str, Any]:
    return T("enum", default, desc=desc, options=options)


@dataclass
class Step:
    id: str
    group: str
    desc: str
    params: dict[str, dict[str, Any]]
    fn: Callable[..., str]
    joins: bool = False  # turns a list of pictures into one
    open: Callable[[str], bool] | None = None  # accepts more names than listed (text fields, effect params...)
    alias: dict[str, str] = field(default_factory=dict)


STEPS: dict[str, Step] = {}
ALIAS = {
    "bw": "black_white", "grayscale": "black_white", "lut": "look", "filter": "look", "wb": "white_balance", "remove": "inpaint", "cutout": "remove_background",
    "color_grading": "color_grade", "colour_grade": "color_grade", "color_match": "colour_match", "noise_reduction": "denoise", "enhance": "auto", "lens_fix": "lens_correction",
    "border": "frame", "round": "rounded", "logo": "watermark", "image": "overlay", "vibrance": "adjust", "exposure": "adjust", "vignette": "adjust", "grain": "adjust",
}  # fmt: skip


def step(id: str, group: str, desc: str, params: dict[str, dict[str, Any]] | None = None, joins: bool = False, open: Callable[[str], bool] | None = None, alias: dict[str, str] | None = None) -> Callable[[Any], Any]:
    def deco(fn: Any) -> Any:
        STEPS[id] = Step(id, group, desc, params or {}, fn, joins, open, alias or {})
        return fn

    return deco


def _close(word: str, names: Any) -> str:
    near = difflib.get_close_matches(word, list(names), 5, 0.45)
    return ", ".join(near)


def find(name: Any) -> Step:
    if not isinstance(name, str) or not name:
        raise UserError('Every edit needs a step name: {"do": "adjust", "exposure": 0.3}', f"Steps: {', '.join(STEPS)}")
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    s = STEPS.get(n) or STEPS.get(ALIAS.get(n, ""))
    if s is None:
        raise UserError(f"Unknown photo step {name!r}", f"Close: {_close(n, STEPS) or 'none'}. All steps: {', '.join(STEPS)}")
    if n in ("vibrance", "exposure", "vignette", "grain"):
        raise UserError(f"{n!r} is a parameter of 'adjust'", f'Write {{"do": "adjust", "{n}": ...}}')
    return s


def check(edit: Any, at: str = "edits") -> tuple[Step, dict[str, Any]]:
    """Validate one edit and fill in defaults."""
    if isinstance(edit, str):
        edit = {"do": edit}
    if not isinstance(edit, dict):
        raise UserError(f"{at}: an edit is an object with 'do', got {edit!r}")
    s = find(edit.get("do"))
    given: dict[str, Any] = {s.alias.get(str(k), str(k)): v for k, v in edit.items() if k != "do"}
    out = {k: p["default"] for k, p in s.params.items() if p["default"] is not REQUIRED}
    for k, v in given.items():
        p = s.params.get(k)
        if p is None:
            if s.open and s.open(k):
                out[k] = v
                continue
            hint = f"Close: {c}. " if (c := _close(k, s.params)) else ""
            raise UserError(f"{at}: {s.id} has no parameter {k!r}", f"{hint}Parameters: {', '.join(s.params) or 'none'}")
        out[k] = value(p, v, f"{at}: {s.id}.{k}")
    gone = [k for k, p in s.params.items() if p["default"] is REQUIRED and k not in given]
    if gone:
        raise UserError(f"{at}: {s.id} needs {', '.join(map(repr, gone))}", f"{s.desc}. Parameters: {', '.join(s.params)}")
    return s, out


def value(p: dict[str, Any], v: Any, where: str) -> Any:
    t = p["type"]
    if v is None:
        if p["default"] is None or t in ("any", "color"):
            return None
        raise UserError(f"{where} cannot be null")
    if t in ("num", "int"):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            try:
                v = float(str(v).strip())
            except ValueError:
                raise UserError(f"{where}: expected a number, got {v!r}") from None
        if v != v or ("min" in p and v < p["min"]) or ("max" in p and v > p["max"]):
            raise UserError(f"{where}: {v:g} is outside {p.get('min', '-inf')}..{p.get('max', 'inf')}", p.get("desc"))
        return int(round(v)) if t == "int" else float(v)
    if t == "bool":
        if not isinstance(v, bool) and v not in (0, 1):
            raise UserError(f"{where}: expected true or false, got {v!r}")
        return bool(v)
    if t in ("enum", "str") and isinstance(v, (int, float)) and not isinstance(v, bool):
        v = f"{v:.15g}"  # 16 is the option "16", and 2026 is a fine text
    if t == "enum":
        got = v if v in p["options"] else next((x for x in p["options"] if isinstance(v, str) and x.lower() == v.strip().lower().replace("-", "_").replace(" ", "_")), None)
        if got is None:
            raise UserError(f"{where}: {v!r} is not an option", f"Options: {', '.join(p['options'])}")
        return got
    if t == "str":
        if not isinstance(v, str):
            raise UserError(f"{where}: expected text, got {v!r}")
        return v
    if t == "color":
        try:
            parse_color(v)
        except UserError as e:
            raise UserError(f"{where}: {e.message}", e.hint) from None
        return v
    if t in ("point", "box"):
        n = 2 if t == "point" else 4
        if not isinstance(v, (list, tuple)) or len(v) != n or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            raise UserError(f"{where}: expected {'[x, y]' if n == 2 else '[x0, y0, x1, y1]'}, got {v!r}", "Fractions 0..1 of the picture, or pixels")
        return list(v)
    if t in ("points", "list"):
        if not isinstance(v, (list, tuple)):
            raise UserError(f"{where}: expected a list, got {v!r}")
        return list(v)
    if t == "obj":
        if not isinstance(v, dict):
            raise UserError(f"{where}: expected an object, got {v!r}")
        return v
    return v


def describe(s: Step) -> str:
    """One compact line for the help text: name=default range (note)."""
    ps = []
    for k, p in s.params.items():
        d = p["default"]
        lo, hi = p.get("min"), p.get("max")
        r = ""
        if "options" in p:
            r = " " + "|".join(p["options"])
        elif lo is not None and hi is not None and (lo, hi) != (-360, 360) and hi < 1000:
            r = f" \u00b1{hi:g}" if lo == -hi else f" {lo:g}..{hi:g}"
        dv = "" if d in (None, "", REQUIRED) or d == [] or d == {} or (d == 0 and not isinstance(d, bool)) or "options" in p else f"={str(d).lower() if isinstance(d, bool) else format(d, 'g') if isinstance(d, (int, float)) else d}"
        if "options" in p and d:
            r = " " + "|".join([str(d), *(str(x) for x in p["options"] if x != d)])
        ps.append(f"{k}{'*' if d is REQUIRED else ''}{dv}{r}" + (f" ({p['desc']})" if p.get("desc") else ""))
    return f"{s.id}: {s.desc}" + (f" | {'; '.join(ps)}" if ps else "")
