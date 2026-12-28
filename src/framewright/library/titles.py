"""Animated title templates built from ordinary clips.

Templates are laid out in design px: the short side of the canvas is always 1080, whatever the real size, so one layout adapts to 16:9,
9:16, 1:1 and 4:5. Text is measured with the same shaping code that draws it, so panels, rules and masks fit the words exactly.

Timing rules every template follows: entrances overlap and are over by about 40 % of the length, exits are quicker than entrances and are
attached to the end of each clip, so trimming a title keeps its exit. ``colors`` is [accent, text, panel, second accent].
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.anim import EvalCtx
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import Project, Sequence, TextSpec, new_id
from ..render.fonts import get_font
from ..render.text import Layout, layout_text
from .animations import MOVES, TEXT

D = dict[str, Any]

# Curves. An exit runs its curve backwards, so an "out" curve there starts slowly and leaves fast.
EXPO = "out_expo"
QUINT = "out_quint"
SWIPE = "cubic-bezier(0.76,0,0.18,1)"  # wipes and panels: quick through the middle, soft at both ends
SPRING = "spring(210,25)"  # settles with a hint of overshoot
BOUNCY = "spring(230,17)"  # stickers and buttons only
CLEAR = "#00000000"


def _lum(c: str) -> float:
    r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parse_color(c)[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    x, y = sorted((_lum(a), _lum(b)))
    return (y + 0.05) / (x + 0.05)


def on(bg: str) -> str:
    """Readable text colour for a fill."""
    return "#FFFFFF" if contrast("#FFFFFF", bg) >= 3.2 else "#111214"


def fade(c: str, alpha: float) -> str:
    r = parse_color(c)
    return to_hex((r[0], r[1], r[2], r[3] * alpha))


def shade(c: str, k: float) -> str:
    """Towards white (k > 0) or black (k < 0)."""
    r = parse_color(c)
    t = 1.0 if k > 0 else 0.0
    return to_hex((*(x + (t - x) * abs(k) for x in r[:3]), r[3]))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- icons (24 x 24, drawn for this library)


def _circ(x: float, y: float, r: float, hole: bool = False) -> str:
    q = r * 0.5523
    if hole:
        return f"M{x} {y - r} C{x - q} {y - r} {x - r} {y - q} {x - r} {y} C{x - r} {y + q} {x - q} {y + r} {x} {y + r} C{x + q} {y + r} {x + r} {y + q} {x + r} {y} C{x + r} {y - q} {x + q} {y - r} {x} {y - r} Z"
    return f"M{x} {y - r} C{x + q} {y - r} {x + r} {y - q} {x + r} {y} C{x + r} {y + q} {x + q} {y + r} {x} {y + r} C{x - q} {y + r} {x - r} {y + q} {x - r} {y} C{x - r} {y - q} {x - q} {y - r} {x} {y - r} Z"


# name: (path, stroke width; 0 = filled)
ICONS: dict[str, tuple[str, float]] = {
    "user": (_circ(12, 8, 4.2) + "M4 21 C4 16.2 7.4 13.8 12 13.8 C16.6 13.8 20 16.2 20 21 Z", 0),
    "bell": ("M12 2.8 C8.4 2.8 6.2 5.4 6.2 9 L6.2 12.6 L4.2 16.6 L19.8 16.6 L17.8 12.6 L17.8 9 C17.8 5.4 15.6 2.8 12 2.8 Z M9.4 18.4 L14.6 18.4 C14.3 20.1 13.4 21 12 21 C10.6 21 9.7 20.1 9.4 18.4 Z", 0),
    "play": ("M7 4.2 L19.5 12 L7 19.8 Z", 0),
    "search": (_circ(10.5, 10.5, 6.6) + "M15.4 15.4 L20.6 20.6", 2.3),
    "pin": ("M12 1.8 C7.6 1.8 4.4 5 4.4 9.2 C4.4 14.6 12 22.4 12 22.4 C12 22.4 19.6 14.6 19.6 9.2 C19.6 5 16.4 1.8 12 1.8 Z" + _circ(12, 9.2, 2.9), 0),
    "cursor": ("M4.5 2 L4.5 19.6 L9 15.6 L11.8 22 L14.9 20.6 L12.1 14.4 L18 13.9 Z", 0),
    "link": ("M9.3 14.7 L14.7 9.3 M10.6 7 L12.9 4.7 C14.7 2.9 17.5 2.9 19.3 4.7 C21.1 6.5 21.1 9.3 19.3 11.1 L17 13.4 M13.4 17 L11.1 19.3 C9.3 21.1 6.5 21.1 4.7 19.3 C2.9 17.5 2.9 14.7 4.7 12.9 L7 10.6", 2.2),
    "up": ("M4.5 15.5 L12 8 L19.5 15.5", 2.6),
    "arrow_up": ("M12 20.5 L12 4 M5 11 L12 4 L19 11", 2.4),
    "arrow_right": ("M3.5 12 L20 12 M13 5 L20 12 L13 19", 2.4),
    "arrow_down": ("M12 3.5 L12 20 M5 13 L12 20 L19 13", 2.4),
    "globe": (_circ(12, 12, 9) + "M3 12 L21 12 M12 3 C8.4 5.6 8.4 18.4 12 21 M12 3 C15.6 5.6 15.6 18.4 12 21", 1.8),
    "sound": ("M3.5 9 L7.6 9 L12.6 4.6 L12.6 19.4 L7.6 15 L3.5 15 Z", 0),
    "waves": ("M15.6 9 C17.2 10.7 17.2 13.3 15.6 15 M18.4 6.4 C21.4 9.5 21.4 14.5 18.4 17.6", 2),
    "eye": ("M1.8 12 C5.2 5.6 18.8 5.6 22.2 12 C18.8 18.4 5.2 18.4 1.8 12 Z" + _circ(12, 12, 3.4, True), 0),
    "comment": ("M3 4.4 L21 4.4 L21 16.6 L11.4 16.6 L6.8 21 L6.8 16.6 L3 16.6 Z", 1.9),
    "repeat": ("M4 11 L4 8.6 C4 7.2 5 6.2 6.4 6.2 L19 6.2 M15.6 2.8 L19 6.2 L15.6 9.6 M20 13 L20 15.4 C20 16.8 19 17.8 17.6 17.8 L5 17.8 M8.4 21.2 L5 17.8 L8.4 14.4", 1.9),
    "heart": ("M12 20.6 C5.2 15.6 2.4 12.2 2.4 8.6 C2.4 5.6 4.6 3.6 7.2 3.6 C9.2 3.6 11 4.7 12 6.6 C13 4.7 14.8 3.6 16.8 3.6 C19.4 3.6 21.6 5.6 21.6 8.6 C21.6 12.2 18.8 15.6 12 20.6 Z", 1.9),
    "check": ("M4 12.8 L9.6 18.2 L20 6.4", 3),
    "cross": ("M5.6 5.6 L18.4 18.4 M18.4 5.6 L5.6 18.4", 3),
    "plus": ("M12 4.4 L12 19.6 M4.4 12 L19.6 12", 2.8),
    "camera": ("M3 7 L15.4 7 L15.4 17.4 L3 17.4 Z M17 10.6 L21.4 7.8 L21.4 16.6 L17 13.8 Z", 0),
    "music": ("M9 18 L9 5 L19 3 L19 16" + _circ(6.6, 18, 2.6) + _circ(16.6, 16, 2.6), 2.2),
    "warning": ("M12 3 L22 20.6 L2 20.6 Z M12 9.4 L12 14.4 M12 17.2 L12 17.5", 1.9),
    "prev": ("M19 5 L9 12 L19 19 Z M5 5 L7.4 5 L7.4 19 L5 19 Z", 0),
    "pause": ("M6 4.5 L10 4.5 L10 19.5 L6 19.5 Z M14 4.5 L18 4.5 L18 19.5 L14 19.5 Z", 0),
    "next": ("M5 5 L15 12 L5 19 Z M16.6 5 L19 5 L19 19 L16.6 19 Z", 0),
}  # fmt: skip

_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "Z": 0}


def move_path(d: str, k: float, dx: float = 0.0, dy: float = 0.0) -> str:
    """Scale then shift SVG path data (absolute commands, no arcs)."""
    out: list[str] = []
    for cmd, args in re.findall(r"([MLHVCSQTZ])([^MLHVCSQTZ]*)", d):
        v = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", args)]
        if cmd in "HV":
            v = [x * k + (dx if cmd == "H" else dy) for x in v]
        else:
            v = [x * k + (dx if i % 2 == 0 else dy) for i, x in enumerate(v)]
        out.append(cmd + " ".join(f"{x:.2f}" for x in v))
    return " ".join(out)


# --------------------------------------------------------------------------- text values


def pair(v: Any) -> tuple[str, str]:
    """One "label=value" item, or [label, value], or {"label", "value"}."""
    if isinstance(v, dict):
        vals = [str(x) for x in v.values()]
        return str(v.get("label", vals[0] if vals else "")), str(v.get("value", vals[1] if len(vals) > 1 else ""))
    if isinstance(v, (list, tuple)):
        return str(v[0]), str(v[1]) if len(v) > 1 else ""
    s = str(v)
    for sep in ("=", ": "):
        if sep in s:
            a, b = s.split(sep, 1)
            return a.strip(), b.strip()
    return s.strip(), ""


@dataclass
class Num:
    v: float
    prefix: str
    suffix: str
    decimals: int
    sep: str
    point: str = "."

    def counter(self, start: float, d: float, frm: float = 0.0, ease: str = "out_quart") -> D:
        return {"from": frm, "to": self.v, "duration": round(d, 3), "start": round(start, 3), "decimals": self.decimals, "prefix": self.prefix, "suffix": self.suffix, "sep": self.sep, "ease": ease, **({"point": self.point} if self.decimals and self.point != "." else {})}


def number(s: Any) -> Num:
    """Split "$1,250.50" or "72%" into a value and what surrounds it, so it can count up."""
    t = str(s).strip()
    m = re.match(r"^(.*?)([-+]?\d[\d.,\u00a0 ]*\d|[-+]?\d)(.*)$", t, re.DOTALL)
    if not m:
        raise UserError(f"{t!r} has no number in it", 'Write values like "72%", "$1,250" or "4.8"')
    raw = m.group(2)
    dec = 0
    k = re.search(r"[.,](\d+)$", raw)
    grouped = bool(re.fullmatch(r"[-+]?\d{1,3}([.,\u00a0 ]\d{3})+", raw))
    if k and not grouped:
        dec = len(k.group(1))
        whole = raw[: k.start()]
        val = float(re.sub(r"[^\d+-]", "", whole) + "." + k.group(1))
        sep = next((c for c in whole if c in ",.\u00a0 "), "")
    else:
        val = float(re.sub(r"[^\d+-]", "", raw))
        sep = next((c for c in raw if c in ",.\u00a0 "), "")
    return Num(val, m.group(1), m.group(3), dec, sep, k.group(0)[0] if k and dec else ".")


# --------------------------------------------------------------------------- layout kit


class Node:
    """One clip being made. x0..y1 is the box it fills once it has settled, in design px."""

    def __init__(self, k: Kit, d: D, x0: float, y0: float, x1: float, y1: float):
        self.k, self.d = k, d
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.base = self.last = y1
        self.cap = self.size = 0.0
        self.counts: dict[str, int] = {}
        self.lay: Layout | None = None
        self.ox = self.oy = 0.0  # text layout origin on the canvas
        self.fixed = False  # full-canvas layers stay put when the title is moved
        self.free = False  # not counted in the title's bounds
        self.shade: tuple[str, float] | None = None  # (side, strength) of a scrim

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def ink(self) -> tuple[float, float]:
        """Cap top of the first line and baseline of the last."""
        return self.base - self.cap, self.last

    # ---- motion

    def _edge(self, slot: str, at: float, d: float, ease: str, o: D) -> Node:
        k, text = self.k, self.d["kind"] == "text"
        unit, st = o.pop("unit", "all"), o.pop("st", None)
        if slot == "anim_out" and unit == "all" and "wipe" not in o:
            unit = self.d.get("anim_in", {}).get("unit", "all")  # a clip animates by one kind of unit; leave together
        dx, dy, wipe = o.pop("dx", 0.0), o.pop("dy", 0.0), o.pop("wipe", "")
        clear, order = o.pop("fade", True), o.pop("order", "forward")
        p: D = {}
        ux, uy = (k.H * 0.06, k.H * 0.06) if text else (k.W, k.H)
        if unit != "all":
            ux = uy = self.size * k.u
        if dx:
            p["x"] = round(dx * k.u / ux, 5)
        if dy:
            p["y"] = round(dy * k.u / uy, 5)
        if o.get("blur"):
            b = o.pop("blur") * k.u
            p["blur"] = round(b / (self.size * k.u) if unit != "all" else b / (60 if text else 90), 5)
        for side in wipe.split():
            key = {"right": "wipe_r", "left": "wipe_l", "up": "wipe_t", "down": "wipe_b"}.get(side)
            if key:
                p[key] = 1
            elif side == "h":
                p |= {"wipe_l": 0.5, "wipe_r": 0.5}
            else:
                p |= {"wipe_t": 0.5, "wipe_b": 0.5}
        o.pop("blur", None)
        p |= o
        if clear and "opacity" not in p:
            p["opacity"] = [[0, 0, "smooth"], [0.5, 1]] if p else 0
        # A named preset that fits the move, with everything it would add switched off
        if unit != "all":
            name = {"char": "char_fade", "word": "word_fade", "line": "line_fade"}[unit]
        elif wipe:
            name = {"right": "wipe_right", "left": "wipe_left", "up": "wipe_up", "down": "wipe_down", "h": "open_h", "v": "open_v"}[wipe.split()[0]]
        elif "scale" in p:
            name = "zoom_in" if not isinstance(p["scale"], (int, float)) or p["scale"] < 1 else "zoom_out"
        elif dy or dx:
            name = ("slide_up" if dy > 0 else "slide_down") if abs(dy) >= abs(dx) else ("slide_left" if dx > 0 else "slide_right")
        else:
            name = "blur_in" if "blur" in p else "fade"
        for q in {**MOVES, **TEXT}[name]["props"]:
            if q not in p:
                p[q] = 1 if q in ("opacity", "scale", "sx", "sy") else 0
        n = max(1, self.counts.get(unit, 1)) if unit != "all" else 1
        f = k.tf if slot == "anim_in" else k.xf
        if st is None:
            st = 0.0 if slot == "anim_out" else 0.04
        if n > 1 and st * (n - 1) > 1.1 * (d + 0.3):  # long texts: keep the whole wave short
            st = 1.1 * (d + 0.3) / (n - 1)
        total = d + st * (n - 1)
        a: D = {"type": name, "duration": round(total * f, 3), "delay": round(at * f, 3), "ease": ease, "params": p}
        if unit != "all":
            a |= {"unit": unit, "stagger": round(st * f, 4), "order": order}
        self.d[slot] = a
        if slot == "anim_in":
            k.settle = max(k.settle, at + total)
        else:
            k.exit = max(k.exit, at + total)
        return self

    def enter(self, at: float = 0.0, d: float = 0.7, ease: str = EXPO, **o: Any) -> Node:
        """Move in from dx/dy px, a wipe direction, scale, blur (px), rot... ``unit`` + ``st`` stagger words, letters or lines."""
        return self._edge("anim_in", at, d, ease, o)

    def leave(self, at: float = 0.0, d: float = 0.4, ease: str = "out_cubic", **o: Any) -> Node:
        """The way out; ``at`` counts back from the end of the clip."""
        return self._edge("anim_out", at, d, ease, o)

    def _slot(self, slot: str, way: str, at: float, d: float, ease: str) -> Node:
        w, h = self.d.get("_box", (self.w, self.h))
        o = {"up": {"dy": h, "wipe": "down"}, "down": {"dy": -h, "wipe": "up"}, "left": {"dx": w, "wipe": "right"}, "right": {"dx": -w, "wipe": "left"}}[way]
        return self._edge(slot, at, d, ease, {**o, "fade": False})

    def rise(self, at: float = 0.0, d: float = 0.8, way: str = "up", ease: str = EXPO) -> Node:
        """Slide out of an invisible slot the size of the clip."""
        return self._slot("anim_in", way, at, d, ease)

    def sink(self, at: float = 0.0, d: float = 0.45, way: str = "up", ease: str = "out_quart") -> Node:
        """Slide back into the slot; ``way`` is the side it came from."""
        return self._slot("anim_out", way, at, d, ease)

    def loop(self, name: str, **params: Any) -> Node:
        self.d["anim_loop"] = {"type": name, "params": params}
        return self

    def key(self, path: str, pts: list[Any], ease: str = EXPO, px: bool = False) -> Node:
        """Keyframes [(t, v, ease?)]. Negative times count back from the end. ``px`` values are design px."""
        k = self.k
        out = []
        for p in pts:
            t, v = p[0], p[1]
            if px:
                v = [x * k.u for x in v] if isinstance(v, (list, tuple)) else v * k.u
            tt = t * k.tf if t >= 0 else k.dur + t * k.xf
            if t >= 0:
                k.settle = max(k.settle, t)
            else:
                k.exit = max(k.exit, -t)
            out.append({"t": round(max(0.0, tt), 4), "v": v, "ease": p[2] if len(p) > 2 else ease})
        return self.put(path, {"kf": sorted(out, key=lambda q: q["t"])})

    def put(self, path: str, v: Any) -> Node:
        o = self.d
        ps = path.split(".")
        for q in ps[:-1]:
            o = o.setdefault(q, {})
        o[ps[-1]] = v
        return self

    def fx(self, kind: str, px: tuple[str, ...] = (), **params: Any) -> Node:
        self.d.setdefault("effects", []).append({"type": kind, "params": {q: v * self.k.u if q in px else v for q, v in params.items()}})
        return self

    def turn(self, deg: float) -> Node:
        return self.put("transform.rotation", deg)

    def about(self, x: float, y: float) -> Node:
        """Pivot around a canvas point, for scaling or turning with something else."""
        t = self.d["transform"]
        w, h = self.d.get("_box", (self.w, self.h))
        left, top = t["x"] / self.k.u - t["anchor"][0] * w, t["y"] / self.k.u - t["anchor"][1] * h
        t["anchor"] = [round((x - left) / w, 5), round((y - top) / h, 5)]
        t["x"], t["y"] = round(x * self.k.u, 2), round(y * self.k.u, 2)
        return self

    def said(self, i: int, lead: float, off: float = 0.0) -> float:
        """Belongs to spoken word i: the clip begins ``lead`` seconds before it, so that an entrance of this length ends on the word. Returns the
        lead there is really room for."""
        k = self.k
        t = k.when[min(i, len(k.when) - 1)] + off
        lead = max(0.0, min(lead, t + k.room))
        self.d["start"], self.d["duration"], self.d["on"] = round(t - lead, 4), round(max(0.3, k.dur - t + lead), 4), i
        return lead

    def span(self, start: float, dur: float) -> Node:
        """Live only for part of the title (sequence time, not scaled)."""
        self.d["start"], self.d["duration"] = round(start, 4), round(dur, 4)
        return self


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


PIVOT = {"c": (0.5, 0.5), "l": (0.0, 0.5), "r": (1.0, 0.5), "t": (0.5, 0.0), "b": (0.5, 1.0), "tl": (0.0, 0.0), "tr": (1.0, 0.0), "bl": (0.0, 1.0), "br": (1.0, 1.0)}


class Kit:
    def __init__(self, t: Template, W: int, H: int, fields: D, dur: float, pal: list[str], fonts: tuple[str, str], scale: float, params: D):
        self.t, self.dur, self.scale = t, dur, scale
        self.W, self.H = float(W), float(H)
        self.u = min(W, H) / 1080 * scale
        self.dw, self.dh = W / self.u, H / self.u
        r = W / H
        self.wide, self.tall = r > 1.2, r < 0.7
        self.portrait = r < 0.95
        self.accent, self.ink, self.panel, self.accent2 = pal
        self.display, self.body = fonts
        self.plain = "Inter"  # for small words beside a face that has its own character
        self.f, self.p = fields, params
        self.nodes: list[Node] = []
        self.tf = self.xf = 1.0
        self.settle = self.exit = 0.0
        self.ctx = EvalCtx(w=W, h=H, dur=dur)
        self.units = units(t, fields)
        self.when: list[float] = list(params.get("when") or [round(0.34 + 0.13 * i, 4) for i in range(len(self.units))])
        self.room = float(params.get("room") or 0.0)  # seconds the title may begin before its time, so that the first word stands on it
        mx, top, bot = (0.065, 0.085, 0.09) if self.wide else (0.08, 0.13, 0.235) if self.tall else (0.075, 0.08, 0.09)
        self.safe = Box(self.dw * mx, self.dh * top, self.dw * (1 - mx), self.dh * (1 - bot))

    def by(self, wide: Any, tall: Any, square: Any = None) -> Any:
        """Pick a value by canvas shape."""
        if self.wide:
            return wide
        return tall if self.tall or square is None else square

    def c(self, name: str) -> str:
        base, _, a = name.partition("/")
        col = {"accent": self.accent, "ink": self.ink, "panel": self.panel, "accent2": self.accent2, "white": "#FFFFFF", "black": "#0B0C0E", "clear": CLEAR}.get(base, base)
        return fade(col, float(a)) if a else col

    def items(self, name: str, most: int) -> list[str]:
        v = self.f.get(name) or []
        v = v if isinstance(v, list) else [q for q in re.split(r"[;\n]", str(v))]
        out = [x if not isinstance(x, str) else x.strip() for x in v]
        return [x for x in out if x][:most]

    def pairs(self, name: str, most: int) -> list[tuple[str, str]]:
        return [pair(x) for x in self.items(name, most)]

    # ---- text

    def shadow(self, kind: str = "soft") -> list[D]:
        u = self.u
        if kind == "soft":  # lifts letters off footage without looking like a drop shadow
            return [{"color": "#00000066", "blur": 34 * u, "dx": 0, "dy": 3 * u}, {"color": "#0000004D", "blur": 7 * u, "dx": 0, "dy": 1 * u}]
        if kind == "deep":  # for very large letters that may stand on white clothes or a bright page
            return [{"color": "#00000094", "blur": 70 * u, "dx": 0, "dy": 4 * u}, {"color": "#0000008A", "blur": 16 * u, "dx": 0, "dy": 2 * u}]
        return [{"color": "#00000052", "blur": 30 * u, "dx": 0, "dy": 10 * u}]

    def text(
        self, s: Any, x: float, y: float, size: float, *, font: str = "body", weight: int = 600, color: str = "ink", align: str = "left", at: str = "base", w: float | None = None,
        lines: int | None = 1, h: float | None = None, track: float = 0.0, lh: float | None = None, case: str = "none", shadow: str | None = None, name: str = "Text", **more: Any,
    ) -> Node:  # fmt: skip
        """Text by its letters, not its box: ``at`` puts the first baseline ("base"), cap top ("cap"), optical middle ("mid") or last baseline
        ("last") on y. Shrinks to fit ``w`` x ``lines`` x ``h``."""
        u = self.u
        fam = {"display": self.display, "body": self.body, "plain": self.plain}.get(font, font)
        room = {"left": self.dw - x - 24, "right": x - 24, "center": 2 * min(x, self.dw - x) - 24}.get(align, self.dw)
        w = max(40.0, w if w is not None else max(60.0, min(room, self.safe.w)))
        f = get_font(fam, weight, bool(more.get("italic")))
        spec: D = {
            "text": str(s), "font": fam, "weight": weight, "size": size * u, "color": self.c(color), "align": align, "letter_spacing": track, "case": case,
            "line_height": round(max(lh or 0, f.ascent + f.descent) if lines == 1 else lh or 1.12, 4), "max_width": math.ceil(w * u), "fit": True, **more,
        }  # fmt: skip
        if lines:
            spec["max_lines"] = lines
        if h:
            spec["max_height"] = math.ceil(h * u)
        if shadow:
            spec["shadows"] = self.shadow(shadow)
        lay = layout_text(TextSpec(**spec), self.ctx)
        spec["size"] = max(4.0, math.floor(lay.size * 20) / 20)
        lay = layout_text(TextSpec(**spec), self.ctx)
        px = spec["size"]
        ex = f.hbfont.get_glyph_extents(f.hbfont.get_nominal_glyph(72) or 0)
        cap = (ex.y_bearing / f.upem if ex and ex.y_bearing else 0.7) * px
        ys = [c.y for c in lay.clusters] or [f.ascent * px]
        b0, b1 = min(ys), max(ys)
        top = {"base": y * u - b0, "cap": y * u + cap - b0, "mid": y * u - (b0 - cap + b1) / 2, "last": y * u - b1, "top": y * u}[at]
        left = {"left": x * u, "right": x * u - lay.w}.get(align, x * u - lay.w / 2)
        if align == "left" and lay.clusters:  # line up the ink, not the side bearings
            bear = []
            for ln in range(len(lay.lines)):
                c = next((c for c in lay.clusters if c.line == ln), None)
                g = c.font.hbfont.get_glyph_extents(c.glyphs[0][0]) if c and not c.font.color else None
                if c and g:
                    bear.append(g.x_bearing / c.font.upem * c.size)
            left -= min(bear, default=0.0)
        ax = {"left": 0.0, "right": 1.0}.get(align, 0.5)
        d: D = {"kind": "text", "name": name, "text": spec, "transform": {"x": round(left + ax * lay.w, 2), "y": round(top + lay.h / 2, 2), "anchor": [ax, 0.5]}, "_box": (lay.w / u, lay.h / u)}
        n = Node(self, d, left / u, (top + b0 - cap) / u, (left + lay.w) / u, (top + b1) / u)
        n.base, n.last, n.cap, n.size, n.counts, n.lay = (top + b0) / u, (top + b1) / u, cap / u, px / u, lay.counts, lay
        n.ox, n.oy = left / u, top / u
        self.nodes.append(n)
        return n

    def drop(self, *nodes: Node) -> None:
        """Forget nodes made only to measure them."""
        for n in nodes:
            self.nodes.remove(n)

    def width(self, s: str, size: float, **kw: Any) -> float:
        n = self.text(s, self.dw / 2, 0, size, align="center", w=99999, **kw)
        self.drop(n)
        return n.w

    def rows(self, s: str, x: float, y: float, size: float, *, w: float, lines: int, lh: float = 1.0, at: str = "cap", case: str = "none", **kw: Any) -> list[Node]:
        """Wrapped text as one clip per line, so each line can slide out of its own slot."""
        s = {"upper": s.upper(), "lower": s.lower()}.get(case, s)
        whole = self.text(s, x, y, size, w=w, lines=lines, lh=lh, at=at, **kw)
        self.drop(whole)
        assert whole.lay is not None
        out = []
        for i in range(len(whole.lay.lines)):
            cs = [c for c in whole.lay.clusters if c.line == i]
            if cs:
                a, b = min(c.ci for c in cs), max(c.ci + len(c.text) for c in cs)
                out.append(self.text(s[a:b], x, whole.oy + cs[0].y / self.u, whole.size, w=w * 1.2, **{**kw, "name": f"{kw.get('name', 'Line')} {i + 1}"}))
        return out

    def label(
        self, s: Any, x: float, y: float, size: float, *, fill: str = "accent", color: str | None = None, px: float | None = None, py: float | None = None, r: float = 0.0, align: str = "left",
        h: float | None = None, minw: float = 0.0, border: tuple[str, float] | None = None, gradient: D | None = None, **kw: Any,
    ) -> Node:  # fmt: skip
        """Text in its own filled box, one clip. x is the box edge (or centre), y the vertical middle; the letters are centred optically."""
        px = size * 0.62 if px is None else px
        py = size * 0.42 if py is None else py
        u = self.u
        kw.setdefault("name", "Label")
        ink = color or ("on" if not fill.startswith("clear") else "ink")
        ink = on(self.c(fill)) if ink == "on" else ink
        side = {"left": x + px, "right": x - px}.get(align, x)
        room = kw.pop("w", None) or {"left": self.dw - x - 2 * px - 20, "right": x - 2 * px - 20}.get(align, 2 * min(x, self.dw - x) - 2 * px - 20)
        n = self.text(s, side, y, size, color=ink, align=align if align != "left" else "left", at="mid", w=room, **kw)
        assert n.lay is not None
        ct, cb = n.ink
        half = max((h or 0) / 2, (cb - ct) / 2 + py)
        want_w = max(minw, n.w + 2 * px, (half * 2) if r >= 900 else 0)
        x0 = {"left": x, "right": x - want_w}.get(align, x - want_w / 2)
        shift = x0 + (want_w - n.w) / 2 - n.x0
        n.d["transform"]["x"] = round(n.d["transform"]["x"] + shift * u, 2)
        n.ox += shift
        lx0, lx1 = min(b.x0 for b in n.lay.words) / u + n.ox, max(b.x1 for b in n.lay.words) / u + n.ox
        ly0, ly1 = min(b.y0 for b in n.lay.lines) / u + n.oy, max(b.y1 for b in n.lay.lines) / u + n.oy
        y0, y1 = y - half, y + half
        pad_x, pad_y = (want_w - (lx1 - lx0)) / 2, (2 * half - (ly1 - ly0)) / 2
        box: D = {"color": self.c(fill), "pad_x": pad_x * u, "pad_y": pad_y * u, "radius": min(r, half, want_w / 2) * u, "dx": (x0 + want_w / 2 - (lx0 + lx1) / 2) * u, "dy": (y - (ly0 + ly1) / 2) * u}
        if gradient:
            box["gradient"] = gradient
        if border:
            box["stroke"] = {"color": self.c(border[0]), "width": border[1] * u, "position": "center"}
        n.d["text"]["box"] = box
        n.x0, n.y0, n.x1, n.y1 = x0, y0, x0 + want_w, y1
        return n

    # ---- shapes and layers

    def shape(self, kind: str, x: float, y: float, w: float, h: float, *, fill: str = "accent", r: float = 0.0, stroke: str | None = None, sw: float = 0.0, pivot: str = "c", name: str | None = None, shadow: str | None = None, **more: Any) -> Node:  # fmt: skip
        u = self.u
        spec: D = {"shape": kind, "w": round(w * u, 2), "h": round(h * u, 2), "fill": self.c(fill)}
        if r:
            spec["radius"] = round(r * u, 2)
        if stroke:
            spec |= {"stroke": self.c(stroke), "stroke_width": round(sw * u, 2)}
        if shadow:
            spec["shadows"] = self.shadow(shadow)
        if "points" in more:
            spec["points"] = [[round(a * u, 2), round(b * u, 2)] for a, b in more.pop("points")]
        if "dash" in more:
            spec["dash"] = [round(q * u, 2) for q in more.pop("dash")]
        for q in ("sketch",):
            if q in more:
                spec[q] = more.pop(q) * u
        spec |= more
        ax, ay = PIVOT[pivot]
        d: D = {"kind": "shape", "name": name or kind.replace("_", " ").title(), "shape": spec, "transform": {"x": round((x + ax * w) * u, 2), "y": round((y + ay * h) * u, 2), "anchor": [ax, ay]}}
        n = Node(self, d, x, y, x + w, y + h)
        self.nodes.append(n)
        return n

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "panel", r: float = 0.0, **kw: Any) -> Node:
        return self.shape("rect", x, y, w, h, fill=fill, r=r, **kw)

    def line(self, x0: float, y: float, x1: float, sw: float = 3.0, color: str = "accent", pivot: str = "l", **kw: Any) -> Node:
        """A horizontal rule centred on y."""
        return self.rect(x0, y - sw / 2, x1 - x0, sw, color, pivot=pivot, **{"name": "Rule", **kw})

    def vline(self, x: float, y0: float, y1: float, sw: float = 3.0, color: str = "accent", pivot: str = "t", **kw: Any) -> Node:
        return self.rect(x - sw / 2, y0, sw, y1 - y0, color, pivot=pivot, **{"name": "Rule", **kw})

    def path(self, d: str, x: float, y: float, w: float, h: float, *, fill: str = "clear", stroke: str | None = None, sw: float = 0.0, k: float = 1.0, **kw: Any) -> Node:
        """SVG path data in design px inside a w x h box at x, y."""
        return self.shape("path", x, y, w, h, fill=fill, stroke=stroke, sw=sw, d=move_path(d, k * self.u), **kw)

    def icon(self, which: str, cx: float, cy: float, size: float, color: str = "ink", solid: bool = False, **kw: Any) -> Node:
        if which not in ICONS:
            raise UserError(f"No icon {which!r}", f"Icons: {', '.join(ICONS)}")
        d, sw = ICONS[which]
        s = size / 24
        a: D = {"fill": color} if not sw or solid else {"stroke": color, "sw": sw * s}
        return self.path(d, cx - size / 2, cy - size / 2, size, size, k=s, **a, **{"name": f"{which.replace('_', ' ').title()} icon", **kw})

    def layer(self, kind: str, name: str, **d: Any) -> Node:
        n = Node(self, {"kind": kind, "name": name, "transform": {}, **d}, 0, 0, self.dw, self.dh)
        n.fixed = n.free = True
        self.nodes.append(n)
        return n

    def fill(self, color: str, name: str = "Background") -> Node:
        return self.layer("solid", name, color=self.c(color))

    def sheet(self, color: str, name: str = "Background") -> Node:
        """Full-frame colour with crisp edges while it wipes."""
        n = self.rect(-4, -4, self.dw + 8, self.dh + 8, color, name=name)
        n.fixed = n.free = True
        return n

    def dim(self, alpha: float = 0.4) -> Node:
        """Even darkening of the whole picture, for centred titles over footage."""
        return self.fill(f"black/{alpha}", "Dim").enter(0, 0.6, "smooth").leave(0, 0.5, "smooth")

    def scrim(self, side: str = "bottom", alpha: float = 0.62, size: float = 0.5) -> Node:
        """Soft shade from one edge so text reads on any footage."""
        if self.tall and side == "bottom":  # the text sits higher there, clear of the app buttons
            size, alpha = min(1.0, size + 0.24), min(0.9, alpha + 0.1)
        stops = [0, 0.3, 0.65, 1] if size >= 1 else [0, 0.35, 0.7, 1]
        cols = [fade("#000000", alpha * q) for q in (0, 0.16, 0.62, 1)]
        ang = {"bottom": 90, "top": 270, "left": 180, "right": 0}[side]
        n = self.layer("gradient", "Shade", gradient={"type": "linear", "colors": cols, "stops": stops, "angle": ang})
        n.shade = (side, alpha)
        W, H = self.W, self.H
        if side in ("top", "bottom"):
            h = H * size
            n.d |= {"size": [W, round(h, 1)], "transform": {"x": W / 2, "y": round(H - h / 2 if side == "bottom" else h / 2, 1)}}
        else:
            w = W * size
            n.d |= {"size": [round(w, 1), H], "transform": {"x": round(w / 2 if side == "left" else W - w / 2, 1), "y": H / 2}}
        return n.enter(0, 0.5, "smooth").leave(0, 0.45, "smooth")

    def glass(self, b: Box, r: float, blur: float = 46, grow: tuple[float, float] | None = None) -> Node:
        """Blur of what is behind a rounded box. ``grow`` = (start, seconds) opens it from the left."""
        W, H, u = self.W, self.H, self.u
        w, h = b.w * u / W, b.h * u / H
        m: D = {"type": "rect", "x": round(b.cx * u / W, 5), "y": round(b.cy * u / H, 5), "w": round(w, 5), "h": round(h, 5), "radius": round(min(0.5, r / max(1.0, min(b.w, b.h))), 4)}
        n = self.layer("adjustment", "Frosted blur", effects=[{"type": "gaussian_blur", "params": {"radius": round(blur * u, 1)}, "masks": [m]}])
        if grow:
            t0, t1 = (q * self.tf for q in (grow[0], grow[0] + grow[1]))
            self.settle = max(self.settle, sum(grow))
            for q, a, z in (("w", 0.0, m["w"]), ("x", b.x0 * u / W, m["x"])):
                m[q] = {"kf": [{"t": round(t0, 4), "v": round(a, 5), "ease": SWIPE}, {"t": round(t1, 4), "v": z}]}
        n.fixed = False
        return n

    # ---- finishing

    def reshade(self, n: Node, b: Box) -> None:
        """Move a scrim to where the title went: the other edge, or a soft patch behind it in the middle of the frame."""
        assert n.shade
        side, alpha = n.shade
        if (side == "bottom" and b.cy > self.dh * 0.6) or (side == "left" and b.cx < self.dw * 0.45):
            return
        t = n.d["transform"]
        if side == "bottom" and b.cy < self.dh * 0.4:
            n.d["gradient"]["angle"] = 270
            t["y"] = round(n.d["size"][1] / 2, 1)
            return
        w = b.w * 1.5 + 320
        n.d["gradient"] = {"type": "radial", "colors": [fade("#000000", alpha * q) for q in (1, 0.8, 0.3, 0)], "stops": [0, 0.45, 0.75, 1], "radius": 0.5}
        n.d["size"] = [round(w * self.u, 1)] * 2
        n.d["transform"] = {"x": round(b.cx * self.u, 1), "y": round(b.cy * self.u, 1), "scale": [1, round((b.h * 1.9 + 260) / w, 4)]}

    def bounds(self) -> Box:
        ns = [n for n in self.nodes if not n.free]
        if not ns:
            return Box(0, 0, self.dw, self.dh)
        return Box(min(n.x0 for n in ns), min(n.y0 for n in ns), max(n.x1 for n in ns), max(n.y1 for n in ns))

    def shift(self, dx: float, dy: float) -> None:
        for n in self.nodes:
            if n.fixed:
                continue
            for ax, delta, full in (("x", dx, self.W), ("y", dy, self.H)):
                if n.d["kind"] == "adjustment":
                    for e in n.d.get("effects", []):
                        for m in e.get("masks", []):
                            m[ax] = _add(m[ax], delta * self.u / full)
                if ax in n.d["transform"]:
                    n.d["transform"][ax] = _add(n.d["transform"][ax], delta * self.u)


def _add(v: Any, q: float) -> Any:
    if isinstance(v, dict) and "kf" in v:
        return {**v, "kf": [{**p, "v": _add(p["v"], q)} for p in v["kf"]]}
    if isinstance(v, dict):
        return {**v, "value": _add(v.get("value", 0), q)}
    return round(v + q, 5)


# --------------------------------------------------------------------------- templates


@dataclass
class Template:
    id: str
    name: str
    category: str
    desc: str
    tags: str
    fields: D
    dur: float
    colors: tuple[str, ...]
    fonts: tuple[str, str]
    make: Callable[[Kit], None]
    params: D = field(default_factory=dict)
    keep: tuple[str, ...] = ()  # fields that fall back to the sample when left out
    optional: tuple[str, ...] = ()  # list fields that may stay empty
    own_font: bool = False  # the face is the idea, so brand fonts do not replace it
    settle: float = 0.4
    at: str | None = None  # keep at this safe-area position when no position is given
    spoken: tuple[str, ...] = ()  # fields whose words arrive on the moment they are said
    about: dict[str, str] = field(default_factory=dict)  # what its params mean, where the name does not say it


def units(t: Template, values: D) -> list[tuple[str, int, str]]:
    """Every word of the spoken fields in order: (field, item of a list, word)."""
    out = []
    for f in t.spoken:
        v = values.get(f)
        for n, x in enumerate([q for q in v if str(q).strip()] if isinstance(v, list) else [v] if v else []):
            out += [(f, n, w) for w in str(x).split()]
    return out


TEMPLATES: dict[str, Template] = {}
WHITE, INK = "#FFFFFF", "#121316"


def tpl(id: str, name: str, category: str, desc: str, tags: str, fields: D, dur: float, colors: tuple[str, ...], fonts: tuple[str, str], **kw: Any) -> Any:
    def reg(fn: Callable[[Kit], None]) -> Callable[[Kit], None]:
        TEMPLATES[id] = Template(id, name, category, desc, tags, fields, dur, colors, fonts, fn, **kw)
        return fn

    return reg


def outro(k: Kit, st: float = 0.05, d: float = 0.38, ease: str = "out_cubic", **o: Any) -> None:
    """Give everything that has no exit yet the same one, last in first out."""
    ns = [n for n in k.nodes if "anim_out" not in n.d]
    st = min(st, 0.32 / max(1, len(ns)))
    for i, n in enumerate(ns):
        n.leave(st * i, d, ease, **(o if n.d["kind"] in ("text", "shape") else {}))


def initials(s: str) -> str:
    ws = [w for w in re.split(r"[\s@._]+", s) if w]
    return "".join(w[0] for w in ws[:2]).upper() or "?"


def even(s: str, n: int) -> list[str]:
    """Break a phrase into at most n lines of similar length."""
    if "\n" in s:
        return [x.strip() for x in s.split("\n") if x.strip()]
    ws = s.split()
    n = min(n, len(ws))
    best, cost = [s], 1e18
    for m in range(2 if len(ws) > 1 and n > 1 else 1, n + 1):
        cut: list[list[list[str]]] = [[]]

        def walk(i: int, left: int, acc: list[list[str]], out: list[list[list[str]]] = cut) -> None:
            if left == 1:
                out.append([*acc, ws[i:]])
                return
            for j in range(i + 1, len(ws) - left + 2):
                walk(j, left - 1, [*acc, ws[i:j]], out)

        if len(ws) <= 14:
            walk(0, m, [])
        for c in cut:
            if c:
                ls = [len(" ".join(x)) for x in c]
                q = (max(ls) - min(ls)) ** 2 + 26 * abs(m - n)
                if q < cost:
                    best, cost = [" ".join(x) for x in c], q
    return best


# ================================================================================================ lower thirds


@tpl("lt_clean", "Clean Bar", "lower_third", "An accent rule grows and the name slides out from behind it", "name role interview documentary corporate simple",
     {"name": "Elena Marin", "role": "Marine biologist"}, 5, ("#FFB400", WHITE, "#101114"), ("Manrope", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.4)
    x = s.x0 + 34
    role = k.text(k.f["role"], x, s.y1 - 4, k.by(36, 40), at="last", weight=500, color="ink/0.92", name="Role") if k.f["role"] else None
    name = k.text(k.f["name"], x, role.y0 - 28 if role else s.y1 - 4, k.by(62, 72), at="last", weight=800, track=-0.02, name="Name", font="display")
    k.vline(s.x0 + 4, name.y0 - 6, s.y1 + 2, 8, pivot="b", name="Bar").enter(0, 0.65, SWIPE, sy=0, fade=False).leave(0, 0.4, SWIPE, sy=0, fade=False)
    name.rise(0.2, 0.85, "right").sink(0.14, 0.4, "right")
    if role:
        role.rise(0.3, 0.85, "right").sink(0.2, 0.36, "right")


@tpl("lt_two_line", "Stacked Boxes", "lower_third", "Two flush boxes wipe open one after the other", "name role news corporate boxes flat",
     {"name": "Daniel Okafor", "role": "Head of restoration"}, 5, ("#E4002B", INK, WHITE), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    rs, ns, px = k.by(32, 36), k.by(58, 64), 30
    y = s.y1
    if k.f["role"]:
        t = k.text(k.f["role"], s.x0 + px, 0, rs, weight=600, color=on(k.accent), name="Role")
        h = t.cap + 2 * 21
        k.drop(t)
        b = k.rect(s.x0, y - h, t.w + 2 * px, h, "accent", name="Role box").enter(0.14, 0.6, SWIPE, wipe="right", fade=False).leave(0, 0.42, SWIPE, wipe="right", fade=False)
        k.text(k.f["role"], s.x0 + px, y - h / 2, rs, at="mid", weight=600, color=on(k.accent), name="Role").rise(0.36, 0.7).sink(0.2, 0.35)
        y = b.y0
    t = k.text(k.f["name"], s.x0 + px, 0, ns, weight=800, track=-0.015, font="display")
    h = t.cap + 2 * 27
    k.drop(t)
    k.rect(s.x0, y - h, t.w + 2 * px, h, "panel", name="Name box").enter(0, 0.6, SWIPE, wipe="right", fade=False).leave(0.08, 0.42, SWIPE, wipe="right", fade=False)
    k.text(k.f["name"], s.x0 + px, y - h / 2, ns, at="mid", weight=800, track=-0.015, font="display", name="Name").rise(0.24, 0.75).sink(0.26, 0.35)


@tpl("lt_name_role", "Name and Role", "lower_third", "Name and role side by side, split by a hairline", "name role minimal conference talk",
     {"name": "Ines Duarte", "role": "Architect, Porto"}, 5, ("#FF6A3D", WHITE, "#101114"), ("Sora", "Sora"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.4)
    ns, rs = k.by(54, 66), k.by(34, 38)
    name = k.text(k.f["name"], s.x0, s.y1 - 14, ns, at="last", weight=700, track=-0.025, name="Name", font="display")
    if not k.f["role"]:
        name.rise(0.1, 0.85).sink()
        return
    room = s.x1 - name.x1 - 72
    if room > 0 and k.width(k.f["role"], rs, weight=400) < room:
        role = k.text(k.f["role"], name.x1 + 72, name.cy, rs, at="mid", weight=400, color="ink/0.92", name="Role")
        k.vline(name.x1 + 36, name.y0 - 14, name.y1 + 14, 3, pivot="c").enter(0, 0.7, SWIPE, sy=0, fade=False).leave(0, 0.4, SWIPE, sy=0, fade=False)
        name.rise(0.2, 0.9, "left").sink(0.12, 0.42, "left")
        role.rise(0.2, 0.9, "right").sink(0.12, 0.42, "right")
        return
    k.drop(name)
    role = k.text(k.f["role"], s.x0, s.y1, rs, at="last", weight=400, color="ink/0.92", name="Role")
    name = k.text(k.f["name"], s.x0, role.y0 - 62, ns, at="last", weight=700, track=-0.025, name="Name", font="display")
    k.line(s.x0, role.y0 - 32, s.x0 + 120, 4).enter(0, 0.7, SWIPE, sx=0, fade=False).leave(0, 0.4, SWIPE, sx=0, fade=False)
    name.rise(0.18, 0.9).sink(0.12, 0.42)
    role.rise(0.26, 0.9, "down").sink(0.12, 0.42, "down")


@tpl("lt_boxed", "Monogram Card", "lower_third", "Initials land, then the card opens out of them", "name role podcast interview card initials",
     {"name": "Tomas Lindqvist", "role": "Host, North Pod"}, 5, ("#2F6BFF", WHITE, "#14161A"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h = k.by(124, 140)
    y, x = s.y1 - h / 2, s.x0
    tx = x + h + 32
    ns = k.by(48, 56)
    room = s.x1 - tx - 40
    if k.f["role"]:
        name = k.text(k.f["name"], tx, y - 10, ns, at="last", weight=700, w=room, track=-0.01, font="display", name="Name")
        role = k.text(k.f["role"], tx, y + 38, k.by(29, 33), weight=400, color="ink/0.86", w=room, name="Role")
    else:
        name, role = k.text(k.f["name"], tx, y, ns, at="mid", weight=700, w=room, track=-0.01, font="display", name="Name"), None
    full = max(name.x1, role.x1 if role else 0) + 40 - x
    k.nodes.clear()
    card = k.rect(x, y - h / 2, full, h, "panel", 20, pivot="l", name="Card")
    card.key("shape.w", [(0.28, h), (0.95, full)], SWIPE, px=True).key("opacity", [(0, 0, "hold"), (0.26, 1)]).leave(0.12, 0.42, SWIPE, wipe="right", fade=False)
    k.nodes += [name, *([role] if role else [])]
    name.rise(0.5, 0.8, "right").sink(0.3, 0.3, "right")
    if role:
        role.rise(0.57, 0.8, "right").sink(0.34, 0.3, "right")
    k.label(initials(k.f["name"]), x, y, k.by(50, 56), fill="accent", weight=700, minw=h, h=h, px=10, r=20, w=h - 24, font="display", name="Initials").enter(0, 0.6, SPRING, scale=0.4).leave(0, 0.3, scale=0.7)


@tpl("lt_minimal_line", "Hairline", "lower_third", "A hairline draws, the name rises from it and the role drops from it", "name role elegant serif film minimal",
     {"name": "Margot Lefevre", "role": "Costume designer"}, 5, ("#FFFFFF", WHITE, "#101114"), ("Instrument Serif", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.42)
    role = k.text(k.f["role"], s.x0, s.y1, k.by(29, 34), at="last", weight=450, color="ink/0.92", name="Role") if k.f["role"] else None
    y = role.y0 - 30 if role else s.y1
    name = k.text(k.f["name"], s.x0, y - 30, k.by(84, 100), at="last", weight=400, font="display", name="Name")
    k.line(s.x0, y, s.x0 + max(name.w, role.w if role else 0, 240), 2.5, "accent").enter(0, 0.9, SWIPE, sx=0, fade=False).leave(0, 0.45, SWIPE, sx=0, fade=False)
    name.rise(0.3, 0.95).sink(0.12, 0.45)
    if role:
        role.rise(0.4, 0.95, "down").sink(0.12, 0.45, "down")


@tpl("lt_news", "News Strap", "lower_third", "Full-width strap with a tag above and a detail line below", "breaking headline broadcast live report",
     {"headline": "Harbour bridge reopens after repairs", "tag": "Local news", "detail": "Two lanes in each direction from Monday"}, 6, ("#D7102F", WHITE, "#0F1626"), ("Barlow Condensed", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    x, w, px, y = s.x0, s.w, 30, s.y1
    if k.f["detail"]:
        t = k.text(k.f["detail"], x + px, y - 30, k.by(30, 34), at="mid", weight=500, w=w - 2 * px, color=INK, name="Detail")
        k.drop(t)
        b = k.rect(x, y - 60, w, 60, "#F1F3F5", name="Detail strip")
        b.rise(0.38, 0.6, "down", QUINT).sink(0.08, 0.35, "down")
        k.nodes.append(t.rise(0.5, 0.7).sink(0.2, 0.3))
        y -= 60
    t = k.text(k.f["headline"], x + px, 0, k.by(70, 74), weight=700, w=w - 2 * px, lines=k.by(1, 2, 2), lh=1.0, font="display", name="Headline")
    k.drop(t)
    h = (t.last - t.base) + t.cap + 2 * 27
    k.rect(x, y - h, w, h, "panel", name="Strap").enter(0, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.45, SWIPE, wipe="left", fade=False)
    k.text(k.f["headline"], x + px, y - h / 2, k.by(70, 74), at="mid", weight=700, w=w - 2 * px, lines=k.by(1, 2, 2), lh=1.0, font="display", name="Headline").enter(0.3, 0.8, EXPO, dx=-60).leave(0.16, 0.35, dx=40)
    if k.f["tag"]:
        n = k.label(k.f["tag"], x, y - h - 27, k.by(33, 36), fill="accent", weight=700, px=22, h=54, font="display", name="Tag")
        n.enter(0.42, 0.5, EXPO, dy=40).leave(0.1, 0.3, dy=30)
        k.nodes.insert(0, k.nodes.pop())


@tpl("lt_social", "Handle Pill", "lower_third", "Icon pops, a pill slides out with the handle", "social username instagram youtube follow creator",
     {"handle": "@elenamarin", "note": "New dives every Friday"}, 4.5, ("#FF4D5E", INK, WHITE), ("Outfit", "Outfit"), params={"icon": "user"})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h = k.by(112, 128)
    x, y = s.x0, s.y1 - h / 2
    tx = x + h + 22
    note = k.f["note"]
    hs = k.by(46, 52)
    a = k.text(k.f["handle"], tx, y - 8 if note else y, hs, at="last" if note else "mid", weight=700, w=s.x1 - tx - 50, name="Handle", font="display")
    b = k.text(note, tx, y + 34, k.by(27, 31), weight=400, w=s.x1 - tx - 50, color="ink/0.78", name="Note") if note else None
    full = max(a.x1, b.x1 if b else 0) + 46 - x
    k.nodes.clear()
    k.rect(x, y - h / 2, full, h, "panel", h / 2, pivot="l", name="Pill", shadow="float").key("shape.w", [(0.22, h), (0.85, full)], SWIPE, px=True).key("opacity", [(0.1, 0), (0.24, 1)], "smooth").leave(0.06, 0.4, SWIPE, wipe="right", fade=False)
    k.nodes += [n for n in (a, b) if n]
    a.rise(0.42, 0.8, "right").sink(0.26, 0.3, "right")
    if b:
        b.rise(0.5, 0.8, "right").sink(0.3, 0.3, "right")
    k.shape("ellipse", x + 9, y - h / 2 + 9, h - 18, h - 18, fill="accent", name="Icon disc").enter(0, 0.55, SPRING, scale=0.2).leave(0, 0.3, scale=0.5)
    k.icon(k.p["icon"], x + h / 2, y, h * 0.42, on(k.accent)).enter(0.08, 0.6, SPRING, scale=0.2, rot=-40).leave(0.02, 0.28, scale=0.5)


@tpl("lt_side_tab", "Edge Tab", "lower_third", "A tab slides in from the edge of the frame", "name role side tab flush sport corporate",
     {"name": "Priya Raman", "role": "Trail runner"}, 5, ("#C8F03C", WHITE, "#15181C"), ("League Spartan", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    x = s.x0 * 0.75
    role = k.text(k.f["role"], x, s.y1 - 36, k.by(31, 36), at="last", weight=500, color="ink/0.9", name="Role") if k.f["role"] else None
    name = k.text(k.f["name"], x, role.y0 - 26 if role else s.y1 - 36, k.by(64, 76), at="last", weight=700, track=-0.02, font="display", name="Name")
    w = max(name.x1, role.x1 if role else 0) + 46
    y0 = name.y0 - 38
    ns = k.nodes[:]
    k.nodes.clear()
    k.rect(0, y0, w + 14, s.y1 - y0, "accent", name="Edge").enter(0, 0.6, QUINT, dx=-(w + 14), fade=False).leave(0, 0.42, "out_quart", dx=-(w + 14), fade=False)
    k.rect(0, y0, w, s.y1 - y0, "panel", name="Tab").enter(0.07, 0.75, EXPO, dx=-w, fade=False).leave(0.05, 0.4, "out_quart", dx=-w, fade=False)
    k.nodes += ns
    name.enter(0.24, 0.8, EXPO, dx=-90).leave(0.14, 0.3, dx=-80)
    if role:
        role.enter(0.32, 0.8, EXPO, dx=-90).leave(0.18, 0.3, dx=-80)


@tpl("lt_glass", "Frosted Panel", "lower_third", "A frosted panel opens over the picture", "glass blur modern apple tech name",
     {"name": "Kenji Watanabe", "role": "Industrial designer"}, 5, ("#FFFFFF", WHITE, "#0C0E12"), ("Inter", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    x = s.x0 + 38
    role = k.text(k.f["role"], x, s.y1 - 36, k.by(30, 35), at="last", weight=450, color="ink/0.88", w=s.w - 80, name="Role") if k.f["role"] else None
    name = k.text(k.f["name"], x, role.y0 - 24 if role else s.y1 - 36, k.by(52, 60), at="last", weight=650, track=-0.022, w=s.w - 80, font="display", name="Name")
    ns = k.nodes[:]
    k.nodes.clear()
    b = Box(s.x0, name.y0 - 36, max(name.x1, role.x1 if role else 0) + 40, s.y1)
    k.glass(b, 24, 54, (0, 0.75)).leave(0, 0.4, "smooth")
    k.rect(b.x0, b.y0, b.w, b.h, "panel/0.42", 24, pivot="l", stroke="ink/0.26", sw=1.6, name="Tint").key("shape.w", [(0, 0), (0.75, b.w)], SWIPE, px=True).leave(0, 0.4, "smooth")
    k.nodes += ns
    name.enter(0.34, 0.8, EXPO, dy=26, blur=10).leave(0.12, 0.3)
    if role:
        role.enter(0.42, 0.8, EXPO, dy=22, blur=10).leave(0.16, 0.3)


@tpl("lt_slant", "Slanted Strap", "lower_third", "Fast slanted blocks for players and teams", "sport esports player number team racing",
     {"name": "Marcus Hale", "role": "Midfield", "number": "23"}, 4.5, ("#FFD400", WHITE, "#0D1B2E"), ("Barlow Condensed", "Barlow Condensed"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    lean, h = -12.0, k.by(116, 124)
    y1 = s.y1 - (62 if k.f["role"] else 0)
    x = s.x0 + 16
    if k.f["number"]:
        t = k.label(k.f["number"], x, y1 - h / 2, k.by(104, 112), fill="clear", color=on(k.accent), weight=900, italic=True, px=26, h=h, font="display", name="Number")
        k.nodes.pop()
        k.rect(x, y1 - h, t.w, h, "accent", name="Number block").put("transform.skew_x", lean).enter(0, 0.5, QUINT, wipe="right", fade=False).leave(0, 0.36, SWIPE, wipe="right", fade=False)
        k.nodes.append(t.enter(0.12, 0.6, EXPO, dx=-70).leave(0.12, 0.25, dx=-50))
        x += t.w
    n = k.text(k.f["name"], x + 34, y1 - h / 2, k.by(88, 92), at="mid", weight=900, italic=True, case="upper", w=s.x1 - x - 90, font="display", name="Name")
    k.nodes.pop()
    k.rect(x, y1 - h, n.w + 74, h, "panel", name="Name block").put("transform.skew_x", lean).enter(0.08, 0.6, QUINT, wipe="right", fade=False).leave(0.06, 0.36, SWIPE, wipe="right", fade=False)
    k.nodes.append(n.enter(0.22, 0.7, EXPO, dx=-90).leave(0.16, 0.25, dx=-60))
    if k.f["role"]:
        r = k.label(k.f["role"], s.x0 + 2, s.y1 - 31, k.by(38, 42), fill="clear", color=INK, weight=700, italic=True, case="upper", px=30, h=62, track=0.02, name="Role")
        k.nodes.pop()
        k.rect(r.x0, r.y0, r.w, r.h, "#FFFFFF", name="Role block").put("transform.skew_x", lean).enter(0.2, 0.55, QUINT, wipe="right", fade=False).leave(0.1, 0.32, SWIPE, wipe="right", fade=False)
        k.nodes.append(r.enter(0.32, 0.6, EXPO, dx=-50).leave(0.16, 0.22, dx=-40))


@tpl("lt_marker", "Marker Underline", "lower_third", "A friendly name with a hand-drawn stroke under it", "vlog casual handwritten creator fun",
     {"name": "Sofia Bianchi", "role": "bakes on Sundays"}, 4.5, ("#FFCF33", WHITE, "#101114"), ("Nunito", "Caveat"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.55, 0.42)
    role = k.text(k.f["role"], s.x0 + 6, s.y1, k.by(54, 62), at="last", weight=700, name="Role") if k.f["role"] else None
    y = role.y0 - 52 if role else s.y1 - 34
    name = k.text(k.f["name"], s.x0, y, k.by(76, 88), at="last", weight=900, track=-0.015, font="display", name="Name")
    u = k.shape("underline", s.x0 - 6, y + 12, name.w + 26, 26, fill="accent", stroke="accent", sw=10, name="Underline")
    u.key("shape.trim", [(0.3, [0, 0]), (0.95, [0, 1])], "in_out_cubic").leave(0, 0.35, SWIPE, wipe="left", fade=False)
    k.nodes.insert(1, k.nodes.pop())
    name.enter(0, 0.8, EXPO, dy=46).leave(0.08, 0.32, dy=20)
    if role:
        role.enter(0.55, 0.6, "smooth", dx=-24).leave(0.14, 0.3)


@tpl("lt_brackets", "Viewfinder", "lower_third", "Corner marks close in around the name while the role is typed", "tech documentary investigation data mono",
     {"name": "Unit 07, Lena Voss", "role": "Field recording, 64 N"}, 5, ("#4CE0B3", WHITE, "#101114"), ("Space Grotesk", "JetBrains Mono"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.62, 0.42)
    x = s.x0 + 34
    role = k.text(k.f["role"], x, s.y1 - 32, k.by(29, 33), at="last", weight=500, color="ink/0.92", w=s.w - 70, name="Role") if k.f["role"] else None
    name = k.text(k.f["name"], x, role.y0 - 26 if role else s.y1 - 32, k.by(56, 62), at="last", weight=600, track=-0.02, w=s.w - 70, font="display", name="Name")
    w, y0 = max(name.x1, role.x1 if role else 0) + 34 - s.x0, name.y0 - 32
    h, a = s.y1 - y0, 26
    d = f"M0 {a} L0 0 L{a} 0 M{w - a} 0 L{w} 0 L{w} {a} M{w} {h - a} L{w} {h} L{w - a} {h} M{a} {h} L0 {h} L0 {h - a}"
    k.path(d, s.x0, y0, w, h, stroke="accent", sw=3.5, cap="butt", join="miter", name="Corners").enter(0, 0.7, EXPO, sx=1.14, sy=1.5).leave(0, 0.35, sx=1.1, sy=1.4)
    name.enter(0.2, 0.55, "out_cubic", unit="char", st=0.018, fade=True, order="forward").leave(0.1, 0.25)
    if role:
        n = max(1, len(k.f["role"]))
        role.put("text.typewriter", {"cps": round(n / (0.9 * k.tf), 2), "start": round(0.55 * k.tf, 3), "cursor": True}).leave(0.14, 0.2)
        k.settle = max(k.settle, 1.45)


@tpl("lt_gradient", "Gradient Pill", "lower_third", "One rounded pill, name bold and role light", "name social creator modern pill",
     {"name": "Noah Fischer", "role": "Sound engineer"}, 4.5, ("#FF5A36", WHITE, "#101114", "#FFB000"), ("Poppins", "Poppins"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    ns, rs = k.by(48, 56), k.by(34, 38)
    ink = INK if contrast(INK, k.accent2) + contrast(INK, k.accent) > contrast(WHITE, k.accent) + contrast(WHITE, k.accent2) + 1.5 else WHITE
    h = k.by(104, 116)
    two = bool(k.f["role"]) and (k.portrait or k.width(k.f["name"], ns, weight=700) + k.width(k.f["role"], rs, weight=500) > s.w - 130)
    if two:
        h = 158
    x, y = s.x0 + (52 if two else 46), s.y1 - h / 2
    name = k.text(k.f["name"], x, y - 12 if two else y, ns, at="last" if two else "mid", weight=700, color=ink, track=-0.015, w=s.w - 110, font="display", name="Name")
    role = None
    if k.f["role"]:
        role = k.text(k.f["role"], x if two else name.x1 + 26, y + 42 if two else name.last, rs, at="base", weight=500, color=ink, w=s.w - 110, name="Role")
    w = max(name.x1, role.x1 if role else 0) + x - 2 * s.x0
    ns_ = k.nodes[:]
    k.nodes.clear()
    k.rect(s.x0, y - h / 2, w, h, "accent", h / 2, pivot="l", gradient={"colors": [k.accent, k.accent2], "angle": 8}, name="Pill").key("shape.w", [(0, h * 0.3), (0.8, w)], EXPO, px=True).enter(0, 0.25, "smooth").leave(0, 0.36, dx=-60)
    k.nodes += ns_
    name.enter(0.22, 0.8, EXPO, dx=-70).leave(0.06, 0.3, dx=-60)
    if role:
        role.enter(0.32, 0.8, EXPO, dx=-70).leave(0.1, 0.28, dx=-60)


@tpl("lt_caps", "Poster Caps", "lower_third", "Tall condensed capitals with the role on an accent block", "bold documentary magazine strong name",
     {"name": "Amara Diallo", "role": "Climbs without oxygen"}, 5, ("#FF3D2E", WHITE, "#101114"), ("Anton", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.5)
    role = k.label(k.f["role"], s.x0, s.y1 - 29, k.by(33, 37), fill="accent", weight=700, px=20, h=58, name="Role") if k.f["role"] else None
    name = k.text(k.f["name"], s.x0, role.y0 - 26 if role else s.y1, k.by(142, 158), at="last", weight=400, case="upper", font="display", name="Name")
    name.enter(0, 0.65, QUINT, dy=96, unit="char", st=0.028).leave(0.08, 0.3, dy=60)
    if role:
        role.enter(0.4, 0.65, EXPO, dx=-60).leave(0, 0.3, dx=-40)


@tpl("lt_location", "Place Pin", "lower_third", "A pin drops, the place name slides out beside it", "location map travel city address",
     {"place": "Sighisoara", "region": "Transylvania, Romania"}, 5, ("#FF4B3E", WHITE, "#101114"), ("Manrope", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.4)
    ps = k.by(104, 116)
    x = s.x0 + ps * 0.82 + 26
    reg = k.text(k.f["region"], x, s.y1 - 6, k.by(32, 37), at="last", weight=500, color="ink/0.92", name="Region") if k.f["region"] else None
    name = k.text(k.f["place"], x, reg.y0 - 26 if reg else s.y1 - 18, k.by(66, 76), at="last", weight=800, track=-0.02, font="display", name="Place")
    cx, tip = s.x0 + ps * 0.4, s.y1 - 4
    ring = k.shape("ellipse", cx - 46, tip - 16, 92, 32, fill="clear", stroke="accent", sw=4, name="Ripple")
    ring.free = True
    ring.enter(0.3, 0.8, "out_cubic", scale=0.1, opacity=[[0, 0], [0.12, 1], [1, 0]]).put("opacity", {"expr": "1 if t < 1.15 else 0"})
    k.icon("pin", cx, tip - ps / 2 + ps * 0.066, ps, "accent", name="Pin").enter(0, 0.7, "spring(240,20)", dy=-130, fade=True).leave(0, 0.3, dy=-40)
    name.rise(0.32, 0.85, "right").sink(0.12, 0.38, "right")
    if reg:
        reg.rise(0.42, 0.85, "right").sink(0.16, 0.36, "right")


# ================================================================================================ big titles


@tpl("kinetic_stack", "Kinetic Stack", "big_title", "Every line set to the same width, sliding in from alternate sides", "bold typography poster block hype trailer",
     {"lines": ["Run before", "the city", "wakes"]}, 3.5, ("#FFE100", WHITE, "#101114"), ("Anton", "Anton"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    ls = k.items("lines", 5)
    if len(ls) == 1:
        ls = even(ls[0], k.by(3, 4, 3))
    k.dim(0.42)
    ls = [x.upper() for x in ls]
    ws = [k.width(x, 200, font="display", weight=400) for x in ls]
    room, gap = s.h * k.by(0.94, 0.72, 0.86), 24.0
    bw = k.by(s.w * 0.6, s.w, s.w * 0.92)
    cap = k.text("H", 100, 100, 200, font="display", weight=400)
    ratio = cap.cap / 200
    k.nodes.pop()
    sizes = [min(bw / w * 200, 470 / ratio) for w in ws]
    tall = sum(z * ratio for z in sizes) + gap * (len(ls) - 1)
    if tall > room:
        f = (room - gap * (len(ls) - 1)) / (tall - gap * (len(ls) - 1))
        sizes, bw = [z * f for z in sizes], bw * f
    y = s.cy - (sum(z * ratio for z in sizes) + gap * (len(ls) - 1)) / 2
    hero = max(range(len(ls)), key=lambda i: sizes[i])
    for i, (line, z) in enumerate(zip(ls, sizes, strict=True)):
        n = k.text(line, s.cx - bw / 2, y, z, at="cap", font="display", weight=400, w=bw + 40, color="accent" if i == hero else "ink", name=f"Line {i + 1}")
        way = "right" if i % 2 else "left"
        n.rise(0.05 + 0.09 * i, 0.95, way).sink(0.05 * i, 0.45, way)
        y += n.cap + gap


@tpl("split_reveal", "Split Reveal", "big_title", "A line opens from the middle, words part above and below it", "elegant intro reveal line two lines",
     {"top": "The long way", "bottom": "home"}, 4, ("#FF7A1A", WHITE, "#101114"), ("Sora", "Sora"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.45)
    z = k.by(138, 118, 118)
    a = k.text(k.f["top"], s.cx, s.cy - 40, z, align="center", at="last", weight=700, track=-0.035, font="display", name="Top")
    b = k.text(k.f["bottom"], s.cx, s.cy + 40, z, align="center", at="cap", weight=300, track=-0.03, font="display", name="Bottom") if k.f["bottom"] else None
    w = max(a.w, b.w if b else 0)
    k.line(s.cx - w / 2, s.cy, s.cx + w / 2, 6, pivot="c").enter(0, 0.8, SWIPE, sx=0, fade=False).leave(0, 0.45, SWIPE, sx=0, fade=False)
    a.rise(0.35, 1.0).sink(0.18, 0.45)
    if b:
        b.rise(0.35, 1.0, "down").sink(0.18, 0.45, "down")


@tpl("cinematic", "Cinematic Wide", "big_title", "Wide capitals come into focus and keep drifting apart", "film trailer elegant tracking blur epic",
     {"text": "Northern light", "sub": "A film in four winters"}, 5, ("#E9D9B8", WHITE, "#101114"), ("Montserrat", "Montserrat"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.45)
    n = k.text(k.f["text"], s.cx, s.cy, k.by(92, 80, 76), align="center", at="mid", weight=500, case="upper", track=0.34, lines=k.by(1, 3, 2), lh=1.5, font="display", w=k.by(s.w * 0.92, s.w, s.w), name="Title")
    n.put("text.letter_spacing", {"expr": "0.26 + 0.08*p"})
    n.enter(0, 1.1, "out_cubic", unit="char", blur=22, st=0.045, order="center").leave(0.05, 0.6, "smooth", blur=14)
    if k.f["sub"]:
        k.text(k.f["sub"], s.cx, n.last + 64, k.by(38, 40), align="center", at="cap", weight=500, track=0.06, color="accent", font="body", name="Subtitle").enter(0.75, 0.85, "smooth", blur=8).leave(0, 0.5, "smooth")


@tpl("outline_fill", "Outline to Fill", "big_title", "Letters are drawn as outlines, then colour runs through them", "stroke fill sport energetic",
     {"text": "Open water"}, 3.5, ("#29E0C2", WHITE, "#101114"), ("Archivo Black", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.42)
    kw: D = {"align": "center", "at": "mid", "weight": 400, "case": "upper", "track": -0.01, "lines": k.by(2, 3, 3), "lh": 0.98, "font": "display", "w": s.w}
    z = k.by(196, 164, 164)
    line = k.text(k.f["text"], s.cx, s.cy, z, color="ink/0", strokes=[{"color": k.ink, "width": 4 * k.u, "position": "center"}], name="Outline", **kw)
    line.enter(0, 0.6, "out_cubic", unit="char", st=0.035, dy=30).leave(0, 0.4)
    k.text(k.f["text"], s.cx, s.cy, z, color="accent", name="Fill", **kw).enter(0.55, 0.85, SWIPE, wipe="right", fade=False).leave(0.12, 0.45, SWIPE, wipe="left", fade=False)


@tpl("extrude_3d", "Solid 3D", "big_title", "Chunky letters with real-looking depth swing up into place", "3d extrude depth fun youtube intro",
     {"text": "Big build"}, 3.5, ("#FF4B2E", "#FFF6E6", "#101114"), ("Archivo Black", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    n = k.text(k.f["text"], s.cx, s.cy, k.by(230, 176, 176), align="center", at="mid", weight=400, case="upper", track=0.005, lines=k.by(2, 3, 3), lh=1.08, font="display", w=s.w * 0.94, color="ink", name="Title",
               extrude={"depth": 30 * k.u, "angle": 62, "color": k.accent}, shadows=[{"color": "#00000070", "blur": 46 * k.u, "dx": 16 * k.u, "dy": 44 * k.u}])  # fmt: skip
    n.put("transform.perspective", 1500 * k.u).put("transform.rotate_y", {"expr": "5*sin(t*0.9 - 0.6)"})
    n.enter(0, 0.95, "spring(190,19)", rx=-78, dy=190, scale=0.72).leave(0, 0.4, "out_quart", rx=60, dy=-120, scale=0.8)


@tpl("glitch", "Glitch", "big_title", "Colour copies tear apart, settle, and slip once more", "digital cyber hacker rgb error tech",
     {"text": "Signal lost"}, 3.5, ("#00E1FF", WHITE, "#0A0B0D", "#FF1F4B"), ("Archivo Black", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.5)
    kw: D = {"align": "center", "at": "mid", "weight": 400, "case": "upper", "track": -0.015, "lines": k.by(1, 3, 2), "lh": 1.0, "font": "display", "w": s.w}
    z = k.by(190, 158, 158)
    on_ = f"(t < {0.62 * k.tf:.3f} or 0 < t - {k.dur * 0.62:.3f} < 0.17 or t > dur - {0.3 * k.xf:.3f})"
    for name, col, sg, sd in (("Red copy", "accent2", -1, 3), ("Blue copy", "accent", 1, 8)):
        n = k.text(k.f["text"], s.cx, s.cy, z, color=col, name=name, **kw)
        n.put("blend", "screen").put("opacity", {"expr": f"0.95 if {on_} else 0"})
        x = n.d["transform"]["x"]
        n.put("transform.x", {"expr": f"value + {sg * 9 * k.u:.2f} + {26 * k.u:.2f}*noise(floor(t*20)*3.7,{sd})", "value": x})
        n.enter(0, 0.05).leave(0, 0.05)
    n = k.text(k.f["text"], s.cx, s.cy, z, name="Title", **kw)
    n.enter(0, 0.6, "linear", fade=False, opacity=[[0, 0, "hold"], [0.12, 1, "hold"], [0.24, 0, "hold"], [0.34, 1, "hold"], [0.52, 0.2, "hold"], [0.62, 1]], dx=0, skew=[[0, 0, "hold"], [0.34, 9, "hold"], [0.5, -4, "hold"], [0.7, 0]])
    n.leave(0, 0.3, "linear", fade=False, opacity=[[0, 0, "hold"], [0.2, 1, "hold"], [0.45, 0, "hold"], [0.6, 1]])
    m = k.text(k.f["text"], s.cx, s.cy, z, name="Torn slice", **kw)
    m.put("crop", {"top": 0.42, "bottom": 0.4}).put("opacity", {"expr": f"1 if {on_} and noise(floor(t*16)*5.3,4) > -0.2 else 0"})
    m.put("transform.x", {"expr": f"value + {70 * k.u:.2f}*noise(floor(t*16)*2.9,6)", "value": m.d["transform"]["x"]}).enter(0, 0.05).leave(0, 0.05)


@tpl("neon_sign", "Neon Sign", "big_title", "Tubes flicker on, frame first, then the words", "night club bar glow retro light",
     {"text": "Open late", "sub": "Kitchen until two"}, 4.5, ("#FF3D8B", "#FFF4F8", "#101114", "#3DE1FF"), ("Pacifico", "Righteous"), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.62)
    u = k.u
    n = k.text(k.f["text"], s.cx, s.cy - (24 if k.f["sub"] else 0), k.by(180, 150, 150), align="center", at="mid", weight=400, lines=k.by(1, 2, 2), lh=1.35, font="display", w=s.w - 200, name="Sign",
               glow={"color": k.accent, "blur": 74 * u, "dy": 0}, strokes=[{"color": k.accent, "width": 3 * u}])  # fmt: skip
    m = k.text(k.f["sub"], s.cx, n.last + 96, k.by(48, 48), align="center", at="cap", weight=400, track=0.05, font="body", color=shade(k.accent2, 0.75), w=s.w - 180, name="Small sign", glow={"color": k.accent2, "blur": 44 * u, "dy": 0}) if k.f["sub"] else None  # fmt: skip
    x0, x1 = min(n.x0, m.x0 if m else 1e9) - 92, max(n.x1, m.x1 if m else 0) + 92
    y0, y1 = n.y0 - 104, (m.y1 if m else n.y1 + 24) + 72
    halo = k.rect(x0, y0, x1 - x0, y1 - y0, "clear", 56, stroke="accent2", sw=20, name="Tube glow").fx("gaussian_blur", ("radius",), radius=34).put("blend", "screen")
    tube = k.rect(x0, y0, x1 - x0, y1 - y0, "clear", 56, stroke=shade(k.accent2, 0.7), sw=6, name="Tube")
    for q in (halo, tube):
        q.key("shape.trim", [(0, [0, 0]), (0.8, [0, 1])], "in_out_cubic").leave(0, 0.35)
    k.nodes.sort(key=lambda q: 0 if q.fixed else 1 if q in (halo, tube) else 2)
    fl = [[0, 0, "hold"], [0.18, 0.9, "hold"], [0.24, 0.15, "hold"], [0.4, 1, "hold"], [0.46, 0.3, "hold"], [0.62, 1, "hold"], [0.68, 0.6, "hold"], [0.74, 1]]
    n.enter(0.55, 0.7, "linear", fade=False, opacity=fl).leave(0.1, 0.3, "linear", fade=False, opacity=[[0, 0, "hold"], [0.3, 0.7, "hold"], [0.45, 0.1, "hold"], [0.65, 1]])
    if m:
        m.enter(1.0, 0.6, "linear", fade=False, opacity=fl).leave(0.05, 0.3)


@tpl("stamp", "Rubber Stamp", "big_title", "A label slams down at an angle", "approved sold verdict impact classified",
     {"text": "Approved", "sub": ""}, 3, ("#C8102E", "#C8102E", "#F6F1E7"), ("Anton", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    n = k.text(k.f["text"], s.cx, s.cy, k.by(220, 200, 190), align="center", at="mid", weight=400, case="upper", track=0.035, font="display", color="accent", w=s.w - 190, name="Word")
    m = k.text(k.f["sub"], s.cx, n.last + 40, 38, align="center", at="cap", weight=700, color="accent", w=n.w, name="Small line") if k.f["sub"] else None
    x0, x1, y0, y1 = n.x0 - 64, n.x1 + 64, n.y0 - 54, (m.y1 if m else n.y1) + 54
    ns = k.nodes[:]
    k.nodes.clear()
    k.rect(x0, y0, x1 - x0, y1 - y0, "panel/0.96", 20, name="Label", shadow="float")
    k.rect(x0 + 17, y0 + 17, x1 - x0 - 34, y1 - y0 - 34, "clear", 9, stroke="accent", sw=8, name="Border")
    k.nodes += ns
    cx, cy = s.cx, (y0 + y1) / 2
    for q in k.nodes:
        q.about(cx, cy).turn(-7)
        q.enter(0.05, 0.46, "linear", scale=[[0, 2.5, "in_quart"], [0.6, 0.955, "out_quad"], [1, 1]], rot=[[0, -9, "in_quart"], [0.6, 0]], fade=False, opacity=[[0, 0, "smooth"], [0.35, 1]]).leave(0, 0.3, "out_quart", scale=0.86)


@tpl("gradient_title", "Warm Gradient", "big_title", "Words rise out of a blur in one sweep of colour", "modern gradient colour launch product",
     {"text": "Made for slow mornings"}, 4, ("#FF4D2E", WHITE, "#101114", "#FFC53D"), ("Sora", "Sora"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.5)
    n = k.text(k.f["text"], s.cx, s.cy, k.by(150, 126, 122), align="center", at="mid", weight=800, track=-0.045, lines=k.by(2, 4, 3), lh=1.04, font="display", w=k.by(s.w * 0.82, s.w, s.w), name="Title",
               gradient={"colors": [k.accent2, k.accent], "angle": 20, "per": "block"})  # fmt: skip
    n.put("text.gradient.angle", {"expr": "14 + 26*p"})
    n.enter(0, 0.95, QUINT, unit="word", blur=26, dy=54, st=0.09).leave(0, 0.45, dy=-26, blur=12)


@tpl("editorial", "Editorial Serif", "big_title", "Large serif lines rise beside a short note", "magazine elegant fashion story serif",
     {"text": "What the river keeps", "emphasis": "river", "note": "Photographs from the delta, 1998 to 2024"}, 5, ("#F2B705", WHITE, "#101114"), ("Instrument Serif", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("left" if k.wide else "bottom", 0.74, k.by(0.72, 0.62, 0.8))
    sp = [{"match": k.f["emphasis"], "italic": True, "color": k.accent}] if k.f["emphasis"] else []
    ls = k.rows(k.f["text"], s.x0, 0, k.by(186, 168, 160), w=k.by(s.w * 0.58, s.w, s.w * 0.94), lines=4, lh=0.94, at="base", weight=400, track=-0.02, font="display", spans=sp, name="Line")
    top, bot = ls[0].y0, ls[-1].last
    note_h = 118 if k.f["note"] else 0
    y = (s.cy - (bot - top + note_h) / 2) if k.wide else s.y1 - (bot - top) - note_h
    for n in ls:
        n.d["transform"]["y"] = round(n.d["transform"]["y"] + (y - top) * k.u, 2)
        n.y0, n.y1, n.base, n.last = (q + y - top for q in (n.y0, n.y1, n.base, n.last))
    for i, n in enumerate(ls):
        n.rise(0.1 + 0.1 * i, 1.05).sink(0.05 * (len(ls) - 1 - i), 0.45)
    if k.f["note"]:
        yy = ls[-1].last + 62
        r = k.line(s.x0, yy + 12, s.x0 + 64, 3).enter(0.55, 0.7, SWIPE, sx=0, fade=False).leave(0, 0.35, SWIPE, sx=0, fade=False)
        k.text(k.f["note"], r.x1 + 26, yy + 12, k.by(38, 40), at="mid", weight=500, lines=2, lh=1.25, w=k.by(s.w * 0.5, s.w - 100), name="Note").enter(0.65, 0.8, EXPO, dx=-30).leave(0, 0.35)


@tpl("swiss_grid", "Swiss Poster", "big_title", "Full-frame colour, tight grotesque, rules and small columns", "poster grid international design minimal full screen",
     {"text": "Form follows weather", "left": "Exhibition", "middle": "12 April to 9 June", "right": "Hall C"}, 4.5, ("#E8351E", INK, "#101114"), ("Inter", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.sheet("accent").enter(0, 0.75, SWIPE, wipe="up", fade=False).leave(0, 0.55, SWIPE, wipe="down", fade=False)
    ink = k.ink if contrast(k.ink, k.accent) >= 3 else on(k.accent)
    y0 = s.y0
    k.line(s.x0, y0, s.x1, 5, ink, name="Top rule").enter(0.4, 0.8, SWIPE, sx=0, fade=False).leave(0.42, 0.35, SWIPE, sx=0, fade=False)
    ls = k.rows(k.f["text"], s.x0, y0 + 52, k.by(226, 178, 176), w=s.w, lines=k.by(3, 5, 4), lh=0.9, at="cap", weight=800, track=-0.055, color=ink, font="display", name="Line")
    for i, n in enumerate(ls):
        n.rise(0.45 + 0.08 * i, 0.95).sink(0.42 + 0.04 * i, 0.35)
    cols = [(q, k.f[q]) for q in ("left", "middle", "right") if k.f[q]]
    if cols:
        z = k.by(34, 36)
        ruler = s.y1 - k.by(66, 66 if len(cols) < 2 else 62 * len(cols) + 8, 66)
        k.line(s.x0, ruler, s.x1, 5, ink, name="Bottom rule").enter(0.5, 0.8, SWIPE, sx=0, fade=False).leave(0.46, 0.35, SWIPE, sx=0, fade=False)
        at = k.by([0, 0.5, 0.82], [0, 0, 0], [0, 0.36, 0.8]) if len(cols) == 3 else [0, 0.5]
        for i, (q, v) in enumerate(cols):
            x, y = (s.x0, ruler + 34 + 58 * i) if k.tall else (s.x0 + s.w * at[i], ruler + 34)
            k.text(v, x, y, z, at="cap", weight=600, lines=1 if k.tall else 2, lh=1.12, color=ink, w=s.w * (0.9 if k.tall else 0.33 if i < 2 else 0.18), name=q.title()).rise(0.7 + 0.06 * i, 0.7).sink(0.5, 0.3)


@tpl("masked_lines", "Masked Lines", "big_title", "Heavy lines rise one after the other out of invisible slots", "clean reveal modern statement headline",
     {"text": "We rebuilt the bakery from the oven up", "sub": "Season two"}, 4, ("#FFC400", WHITE, "#101114"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.78, k.by(0.85, 0.6, 0.8))
    kw: D = {"w": k.by(s.w * 0.72, s.w, s.w), "lines": k.by(3, 5, 4), "lh": 1.0, "weight": 850, "track": -0.035, "font": "display", "name": "Line"}
    z = k.by(136, 122, 118)
    ls = k.rows(k.f["text"], s.x0, s.y1, z, at="last", **kw)
    for i, n in enumerate(ls):
        n.rise(0.05 + 0.1 * i, 1.0).sink(0.05 * (len(ls) - 1 - i), 0.42)
    if k.f["sub"]:
        k.text(k.f["sub"], s.x0 + 2, ls[0].y0 - 42, k.by(40, 42), weight=600, color="accent", name="Small line").rise(0.5, 0.8).sink(0, 0.35)


@tpl("word_focus", "Words in Focus", "big_title", "Words sharpen one by one, calm and exact", "apple keynote product premium blur word by word",
     {"text": "Quiet enough to hear the rain"}, 4, ("#FFFFFF", WHITE, "#101114"), ("Inter", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.5)
    n = k.text(k.f["text"], s.cx, s.cy, k.by(128, 116, 110), align="center", at="mid", weight=650, track=-0.042, lines=k.by(3, 5, 4), lh=1.08, font="display", w=k.by(s.w * 0.74, s.w, s.w), name="Title")
    n.enter(0, 0.9, "out_cubic", unit="word", blur=30, dy=16, st=0.13).leave(0, 0.5, "smooth", blur=16)
    n.put("transform.scale", {"expr": "1 + 0.018*p", "value": 1})


@tpl("highlight_blocks", "Headline Blocks", "big_title", "Each line sits on its own block that wipes open", "tabloid news social bold blocks",
     {"text": "Three ferries, one harbour, no captain"}, 4, ("#FFE100", INK, WHITE), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z, pad = k.by(98, 90, 88), 26.0
    whole = k.text(k.f["text"], s.x0 + pad, 500, z, w=k.by(s.w * 0.62, s.w - 60, s.w * 0.9), lines=5, lh=1.0, weight=850, track=-0.03, font="display")
    k.drop(whole)
    assert whole.lay is not None
    n = len(whole.lay.lines)
    h = whole.cap + 2 * 26
    y = s.cy - (h * n + 8 * (n - 1)) / 2
    text = k.f["text"]
    for i in range(n):
        cs = [c for c in whole.lay.clusters if c.line == i]
        t = text[min(c.ci for c in cs) : max(c.ci + len(c.text) for c in cs)]
        fill = "accent" if i == n - 1 else "panel"
        m = k.text(t, s.x0 + pad, y + h / 2, whole.size, at="mid", weight=850, track=-0.03, font="display", color="ink" if fill == "panel" else on(k.accent), w=s.w, name=f"Line {i + 1}")
        k.nodes.pop()
        k.rect(s.x0, y, m.w + 2 * pad, h, fill, name=f"Block {i + 1}").enter(0.09 * i, 0.6, SWIPE, wipe="right", fade=False).leave(0.05 * i, 0.4, SWIPE, wipe="right", fade=False)
        k.nodes.append(m.rise(0.36 + 0.09 * i, 0.75).sink(0.32 + 0.05 * i, 0.3))
        y += h + 8


@tpl("emblem", "Round Emblem", "big_title", "A badge draws itself: arched lines around a script name", "logo badge retro craft vintage circle",
     {"text": "Salt and Pine", "top": "Coastal kitchen", "bottom": "Since 1987"}, 4.5, ("#F4C95D", "#FFF8EA", "#17302B"), ("Lobster", "Montserrat"), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    R = k.by(330, 370, 350)
    cx, cy, u = s.cx, s.cy, k.u
    k.shape("ellipse", cx - R - 62, cy - R - 62, 2 * R + 124, 2 * R + 124, fill="panel", name="Disc", shadow="float").enter(0, 0.7, SPRING, scale=0.5).leave(0, 0.35, scale=0.8)
    k.shape("ellipse", cx - R - 36, cy - R - 36, 2 * R + 72, 2 * R + 72, fill="clear", stroke="accent", sw=4, name="Outer ring").key("shape.trim", [(0.2, [0, 0]), (1.0, [0, 1])], "in_out_cubic").leave(0.05, 0.3, scale=0.8)
    for f, up in (("top", 1), ("bottom", -1)):
        if not k.f[f]:
            continue
        rr = R - 34 if up > 0 else R
        flat = k.text(k.f[f], cx, cy, 46, align="center", weight=700, case="upper", track=0.16, w=3000)
        k.nodes.pop()
        z = 46 * min(1.0, rr * 2.3 / flat.w)
        deg = math.degrees(flat.w * z / 46 / rr)
        n = k.text(k.f[f], cx, cy, z, align="center", weight=700, case="upper", track=0.16, w=3000, color="accent", name=f"{f.title()} arc", fit=False, max_width=100000, curve=up * deg)
        assert n.lay is not None
        n.free = True
        hh = n.lay.h / u
        top = cy - rr - z if up > 0 else cy + rr + 0.35 * z - hh
        n.d["transform"]["y"] = round((top + hh / 2) * u, 2)
        n.enter(0.45, 0.5, "out_cubic", unit="char", st=0.03, order="center").leave(0.1, 0.25)
    n = k.text(k.f["text"], cx, cy, 150, align="center", at="mid", weight=400, font="display", lines=2 if len(k.f["text"]) > 10 else 1, lh=0.98, w=2 * R - 120, h=R * 1.05, name="Name")
    n.enter(0.3, 0.85, SPRING, scale=0.7, blur=8).leave(0.12, 0.3, scale=0.9)


@tpl("echo_stack", "Echo Stack", "big_title", "Outlined echoes spring out above and below the word", "repeat kinetic fashion music loop",
     {"text": "Louder"}, 3.5, ("#FF4B1F", WHITE, "#101114"), ("Anton", "Anton"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.45)
    kw: D = {"align": "center", "at": "mid", "weight": 400, "case": "upper", "font": "display", "w": k.by(s.w * 0.8, s.w, s.w)}
    n = k.text(k.f["text"], s.cx, s.cy, k.by(250, 300, 260), color="accent", name="Word", **kw)
    pitch = n.cap + 22
    m = max(1, min(k.by(2, 3, 2), int((s.h / 2 + 40) / pitch - 0.4)))
    k.nodes.pop()
    for i in range(m, 0, -1):
        for sg in (-1, 1):
            a = 0.85 - 0.25 * (i - 1)
            e = k.text(k.f["text"], s.cx, s.cy + sg * i * pitch, n.size, color="ink/0", strokes=[{"color": fade(k.ink, a), "width": 4 * k.u, "position": "center"}], name=f"Echo {'up' if sg < 0 else 'down'} {i}", **kw)
            e.enter(0.24 + 0.05 * i, 0.85, "spring(190,23)", dy=-sg * i * pitch, fade=False, opacity=[[0, 0], [0.12, 1]]).leave(0.0, 0.42, "out_quart", dy=-sg * i * pitch, fade=False, opacity=[[0, 0], [0.1, 1]])
    k.nodes.append(n.enter(0, 0.6, QUINT, scale=1.35, blur=10).leave(0, 0.2, scale=0.96))


@tpl("impact_words", "Impact Words", "big_title", "Words hit one after the other", "slam trailer punchy sport hype",
     {"text": "No plan. No map. Just go."}, 3, ("#FFD60A", WHITE, "#101114"), ("Anton", "Anton"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.45)
    t = k.f["text"]
    parts = [q for q in re.findall(r"[^.!?]+[.!?]*", t) if q.strip()]
    if 1 < len(parts) <= 5 and "\n" not in t:  # one sentence per line reads as one hit each
        t = "\n".join(q.strip() for q in parts)
    last = max(t.rfind("\n"), t.rfind(" ") if "\n" not in t else -1) + 1
    n = k.text(t, s.cx, s.cy, k.by(270, 250, 230), align="center", at="mid", weight=400, case="upper", lines=5, lh=1.14, font="display", w=k.by(s.w * 0.86, s.w, s.w), h=s.h * k.by(0.96, 0.8, 0.9), name="Title",
               spans=[{"start": last, "end": len(t), "color": k.accent}] if last else [])  # fmt: skip
    n.enter(0, 0.3, "in_cubic", unit="word", scale=1.9, st=0.12, fade=False, opacity=[[0, 0], [0.45, 0], [0.75, 1]]).leave(0, 0.28, "out_quart", dy=30)


@tpl("type_on", "Typed Line", "big_title", "A sentence typed with a cursor", "typewriter code terminal story mono",
     {"text": "Day 41. The radio works again.", "sub": ""}, 5, ("#54E08A", "#F4F6F5", "#0B0F0D"), ("JetBrains Mono", "JetBrains Mono"), params={"typing": None}, about={"typing": "seconds the typing takes; found by itself when somebody says the line"})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z, pad = k.by(74, 66, 64), 46.0
    n = k.text(k.f["text"], s.x0 + pad, 500, z, weight=600, track=-0.02, lines=k.by(3, 6, 5), lh=1.32, font="display", w=s.w - 2 * pad, name="Typed text")
    k.nodes.pop()
    h, w = n.y1 - n.y0 + 2 * 62, n.w + 2 * pad + 26
    b = k.rect(s.cx - w / 2, s.cy - h / 2, w, h, "panel/0.88", 10, name="Screen").enter(0, 0.4, "out_cubic", sy=0.7).leave(0, 0.3)
    n = k.text(k.f["text"], b.x0 + pad, s.cy, z, at="mid", weight=600, track=-0.02, lines=k.by(3, 6, 5), lh=1.32, font="display", w=s.w - 2 * pad, name="Typed text")
    n.put("text.typewriter", {"cps": round(len(k.f["text"]) / max(0.2, float(k.p["typing"] or 1.6 * k.tf)), 2), "start": round(0.25 * k.tf, 3), "cursor": True}).leave(0.1, 0.25)
    k.settle = max(k.settle, 1.85)


@tpl("split_flap", "Split-flap Board", "big_title", "Departure-board tiles flip over letter by letter", "airport travel station retro board",
     {"rows": ["Lisbon", "Gate 14"]}, 4, ("#FFC93C", "#F7F4EC", "#1B1D21"), ("JetBrains Mono", "JetBrains Mono"), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    rows = k.items("rows", 4)
    if len(rows) == 1:
        rows = even(rows[0], 3) if len(rows[0]) > 12 else rows
    rows = [r.upper() for r in rows]
    most = max(len(r) for r in rows)
    z = min(k.by(150, 132, 130), s.w * 0.97 / (most * 0.84))
    pitch = z * 1.42
    y = s.cy - pitch * (len(rows) - 1) / 2
    for i, r in enumerate(rows):
        spaced = " ".join("\u00b7" if c == " " else c for c in r)
        n = k.text(spaced, s.cx, y + i * pitch, z, align="center", at="mid", weight=700, w=99999, word_spacing=-0.36, color="accent" if i else "ink", font="display", name=f"Row {i + 1}")
        assert n.lay is not None
        ln = n.lay.lines[0]
        want = z * 1.24
        have = (ln.y1 - ln.y0) / k.u
        n.d["text"]["box"] = {"color": k.panel, "mode": "word", "pad_x": 0.082 * z * k.u, "pad_y": (want - have) / 2 * k.u, "radius": 0.07 * z * k.u, "dy": ((y + i * pitch) - ((ln.y0 + ln.y1) / 2 / k.u + n.oy)) * k.u}
        if " " in r:
            n.d["text"]["spans"] = [{"match": "\u00b7", "color": CLEAR}]
        n.y0, n.y1, n.x0, n.x1 = y + i * pitch - want / 2, y + i * pitch + want / 2, n.x0 - 12, n.x1 + 12
        n.enter(0.12 * i, 0.55, "out_cubic", unit="word", st=0.055, fade=False, rx=[[0, 90, "out_quad"], [0.7, -16, "in_out_sine"], [1, 0]], opacity=[[0, 0, "hold"], [0.02, 1]]).leave(0.04 * i, 0.3, "linear", fade=False, rx=[[0, 90, "out_quad"], [1, 0]], opacity=1)
        k.line(n.x0, y + i * pitch, n.x1, max(2.0, z * 0.02), "#000000/0.7", name=f"Hinge {i + 1}").enter(0.12 * i + 0.1, 0.6, wipe="right", fade=False).leave(0.04 * i, 0.2)


# ================================================================================================ openers and chapters


@tpl("chapter_number", "Chapter Number", "opener", "A huge outlined numeral with the chapter title beside it", "chapter section documentary course",
     {"title": "Learning to land", "number": "3", "label": "Chapter"}, 4, ("#FFB000", WHITE, "#101114"), ("Anton", "Archivo"), keep=("number", "label"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.55)
    big = k.text(k.f["number"], s.x0, s.cy, k.by(660, 560, 460), at="mid", weight=400, font="display", color="ink/0", w=s.w * 0.6, strokes=[{"color": k.accent, "width": 6 * k.u, "position": "center"}], name="Numeral")
    if k.wide:
        gap, x = 70, big.x1 + 76
        title = k.rows(k.f["title"], x, s.cy + 6, 118, w=s.x1 - x, lines=3, lh=1.0, at="mid", weight=800, track=-0.03, font="body", name="Title")
        lab = k.text(k.f["label"], x + 2, title[0].y0 - 48, 42, weight=600, color="accent", name="Label")
    else:
        gap = 64
        total = big.h + gap + 300
        k.drop(big)
        big = k.text(k.f["number"], s.x0, s.cy - total / 2, k.by(660, 560, 460), at="cap", weight=400, font="display", color="ink/0", strokes=[{"color": k.accent, "width": 6 * k.u, "position": "center"}], name="Numeral")
        lab = k.text(k.f["label"], s.x0 + 2, big.y1 + gap + 6, 46, weight=600, at="cap", color="accent", name="Label")
        title = k.rows(k.f["title"], s.x0, lab.y1 + 44, 112, w=s.w, lines=3, lh=1.0, at="cap", weight=800, track=-0.03, font="body", name="Title")
    big.rise(0, 1.1).sink(0, 0.5)
    lab.rise(0.35, 0.8).sink(0.1, 0.35)
    for i, n in enumerate(title):
        n.rise(0.42 + 0.09 * i, 0.95).sink(0.08, 0.4)


@tpl("part_card", "Part Card", "opener", "Two colour panels sweep the frame and leave the part title", "part act section full screen transition",
     {"title": "The crossing", "part": "Part two"}, 3.5, ("#FF5A1F", WHITE, "#14202B"), ("League Spartan", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.sheet("accent", "First panel").enter(0, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.6, SWIPE, wipe="left", fade=False)
    k.sheet("panel", "Second panel").enter(0.13, 0.7, SWIPE, wipe="right", fade=False).leave(0.13, 0.6, SWIPE, wipe="left", fade=False)
    ls = k.rows(k.f["title"], s.x0, s.cy + 20, k.by(210, 176, 170), w=s.w, lines=3, lh=0.96, at="mid", weight=700, track=-0.045, font="display", name="Title")
    for i, n in enumerate(ls):
        n.rise(0.55 + 0.09 * i, 0.9).sink(0.5, 0.35)
    if k.f["part"]:
        k.text(k.f["part"], s.x0 + 4, ls[0].y0 - 54, k.by(50, 54), weight=600, color="accent", name="Part").rise(0.5, 0.8).sink(0.52, 0.3)


@tpl("section_band", "Section Band", "opener", "A full-width band opens across the frame with the section title", "divider section topic segment",
     {"title": "Tools you need", "note": "Under 40 euros"}, 3.5, ("#1E5AFF", WHITE, "#101114"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    t = k.text(k.f["title"], s.x0, s.cy, k.by(116, 104, 100), at="mid", weight=700, track=-0.03, lines=2, lh=1.02, w=s.w, font="display", name="Title")
    side = bool(k.f["note"]) and k.wide and k.width(k.f["note"], 42) < s.x1 - t.x1 - 60
    k.nodes.clear()
    h = t.h + 2 * 74 + (0 if side or not k.f["note"] else 66)
    y0 = s.cy - h / 2
    b = k.rect(0, y0, k.dw, h, "accent", name="Band")
    b.enter(0, 0.75, SWIPE, wipe="v", fade=False).leave(0, 0.45, SWIPE, wipe="v", fade=False)
    n = k.text(k.f["title"], s.x0, s.cy if side or not k.f["note"] else y0 + 74, t.size, at="mid" if side or not k.f["note"] else "cap", weight=700, track=-0.03, lines=2, lh=1.02, w=s.w, font="display", color=on(k.accent), name="Title")
    n.enter(0.28, 0.9, EXPO, dx=-110).leave(0.12, 0.32, dx=90)
    if side:
        k.text(k.f["note"], s.x1, n.last, 42, align="right", weight=400, color=on(k.accent), name="Note").enter(0.4, 0.9, EXPO, dx=90).leave(0.14, 0.3, dx=60)
    elif k.f["note"]:
        k.text(k.f["note"], s.x0 + 2, n.last + 62, k.by(42, 44), weight=400, color=on(k.accent), name="Note").enter(0.4, 0.9, EXPO, dx=-80).leave(0.14, 0.3, dx=60)


@tpl("date_location", "Date and Place", "opener", "Typed place and date, documentary style", "timestamp location typed documentary spy",
     {"place": "Longyearbyen, Svalbard", "date": "14 February, 06:40"}, 5, ("#FFFFFF", WHITE, "#0B0C0E"), ("JetBrains Mono", "JetBrains Mono"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.66, 0.4)
    z = k.by(50, 48)
    d = k.text(k.f["date"], s.x0, s.y1, z, at="last", weight=400, track=-0.01, color="ink/0.9", name="Date") if k.f["date"] else None
    p = k.text(k.f["place"], s.x0, d.y0 - 34 if d else s.y1, z, at="last", weight=700, track=-0.01, font="display", name="Place")
    t, cps = 0.15, max(24.0, (len(k.f["place"]) + len(k.f["date"])) / 1.5)
    for n in (p, d):
        if n and n.lay:
            c = len(n.lay.clusters)
            n.put("text.typewriter", {"cps": round(cps / k.tf, 2), "start": round(t * k.tf, 3), "cursor": n is (d or p)}).leave(0, 0.35)
            t += c / cps + 0.12
    k.settle = max(k.settle, t)
    if d:  # its cursor waits until the first line is done
        d.put("opacity", {"expr": f"1 if t >= {(t - 0.12 - len(k.f['date']) / cps) * k.tf - 0.02:.3f} else 0"})


@tpl("episode_card", "Episode Card", "opener", "Series title with an episode tag and a one-line summary", "series season show streaming episode",
     {"title": "Salt roads", "episode": "S2, E4", "summary": "A caravan sets out three weeks late."}, 5, ("#E9FF4F", WHITE, "#101114"), ("Sora", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.82, k.by(0.72, 0.6, 0.7))
    y = s.y1
    if k.f["summary"]:
        n = k.text(k.f["summary"], s.x0, y, k.by(38, 42), at="last", weight=500, lines=k.by(2, 3, 3), lh=1.35, color="ink/0.94", w=k.by(s.w * 0.55, s.w), name="Summary")
        n.enter(0.5, 0.8, EXPO, dy=26).leave(0, 0.35)
        y = n.y0 - 52
    ls = k.rows(k.f["title"], s.x0, y, k.by(156, 138, 130), at="last", w=s.w, lines=3, lh=1.0, weight=800, track=-0.05, font="display", name="Title")
    for i, n in enumerate(ls):
        n.rise(0.12 + 0.09 * i, 1.0).sink(0.08, 0.42)
    if k.f["episode"]:
        k.label(k.f["episode"], s.x0, ls[0].y0 - 66, k.by(34, 38), fill="accent", weight=700, px=20, h=56, r=8, name="Episode").enter(0.42, 0.6, EXPO, dx=-50).leave(0.1, 0.3)


@tpl("presents", "Studio Presents", "opener", "Studio line between two rules, then the film title", "film trailer production intro cinema",
     {"title": "The orchard keeper", "studio": "Falcon Street", "line": "presents"}, 5, ("#D8B26E", "#F7F1E6", "#101114"), ("Cinzel", "Cinzel"), keep=("line",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.6)
    n = k.text(k.f["title"], s.cx, s.cy + 30, k.by(134, 116, 110), align="center", at="mid", weight=600, case="upper", lines=k.by(2, 4, 3), lh=1.14, track=0.02, w=k.by(s.w * 0.86, s.w, s.w), font="display", name="Title")
    n.enter(0.55, 1.05, "out_cubic", unit="char", blur=16, st=0.03, order="center").leave(0, 0.5, "smooth", blur=10)
    n.put("transform.scale", {"expr": "1 + 0.02*p", "value": 1})
    if k.f["studio"]:
        t = k.text(f"{k.f['studio']} {k.f['line']}".strip(), s.cx, n.y0 - 84, k.by(36, 36), align="center", weight=500, track=0.05, color="accent", w=s.w - 260, name="Studio")
        t.enter(0, 0.8, "smooth", blur=6).leave(0.05, 0.45, "smooth")
        for side in (-1, 1):
            a = t.cx + side * (t.w / 2 + 34)
            k.line(min(a, a + side * 96), t.cy, max(a, a + side * 96), 2.5, pivot="r" if side < 0 else "l").enter(0.2, 0.9, SWIPE, sx=0, fade=False).leave(0.05, 0.4, SWIPE, sx=0, fade=False)


@tpl("time_card", "Time Card", "opener", "White serif words on black, slow in and out", "later meanwhile story silent film black",
     {"text": "Three days later"}, 3.5, ("#FFFFFF", "#F4F0E8", "#060607"), ("Instrument Serif", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.fill("panel").enter(0, 0.45, "smooth").leave(0, 0.5, "smooth")
    n = k.text(k.f["text"], s.cx, s.cy, k.by(140, 132, 128), align="center", at="mid", weight=400, italic=True, track=-0.01, lines=4, lh=1.1, w=k.by(s.w * 0.7, s.w, s.w), font="display", name="Words")
    n.enter(0.3, 0.95, "out_cubic", unit="word", blur=16, st=0.1).leave(0.3, 0.4, "smooth")
    n.put("transform.scale", {"expr": "1 + 0.015*p", "value": 1})


@tpl("year_jump", "Year Jump", "opener", "The year spins forward over a moving scale", "history timeline date past future counter",
     {"year": "2041", "from": "2024", "note": "The last glacier"}, 4, ("#FF4F2E", WHITE, "#101114"), ("Barlow Condensed", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.55)
    to = number(k.f["year"])
    a = number(k.f["from"]).v if k.f["from"] else to.v - 25
    n = k.text(k.f["year"], s.cx, s.cy - 20, k.by(480, 460, 420), align="center", at="mid", weight=900, font="display", features=["tnum"], name="Year")
    n.put("text.counter", {**to.counter(0.1 * k.tf, 1.35 * k.tf, a, "in_out_quart")}).enter(0, 0.4, "smooth", dy=40).leave(0.05, 0.35, dy=-40)
    k.settle = max(k.settle, 1.45)
    y, gap, run = n.y1 + 74, 30.0, 24
    ticks = int(k.dw / gap) + run + 2
    x0 = s.cx - round(s.cx / gap) * gap - gap  # a tick always rests under the needle
    d = " ".join(f"M{i * gap:.0f} 0 L{i * gap:.0f} {44 if i % 5 == 0 else 24}" for i in range(ticks))
    r = k.path(d, x0, y, ticks * gap, 44, stroke="ink/0.85", sw=3, cap="butt", pivot="l", name="Scale")
    r.free = True
    r.key("transform.x", [(0, x0), (1.45, x0 - run * gap)], "in_out_quart", px=True)
    r.enter(0, 0.5, "smooth").leave(0, 0.3)
    k.rect(s.cx - 4, y - 18, 8, 80, "accent", name="Needle").enter(0, 0.5, SWIPE, sy=0, fade=False).leave(0, 0.3, SWIPE, sy=0, fade=False)
    if k.f["note"]:
        k.text(k.f["note"], s.cx, y + 126, k.by(48, 50), align="center", at="cap", weight=600, name="Note").rise(0.85, 0.75).sink(0, 0.35)


# ================================================================================================ quotes


@tpl("quote_serif", "Serif Quote", "quote", "Large serif quotation, word by word, with its author", "testimonial citation words elegant",
     {"quote": "We stopped counting the boats and started naming them.", "author": "Ana Reis", "source": "Harbour pilot"}, 6, ("#F2B84B", WHITE, "#101114"), ("Instrument Serif", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.6)
    z = k.by(112, 104, 98)
    w = k.by(s.w * 0.76, s.w, s.w)
    x = s.x0
    foot = 120 if k.f["author"] else 0
    n = k.text(k.f["quote"], x, s.cy - foot / 2 + 40, z, at="mid", weight=400, track=-0.012, lines=k.by(4, 7, 6), lh=1.08, w=w, h=s.h * 0.72, font="display", name="Quote")
    n.enter(0.12, 0.8, "out_cubic", unit="word", dy=22, blur=8, st=0.06).leave(0.06, 0.45, "smooth")
    m = k.text("\u201c", x - 6, n.y0 + 36, 260, weight=400, color="accent", font="DM Serif Display", name="Mark")
    m.enter(0, 0.7, EXPO, dy=40).leave(0, 0.4)
    m.y0, m.y1 = n.y0 - 120, n.y0 - 40
    if k.f["author"]:
        who = k.text(k.f["author"], x + 2, n.last + 92, k.by(38, 42), weight=600, name="Author")
        who.enter(0.75, 0.8, EXPO, dx=-30).leave(0, 0.4)
        if k.f["source"]:
            fits = who.w + 40 + k.width(k.f["source"], k.by(38, 42), weight=400) < s.w
            k.text(k.f["source"], who.x1 + 28 if fits else x + 2, who.last if fits else who.last + 58, k.by(38, 42), weight=400, color="ink/0.86", name="Source").enter(0.85, 0.8, EXPO, dx=-30).leave(0, 0.4)


@tpl("quote_card", "Paper Quote", "quote", "The quotation on a paper card, key words marked", "card testimonial review light",
     {"quote": "I came for one evening and stayed for eleven years.", "highlight": "eleven years", "author": "Mara, innkeeper"}, 6, ("#FFD84D", "#1B1A17", "#FBF7EE"), ("DM Serif Display", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad = k.by(84, 72, 72)
    w = k.by(1120, s.w, s.w)
    z = k.by(80, 80, 76)
    x = s.cx - w / 2
    q = k.text(k.f["quote"], x + pad, 0, z, at="cap", weight=400, lines=k.by(5, 8, 6), lh=1.18, w=w - 2 * pad, h=s.h * 0.62, font="display", name="Quote")
    foot = 98 if k.f["author"] else 0
    h = q.h + foot + 2 * pad
    y = s.cy - h / 2
    k.nodes.clear()
    k.rect(x, y, w, h, "panel", 6, name="Card", shadow="float").enter(0, 0.8, EXPO, dy=120, rot=2.5).leave(0, 0.42, "out_quart", dy=90)
    q = k.text(k.f["quote"], x + pad, y + pad, z, at="cap", weight=400, lines=k.by(5, 8, 6), lh=1.18, w=w - 2 * pad, h=s.h * 0.62, font="display", name="Quote")
    k.nodes.pop()
    for i, b in enumerate(marks(q, k.f["highlight"])):
        k.rect(b.x0 - 8, b.y0 - 6, b.w + 16, b.h + 16, "accent", 3, name=f"Marker {i + 1}").enter(0.8 + 0.16 * i, 0.5, SWIPE, wipe="right", fade=False).leave(0.06, 0.32, dy=70)
    k.nodes.append(q.enter(0.22, 0.75, EXPO, unit="line", dy=34, st=0.07).leave(0.06, 0.32, dy=70))
    if k.f["author"]:
        k.text(k.f["author"], x + pad, y + h - pad, 36, at="last", weight=600, color="ink/0.78", w=w - 2 * pad, name="Author").enter(0.6, 0.7, EXPO, dy=24).leave(0.06, 0.32, dy=70)


@tpl("quote_bold", "Statement Quote", "quote", "Full-colour frame with a heavy sans quotation", "statement full screen bold colour",
     {"quote": "Make the boring part beautiful.", "author": "Workshop rule no. 4"}, 5, ("#0F7B5F", WHITE, "#101114"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    ink = on(k.accent)
    k.sheet("accent").enter(0, 0.7, SWIPE, wipe="down", fade=False).leave(0, 0.5, SWIPE, wipe="up", fade=False)
    ls = k.rows(k.f["quote"], s.x0, s.cy - (30 if k.f["author"] else 0), k.by(172, 142, 138), at="mid", w=k.by(s.w * 0.9, s.w, s.w), lines=k.by(4, 6, 5), lh=0.98, weight=850, track=-0.045, color=ink, font="display", name="Line")
    for i, n in enumerate(ls):
        n.rise(0.4 + 0.09 * i, 0.95).sink(0.34 + 0.03 * i, 0.35)
    if k.f["author"]:
        k.text(k.f["author"], s.x0 + 3, ls[-1].last + 84, k.by(42, 44), at="cap", weight=500, color=ink, name="Author").rise(0.85, 0.75).sink(0.36, 0.3)


@tpl("quote_rating", "Review Quote", "quote", "Stars fill, then the review and who wrote it", "review stars testimonial product customer",
     {"quote": "It fixed the squeak and the marriage.", "author": "R. Costa", "rating": "5"}, 5, ("#FFB400", WHITE, "#14161B"), ("Manrope", "Manrope"), keep=("rating",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad, w = 64.0, k.by(980, s.w, s.w)
    x = s.cx - w / 2
    z = k.by(62, 64)
    q = k.text(f"\u201c{k.f['quote']}\u201d", x + pad, 0, z, at="cap", weight=700, track=-0.02, lines=6, lh=1.18, w=w - 2 * pad, font="display", name="Quote")
    h = 2 * pad + 52 + 48 + q.h + (84 if k.f["author"] else 0)
    y = s.cy - h / 2
    k.nodes.clear()
    k.rect(x, y, w, h, "panel", 24, name="Card", shadow="float").enter(0, 0.75, EXPO, dy=90).leave(0, 0.36, dy=60)
    star_row(k, x + pad, y + pad, 52, number(k.f["rating"]).v, 0.25)
    k.text(f"\u201c{k.f['quote']}\u201d", x + pad, y + pad + 100, z, at="cap", weight=700, track=-0.02, lines=6, lh=1.18, w=w - 2 * pad, font="display", name="Quote").enter(0.4, 0.8, EXPO, unit="line", dy=30, st=0.07).leave(0.05, 0.3, dy=40)
    if k.f["author"]:
        k.text(k.f["author"], x + pad, y + h - pad, 34, at="last", weight=500, color="ink/0.78", w=w - 2 * pad, name="Author").enter(0.7, 0.7, EXPO, dy=20).leave(0.05, 0.3, dy=40)


def marks(n: Node, phrase: str) -> list[Box]:
    """Boxes around a phrase inside laid-out text, one per line it touches."""
    if not phrase or n.lay is None:
        return []
    text = str(n.d["text"]["text"]).lower()
    a = text.find(phrase.lower())
    if a < 0:
        raise UserError(f"{phrase!r} does not appear in the text", "Use words exactly as they are written in the main field")
    out: dict[int, Box] = {}
    for c in n.lay.clusters:
        if a <= c.ci < a + len(phrase):
            x0, x1, y = n.ox + c.x / n.k.u, n.ox + (c.x + c.adv) / n.k.u, n.oy + c.y / n.k.u
            b = out.setdefault(c.line, Box(x0, y - n.cap, x1, y))
            b.x0, b.x1 = min(b.x0, x0), max(b.x1, x1)
    return list(out.values())


def star_row(k: Kit, x: float, y: float, size: float, value: float, at: float, gap: float = 0.22) -> list[Node]:
    pts = []
    for i in range(10):
        r, a = (0.5 if i % 2 == 0 else 0.215), math.pi * i / 5
        pts.append((0.5 + math.sin(a) * r, 0.525 - math.cos(a) * r))
    one = "M" + " L".join(f"{px:.4f} {py:.4f}" for px, py in pts) + " Z"
    step = size * (1 + gap)
    d = " ".join(move_path(one, size, i * step, 0) for i in range(5))
    w = size * 5 + size * gap * 4
    v = max(0.0, min(5.0, value))
    part = v - math.floor(v)
    edge = (math.floor(v) * step + part * size) / w
    base = k.path(d, x, y, w, size, fill="ink/0.2", join="round", name="Empty stars").enter(at, 0.5, "smooth").leave(0.05, 0.3)
    full = k.path(d, x, y, w, size, fill="accent", name="Stars")
    if edge < 0.999:
        full.put("crop", {"right": round(1 - edge, 4)})
    full.enter(at + 0.12, 0.85, "in_out_cubic", wipe="right", fade=False).leave(0.05, 0.3)
    return [base, full]


# ================================================================================================ lists


def list_frame(k: Kit, title: str, blocks: Callable[[float, float], tuple[float, Callable[[float], None]]], *, size: float | None = None) -> None:
    """A dark side panel (wide) or sheet (tall) with a heading. ``blocks(x, w)`` returns the body height and a painter that gets its top."""
    s = k.safe
    pad = 72.0
    w = k.by(min(900.0, k.dw * 0.47), s.w, s.w)
    x = s.x0 if not k.wide else s.x0 - 20
    inner = w - 2 * pad
    z = size or k.by(74, 76, 72)
    kw: D = {"weight": 800, "track": -0.03, "lines": 2, "lh": 1.04, "w": inner, "font": "display", "name": "Heading"}
    t = k.text(title, x + pad, 0, z, at="cap", **kw) if title else None
    k.nodes.clear()
    body, paint = blocks(x + pad, inner)
    k.nodes.clear()
    head = t.h + 62 if t else 0
    h = body + head + 2 * pad
    y = s.cy - h / 2
    k.rect(x, y, w, h, "panel/0.94", 22, name="Panel").enter(0, 0.8, EXPO, dx=-140 if k.wide else 0, dy=0 if k.wide else 120).leave(0, 0.42, "out_quart", dx=-110 if k.wide else 0, dy=0 if k.wide else 90)
    if title:
        k.text(title, x + pad, y + pad, z, at="cap", **kw).enter(0.2, 0.85, EXPO, dy=36).leave(0.06, 0.3)
    paint(y + pad + head)


def fit_items(k: Kit, items: list[str], w: float, size: float, room: float, gap: float, **kw: Any) -> tuple[float, float, list[float]]:
    """One size for all items so the list fits ``room``; returns size, gap and each item's height."""
    hs: list[float] = []
    for _ in range(12):
        hs = []
        for it in items:
            n = k.text(it, 100, 0, size, at="cap", w=w, lines=3, **kw)
            hs.append(n.h if n.size >= size - 0.3 else 1e6)
            k.drop(n)
        if sum(hs) + gap * (len(items) - 1) <= room or size < 20:
            break
        size, gap = size * 0.93, gap * 0.95
    for i, it in enumerate(items):
        if hs[i] >= 1e6:  # one endless word: it alone is set smaller
            n = k.text(it, 100, 0, size, at="cap", w=w, lines=3, **kw)
            hs[i] = n.h
            k.drop(n)
    return size, gap, hs


@tpl("bullets", "Bullet List", "list", "A panel slides in and points appear one by one", "points key takeaways sequential",
     {"title": "Pack light", "items": ["One pair of good shoes", "Paper map, dry bag", "Something to give away"]}, 7, ("#FFB000", WHITE, "#121418"), ("Manrope", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    items = k.items("items", 8)

    def blocks(x: float, w: float) -> tuple[float, Callable[[float], None]]:
        kw: D = {"weight": 500, "lh": 1.25}
        z, gap, hs = fit_items(k, items, w - 50, k.by(46, 48, 46), k.safe.h - 330, 50, **kw)

        def paint(y: float) -> None:
            st = min(0.16, 0.7 / len(items))
            for i, (it, h) in enumerate(zip(items, hs, strict=True)):
                n = k.text(it, x + 50, y, z, at="cap", w=w - 48, lines=3, name=f"Point {i + 1}", **kw)
                k.rect(x, y + n.cap / 2 - 9, 18, 18, "accent", 3, name=f"Mark {i + 1}").enter(0.45 + st * i, 0.45, SPRING, scale=0).leave(0.04, 0.3)
                n.enter(0.45 + st * i, 0.75, EXPO, dx=44).leave(0.04, 0.3)
                y += h + gap

        return sum(hs) + gap * (len(hs) - 1), paint

    list_frame(k, k.f["title"], blocks)


@tpl("checklist", "Checklist", "list", "Boxes tick themselves one after the other", "done tasks todo steps check",
     {"title": "Before you leave", "items": ["Gas off", "Windows shut", "Keys with Mrs Petrov"]}, 7, ("#22B573", INK, "#FFFFFF"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    items = k.items("items", 7)

    def blocks(x: float, w: float) -> tuple[float, Callable[[float], None]]:
        kw: D = {"weight": 500, "lh": 1.22}
        z, gap, hs = fit_items(k, items, w - 84, k.by(48, 50, 48), k.safe.h - 330, 54, **kw)

        def paint(y: float) -> None:
            st = min(0.22, 0.8 / len(items))
            b = z * 1.08
            d = ""
            tops = []
            for h in hs:
                tops.append(y)
                y += h + gap
            cap = z * 0.7
            boxes = [t + cap / 2 - b / 2 for t in tops]
            for q in boxes:
                d += _round_box(0, q - boxes[0], b, b, b * 0.26) + " "
            k.path(d, x, boxes[0], b, boxes[-1] - boxes[0] + b, stroke="ink/0.34", sw=3.5, name="Boxes").enter(0.35, 0.6, "smooth", dx=30).leave(0.04, 0.3)
            for i, it in enumerate(items):
                at = 0.72 + st * i
                k.rect(x, boxes[i], b, b, "accent", b * 0.26, name=f"Tick box {i + 1}").enter(at, 0.4, SPRING, scale=0.3).leave(0.04, 0.3)
                k.path("M4.6 12.6 L9.8 17.6 L19.4 6.8", x, boxes[i], b, b, k=b / 24, stroke=on(k.accent), sw=b * 0.125, name=f"Tick {i + 1}").key("shape.trim", [(at + 0.08, [0, 0]), (at + 0.38, [0, 1])], "out_cubic").leave(0.04, 0.3)
                k.text(it, x + 84, tops[i], z, at="cap", w=w - 82, lines=3, name=f"Item {i + 1}", **kw).enter(0.35 + 0.06 * i, 0.75, EXPO, dx=40).leave(0.04, 0.3)

        return sum(hs) + gap * (len(hs) - 1), paint

    list_frame(k, k.f["title"], blocks)


def _round_box(x: float, y: float, w: float, h: float, r: float) -> str:
    q = r * 0.4477
    return (
        f"M{x + r:.2f} {y:.2f} L{x + w - r:.2f} {y:.2f} C{x + w - q:.2f} {y:.2f} {x + w:.2f} {y + q:.2f} {x + w:.2f} {y + r:.2f} L{x + w:.2f} {y + h - r:.2f} "
        f"C{x + w:.2f} {y + h - q:.2f} {x + w - q:.2f} {y + h:.2f} {x + w - r:.2f} {y + h:.2f} L{x + r:.2f} {y + h:.2f} C{x + q:.2f} {y + h:.2f} {x:.2f} {y + h - q:.2f} {x:.2f} {y + h - r:.2f} "
        f"L{x:.2f} {y + r:.2f} C{x:.2f} {y + q:.2f} {x + q:.2f} {y:.2f} {x + r:.2f} {y:.2f} Z"
    )


@tpl("steps", "Numbered Steps", "list", "Steps appear along a line that draws itself", "process how to tutorial numbers timeline",
     {"title": "Sourdough in three moves", "items": ["Feed the starter", "Fold every hour", "Bake it dark"]}, 7, ("#FF5B3A", WHITE, "#121418"), ("Sora", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    items = k.items("items", 5)
    n = len(items)
    k.dim(0.66)
    r = k.by(46, 48, 44)
    st = min(0.2, 0.7 / n)
    if k.wide:
        top = s.cy - (150 if k.f["title"] else 0) + 40
        if k.f["title"]:
            k.text(k.f["title"], s.x0, top - 130, 78, weight=700, track=-0.035, font="display", name="Heading").rise(0, 0.9).sink(0, 0.35)
        col = s.w / n
        k.line(s.x0 + r, top + r, s.x0 + col * (n - 1) + r, 4, "ink/0.5", name="Path").enter(0.2, 0.55 + st * n, SWIPE, sx=0, fade=False).leave(0, 0.35)
        for i, it in enumerate(items):
            x, at = s.x0 + col * i, 0.3 + st * i
            k.label(str(i + 1), x, top + r, 44, fill="accent", weight=700, minw=2 * r, h=2 * r, px=8, r=r, font="display", name=f"Number {i + 1}").enter(at, 0.55, SPRING, scale=0).leave(0.03, 0.3, scale=0.6)
            k.text(it, x + 2, top + 2 * r + 50, 46, at="cap", weight=600, lines=3, lh=1.18, w=col - 56, name=f"Step {i + 1}").enter(at + 0.1, 0.8, EXPO, dy=34).leave(0.03, 0.3)
        return
    z = 50.0
    w = s.w - 2 * r - 44
    z, gap, hs = fit_items(k, items, w, z, s.h - 300, 76, weight=600, lh=1.18)
    hs = [max(h, 2 * r) for h in hs]
    head = None
    if k.f["title"]:
        head = k.text(k.f["title"], s.x0, 0, 84, at="cap", weight=700, track=-0.035, lines=3, lh=1.05, font="display", w=s.w, name="Heading")
        k.drop(head)
    y = s.cy - (sum(hs) + gap * (n - 1) + (head.h + 86 if head else 0)) / 2
    if head:
        k.text(k.f["title"], s.x0, y, 84, at="cap", weight=700, track=-0.035, lines=3, lh=1.05, font="display", w=s.w, name="Heading").enter(0, 0.9, EXPO, dy=44).leave(0, 0.35)
        y += head.h + 86
    k.vline(s.x0 + r, y + r, y + sum(hs[:-1]) + gap * (n - 1) + r, 4, "ink/0.5", name="Path").enter(0.2, 0.55 + st * n, SWIPE, sy=0, fade=False).leave(0, 0.35)
    for i, it in enumerate(items):
        at = 0.3 + st * i
        k.label(str(i + 1), s.x0, y + r, 44, fill="accent", weight=700, minw=2 * r, h=2 * r, px=8, r=r, font="display", name=f"Number {i + 1}").enter(at, 0.55, SPRING, scale=0).leave(0.03, 0.3, scale=0.6)
        k.text(it, s.x0 + 2 * r + 40, y + r, z, at="mid", weight=600, lines=3, lh=1.18, w=w, name=f"Step {i + 1}").enter(at + 0.1, 0.8, EXPO, dx=44).leave(0.03, 0.3)
        y += hs[i] + gap


@tpl("pros_cons", "Pros and Cons", "list", "Two columns face each other, ticks on one side and crosses on the other", "compare versus good bad review",
     {"pros": ["Starts at minus 20", "Parts in any village"], "cons": ["Loud above 80", "No airbags"], "pros_title": "For", "cons_title": "Against"}, 7, ("#1FA971", INK, "#FFFFFF", "#E5484D"), ("Archivo", "Archivo"), keep=("pros_title", "cons_title"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    gap = 22.0
    cols = [("pros", "check", k.accent), ("cons", "cross", k.accent2)]
    w = k.by((min(s.w, 1500) - gap) / 2, s.w, s.w)
    pad, kw = 52.0, {"weight": 550, "lh": 1.2}
    lists = [k.items(c[0], 5) for c in cols]
    room = (s.h * 0.9 - 180) if k.wide else (s.h - gap) / 2 - 190
    z, g = k.by(44, 46, 42), 38.0
    for it in lists:
        z, g, _hs = fit_items(k, it, w - 2 * pad - 66, z, room, g, **kw)
    heights = []
    for it in lists:
        _z, _g, hs = fit_items(k, it, w - 2 * pad - 66, z, 1e9, g, **kw)
        heights.append(hs)
    top_h = 104.0
    body = [top_h + 2 * pad + sum(h) + g * (len(h) - 1) for h in heights]
    if k.wide:
        body = [max(body)] * 2
    ink = WHITE if min(contrast(WHITE, c[2]) for c in cols) > 2.6 else INK
    x, y = s.cx - (2 * w + gap) / 2 if k.wide else s.x0, s.cy - (body[0] if k.wide else sum(body) + gap) / 2
    for c, (name, icon, col) in enumerate(cols):
        sg = -1 if c == 0 else 1
        k.rect(x, y, w, body[c], "panel", name=f"{name.title()} panel").enter(0.06 * c, 0.75, EXPO, dx=sg * 160).leave(0, 0.38, "out_quart", dx=sg * 120)
        k.rect(x, y, w, top_h, col, name=f"{name.title()} header").enter(0.06 * c, 0.75, EXPO, dx=sg * 160).leave(0, 0.38, "out_quart", dx=sg * 120)
        k.text(k.f[f"{name}_title"], x + pad, y + top_h / 2, 54, at="mid", weight=800, track=-0.02, color=ink, w=w - 2 * pad, font="display", name=f"{name.title()} title").enter(0.22 + 0.06 * c, 0.7, EXPO, dx=sg * 60).leave(0.06, 0.28)
        yy = y + top_h + pad
        tops, d = [], ""
        for h in heights[c]:
            tops.append(yy)
            yy += h + g
        s0 = z * 0.84
        for t in tops:
            d += move_path(ICONS[icon][0], s0 / 24, 0, t + z * 0.35 - s0 / 2 - tops[0]) + " "
        k.path(d, x + pad, tops[0], s0, tops[-1] - tops[0] + z, stroke=col, sw=z * 0.115, name=f"{icon.title()} marks").enter(0.42 + 0.06 * c, 0.4 + 0.12 * len(tops), SWIPE, wipe="down", fade=False).leave(0.05, 0.28)
        for i, (it, t) in enumerate(zip(lists[c], tops, strict=True)):
            k.text(it, x + pad + 66, t, z, at="cap", w=w - 2 * pad - 64, lines=3, name=f"{name.title()} {i + 1}", **kw).enter(0.42 + 0.06 * c + 0.1 * i, 0.7, EXPO, dx=36).leave(0.05, 0.28)
        if k.wide:
            x += w + gap
        else:
            y += body[c] + gap


@tpl("agenda", "Agenda", "list", "Rows with a rule each and the time on the right", "schedule programme contents table menu",
     {"title": "Tonight", "items": ["Doors=19:00", "Short films=19:30", "Panel=21:00", "Bar=late"]}, 7, ("#F6C445", WHITE, "#101418"), ("League Spartan", "Manrope"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    items = k.pairs("items", 7)
    k.dim(0.7)
    n = len(items)
    pitch = min(k.by(108, 124, 112), (s.h - (190 if k.f["title"] else 0)) / n)
    z = pitch * 0.44
    w = k.by(min(s.w, 1240), s.w, s.w)
    x = s.x0
    y = s.cy - (pitch * n + (190 if k.f["title"] else 0)) / 2
    if k.f["title"]:
        k.text(k.f["title"], x, y, k.by(116, 128, 112), at="cap", weight=700, track=-0.035, color="accent", w=w, font="display", name="Heading").rise(0, 0.95).sink(0, 0.4)
        y += 190
    d = " ".join(f"M0 {i * pitch:.1f} L{w:.1f} {i * pitch:.1f}" for i in range(n + 1))
    k.path(d, x, y, w, pitch * n, stroke="ink/0.42", sw=2.5, cap="butt", name="Rules").enter(0.15, 1.0, SWIPE, wipe="right", fade=False).leave(0, 0.4, SWIPE, wipe="right", fade=False)
    lh = pitch / z
    base: D = {"at": "mid", "lines": n, "lh": lh, "balance": False}
    left = k.text("\n".join(a for a, _ in items), x, y + pitch * n / 2, z, weight=600, w=w * 0.7, name="Topics", **base)
    left.enter(0.35, 0.75, EXPO, unit="line", dy=30, st=0.08).leave(0.04, 0.3)
    if any(b for _, b in items):
        k.text("\n".join(b or " " for _, b in items), x + w, y + pitch * n / 2, z, align="right", weight=500, color="ink/0.86", w=w * 0.34, features=["tnum"], name="Times", **base).enter(0.42, 0.75, EXPO, unit="line", dy=30, st=0.08).leave(0.04, 0.3)


@tpl("versus", "Versus", "list", "Two halves slam together with the names on each side", "vs battle compare match split",
     {"left": "Handmade", "right": "Machine", "middle": "vs"}, 4, ("#FF3B2F", WHITE, "#12233F", "#1F5BFF"), ("Barlow Condensed", "Barlow Condensed"), keep=("middle",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    cols = [k.accent, k.accent2]
    names = [k.f["left"], k.f["right"]]
    lean = 90.0 if k.wide else 110.0
    if k.wide:
        m = k.dw / 2
        shapes = [f"M-10 -10 L{m + lean} -10 L{m - lean} {k.dh + 10} L-10 {k.dh + 10} Z", f"M{m + lean} -10 L{k.dw + 10} -10 L{k.dw + 10} {k.dh + 10} L{m - lean} {k.dh + 10} Z"]
        spots = [(s.x0 + (m - 110 - s.x0) / 2, s.cy, m - 230 - s.x0), (s.x1 - (s.x1 - m - 110) / 2, s.cy, s.x1 - m - 230)]
        moves: list[D] = [{"dx": -(m + lean)}, {"dx": m + lean}]
    else:
        m = k.dh / 2
        shapes = [f"M-10 -10 L{k.dw + 10} -10 L{k.dw + 10} {m - lean} L-10 {m + lean} Z", f"M{k.dw + 10} {m - lean} L{k.dw + 10} {k.dh + 10} L-10 {k.dh + 10} L-10 {m + lean} Z"]
        spots = [(s.cx, (s.y0 + m - 120) / 2, s.w), (s.cx, (m + 120 + s.y1) / 2, s.w)]
        moves = [{"dy": -(m + lean)}, {"dy": m + lean}]
    for i in range(2):
        n = k.path(shapes[i], 0, 0, k.dw, k.dh, fill=cols[i], name=f"Side {i + 1}")
        n.fixed = n.free = True
        n.enter(0, 0.55, "out_quint", fade=False, **moves[i]).leave(0, 0.42, "out_quart", fade=False, **moves[i])
    for i in range(2):
        cx, cy, w = spots[i]
        k.text(names[i], cx, cy, k.by(230, 230, 200), align="center", at="mid", weight=900, italic=True, case="upper", track=-0.015, lines=2, lh=0.92, w=w, color=on(cols[i]), font="display", name=f"Name {i + 1}").enter(0.22 + 0.06 * i, 0.75, EXPO, **{q: v * 0.35 for q, v in moves[i].items()}).leave(0.08, 0.32, **{q: v * 0.3 for q, v in moves[i].items()})
    if k.f["middle"]:
        k.label(k.f["middle"], k.dw / 2, k.dh / 2, 92, fill="panel", color="#FFFFFF", align="center", weight=900, italic=True, case="upper", minw=196, h=196, px=20, r=98, font="display", name="Middle").enter(0.34, 0.5, BOUNCY, scale=0).leave(0.1, 0.25, scale=0.4)


# ================================================================================================ data


@tpl("counter", "Big Counter", "data", "One large number counts up over a growing rule", "number statistic count up kpi figure",
     {"value": "48,200", "label": "trees planted since spring"}, 4.5, ("#FFC22E", WHITE, "#101114"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.55)
    v = number(k.f["value"])
    n = k.text(k.f["value"], s.cx, s.cy - 50, k.by(330, 270, 250), align="center", at="mid", weight=850, track=-0.045, features=["tnum"], w=s.w, font="display", name="Number")
    n.put("text.counter", v.counter(0.05 * k.tf, 1.6 * k.tf)).enter(0, 0.7, EXPO, dy=60).leave(0.06, 0.38, dy=-36)
    k.settle = max(k.settle, 1.65)
    y = n.last + 62
    k.line(n.x0, y, n.x1, 8, pivot="l").enter(0.05, 1.6, "out_quart", sx=0, fade=False).leave(0, 0.4, SWIPE, wipe="left", fade=False)
    if k.f["label"]:
        k.text(k.f["label"], s.cx, y + 56, k.by(54, 54), align="center", at="cap", weight=600, lines=2, lh=1.2, w=s.w, name="Label").rise(0.5, 0.85).sink(0, 0.38)


@tpl("percent_ring", "Percentage Ring", "data", "A ring fills to the value while the number counts with it", "percent progress circle donut chart",
     {"value": "72%", "label": "of the water comes back clean"}, 4.5, ("#2CC8A7", WHITE, "#101418"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.58)
    v = number(k.f["value"])
    d, sw = k.by(470, 560, 480), 38.0
    lab = bool(k.f["label"])
    cx, cy = (s.x0 + s.w * 0.3 if lab else s.cx, s.cy) if k.wide else (s.cx, s.cy - (110 if lab else 0))
    ring = k.shape("progress_ring", cx - d / 2, cy - d / 2, d, d, fill="accent", stroke="ink/0.2", sw=sw, name="Ring")
    ring.enter(0, 0.6, "out_cubic", scale=0.9).leave(0, 0.35, scale=0.94)
    ring.key("shape.progress", [(0.15, 0), (1.6, round(max(0, min(1, v.v / 100)), 4))], "in_out_cubic")
    t = k.text(k.f["value"], cx, cy, d * 0.33, align="center", at="mid", weight=700, track=-0.04, features=["tnum"], w=d - 2 * sw - 40, font="display", name="Number")
    t.put("text.counter", v.counter(0.15 * k.tf, 1.45 * k.tf, 0, "in_out_cubic")).enter(0.05, 0.5, "smooth").leave(0.04, 0.3)
    if lab:
        if k.wide:
            k.text(k.f["label"], cx + d / 2 + 96, cy, 84, at="mid", weight=600, track=-0.02, lines=4, lh=1.12, w=s.x1 - cx - d / 2 - 96, name="Label").enter(0.4, 0.9, EXPO, unit="line", dx=60, st=0.08).leave(0, 0.35)
        else:
            k.text(k.f["label"], cx, cy + d / 2 + 84, 64, align="center", at="cap", weight=600, track=-0.015, lines=3, lh=1.16, w=s.w * 0.9, name="Label").enter(0.4, 0.9, EXPO, unit="line", dy=40, st=0.08).leave(0, 0.35)


@tpl("progress_bar", "Progress Bar", "data", "A wide bar fills and carries its value along", "percent goal funding loading level",
     {"value": "64%", "label": "Roof fund", "note": "Goal: 20,000"}, 4.5, ("#FF7A1A", WHITE, "#101418"), ("Sora", "Sora"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.8, 0.55)
    v = number(k.f["value"])
    f = max(0.0, min(1.0, v.v / 100))
    w, h = s.w, 34.0
    foot = 74 if k.f["note"] else 0
    y = s.y1 - h - foot
    k.rect(s.x0, y, w, h, "ink/0.24", h / 2, pivot="l", name="Track").enter(0, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.4, SWIPE, wipe="right", fade=False)
    k.rect(s.x0, y, max(h, w * f), h, "accent", h / 2, pivot="l", name="Bar").key("shape.w", [(0.3, 0), (1.65, max(h, w * f))], "in_out_cubic", px=True).leave(0.05, 0.4, SWIPE, wipe="right", fade=False)
    num_w = k.width(k.f["value"], 92, weight=700, track=-0.03, font="display")
    stop = min(max(s.x0 + w * f, s.x0 + num_w), s.x1)
    n = k.text(k.f["value"], stop, y - 44, 92, align="right", weight=700, track=-0.03, features=["tnum"], w=600, font="display", name="Value")
    first = s.x0 + num_w
    n.put("text.counter", v.counter(0.3 * k.tf, 1.35 * k.tf, 0, "in_out_cubic"))
    if stop > first + 1:
        n.key("transform.x", [(0.3, first), (1.65, stop)], "in_out_cubic", px=True)
    n.enter(0.2, 0.5, "smooth", dy=30).leave(0.05, 0.3)
    if k.f["label"]:
        k.text(k.f["label"], s.x0, n.y0 - 44, k.by(58, 62), weight=600, track=-0.02, name="Label").rise(0.1, 0.85).sink(0.05, 0.38)
    if k.f["note"]:
        k.text(k.f["note"], s.x1, s.y1, k.by(36, 40), align="right", at="last", weight=400, color="ink/0.92", name="Note").enter(0.6, 0.7, "smooth").leave(0.05, 0.3)


@tpl("bar_chart", "Bar Chart", "data", "Horizontal bars grow in turn, the longest one in colour", "graph chart comparison ranking bars",
     {"title": "Bikes counted per day", "items": ["Mon=420", "Tue=510", "Wed=780", "Thu=640", "Fri=390"], "source": ""}, 6, ("#FFB000", WHITE, "#13161B"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    rows = [(a, number(b)) for a, b in k.pairs("items", 8)]
    n, pad = len(rows), k.by(70, 58, 58)
    w = k.by(min(s.w, 1360), s.w, s.w)
    x = s.cx - w / 2
    inner = w - 2 * pad
    t = k.text(k.f["title"], x + pad, 0, k.by(62, 66, 60), at="cap", weight=800, track=-0.03, lines=2, lh=1.08, w=inner, font="display") if k.f["title"] else None
    foot = 62.0 if k.f["source"] else 0.0
    room = s.h - 2 * pad - (t.h + 60 if t else 0) - foot
    pitch = min(k.by(96, 116, 100), room / n)
    z = pitch * 0.43
    raw = [r[1] for r in rows]
    vals = [str(b).strip() for _, b in k.pairs("items", 8)]
    lw = max(k.width(a, z, weight=600) for a, _ in rows)
    lw = min(lw, inner * 0.36)
    vw = max(k.width(q, z, weight=700) for q in vals)
    k.nodes.clear()
    h = 2 * pad + (t.h + 60 if t else 0) + pitch * n - (pitch - z * 0.72) + 16 + foot
    y = s.cy - h / 2
    k.rect(x, y, w, h, "panel/0.95", 18, name="Panel").enter(0, 0.75, EXPO, dy=100).leave(0, 0.4, "out_quart", dy=80)
    yy = y + pad
    if t:
        k.text(k.f["title"], x + pad, yy, k.by(62, 66, 60), at="cap", weight=800, track=-0.03, lines=2, lh=1.08, w=inner, font="display", name="Heading").enter(0.15, 0.8, EXPO, dy=30).leave(0.05, 0.3, dy=40)
        yy += t.h + 60
    mid = yy + z * 0.36 + 8
    block = mid + pitch * (n - 1) / 2
    base: D = {"at": "mid", "lines": n, "lh": pitch / z, "balance": False}
    k.text("\n".join(a for a, _ in rows), x + pad, block, z, weight=600, w=lw + 4, name="Labels", **base).enter(0.3, 0.6, EXPO, unit="line", dx=-30, st=0.07).leave(0.05, 0.3, dy=40)
    k.text("\n".join(vals), x + w - pad, block, z, align="right", weight=700, features=["tnum"], w=vw + 40, name="Values", **base).enter(0.75, 0.5, "smooth", unit="line", dx=-20, st=0.07).leave(0.05, 0.3, dy=40)
    x0, full = x + pad + lw + 34, inner - lw - vw - 34 - 34
    top = max(abs(q.v) for q in raw) or 1.0
    for i, q in enumerate(raw):
        bw = max(6.0, full * abs(q.v) / top)
        best = abs(q.v) == top
        k.rect(x0, mid + pitch * i - pitch * 0.26, bw, pitch * 0.52, "accent" if best else "ink/0.42", 5, pivot="l", name=f"Bar {rows[i][0]}").key("shape.w", [(0.35 + 0.07 * i, 0), (1.3 + 0.07 * i, bw)], QUINT, px=True).leave(0.05, 0.3, dy=40)
    if k.f["source"]:
        k.text(k.f["source"], x + pad, y + h - pad + 6, 30, at="last", weight=450, color="ink/0.72", w=inner, name="Source").enter(0.8, 0.5, "smooth").leave(0.05, 0.3)


@tpl("line_chart", "Line Chart", "data", "A curve draws itself and ends on its value", "graph trend growth line area",
     {"title": "Sea temperature in May", "values": ["9.8", "10.1", "9.9", "10.9", "11.6", "12.4"], "first": "1970", "last": "2020", "unit": "°C"}, 6, ("#FF5236", WHITE, "#13161B"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    vals = [number(v) for v in k.items("values", 40)]
    if len(vals) < 2:
        raise UserError("line_chart needs at least two values", '"values": [3, 5, 8]')
    ys = [v.v for v in vals]
    pad = k.by(70, 58, 58)
    w, ch = k.by(min(s.w, 1360), s.w, s.w), k.by(360, 480, 400)
    x, inner = s.cx - w / 2, w - 2 * pad
    t = k.text(k.f["title"], x + pad, 0, k.by(62, 66, 60), at="cap", weight=800, track=-0.03, lines=2, lh=1.08, w=inner, font="display") if k.f["title"] else None
    k.nodes.clear()
    axis = 74.0 if k.f["first"] or k.f["last"] else 10.0
    h = 2 * pad + (t.h + 70 if t else 0) + ch + axis
    y = s.cy - h / 2
    k.rect(x, y, w, h, "panel/0.95", 18, name="Panel").enter(0, 0.75, EXPO, dy=100).leave(0, 0.4, "out_quart", dy=80)
    yy = y + pad
    out: D = {"dy": 40}
    if t:
        k.text(k.f["title"], x + pad, yy, k.by(62, 66, 60), at="cap", weight=800, track=-0.03, lines=2, lh=1.08, w=inner, font="display", name="Heading").enter(0.15, 0.8, EXPO, dy=30).leave(0.05, 0.3, **out)
        yy += t.h + 70
    end = f"{k.items('values', 40)[-1]}{k.f['unit']}"
    ew = min(k.width(end, 66, weight=800, track=-0.02), inner * 0.34)
    gw = inner - ew - 40
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    pts = [(gw * i / (len(ys) - 1), ch - 24 - (ch - 60) * (v - lo) / span) for i, v in enumerate(ys)]
    rules = " ".join(f"M0 {q * ch:.1f} L{inner:.1f} {q * ch:.1f}" for q in (0, 1 / 3, 2 / 3, 1))
    k.path(rules, x + pad, yy, inner, ch, stroke="ink/0.17", sw=2, cap="butt", name="Grid").enter(0.2, 0.7, SWIPE, wipe="right", fade=False).leave(0.05, 0.3, **out)
    curve = _smooth_d(pts)
    k.path(curve + f" L{gw:.1f} {ch:.1f} L0 {ch:.1f} Z", x + pad, yy, gw, ch, fill="accent", gradient={"colors": [fade(k.accent, 0.42), fade(k.accent, 0.0)], "angle": 90}, name="Area").enter(0.45, 1.25, "in_out_cubic", wipe="right", fade=False).leave(0.05, 0.3, **out)
    k.path(curve, x + pad, yy, gw, ch, stroke="accent", sw=8, name="Curve").key("shape.trim", [(0.45, [0, 0]), (1.7, [0, 1])], "in_out_cubic").leave(0.05, 0.3, **out)
    ex, ey = x + pad + pts[-1][0], yy + pts[-1][1]
    k.shape("ellipse", ex - 15, ey - 15, 30, 30, fill="ink", stroke="accent", sw=8, name="End point").enter(1.5, 0.45, SPRING, scale=0).leave(0.05, 0.3, **out)
    k.text(end, ex + 34, ey, 66, at="mid", weight=800, track=-0.02, w=ew + 4, name="End value").enter(1.55, 0.6, EXPO, dx=-30).leave(0.05, 0.3, **out)
    for f, xx, al in (("first", x + pad, "left"), ("last", ex, "center")):
        if k.f[f]:
            k.text(k.f[f], xx, yy + ch + 40, 36, align=al, at="cap", weight=500, color="ink/0.8", w=min(300.0, 2 * (x + w - pad - xx)) if f == "last" else 300, name=f"{f.title()} label").enter(0.4, 0.6, "smooth").leave(0.05, 0.3, **out)


def _smooth_d(pts: list[tuple[float, float]]) -> str:
    """Monotone cubic path, so the curve never overshoots the data."""
    n = len(pts)
    m = [(pts[i + 1][1] - pts[i][1]) / (pts[i + 1][0] - pts[i][0]) for i in range(n - 1)]
    g = [m[0]] + [0.0 if m[i - 1] * m[i] <= 0 else 2 * m[i - 1] * m[i] / (m[i - 1] + m[i]) for i in range(1, n - 1)] + [m[-1]]
    out = f"M{pts[0][0]:.2f} {pts[0][1]:.2f}"
    for i in range(n - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        q = (x1 - x0) / 3
        out += f" C{x0 + q:.2f} {y0 + g[i] * q:.2f} {x1 - q:.2f} {y1 - g[i + 1] * q:.2f} {x1:.2f} {y1:.2f}"
    return out


@tpl("stat_trio", "Three Figures", "data", "Three numbers count up side by side, split by hairlines", "statistics kpi numbers summary",
     {"items": ["12 km=of new path", "340=volunteers", "0=trees felled"]}, 5, ("#FFC22E", WHITE, "#101114"), ("Barlow Condensed", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    items = k.pairs("items", 4)
    n = len(items)
    z = k.by(190, 176, 160)
    if k.wide or k.dh < 1200 and n <= 3 and not k.portrait:
        k.scrim("bottom", 0.82, 0.62)
        col = s.w / n
        labs = [k.text(b, 0, 0, 42, at="cap", weight=500, lines=2, lh=1.2, w=col - 70) for _, b in items]
        deep = max(q.h for q in labs)
        k.nodes[1:] = []
        y = s.y1 - deep
        d = " ".join(f"M{col * i:.1f} 0 L{col * i:.1f} {deep + 40 + z * 0.7:.1f}" for i in range(1, n))
        if d:
            k.path(d, s.x0 - 34, y - 40 - z * 0.7, s.w, deep + 40 + z * 0.7, stroke="ink/0.36", sw=2.5, cap="butt", name="Dividers").enter(0.1, 0.8, SWIPE, wipe="down", fade=False).leave(0, 0.35)
        for i, (a, b) in enumerate(items):
            _stat(k, a, b, s.x0 + col * i, y, z, 42, col - 70, 0.1 + 0.12 * i)
        return
    k.dim(0.6)
    pitch = min(330.0, s.h / n)
    y = s.cy - pitch * n / 2
    d = " ".join(f"M0 {pitch * i:.1f} L{s.w:.1f} {pitch * i:.1f}" for i in range(1, n))
    if d:
        k.path(d, s.x0, y, s.w, pitch * n, stroke="ink/0.36", sw=2.5, cap="butt", name="Dividers").enter(0.1, 0.8, SWIPE, wipe="right", fade=False).leave(0, 0.35)
    z = min(z, pitch * 0.55)
    for i, (a, b) in enumerate(items):
        block = z * 0.7 + 40 + 34
        _stat(k, a, b, s.x0, y + pitch * i + (pitch - block) / 2 + z * 0.7 + 40, z, 48, s.w, 0.1 + 0.12 * i)


def _stat(k: Kit, value: str, label: str, x: float, y: float, z: float, lz: float, w: float, at: float) -> None:
    n = k.text(value, x, y - 40, z, weight=700, track=-0.02, color="accent", features=["tnum"], w=w, font="display", name="Number")
    if re.search(r"\d", value):
        n.put("text.counter", number(value).counter(at * k.tf, 1.2 * k.tf))
        k.settle = max(k.settle, at + 1.2)
    n.enter(at, 0.7, EXPO, dy=44).leave(0.05, 0.32)
    if label:
        k.text(label, x + 2, y, lz, at="cap", weight=500, lines=2, lh=1.2, w=w, name="Label").enter(at + 0.12, 0.75, EXPO, dy=30).leave(0.02, 0.32)


@tpl("comparison_bars", "Before and After", "data", "Two thick bars race and the winner takes the colour", "compare difference faster better result",
     {"title": "Minutes to boil a litre", "items": ["Old stove=9.5", "New stove=3.2"], "unit": " min"}, 5, ("#2BB673", WHITE, "#13161B"), ("Outfit", "Outfit"), params={"best": "last"})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.62)
    rows = [(a, number(b), b) for a, b in k.pairs("items", 4)]
    n = len(rows)
    top = max(abs(q.v) for _, q, _ in rows) or 1.0
    vals = [q.v for _, q, _ in rows]
    pick = {"last": n - 1, "first": 0, "high": vals.index(max(vals)), "low": vals.index(min(vals))}.get(str(k.p["best"]), n - 1)
    bh = k.by(112, 120, 104)
    pitch = bh + 96
    head = 0.0
    if k.f["title"]:
        t = k.text(k.f["title"], s.x0, 0, k.by(86, 84, 78), at="cap", weight=700, track=-0.03, lines=2, lh=1.06, w=s.w, font="display")
        k.drop(t)
        head = t.h + 86
    y = s.cy - (head + pitch * n - 40) / 2
    if k.f["title"]:
        k.text(k.f["title"], s.x0, y, k.by(86, 84, 78), at="cap", weight=700, track=-0.03, lines=2, lh=1.06, w=s.w, font="display", name="Heading").enter(0, 0.85, EXPO, dy=40).leave(0, 0.35)
        y += head
    vw = min(max(k.width(f"{r}{k.f['unit']}", 76, weight=700, track=-0.02) for _, _, r in rows), s.w * 0.4)
    full = s.w - vw - 36
    for i, (a, q, r) in enumerate(rows):
        yy = y + pitch * i
        w = max(10.0, full * abs(q.v) / top)
        k.text(a, s.x0 + 2, yy + 24, 42, weight=500, name=f"{a} label").enter(0.15 + 0.1 * i, 0.7, EXPO, dx=-30).leave(0.04, 0.3)
        k.rect(s.x0, yy + 46, w, bh, "accent" if i == pick else "ink/0.4", 10, pivot="l", name=f"{a} bar").key("shape.w", [(0.25 + 0.1 * i, 0), (1.5 + 0.1 * i, w)], "in_out_cubic", px=True).leave(0.04, 0.38, SWIPE, wipe="right", fade=False)
        m = k.text(f"{r}{k.f['unit']}", s.x0 + w + 30, yy + 46 + bh / 2, 76, at="mid", weight=700, track=-0.02, features=["tnum"], w=vw + 4, name=f"{a} value")
        m.put("text.counter", {**q.counter((0.25 + 0.1 * i) * k.tf, 1.25 * k.tf, 0, "in_out_cubic"), "suffix": q.suffix + k.f["unit"]})
        end = m.d["transform"]["x"] / k.u
        m.key("transform.x", [(0.25 + 0.1 * i, end - w), (1.5 + 0.1 * i, end)], "in_out_cubic", px=True).enter(0.2 + 0.1 * i, 0.4, "smooth").leave(0.08, 0.28)


@tpl("price_tag", "Price Drop", "data", "The old price is struck out and the new one lands", "sale discount offer shop deal",
     {"new": "$49", "old": "$79", "label": "Until Sunday"}, 4, ("#FF3B2F", INK, "#FFFFFF"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z = k.by(250, 260, 230)
    pad = 64.0
    new = k.text(k.f["new"], 100, 100, z, at="cap", weight=850, track=-0.05, w=s.w - 2 * pad, font="display")
    old = k.text(k.f["old"], 100, 100, 96, at="cap", weight=600, w=s.w - 300) if k.f["old"] else None
    save = ""
    if old:
        a, b = number(k.f["old"]).v, number(k.f["new"]).v
        save = f"-{round((1 - b / a) * 100)}%" if a > b > 0 else ""
    k.nodes.clear()
    lab = 84.0 if k.f["label"] else 0.0
    w = max(new.w, (old.w + 210 if old and save else old.w if old else 0), 380) + 2 * pad
    h = new.cap + (old.cap + 62 if old else 0) + 2 * pad + lab
    x, y = s.cx - w / 2, s.cy - h / 2
    k.rect(x, y, w, h, "panel", 26, name="Card", shadow="float").enter(0, 0.7, SPRING, scale=0.82, dy=60).leave(0, 0.35, scale=0.9)
    yy = y + pad
    if old:
        o = k.text(k.f["old"], x + pad, yy, 96, at="cap", weight=600, color="ink/0.62", w=s.w - 300, name="Old price").enter(0.15, 0.6, EXPO, dy=26).leave(0.04, 0.28)
        k.rect(o.x0 - 14, o.cy - 5, o.w + 28, 10, "accent", 5, pivot="l", name="Strike").turn(-7).enter(0.6, 0.45, SWIPE, sx=0, fade=False).leave(0.04, 0.28)
        k.nodes[-1].about(o.cx, o.cy)
        if save:
            k.label(save, x + w - pad, o.cy, 50, fill="accent", align="right", weight=800, px=24, h=82, r=41, name="Saving").enter(1.05, 0.5, BOUNCY, scale=0).leave(0.04, 0.25, scale=0.6)
        yy += old.cap + 62
    t = 0.85 if old else 0.2
    k.text(k.f["new"], x + pad, yy, z, at="cap", weight=850, track=-0.05, w=s.w - 2 * pad, font="display", color="accent", name="New price").enter(t, 0.55, SPRING, scale=0.55, dy=40).leave(0.04, 0.3)
    if k.f["label"]:
        k.text(k.f["label"], x + pad + 3, y + h - pad + 6, 44, at="last", weight=600, w=w - 2 * pad, name="Label").enter(t + 0.2, 0.6, EXPO, dy=24).leave(0.04, 0.28)


@tpl("countdown", "Countdown", "data", "Numbers tick down inside a sweeping ring, one per second", "timer 3 2 1 start seconds",
     {"from": "5", "label": ""}, 5, ("#FF4B2E", WHITE, "#101114"), ("Barlow Condensed", "Archivo"), settle=1.0)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    n = int(max(1, min(60, number(k.f["from"]).v)))
    n = min(n, max(1, round(k.dur / 0.4)))
    k.dim(0.5)
    step = k.dur / n
    d = k.by(560, 640, 560)
    cy = s.cy - (40 if k.f["label"] else 0)
    k.shape("ellipse", s.cx - d / 2, cy - d / 2, d, d, fill="panel/0.55", stroke="ink/0.25", sw=20, name="Dial").enter(0, 0.35, "out_cubic", scale=0.9).leave(0, 0.25, scale=1.1)
    arc = k.shape("arc", s.cx - d / 2, cy - d / 2, d, d, fill="accent", stroke="accent", sw=20, name="Sweep")
    arc.put("shape.sweep", {"kf": [{"t": 0, "v": 360, "ease": "linear"}, {"t": round(step, 4), "v": 0}], "loop": "repeat"}).leave(0, 0.12)
    for i in range(n):
        q = k.text(str(n - i), s.cx, cy, d * 0.72, align="center", at="mid", weight=800, features=["tnum"], w=d * 0.78, font="display", name=f"Number {n - i}").span(step * i, step)
        q.d["anim_in"] = {"type": "zoom_out", "duration": round(min(0.35, step * 0.4), 3), "ease": EXPO, "params": {"scale": 1.45}}
        q.d["anim_out"] = {"type": "fade", "duration": round(min(0.14, step * 0.2), 3), "params": {}}
    if k.f["label"]:
        k.text(k.f["label"], s.cx, cy + d / 2 + 74, 58, align="center", at="cap", weight=700, name="Label").rise(0.1, 0.7).sink(0, 0.3)


@tpl("rating", "Star Rating", "data", "Stars fill to the exact score beside the number", "stars review score product",
     {"score": "4.6", "label": "from 812 riders"}, 4, ("#FFB400", WHITE, "#13161B"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    v = number(k.f["score"])
    size, pad = k.by(72, 84, 76), 54.0
    num = k.text(k.f["score"], 200, 200, k.by(170, 200, 180), weight=700, track=-0.04, w=600, font="display")
    k.nodes.clear()
    row = size * 5 + size * 0.22 * 4
    side = 1 if k.wide else 0
    lab = 66.0 if k.f["label"] else 0.0
    w = num.w + 56 + row + 2 * pad if side else max(row, num.w) + 2 * pad
    h = max(num.cap, size + lab) + 2 * pad if side else num.cap + 54 + size + lab + 2 * pad
    x, y = s.cx - w / 2, s.cy - h / 2
    k.rect(x, y, w, h, "panel/0.95", 26, name="Card", shadow="float").enter(0, 0.7, EXPO, dy=80).leave(0, 0.35, dy=50)
    a = k.text(k.f["score"], x + pad if side else s.cx, s.cy if side else y + pad, num.size, at="mid" if side else "cap", align="left" if side else "center", weight=700, track=-0.04, features=["tnum"], w=600, font="display", name="Score")
    a.put("text.counter", v.counter(0.2 * k.tf, 1.1 * k.tf, 0, "in_out_cubic")).enter(0.15, 0.5, "smooth").leave(0.05, 0.28)
    sx = x + pad + num.w + 56 if side else s.cx - row / 2
    sy = s.cy - (size + lab) / 2 if side else y + pad + num.cap + 54
    star_row(k, sx, sy, size, v.v, 0.2)
    if k.f["label"]:
        k.text(k.f["label"], sx + 4 if side else s.cx, sy + size + 34, 40, at="cap", align="left" if side else "center", weight=500, color="ink/0.84", w=row, name="Label").enter(0.6, 0.6, EXPO, dy=20).leave(0.05, 0.28)


@tpl("fact_dots", "One in Ten", "data", "A row of ten figures, the counted ones light up", "people ratio fraction share population",
     {"value": "3 in 10", "label": "commute by river"}, 4.5, ("#FFC22E", WHITE, "#101114"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    m = re.search(r"(\d+)\s*(?:in|of|/|out of|din)\s*(\d+)", k.f["value"])
    if m:
        a, b = int(m.group(1)), int(m.group(2))
    else:
        a, b = round(number(k.f["value"]).v / 10), 10
    b = max(1, min(30, b))
    a = max(0, min(a, b))
    k.dim(0.62)
    per = b if (k.wide and b <= 12) or b <= 5 else math.ceil(b / 2) if b <= 20 else 10
    lines = math.ceil(b / per)
    cw = min(k.by(118, 150, 130), s.w / per)
    ph = cw * 1.62
    t = k.text(k.f["value"], s.x0, 0, k.by(170, 180, 160), at="cap", weight=850, track=-0.045, w=s.w, font="display")
    lab = k.text(k.f["label"], s.x0, 0, k.by(62, 64, 58), at="cap", weight=600, track=-0.015, lines=2, lh=1.14, w=s.w) if k.f["label"] else None
    k.nodes[1:] = []
    total = t.cap + (lab.h + 44 if lab else 0) + 84 + ph * lines
    y = s.cy - total / 2
    x = s.x0
    k.text(k.f["value"], x, y, t.size, at="cap", weight=850, track=-0.045, color="accent", w=s.w, font="display", name="Ratio").rise(0, 0.9).sink(0.05, 0.4)
    yy = y + t.cap + 44
    if lab:
        k.text(k.f["label"], x + 2, yy, lab.size, at="cap", weight=600, track=-0.015, lines=2, lh=1.14, w=s.w, name="Label").enter(0.2, 0.8, EXPO, dy=30).leave(0.03, 0.35)
        yy += lab.h
    yy += 62
    one = _circ(12, 5.2, 4.4) + "M12 11 C16.4 11 19 13.8 19 18 L19 25.4 C19 26.6 18.2 27.4 17 27.4 L16.4 27.4 L15.6 35.4 L8.4 35.4 L7.6 27.4 L7 27.4 C5.8 27.4 5 26.6 5 25.4 L5 18 C5 13.8 7.6 11 12 11 Z"
    f = cw * 0.92 / 24
    cells = [(cw * (i % per), ph * (i // per)) for i in range(b)]
    w = cw * per
    k.path(" ".join(move_path(one, f, cx, cy) for cx, cy in cells), x - 8, yy, w, ph * lines, fill="ink/0.3", name="Everyone").enter(0.3, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.35)
    for r in range(lines):
        part = [c for i, c in enumerate(cells) if i < a and i // per == r]
        if part:
            pw = cw * len(part)
            k.path(" ".join(move_path(one, f, cx, 0) for cx, _ in part), x - 8, yy + ph * r, pw, ph, fill="accent", name=f"Counted {r + 1}").enter(0.8 + 0.3 * r, 0.14 * len(part), f"steps({len(part)})", wipe="right", fade=False).leave(0, 0.35)


@tpl("timeline", "Timeline", "data", "Dates light up along a line", "history events years milestones",
     {"items": ["1911=First tram", "1948=Closed", "1996=Track found", "2025=Running again"], "title": ""}, 7, ("#FFB000", WHITE, "#101114"), ("Barlow Condensed", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    items = k.pairs("items", 7)
    n = len(items)
    st = min(0.24, 0.95 / n)
    head = 170.0 if k.f["title"] else 0.0
    if k.wide:
        k.scrim("bottom", 0.84, 0.62)
        y = s.y1 - 218
        col = s.w / n
        if k.f["title"]:
            k.text(k.f["title"], s.x0, y - 92, 76, weight=700, track=-0.01, font="display", name="Heading").rise(0, 0.9).sink(0, 0.35)
        k.line(s.x0, y, s.x1, 4, "ink/0.5", name="Line").enter(0.1, 0.5 + st * n, "in_out_cubic", sx=0, fade=False).leave(0, 0.4, SWIPE, sx=0, fade=False)
        for i, (a, b) in enumerate(items):
            x, at = s.x0 + col * i, 0.2 + st * i
            k.shape("ellipse", x, y - 13, 26, 26, fill="accent", name=f"Point {a}").enter(at, 0.45, SPRING, scale=0).leave(0.03, 0.28, scale=0)
            k.text(a, x, y + 48, 84, at="cap", weight=700, w=col - 40, font="display", name=a).enter(at + 0.08, 0.7, EXPO, dy=36).leave(0.03, 0.3)
            k.text(b, x + 1, y + 146, 38, at="cap", weight=500, lines=2, lh=1.18, w=col - 44, name=f"{a} text").enter(at + 0.15, 0.7, EXPO, dy=30).leave(0.03, 0.3)
        return
    k.dim(0.66)
    pitch = min(210.0, (s.h - head) / n)
    y = s.cy - (head + pitch * (n - 1) + 100) / 2
    if k.f["title"]:
        k.text(k.f["title"], s.x0, y, 100, at="cap", weight=700, font="display", name="Heading").rise(0, 0.9).sink(0, 0.35)
        y += head
    x = s.x0 + 13
    k.vline(x, y + 30, y + pitch * (n - 1) + 30, 4, "ink/0.5", name="Line").enter(0.1, 0.5 + st * n, "in_out_cubic", sy=0, fade=False).leave(0, 0.4, SWIPE, sy=0, fade=False)
    for i, (a, b) in enumerate(items):
        yy, at = y + pitch * i, 0.2 + st * i
        k.shape("ellipse", s.x0, yy + 17, 26, 26, fill="accent", name=f"Point {a}").enter(at, 0.45, SPRING, scale=0).leave(0.03, 0.28, scale=0)
        k.text(a, x + 58, yy + 30, 92, at="mid", weight=700, font="display", name=a).enter(at + 0.08, 0.7, EXPO, dx=40).leave(0.03, 0.3)
        k.text(b, x + 59, yy + 92, 44, at="cap", weight=500, w=s.w - 80, name=f"{a} text").enter(at + 0.15, 0.7, EXPO, dx=40).leave(0.03, 0.3)


# ================================================================================================ callouts (they point at params.target, a fraction of the frame)


def aim(k: Kit) -> tuple[float, float, float]:
    """Target point in design px and the size factor."""
    x, y = _spot(k.p["target"])
    return x * k.dw, y * k.dh, float(k.p.get("size", 1.0))


def away(k: Kit, x: float, y: float) -> tuple[int, int]:
    """Direction from the target towards the roomier side of the frame."""
    return (1 if x < k.dw * 0.5 else -1), (1 if y < k.dh * 0.52 else -1)


@tpl("arrow_label", "Arrow and Note", "callout", "A hand-drawn arrow swings from a note to the thing you mean", "point annotation handwritten explain",
     {"text": "Look at this"}, 4, ("#FFE14D", WHITE, "#101114"), ("Caveat", "Caveat"), params={"target": [0.6, 0.45], "size": 1.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    sx, sy = away(k, tx, ty)
    size = k.by(110, 120, 110) * z
    lx = min(max(tx + sx * 430 * z, s.x0 + 180), s.x1 - 180)
    ly = min(max(ty + sy * 270 * z, s.y0 + 60), s.y1 - 60)
    n = k.text(k.f["text"], lx, ly, size, align="center", at="mid", weight=700, color="accent", shadow="soft", lines=2, lh=0.95, w=620, name="Note")
    if not s.x0 <= n.x0 <= n.x1 <= s.x1:
        k.drop(n)
        lx = min(max(lx, s.x0 + n.w / 2), s.x1 - n.w / 2)
        n = k.text(k.f["text"], lx, ly, size, align="center", at="mid", weight=700, color="accent", shadow="soft", lines=2, lh=0.95, w=620, name="Note")
    n.turn(-4 * sx).enter(0, 0.5, "out_cubic", unit="char", st=0.03, dy=14).leave(0.05, 0.3)
    ax, ay = lx - sx * min(n.w * 0.32, 160), (n.y0 - 26 if sy > 0 else n.y1 + 30)
    ex, ey = tx + sx * 34 * z, ty + sy * 40 * z
    mx, my = ex + (ax - ex) * 0.22, ay + (ey - ay) * 0.28
    x0, y0 = min(ax, ex, mx), min(ay, ey, my)
    a = k.shape("arrow", x0, y0, max(ax, ex, mx) - x0, max(ay, ey, my) - y0, fill="accent", stroke="accent", sw=11 * z, points=[(ax - x0, ay - y0), (mx - x0, my - y0), (ex - x0, ey - y0)], head=4.2, name="Arrow", shadow="soft")
    a.key("shape.trim", [(0.35, [0, 0.02]), (0.95, [0, 1])], "in_out_cubic").enter(0.35, 0.12, "smooth").leave(0, 0.3)


@tpl("circle_mark", "Circled", "callout", "A marker circle is drawn around the target with a short note", "highlight circle annotation attention",
     {"text": "Second seat, left"}, 4, ("#FF3B2F", WHITE, "#101114"), ("Permanent Marker", "Permanent Marker"), params={"target": [0.6, 0.45], "size": 1.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    _sx, sy = away(k, tx, ty)
    w, h = 400 * z, 300 * z
    c = k.shape("circle_mark", tx - w / 2, ty - h / 2, w, h, fill="accent", stroke="accent", sw=12 * z, name="Circle")
    c.key("shape.trim", [(0, [0, 0.01]), (0.75, [0, 1])], "in_out_cubic").leave(0, 0.3)
    if k.f["text"]:
        size = k.by(62, 72, 64) * z
        wd = k.width(k.f["text"], size, font="display", weight=400)
        lx = min(max(tx, s.x0 + wd / 2), s.x1 - wd / 2) if wd < s.w else s.cx
        n = k.text(k.f["text"], lx, ty + sy * (h / 2 + 74 * z), size, align="center", at="mid", weight=400, font="display", shadow="soft", w=s.w, name="Note")
        n.turn(-3).enter(0.45, 0.6, EXPO, dy=30 * sy).leave(0.05, 0.28)


@tpl("marker_text", "Highlighter", "callout", "A paper strip with one phrase swiped by a highlighter", "underline mark article phrase document",
     {"text": "Tenants may keep one goat per balcony", "highlight": "one goat"}, 4.5, ("#FFE600", INK, "#FBFAF6"), ("DM Serif Display", "Inter"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad = 60.0
    z = k.by(88, 84, 80)
    kw: D = {"weight": 400, "lines": k.by(3, 6, 5), "lh": 1.24, "w": k.by(min(s.w, 1240), s.w, s.w) - 2 * pad, "font": "display", "name": "Text"}
    q = k.text(k.f["text"], s.x0 + pad, s.cy, z, at="mid", **kw)
    k.drop(q)
    w, h = q.w + 2 * pad, q.h + 2 * 66
    x, y = s.cx - w / 2, s.cy - h / 2
    k.rect(x, y, w, h, "panel", 4, name="Paper", shadow="float").enter(0, 0.7, EXPO, dy=80, rot=-2).leave(0, 0.35, dy=60)
    q = k.text(k.f["text"], x + pad, s.cy, z, at="mid", **kw)
    k.nodes.pop()
    for i, b in enumerate(marks(q, k.f["highlight"])):
        d = f"M4 {b.h * 0.1:.1f} L{b.w + 14:.1f} 0 L{b.w + 22:.1f} {b.h * 0.94:.1f} L0 {b.h + 14:.1f} Z"
        k.path(d, b.x0 - 11, b.y0 - 4, b.w + 22, b.h + 18, fill="accent", name=f"Highlighter {i + 1}").enter(0.65 + 0.3 * i, 0.5, "in_out_cubic", wipe="right", fade=False).leave(0.03, 0.3, dy=50)
    k.nodes.append(q.enter(0.15, 0.6, "smooth").leave(0.03, 0.3, dy=50))


@tpl("tooltip", "Tooltip", "callout", "A pulsing dot opens a small bubble with a label", "info hint product feature label bubble",
     {"title": "Spare fuse", "text": "Behind the left panel"}, 4.5, ("#1E6BFF", WHITE, "#14171C"), ("Outfit", "Outfit"), params={"target": [0.6, 0.55], "size": 1.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    up = ty > s.y0 + 330 * z
    sg = -1 if up else 1
    pad = 34.0 * z
    a = k.text(k.f["title"], 200, 200, 48 * z, at="cap", weight=700, track=-0.01, w=s.w - 2 * pad, font="display")
    b = k.text(k.f["text"], 200, 200, 36 * z, at="cap", weight=400, lines=3, lh=1.25, w=min(620 * z, s.w - 2 * pad)) if k.f["text"] else None
    k.nodes.clear()
    w = max(a.w, b.w if b else 0) + 2 * pad
    h = a.cap + (b.h + 26 * z if b else 0) + 2 * pad
    x = min(max(tx - w / 2, s.x0 * 0.6), k.dw - s.x0 * 0.6 - w)
    tip, base = ty + sg * 40 * z, ty + sg * 70 * z
    y = base - h if up else base
    px = min(max(tx, x + 50 * z), x + w - 50 * z)
    k.shape("ellipse", tx - 44 * z, ty - 44 * z, 88 * z, 88 * z, fill="clear", stroke="accent", sw=5 * z, name="Pulse").put("transform.scale", {"expr": "0.35 + 0.65*fract(t*0.7)", "value": 1}).put("opacity", {"expr": "1 - fract(t*0.7)"})
    k.nodes[-1].free = True
    k.shape("ellipse", tx - 17 * z, ty - 17 * z, 34 * z, 34 * z, fill="accent", stroke="#FFFFFF", sw=5 * z, name="Dot").enter(0, 0.45, SPRING, scale=0).leave(0, 0.25, scale=0)
    hw = 22 * z
    d = _round_box(x - x, 0, w, h, 18 * z)
    ax = px - x
    d += f" M{ax - hw:.1f} {h - 1 if up else 1:.1f} L{ax:.1f} {(tip - y):.1f} L{ax + hw:.1f} {h - 1 if up else 1:.1f} Z"
    n = k.path(d, x, y, w, h, fill="panel", name="Bubble", shadow="float").about(px, tip)
    n.enter(0.22, 0.6, SPRING, scale=0.2).leave(0.03, 0.28, scale=0.6)
    k.text(k.f["title"], x + pad, y + pad, 48 * z, at="cap", weight=700, track=-0.01, w=s.w - 2 * pad, font="display", name="Title").enter(0.42, 0.55, EXPO, dy=20).leave(0.06, 0.2)
    if b:
        k.text(k.f["text"], x + pad, y + pad + a.cap + 26 * z, 36 * z, at="cap", weight=400, lines=3, lh=1.25, color="ink/0.86", w=min(620 * z, s.w - 2 * pad), name="Text").enter(0.5, 0.55, EXPO, dy=20).leave(0.06, 0.2)


@tpl("magnifier", "Magnifier", "callout", "A lens grows over the target and enlarges the picture inside it", "zoom loupe detail enlarge inspect",
     {"text": "Hairline crack"}, 4.5, ("#FFFFFF", WHITE, "#101114"), ("Manrope", "Manrope"), params={"target": [0.6, 0.42], "size": 1.0, "zoom": 2.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    r, zoom = 190.0 * z, max(1.05, float(k.p["zoom"]))
    u = k.u
    m: D = {"type": "ellipse", "x": round(tx / k.dw, 5), "y": round(ty / k.dh, 5), "w": round(2 * r / zoom / k.dw, 5), "h": round(2 * r / zoom / k.dh, 5)}
    lens = k.layer("adjustment", "Enlarged picture", masks=[m], transform={"x": round(tx * u, 2), "y": round(ty * u, 2), "anchor": [m["x"], m["y"]]})
    lens.key("transform.scale", [(0, 0.05), (0.75, zoom), (-0.35, zoom, "in_cubic"), (-0.02, 0.05)], SPRING)
    ring = k.shape("ellipse", tx - r, ty - r, 2 * r, 2 * r, fill="clear", stroke="accent", sw=13 * z, name="Lens ring")
    ring.key("transform.scale", [(0, 0.05 / zoom), (0.75, 1), (-0.35, 1, "in_cubic"), (-0.02, 0.05 / zoom)], SPRING)
    sx, sy = away(k, tx, ty)
    q = r + 7 * z
    hx, hy = tx + sx * q * 0.7071, ty + sy * q * 0.7071
    ln, th = 150 * z, 34 * z
    hd = k.rect(hx, hy - th / 2, ln, th, "accent", th / 2, pivot="l", name="Handle").turn(45 if sx * sy > 0 else 135 if sy > 0 else -45)
    if sx < 0 and sy < 0:
        hd.turn(-135)
    hd.enter(0.3, 0.5, EXPO, sx=0, fade=False).leave(0.1, 0.25, sx=0, fade=False)
    hd.x0, hd.x1, hd.y0, hd.y1 = min(hx, hx + sx * ln * 0.7), max(hx, hx + sx * ln * 0.7), min(hy, hy + sy * ln * 0.7), max(hy, hy + sy * ln * 0.7)
    if k.f["text"]:
        lx, ly = hx + sx * (ln * 0.7071 + 34 * z), hy + sy * (ln * 0.7071 + 8 * z)
        k.label(k.f["text"], min(max(lx, s.x0), s.x1), min(max(ly, s.y0 + 40), s.y1 - 40), 46 * z, fill="panel/0.94", weight=700, align="left" if sx > 0 else "right", r=14, px=30 * z, h=88 * z, name="Label").enter(0.55, 0.6, EXPO, dx=-40 * sx).leave(0.1, 0.25)


@tpl("key_press", "Keyboard Keys", "callout", "Keys are pressed one by one with what they do beside them", "shortcut keyboard tutorial software hotkey",
     {"text": "Undo the last cut", "keys": ["cmd", "Z"]}, 4, ("#FFFFFF", WHITE, "#15181D"), ("Inter", "Inter"), keep=("keys",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    names = {"cmd": "\u2318", "command": "\u2318", "shift": "\u21e7", "alt": "\u2325", "option": "\u2325", "ctrl": "\u2303", "control": "\u2303", "enter": "\u21b5", "return": "\u21b5", "up": "\u2191", "down": "\u2193", "left": "\u2190", "right": "\u2192", "tab": "\u21e5", "backspace": "\u232b", "delete": "\u232b"}
    keys = [str(x) for x in k.items("keys", 5)]
    if len(keys) == 1 and "+" in keys[0] and len(keys[0]) > 1:
        keys = [q.strip() for q in keys[0].split("+")]
    keys = [names.get(q.lower(), q) for q in keys]
    h, gap, lip = k.by(136, 144, 136), 20.0, 14.0
    ws = [max(h, min(k.width(q, h * 0.44, weight=600), s.w * 0.8) + h * 0.6) for q in keys]
    row = sum(ws) + gap * (len(ws) - 1)
    if row > s.w - 88:
        f = (s.w - 88) / row
        h, gap, ws, row = h * f, gap * f, [q * f for q in ws], row * f
    text = k.f["text"]
    side = k.wide and bool(text)
    tw = k.width(text, 56, weight=600, track=-0.02) if text else 0
    pad = 44.0
    if side and row + tw + 60 + 2 * pad > s.w:
        side = False
    w = (row + (56 + tw if side else 0)) + 2 * pad if side else max(row, min(tw, s.w - 2 * pad)) + 2 * pad
    ph = h + lip + 2 * pad + (0 if side or not text else 104)
    x, y = s.cx - w / 2, s.y1 - ph
    k.rect(x, y, w, ph, "panel/0.92", 30, name="Panel", shadow="float").enter(0, 0.65, EXPO, dy=90).leave(0, 0.36, "out_quart", dy=80)
    kx = x + pad if side else s.cx - row / 2
    out: D = {"dy": 60}
    d = ""
    xs = []
    for q in ws:
        xs.append(kx)
        d += _round_box(kx - xs[0], 0, q, h, 24) + " "
        kx += q + gap
    k.path(d, xs[0], y + pad + lip, row, h, fill=shade(k.accent, -0.42), name="Key sides").enter(0.1, 0.65, EXPO, dy=70).leave(0.03, 0.3, **out)
    for i, (q, cw) in enumerate(zip(keys, ws, strict=True)):
        n = k.label(q, xs[i], y + pad + h / 2, h * 0.44, fill="accent", weight=600, minw=cw, h=h, px=10, r=24, w=cw, name=f"Key {q}")
        ny, t = n.d["transform"]["y"] / k.u, 0.7 + 0.16 * i
        n.key("transform.y", [(t, ny), (t + 0.09, ny + lip * 0.85, "hold"), (1.16 + 0.05 * i, ny + lip * 0.85, "out_cubic"), (1.4 + 0.05 * i, ny)], "out_cubic", px=True)
        n.enter(0.1, 0.65, EXPO, dy=70).leave(0.03, 0.3, **out)
    if text:
        kw: D = {"weight": 600, "track": -0.02, "name": "Text"}
        n = k.text(text, xs[-1] + ws[-1] + 56, y + ph / 2, 56, at="mid", w=tw + 10, **kw) if side else k.text(text, s.cx, y + ph - pad - 8, 56, align="center", at="last", w=min(max(tw + 4, row), s.w - 2 * pad), **kw)
        n.enter(0.3, 0.7, EXPO, dx=40 if side else 0, dy=0 if side else 30).leave(0.05, 0.28, **out)


@tpl("pointer_line", "Leader Line", "callout", "A thin line runs from the target to a title and detail", "spec product technical label annotation",
     {"title": "Ash handle", "text": "Turned by hand, oiled twice"}, 5, ("#FFFFFF", WHITE, "#101114"), ("Sora", "Manrope"), params={"target": [0.55, 0.5], "size": 1.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    sx = 1 if tx < k.dw * 0.5 else -1
    sy = -1 if ty > s.y0 + 260 * z else 1
    a = k.text(k.f["title"], 0, 0, 58 * z, weight=700, track=-0.025, w=s.w * 0.7, font="display")
    b = k.text(k.f["text"], 0, 0, 36 * z, weight=500, lines=2, lh=1.25, w=min(560 * z, s.w * 0.7)) if k.f["text"] else None
    k.nodes.clear()
    w = max(a.w, b.w if b else 0, 200 * z)
    reach = k.by(170, 110, 130) * z
    ex, ey = tx + sx * reach, ty + sy * reach
    end = ex + sx * w
    if not s.x0 * 0.6 <= end <= k.dw - s.x0 * 0.6:
        end = min(max(end, s.x0 * 0.6), k.dw - s.x0 * 0.6)
        ex = end - sx * w
    x0, y0 = min(tx, ex, end), min(ty, ey)
    k.scrim("top" if ey < k.dh / 2 else "bottom", 0.5, 0.6)
    d = f"M{tx - x0:.1f} {ty - y0:.1f} L{ex - x0:.1f} {ey - y0:.1f} L{end - x0:.1f} {ey - y0:.1f}"
    k.path(d, x0, y0, max(tx, ex, end) - x0, abs(ty - ey), stroke="accent", sw=3.5 * z, name="Line").key("shape.trim", [(0.15, [0, 0]), (0.85, [0, 1])], "in_out_cubic").leave(0, 0.3)
    k.shape("ellipse", tx - 28 * z, ty - 28 * z, 56 * z, 56 * z, fill="accent/0.28", stroke="accent", sw=3 * z, name="Halo").enter(0, 0.5, SPRING, scale=0).leave(0, 0.25, scale=0)
    k.shape("ellipse", tx - 10 * z, ty - 10 * z, 20 * z, 20 * z, fill="accent", name="Dot").enter(0, 0.4, SPRING, scale=0).leave(0, 0.25, scale=0)
    lx = min(ex, end)
    k.text(k.f["title"], lx, ey - 24 * z, 58 * z, weight=700, track=-0.025, w=s.w * 0.7, font="display", shadow="soft", name="Title").enter(0.6, 0.8, EXPO, dy=36).leave(0.06, 0.3)
    if b:
        k.text(k.f["text"], lx, ey + 30 * z, 36 * z, at="cap", weight=500, lines=2, lh=1.25, w=min(560 * z, s.w * 0.7), shadow="soft", name="Text").enter(0.68, 0.8, EXPO, dy=-28).leave(0.06, 0.3)


@tpl("focus_box", "Focus Box", "callout", "Corner marks lock onto the target like autofocus", "camera focus detect scan tracking object",
     {"text": "Bearing, worn"}, 4, ("#FFD60A", INK, "#101114"), ("Archivo", "Archivo"), params={"target": [0.6, 0.45], "size": 1.0, "w": 420, "h": 320})  # fmt: skip
def _(k: Kit) -> None:
    tx, ty, z = aim(k)
    w, h = float(k.p["w"]) * z, float(k.p["h"]) * z
    a = min(w, h) * 0.2
    d = f"M0 {a} L0 0 L{a} 0 M{w - a} 0 L{w} 0 L{w} {a} M{w} {h - a} L{w} {h} L{w - a} {h} M{a} {h} L0 {h} L0 {h - a}"
    n = k.path(d, tx - w / 2, ty - h / 2, w, h, stroke="accent", sw=8 * z, cap="butt", join="miter", name="Corners")
    n.enter(0, 0.7, "linear", fade=False, scale=[[0, 1.7, "out_cubic"], [0.45, 0.93, "in_out_sine"], [0.7, 1.05, "in_out_sine"], [1, 1]], opacity=[[0, 0], [0.2, 1]]).leave(0, 0.3, scale=1.2)
    if k.f["text"]:
        top = ty - h / 2 - 48 * z > k.safe.y0
        k.label(k.f["text"], tx - w / 2 - 4 * z, ty - h / 2 - 46 * z if top else ty + h / 2 + 46 * z, 38 * z, fill="accent", weight=700, px=18 * z, h=60 * z, name="Label").enter(0.45, 0.5, EXPO, dx=-30).leave(0.05, 0.25)


@tpl("spotlight", "Spotlight", "callout", "Everything dims except a circle around the target", "focus dim highlight attention vignette",
     {"text": "Watch the left hand"}, 4.5, ("#FFFFFF", WHITE, "#07080A"), ("Manrope", "Manrope"), params={"target": [0.6, 0.45], "size": 1.0})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    r = 230.0 * z
    m: D = {"type": "ellipse", "x": round(tx / k.dw, 5), "y": round(ty / k.dh, 5), "invert": True, "feather": round(5 * k.u, 2)}
    for q, full in (("w", k.dw), ("h", k.dh)):
        v = 2 * r / full
        m[q] = {"kf": [{"t": 0, "v": round(v * 3.2, 5), "ease": QUINT}, {"t": round(0.95 * k.tf, 4), "v": round(v, 5)}]}
    n = k.rect(0, 0, k.dw, k.dh, "panel/0.74", name="Dimmed surroundings")
    n.fixed = n.free = True
    n.put("masks", [m]).enter(0, 0.4, "smooth").leave(0, 0.35, "smooth")
    k.settle = max(k.settle, 0.95)
    if k.f["text"]:
        sy = 1 if ty + r + 150 * z < s.y1 else -1
        size = k.by(64, 68, 64) * z
        wd = min(k.width(k.f["text"], size, weight=700, track=-0.02), s.w)
        lx = min(max(tx, s.x0 + wd / 2), s.x1 - wd / 2)
        k.text(k.f["text"], lx, ty + sy * (r + 78 * z), size, align="center", at="mid", weight=700, track=-0.02, w=s.w, name="Text").enter(0.45, 0.8, EXPO, dy=40 * sy).leave(0, 0.3)


@tpl("step_badge", "Numbered Point", "callout", "A number lands on the target and its label slides out", "step number tutorial label point",
     {"text": "Loosen this first", "number": "1"}, 4, ("#FF4B2E", WHITE, "#14171C"), ("Outfit", "Outfit"), params={"target": [0.45, 0.5], "size": 1.0}, keep=("number",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    tx, ty, z = aim(k)
    r = 52.0 * z
    size = 48 * z
    sx = 1 if tx < k.dw * 0.5 or tx + k.width(k.f["text"], size, weight=600) + r + 74 * z < s.x1 else -1
    room = (s.x1 - tx if sx > 0 else tx - s.x0) - r - 74 * z
    wd = min(k.width(k.f["text"], size, weight=600), room) + r + 74 * z
    x0 = tx if sx > 0 else tx - wd
    p = k.rect(x0, ty - r * 0.86, wd, r * 1.72, "panel", r * 0.86, pivot="l" if sx > 0 else "r", name="Label pill", shadow="float")
    p.key("shape.w", [(0.3, r), (0.9, wd)], SWIPE, px=True).enter(0.25, 0.1, "smooth").leave(0.05, 0.35, SWIPE, wipe="right" if sx > 0 else "left", fade=False)
    n = k.text(k.f["text"], x0 + r + 34 * z if sx > 0 else x0 + 40 * z, ty, size, at="mid", weight=600, w=room + 4, name="Text")
    n.enter(0.55, 0.65, EXPO, dx=-40 * sx).leave(0.18, 0.2)
    k.label(k.f["number"], tx, ty, 60 * z, fill="accent", align="center", weight=700, px=6, minw=2 * r, h=2 * r, r=r, border=("#FFFFFF", 6 * z), font="display", name="Number").enter(0, 0.55, SPRING, scale=0).leave(0, 0.28, scale=0.3)


# ================================================================================================ social (generic shapes, no platform logos)


def _tap(k: Kit, x: float, y: float, t: float, size: float = 76) -> Node:
    """A pointer that flies in, presses at time t with its tip on x, y, and leaves."""
    d, _sw = ICONS["cursor"]
    n = k.path(d, x - 4.5 / 24 * size, y - 2 / 24 * size, size, size, k=size / 24, fill="#FFFFFF", stroke="#111214", sw=4, name="Pointer", shadow="soft")
    n.free = True
    t_ = n.d["transform"]
    px, py = t_["x"] / k.u, t_["y"] / k.u
    n.key("transform.x", [(t - 0.75, px + 190), (t - 0.1, px), (t + 0.35, px, "in_cubic"), (t + 0.8, px + 150)], "out_quart", px=True)
    n.key("transform.y", [(t - 0.75, py + 230), (t - 0.1, py), (t + 0.35, py, "in_cubic"), (t + 0.8, py + 190)], "out_quart", px=True)
    n.key("transform.scale", [(t - 0.06, 1.0), (t + 0.02, 0.82, "out_cubic"), (t + 0.22, 1.0)], "out_quad")
    n.key("opacity", [(t - 0.75, 0), (t - 0.5, 1), (t + 0.4, 1), (t + 0.75, 0)], "linear")
    return n


def _press(n: Node, t: float) -> Node:
    return n.key("transform.scale", [(t - 0.05, 1.0), (t + 0.05, 0.93, "out_cubic"), (t + 0.4, 1.0)], "out_quad")


def _flip_at(n: Node, t: float, show: bool) -> Node:
    """Hard switch: visible only before or after t."""
    return n.key("opacity", [(0, 0.0 if show else 1.0, "hold"), (t, 1.0 if show else 0.0)])


@tpl("subscribe", "Subscribe Button", "social", "A pointer presses the button, it switches state and the bell rings", "button click follow channel video",
     {"button": "Subscribe", "done": "Subscribed"}, 4, ("#F0322B", WHITE, "#2A2D33"), ("Outfit", "Outfit"), keep=("done",), at="lower_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = k.by(124, 140), k.by(56, 62)
    f = min(1.0, (s.w - 180) / max(k.width(q, z, weight=700) for q in (k.f["button"], k.f["done"])))
    h, z, t = max(80.0, h * f), z * f, 1.05
    a = k.label(k.f["button"], s.cx, s.cy, z, fill="accent", align="center", weight=700, px=58, h=h, r=h / 2, shadow=None, name="Button")
    dw = k.width(k.f["done"], z, weight=600)
    bw = 48 + z + 26 + dw + 56
    p = k.rect(s.cx - bw / 2, s.cy - h / 2, bw, h, "panel", h / 2, name="Pressed button")
    b = k.text(k.f["done"], s.cx - bw / 2 + 48 + z + 26, s.cy, z, at="mid", weight=600, w=dw + 20, name="Pressed text")
    bell = k.icon("bell", s.cx - bw / 2 + 48 + z / 2, s.cy, z * 0.98, "ink", name="Bell")
    a.enter(0, 0.6, SPRING, scale=0.5).leave(0, 0.05)
    _flip_at(a, t + 0.05, False)
    for n in (a, p, b):
        _press(n.about(s.cx, s.cy), t)
    for n in (p, b):
        _flip_at(n, t + 0.05, True).leave(0, 0.32, scale=0.8)
    bell.put("transform.anchor", [0.5, 0.1]).put("transform.y", round(bell.d["transform"]["y"] - 0.4 * z * 0.98 * k.u, 2))
    bell.key("opacity", [(t + 0.05, 0), (t + 0.2, 1)]).key("transform.rotation", [(t + 0.25, 0), (t + 0.35, 24), (t + 0.5, -19), (t + 0.65, 12), (t + 0.8, -6), (t + 0.95, 0)], "in_out_sine").leave(0, 0.32, scale=0.8)
    r = k.rect(a.x0, a.y0, a.w, h, "clear", h / 2, stroke="accent", sw=6, name="Ripple")
    r.free = True
    r.key("transform.scale", [(t, 1.0), (t + 0.5, 1.28)], "out_cubic").key("opacity", [(0, 0, "hold"), (t, 0.9, "linear"), (t + 0.5, 0)])
    k.nodes.insert(0, k.nodes.pop())
    _tap(k, s.cx + a.w * 0.2, s.cy + h * 0.1, t)


@tpl("like_follow", "Like and Follow", "social", "The heart fills with a burst, then the follow button is pressed", "heart like follow button creator",
     {"name": "@saltandpine", "button": "Follow", "done": "Following", "count": "1,204"}, 4, ("#FF2E55", INK, "#FFFFFF"), ("Outfit", "Outfit"), keep=("button", "done"), at="lower_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = 150.0, 44.0
    bw = max(k.width(k.f["button"], z, weight=700), k.width(k.f["done"], z, weight=700)) + 76
    nw = max(k.width(k.f["name"], z, weight=700), 120)
    hw = 70 + (k.width(k.f["count"], z, weight=600) + 20 if k.f["count"] else 0)
    w = 44 + nw + 44 + bw + 44 + hw + 48
    f = min(1.0, s.w / w)
    h, z, bw, nw, hw, w = h * f, z * f, bw * f, nw * f, hw * f, w * f
    x, y = s.cx - w / 2, s.cy
    k.rect(x, y - h / 2, w, h, "panel", h / 2, name="Bar", shadow="float").enter(0, 0.65, SPRING, scale=0.7, dy=60).leave(0, 0.32, dy=60)
    out: D = {"dy": 60}
    k.text(k.f["name"], x + 50 * f, y, z, at="mid", weight=700, w=nw + 20, name="Name").enter(0.2, 0.6, EXPO, dx=-30).leave(0.02, 0.28, **out)
    bx, bh = x + 50 * f + nw + 44 * f, h * 0.58
    t1, t2 = 0.8, 1.3
    a = k.label(k.f["button"], bx + bw / 2, y, z * 0.92, fill="ink", color="panel", align="center", weight=700, minw=bw, h=bh, px=10, r=bh / 2, w=bw, name="Follow button")
    b = k.label(k.f["done"], bx + bw / 2, y, z * 0.92, fill="ink/0.12", color="ink", align="center", weight=700, minw=bw, h=bh, px=10, r=bh / 2, w=bw, name="Following button")
    a.enter(0.26, 0.5, SPRING, scale=0.6).leave(0, 0.05)
    for n in (a, b):
        _press(n, t2)
    _flip_at(a, t2 + 0.05, False)
    _flip_at(b, t2 + 0.05, True).leave(0.02, 0.28, **out)
    cx, hs = bx + bw + 44 * f + 34 * f, 62 * f
    e = k.icon("heart", cx, y, hs, "ink", name="Heart outline").enter(0.32, 0.5, SPRING, scale=0.5).leave(0, 0.05)
    _flip_at(e, t1 + 0.04, False)
    g = k.icon("heart", cx, y, hs, "accent", solid=True, name="Heart")
    g.key("opacity", [(0, 0, "hold"), (t1, 1)]).key("transform.scale", [(t1, 0.3), (t1 + 0.55, 1.0)], "spring(260,14)").leave(0.02, 0.28, **out)
    d = " ".join(_circ(50 + math.cos(i * math.tau / 8) * 44, 50 + math.sin(i * math.tau / 8) * 44, 4.6) for i in range(8))
    q = k.path(d, cx - hs, y - hs, 2 * hs, 2 * hs, k=2 * hs / 100, fill="accent", name="Burst")
    q.free = True
    q.key("transform.scale", [(t1 + 0.03, 0.35), (t1 + 0.55, 1.05)], "out_quart").key("opacity", [(0, 0, "hold"), (t1 + 0.03, 1, "in_cubic"), (t1 + 0.55, 0)])
    if k.f["count"]:
        v = number(k.f["count"])
        c = k.text(k.f["count"], cx + 52 * f, y, z, at="mid", weight=600, features=["tnum"], w=hw, name="Count")
        c.put("text.counter", {**v.counter(t1 * k.tf, 0.3 * k.tf, v.v - 1 if not v.decimals else v.v, "linear")}).enter(0.34, 0.5, "smooth", dx=20).leave(0.02, 0.28, **out)


@tpl("comment_bubble", "Comment Bubble", "social", "A viewer comment pops up with avatar, text and likes", "reply comment question viewer sticker",
     {"text": "Does it still work in the rain?", "name": "tide.runner", "likes": "318"}, 4.5, ("#FF7A45", INK, "#FFFFFF"), ("Outfit", "Outfit"), at="upper_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad, av = 44.0, 100.0
    w = k.by(900, s.w, 860)
    tx = pad + av + 30
    q = k.text(k.f["text"], 0, 0, k.by(52, 58, 54), at="cap", weight=600, lines=4, lh=1.2, w=w - tx - pad)
    k.nodes.clear()
    w = max(min(w, tx + q.w + pad), 560)
    head = 62.0 if k.f["name"] else 0.0
    h = max(2 * pad + head + q.h + (72 if k.f["likes"] else 6), av + 2 * pad)
    x, y = s.cx - w / 2, s.cy - h / 2
    r = 40.0
    d = _round_box(0, 0, w, h, r) + f" M{pad + 10:.1f} {h - 2:.1f} L{pad + 6:.1f} {h + 42:.1f} L{pad + 74:.1f} {h - 2:.1f} Z"
    k.path(d, x, y, w, h, fill="panel", name="Bubble", shadow="float").about(x + pad, y + h + 40).enter(0, 0.65, SPRING, scale=0.25).leave(0, 0.3, scale=0.6)
    k.label(initials(k.f["name"] or "A")[:1], x + pad, y + pad + av / 2, 50, fill="accent", weight=700, minw=av, h=av, r=av / 2, px=6, name="Avatar").enter(0.18, 0.5, SPRING, scale=0).leave(0.05, 0.22)
    yy = y + pad
    if k.f["name"]:
        k.text(k.f["name"], x + tx, yy + 2, 36, at="cap", weight=500, color="ink/0.66", w=w - tx - pad, name="Name").enter(0.26, 0.55, EXPO, dx=-24).leave(0.05, 0.22)
        yy += head
    q = k.text(k.f["text"], x + tx, yy, k.by(52, 58, 54), at="cap", weight=600, lines=4, lh=1.2, w=w - tx - pad, name="Comment").enter(0.34, 0.6, EXPO, dx=-24).leave(0.05, 0.22)
    if k.f["likes"]:
        ly = q.last + 56
        k.icon("heart", x + tx + 16, ly, 34, "accent", solid=True, name="Heart").enter(0.7, 0.5, BOUNCY, scale=0).leave(0.05, 0.22)
        k.text(k.f["likes"], x + tx + 46, ly, 34, at="mid", weight=500, color="ink/0.66", w=300, name="Likes").enter(0.72, 0.5, "smooth").leave(0.05, 0.22)


@tpl("notification", "Notification", "social", "A banner drops from the top edge and rests", "alert toast message banner phone",
     {"title": "Ferry 14 delayed", "text": "New departure 18:25 from pier 3", "app": "Harbour", "time": "now"}, 4, ("#1E6BFF", INK, "#F7F8FA"), ("Inter", "Inter"), at="top", keep=("time",), params={"icon": "bell"})  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    w = k.by(860, s.w, s.w)
    pad, ic = 34.0, 104.0
    tx = pad + ic + 28
    body = k.text(k.f["text"], 0, 0, 38, at="cap", weight=400, lines=2, lh=1.26, w=w - tx - pad) if k.f["text"] else None
    k.nodes.clear()
    top = 50.0 if k.f["app"] else 0.0
    h = max(2 * pad + 8 + top + 32 + (body.h + 24 if body else 0), ic + 2 * pad)
    x, y = s.cx - w / 2, s.cy - h / 2
    fly: D = {"dy": -(h + 260)}
    ns = [k.rect(x, y, w, h, "panel/0.97", 40, name="Banner", shadow="float")]
    ns.append(k.rect(x + pad, y + h / 2 - ic / 2, ic, ic, "accent", 26, name="App icon"))
    ns.append(k.icon(k.p["icon"], x + pad + ic / 2, y + h / 2, 58, on(k.accent)))
    yy = y + (h - (8 + top + 32 + (body.h + 24 if body else 0))) / 2 + 4
    if k.f["app"]:
        ns.append(k.text(k.f["app"], x + tx, yy, 30, at="cap", weight=500, color="ink/0.64", w=w - tx - pad - 140, name="App"))
        if k.f["time"]:
            ns.append(k.text(k.f["time"], x + w - pad - 6, yy, 30, align="right", at="cap", weight=400, color="ink/0.64", w=160, name="Time"))
        yy += top
    ns.append(k.text(k.f["title"], x + tx, yy, 42, at="cap", weight=650, track=-0.015, w=w - tx - pad, name="Title"))
    if body:
        ns.append(k.text(k.f["text"], x + tx, yy + 32 + 24, 38, at="cap", weight=400, lines=2, lh=1.26, color="ink/0.86", w=w - tx - pad, name="Text"))
    for n in ns:
        n.enter(0, 0.85, "spring(150,19)", fade=False, **fly).leave(0, 0.42, "out_quart", fade=False, **fly)


@tpl("search_bar", "Search Bar", "social", "A query is typed and suggestions drop down", "google type query search question intro",
     {"query": "how to fix a wooden boat", "suggestions": ["how to fix a wooden boat in winter", "how to fix a wooden boat hull"]}, 5, ("#1E6BFF", INK, "#FFFFFF"), ("Inter", "Inter"), at="center", optional=("suggestions",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    w, h = k.by(1120, s.w, s.w), k.by(116, 124)
    x = s.cx - w / 2
    sug = k.items("suggestions", 4)
    row = 84.0
    ph = row * len(sug) + 40 if sug else 0
    y = s.cy - (h + (ph + 16 if sug else 0)) / 2
    k.rect(x, y, w, h, "panel", h / 2, name="Field", shadow="float").enter(0, 0.7, EXPO, sx=0.35).leave(0, 0.35, dy=30)
    k.icon("search", x + h * 0.56, y + h / 2, 56, "ink/0.6").enter(0.2, 0.4, "smooth").leave(0.03, 0.28)
    q = k.f["query"]
    t0, secs = 0.45, min(1.1, 0.045 * len(q) + 0.2)
    n = k.text(q, x + h * 1.05, y + h / 2, k.by(50, 50), at="mid", weight=450, track=-0.01, w=w - h * 1.6, name="Query")
    n.put("text.typewriter", {"cps": round(len(q) / (secs * k.tf), 2), "start": round(t0 * k.tf, 3), "cursor": True}).enter(0.25, 0.2, "smooth").leave(0.03, 0.28)
    done = t0 + secs
    k.settle = max(k.settle, done)
    if sug:
        py = y + h + 16
        k.rect(x, py, w, ph, "panel", 34, pivot="t", name="Suggestions", shadow="float").enter(done - 0.35, 0.55, EXPO, wipe="down", dy=-20).leave(0.02, 0.3, dy=30)
        d = " ".join(move_path(ICONS["search"][0], 34 / 24, 0, row * i) for i in range(len(sug)))
        k.path(d, x + h * 0.56 - 17, py + 20 + row / 2 - 17, 34, row * (len(sug) - 1) + 34, stroke="ink/0.45", sw=3, name="Row icons").enter(done - 0.1, 0.4, "smooth").leave(0.05, 0.25)
        kw: D = {"weight": 650, "w": w - h * 1.5}
        for i, r in enumerate(sug):
            same = len(q) if r.lower().startswith(q.lower()) else 0
            m = k.text(r, x + h * 1.05, py + 20 + row * i + row / 2, 40, at="mid", name=f"Suggestion {i + 1}", spans=[{"start": 0, "end": same, "weight": 400}] if same else [], **kw)
            m.enter(done - 0.12 + 0.07 * i, 0.5, EXPO, dy=-18).leave(0.05, 0.25)


@tpl("chat", "Chat Messages", "social", "Messages arrive one by one, yours on the right", "text message conversation bubbles story",
     {"messages": ["Did you take the ladder?", "> Which ladder", "The one you are standing on", "> Ah"]}, 7, ("#1E6BFF", INK, "#ECEEF1"), ("Inter", "Inter"), settle=0.55)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    msgs = [(m.lstrip("> ").strip(), m.lstrip().startswith(">")) for m in (str(q) for q in k.items("messages", 8))]
    w = k.by(980, s.w, 900)
    x0, x1 = s.cx - w / 2, s.cx + w / 2
    z, px, py = k.by(46, 52, 48), 36.0, 27.0
    hs: list[float] = []
    gaps = [0.0] + [14.0 if msgs[i][1] == msgs[i - 1][1] else 28.0 for i in range(1, len(msgs))]
    for _ in range(8):
        hs = []
        for m, _mine in msgs:
            n = k.text(m, 0, 0, z, weight=450, lines=4, lh=1.24, w=w * 0.74)
            hs.append(n.h + 2 * py)
            k.drop(n)
        if sum(hs) + sum(gaps) <= s.h * 0.96:
            break
        z *= 0.9
    y = s.cy - (sum(hs) + sum(gaps)) / 2
    st = 0.5
    for i, ((m, mine), h) in enumerate(zip(msgs, hs, strict=True)):
        y += gaps[i]
        x = x1 if mine else x0
        n = k.label(m, x, y + h / 2, z, fill="accent" if mine else "panel", color=on(k.accent) if mine else "ink", align="right" if mine else "left", weight=450, lines=4, lh=1.24, w=w * 0.74, px=px, h=h, r=38, name=f"Message {i + 1}", shadow=None)
        if mine:  # wrapped lines still read from the left
            n.d["text"]["align"] = "left"
        n.about(x, y + h).enter(0.05 + st * i, 0.5, SPRING, scale=0.55, dy=36).leave(0.02 * (len(msgs) - i), 0.3, dy=-24)
        y += h


@tpl("post_card", "Post Card", "social", "A short post with avatar, handle, text and counts", "tweet thread quote social post card",
     {"text": "Bought a lighthouse. It came with a goat. The goat was not in the listing.", "name": "Mirela Stan", "handle": "@mirela", "time": "8:14, 3 May", "replies": "214", "shares": "1.1K", "likes": "9.6K"}, 6, ("#F23A5B", INK, "#FFFFFF"), ("Inter", "Inter"), at="center")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad, av = k.by(58, 52), 104.0
    w = k.by(1060, s.w, s.w)
    z = k.by(54, 56, 52)
    kw: D = {"weight": 450, "track": -0.015, "lines": 8, "lh": 1.28, "w": w - 2 * pad}
    q = k.text(k.f["text"], 0, 0, z, at="cap", **kw)
    k.nodes.clear()
    meta = 66.0 if k.f["time"] else 0.0
    acts = [(i, k.f[f]) for i, f in (("comment", "replies"), ("repeat", "shares"), ("heart", "likes")) if k.f[f]]
    foot = 104.0 if acts else 0.0
    h = 2 * pad + av + 52 + q.h + meta + foot
    x, y = s.cx - w / 2, s.cy - h / 2
    out: D = {"dy": 70}
    k.rect(x, y, w, h, "panel", 34, name="Card", shadow="float").enter(0, 0.8, EXPO, dy=130, scale=0.94).leave(0, 0.36, "out_quart", **out)
    k.label(initials(k.f["name"] or k.f["handle"] or "?")[:1], x + pad, y + pad + av / 2, 52, fill="accent", weight=700, minw=av, h=av, r=av / 2, px=6, name="Avatar").enter(0.2, 0.5, SPRING, scale=0.3).leave(0.02, 0.32, **out)
    if k.f["name"]:
        k.text(k.f["name"], x + pad + av + 26, y + pad + av / 2 - 10, 42, weight=700, track=-0.015, w=w - 2 * pad - av - 40, name="Name").enter(0.26, 0.6, EXPO, dx=-24).leave(0.02, 0.32, **out)
    if k.f["handle"]:
        k.text(k.f["handle"], x + pad + av + 26, y + pad + av / 2 + 40, 34, weight=400, color="ink/0.62", w=w - 2 * pad - av - 40, name="Handle").enter(0.3, 0.6, EXPO, dx=-24).leave(0.02, 0.32, **out)
    yy = y + pad + av + 52
    q = k.text(k.f["text"], x + pad, yy, z, at="cap", name="Post", **kw).enter(0.36, 0.7, EXPO, unit="line", dy=26, st=0.06).leave(0.02, 0.32, **out)
    yy = q.last
    if k.f["time"]:
        k.text(k.f["time"], x + pad, yy + 60, 32, weight=400, color="ink/0.62", w=w - 2 * pad, name="Time").enter(0.7, 0.5, "smooth").leave(0.02, 0.32, **out)
        yy += 66
    if acts:
        k.line(x + pad, yy + 34, x + w - pad, 2.5, "ink/0.14", name="Divider").enter(0.6, 0.6, SWIPE, sx=0, fade=False).leave(0.02, 0.32, **out)
        ay, step = yy + 86, k.by(230, 240, 230)
        for i, (ic, v) in enumerate(acts):
            ax = x + pad + 20 + step * i
            hot = ic == "heart"
            k.icon(ic, ax, ay, 42, "accent" if hot else "ink/0.62", solid=hot).enter(0.75 + 0.07 * i, 0.45, SPRING, scale=0.3).leave(0.02, 0.32, **out)
            k.text(v, ax + 36, ay, 34, at="mid", weight=500, color="accent" if hot else "ink/0.7", w=160, name=f"{ic.title()} count").enter(0.78 + 0.07 * i, 0.45, "smooth").leave(0.02, 0.32, **out)


@tpl("phone_toast", "Phone Toast", "social", "A phone rises and a message lands on its lock screen", "mobile message lock screen device mockup",
     {"title": "Grandma", "text": "The soup is ready. Bring bread.", "clock": "18:42", "date": "Sunday 12 October"}, 5, ("#FF6A4D", WHITE, "#17181C", "#3A2A5E"), ("Inter", "Inter"), keep=("clock", "date"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.35)
    pw = k.by(560, 700, 560)
    ph = pw * 2.05
    x = s.cx - pw / 2
    y = k.by(k.dh * 0.14, s.y0 + 20, k.dh * 0.13)
    up: D = {"dy": k.dh - y + 40}
    e, z = pw * 0.026, pw / 560
    ns = [k.rect(x, y, pw, ph, "#0B0B0D", pw * 0.15, stroke="#6B6E76", sw=4 * z, name="Phone", shadow="float")]
    ns.append(k.rect(x + e, y + e, pw - 2 * e, ph - 2 * e, "accent", pw * 0.127, gradient={"colors": [k.accent2, k.accent], "angle": 80}, name="Screen"))
    ns.append(k.rect(s.cx - pw * 0.14, y + e * 2.1, pw * 0.28, pw * 0.066, "#0B0B0D", pw * 0.033, name="Camera"))
    if k.f["date"]:
        ns.append(k.text(k.f["date"], s.cx, y + pw * 0.27, 30 * z, align="center", weight=500, color="#FFFFFF", w=pw - 80, name="Date"))
    if k.f["clock"]:
        ns.append(k.text(k.f["clock"], s.cx, y + pw * 0.33, 138 * z, align="center", at="cap", weight=650, track=-0.03, color="#FFFFFF", w=pw - 80, name="Clock"))
    for n in ns:
        n.free = True
        n.enter(0, 1.0, "spring(120,20)", fade=False, **up).leave(0, 0.5, "out_quart", fade=False, **up)
    tw, pad = pw - 2 * e - 28 * z, 24 * z
    bx, by = s.cx - tw / 2, y + pw * 0.33 + 138 * z * 0.73 + 56 * z
    ic = 74 * z
    m = k.text(k.f["text"], 0, 0, 30 * z, at="cap", weight=450, lines=3, lh=1.26, w=tw - ic - 3 * pad)
    k.nodes.pop()
    th = max(ic, 26 * z + 20 * z + m.h) + 2 * pad
    drop: D = {"dy": -70 * z, "scale": 0.86}
    out: D = {"dy": up["dy"], "fade": False}
    toast = k.rect(bx, by, tw, th, "#FFFFFF/0.94", 30 * z, name="Toast", shadow="soft").enter(0.85, 0.6, SPRING, **drop).leave(0, 0.5, "out_quart", **out)
    toast.free = False
    tx = bx + pad + ic + 20 * z
    top = by + (th - (26 * z + 20 * z + m.h)) / 2 + 2 * z
    k.label(initials(k.f["title"])[:1], bx + pad, by + th / 2, 36 * z, fill="accent", weight=700, minw=ic, h=ic, r=ic / 2, px=4, name="Avatar").enter(0.85, 0.6, SPRING, **drop).leave(0, 0.5, "out_quart", **out)
    k.text(k.f["title"], tx, top, 31 * z, at="cap", weight=700, color=INK, w=tw - ic - 3 * pad, name="Title").enter(0.9, 0.6, SPRING, dy=-70 * z).leave(0, 0.5, "out_quart", **out)
    k.text(k.f["text"], tx, top + 46 * z, 30 * z, at="cap", weight=450, lines=3, lh=1.26, color=INK, w=tw - ic - 3 * pad, name="Text").enter(0.94, 0.6, SPRING, dy=-70 * z).leave(0, 0.5, "out_quart", **out)


@tpl("poll", "Poll", "social", "A question with answers whose bars fill to the result", "vote survey question percent options",
     {"question": "Window or aisle?", "options": ["Window=63%", "Aisle=37%"]}, 5, ("#1E6BFF", INK, "#FFFFFF"), ("Outfit", "Outfit"), at="center")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    opts = [(a, number(b)) for a, b in k.pairs("options", 5)]
    pad, w = 54.0, k.by(980, s.w, s.w)
    z, rh, gap = 46.0, 112.0, 20.0
    kw: D = {"weight": 700, "track": -0.025, "lines": 3, "lh": 1.1, "w": w - 2 * pad, "font": "display"}
    q = k.text(k.f["question"], 0, 0, k.by(70, 74, 68), at="cap", **kw)
    k.nodes.clear()
    h = 2 * pad + q.h + 58 + len(opts) * (rh + gap) - gap
    x, y = s.cx - w / 2, s.cy - h / 2
    out: D = {"dy": 60}
    k.rect(x, y, w, h, "panel", 36, name="Card", shadow="float").enter(0, 0.7, EXPO, dy=100).leave(0, 0.34, **out)
    k.text(k.f["question"], x + pad, y + pad, k.by(70, 74, 68), at="cap", name="Question", **kw).enter(0.15, 0.7, EXPO, dy=30).leave(0.02, 0.3, **out)
    yy = y + pad + q.h + 58
    iw = w - 2 * pad
    d = " ".join(_round_box(0, (rh + gap) * i, iw, rh, 24) for i in range(len(opts)))
    k.path(d, x + pad, yy, iw, len(opts) * (rh + gap) - gap, fill="ink/0.09", name="Tracks").enter(0.25, 0.6, "smooth", dy=30).leave(0.02, 0.3, **out)
    top = max(v.v for _, v in opts)
    for i, (a, v) in enumerate(opts):
        ty = yy + (rh + gap) * i
        fw = max(48.0, iw * min(1.0, v.v / 100))
        win = v.v == top
        k.rect(x + pad, ty, fw, rh, "accent" if win else "ink/0.2", 24, pivot="l", name=f"{a} share").key("shape.w", [(0.6 + 0.1 * i, 48), (1.6 + 0.1 * i, fw)], "in_out_cubic", px=True).enter(0.5 + 0.1 * i, 0.2, "smooth").leave(0.02, 0.3, **out)
        inside = win and k.width(a, z, weight=600) + 64 < fw
        k.text(a, x + pad + 34, ty + rh / 2, z, at="mid", weight=600, w=iw - 260, name=a)
        if inside:
            k.nodes[-1].key("text.color", [(0.85, k.ink), (1.0, on(k.accent))], "smooth")
        k.nodes[-1].enter(0.32 + 0.07 * i, 0.6, EXPO, dx=-24).leave(0.02, 0.3, **out)
        n = k.text(k.pairs("options", 5)[i][1], x + w - pad - 34, ty + rh / 2, z, align="right", at="mid", weight=700, features=["tnum"], w=200, color=on(k.accent) if win and fw > iw - 150 else "ink", name=f"{a} result")
        n.put("text.counter", v.counter((0.6 + 0.1 * i) * k.tf, 1.0 * k.tf, 0, "in_out_cubic")).enter(0.55 + 0.1 * i, 0.3, "smooth").leave(0.02, 0.3, **out)


@tpl("now_playing", "Now Playing", "social", "A compact player card with a moving progress line", "music song player audio podcast track",
     {"title": "Harbour at five", "artist": "The Slow Boats"}, 6, ("#FF6B4A", WHITE, "#16171B", "#FFC24A"), ("Outfit", "Outfit"), at="lower_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    pad, cover = 32.0, 212.0
    w, h = k.by(820, min(s.w, 900), 820), cover + 2 * pad
    x, y = s.cx - w / 2, s.cy - h / 2
    out: D = {"dy": 70}
    k.rect(x, y, w, h, "panel/0.96", 34, name="Card", shadow="float").enter(0, 0.7, EXPO, dy=110).leave(0, 0.36, "out_quart", **out)
    k.rect(x + pad, y + pad, cover, cover, "accent", 20, gradient={"colors": [k.accent2, k.accent], "angle": 55}, name="Cover").enter(0.12, 0.7, EXPO, scale=0.8).leave(0.02, 0.32, **out)
    k.icon("music", x + pad + cover / 2 - 4, y + h / 2, 96, on(k.accent)).enter(0.25, 0.6, SPRING, scale=0.4).leave(0.02, 0.32, **out)
    tx, tw = x + pad + cover + 36, w - cover - 2 * pad - 36 - 8
    k.text(k.f["title"], tx, y + pad + 16, 50, at="cap", weight=700, track=-0.015, w=tw, font="display", name="Title").enter(0.22, 0.7, EXPO, dx=36).leave(0.02, 0.32, **out)
    if k.f["artist"]:
        k.text(k.f["artist"], tx, y + pad + 76, 36, at="cap", weight=400, color="ink/0.74", w=tw, name="Artist").enter(0.28, 0.7, EXPO, dx=36).leave(0.02, 0.32, **out)
    ly = y + pad + 136
    k.rect(tx, ly - 4, tw, 8, "ink/0.2", 4, name="Track line").enter(0.35, 0.6, SWIPE, wipe="right", fade=False).leave(0.02, 0.32, **out)
    p = k.rect(tx, ly - 4, tw * 0.6, 8, "accent", 4, pivot="l", name="Progress").enter(0.4, 0.6, SWIPE, wipe="right", fade=False).leave(0.02, 0.32, **out)
    p.put("shape.w", {"expr": f"{tw * k.u:.1f}*(0.34 + 0.26*p)", "value": round(tw * 0.6 * k.u, 1)})
    d, f = "", 46 / 24
    for i, ic in enumerate(("prev", "pause", "next")):
        d += move_path(ICONS[ic][0], f, i * 96, 0) + " "
    k.path(d, tx - 4, y + h - pad - 48, 96 * 2 + 46, 46, fill="ink", name="Controls").enter(0.42, 0.6, EXPO, dy=20).leave(0.02, 0.32, **out)


# ================================================================================================ calls to action and endings


@tpl("end_card", "End Card", "cta", "Closing frame: a headline, one line of detail and an address", "outro ending full screen website thanks",
     {"title": "See you on the water", "text": "New film every second Thursday", "link": "saltroads.example"}, 5, ("#FFC22E", WHITE, "#12202B"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.sheet("accent", "First panel").enter(0, 0.7, SWIPE, wipe="up", fade=False).leave(0.46, 0.04, "linear")
    k.sheet("panel", "Second panel").enter(0.12, 0.7, SWIPE, wipe="up", fade=False).leave(0, 0.45, "smooth", fade=False, opacity=0)
    y = s.cy - (50 if k.f["text"] or k.f["link"] else 0)
    ls = k.rows(k.f["title"], s.x0, y, k.by(180, 150, 144), at="mid", w=k.by(s.w * 0.84, s.w, s.w), lines=4, lh=0.98, weight=850, track=-0.045, font="display", name="Title")
    for i, n in enumerate(ls):
        n.rise(0.5 + 0.09 * i, 0.95).leave(0, 0.4, "smooth", fade=False, opacity=0)
    y = ls[-1].last + 86
    if k.f["text"]:
        n = k.text(k.f["text"], s.x0 + 3, y, k.by(48, 48), at="cap", weight=500, lines=2, lh=1.3, color="ink/0.9", w=s.w, name="Detail").enter(0.85, 0.8, EXPO, dy=30).leave(0, 0.4, "smooth", fade=False, opacity=0)
        y = n.last + 78
    if k.f["link"]:
        k.label(k.f["link"], s.x0, y + 44, k.by(46, 48), fill="accent", weight=700, px=34, h=92, r=12, name="Link").enter(1.0, 0.7, EXPO, dy=36).leave(0, 0.4, "smooth", fade=False, opacity=0)


@tpl("link_in_bio", "Link in Bio", "cta", "A pill with a link icon and an arrow nudging towards the profile", "instagram tiktok link profile cta",
     {"text": "Link in bio"}, 4, ("#FF4D2E", WHITE, "#14161A"), ("Outfit", "Outfit"), at="lower_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = k.by(120, 136), k.by(54, 62)
    tw = k.width(k.f["text"], z, weight=700)
    w = 44 + 60 + 24 + tw + 56
    f = min(1.0, (s.w - h - 20) / w)
    h, z, w, tw = h * f, z * f, w * f, tw * f
    x, y = s.cx - (w + 18 * f + h) / 2, s.cy
    k.rect(x, y - h / 2, w, h, "accent", h / 2, name="Pill", shadow="float").enter(0, 0.65, SPRING, scale=0.6, dy=40).leave(0, 0.32, scale=0.85, dy=30)
    ink = on(k.accent)
    k.icon("link", x + 74 * f, y, 56 * f, ink).enter(0.2, 0.6, SPRING, scale=0.3, rot=-60).leave(0.03, 0.25)
    k.text(k.f["text"], x + 128 * f, y, z, at="mid", weight=700, track=-0.01, color=ink, w=tw + 20, name="Text").enter(0.26, 0.65, EXPO, dx=-34).leave(0.03, 0.25)
    cx = x + w + 18 * f + h / 2
    k.shape("ellipse", cx - h / 2, y - h / 2, h, h, fill="panel", name="Arrow disc", shadow="float").enter(0.12, 0.65, SPRING, scale=0.2, dx=-60).leave(0.03, 0.3, scale=0.6)
    a = k.icon("arrow_down", cx, y, 60 * f, "#FFFFFF", name="Arrow").enter(0.3, 0.5, "smooth").leave(0.03, 0.25)
    a.put("transform.y", {"expr": f"value + {9 * f * k.u:.2f}*sin(tau*t*0.9)", "value": a.d["transform"]["y"]})


@tpl("swipe_up", "Swipe Up", "cta", "Three chevrons climb above a label", "story arrow gesture up cta",
     {"text": "Swipe up"}, 4, ("#FFFFFF", INK, "#101114"), ("Outfit", "Outfit"), at="bottom")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z = k.by(50, 58)
    n = k.label(k.f["text"], s.cx, s.y1 - 58, z, fill="accent", align="center", weight=700, px=52, h=k.by(104, 116), r=60, name="Label", shadow=None)
    n.enter(0, 0.65, SPRING, scale=0.6, dy=50).leave(0, 0.32, dy=-60)
    size = k.by(76, 88)
    for i in range(3):
        c = k.icon("up", s.cx, n.y0 - 46 - i * size * 0.42, size, "accent", name=f"Chevron {i + 1}", shadow="soft")
        c.put("opacity", {"expr": f"0.4 + 0.6*max(0, sin(tau*(t*0.75 - {i * 0.14:.2f})))"})
        c.enter(0.2 + 0.08 * i, 0.6, EXPO, dy=60).leave(0.02 * i, 0.3, dy=-60)


@tpl("website_strip", "Website Strip", "cta", "A thin strip along the bottom with an address and a note", "url website lower strip address",
     {"link": "saltroads.example", "note": "Tickets from 12 euros"}, 5, ("#FF5B2E", WHITE, "#13161B"), ("Outfit", "Outfit"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h = k.by(104, 120)
    y = s.y1 - h
    k.rect(-6, y, k.dw + 12, h, "panel", name="Strip").enter(0, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.45, SWIPE, wipe="left", fade=False)
    k.icon("globe", s.x0 + 26, y + h / 2, 52, "accent").enter(0.35, 0.6, SPRING, scale=0.2, rot=-90).leave(0.14, 0.28)
    z = k.by(50, 50)
    n = k.text(k.f["link"], s.x0 + 78, y + h / 2, z, at="mid", weight=700, w=s.w - 90, name="Link").enter(0.36, 0.8, EXPO, dx=-60).leave(0.14, 0.28)
    if k.f["note"]:
        nw = k.width(k.f["note"], 40, weight=400)
        if n.x1 + 60 + nw < s.x1:
            k.text(k.f["note"], s.x1, y + h / 2, 40, align="right", at="mid", weight=400, color="ink/0.86", name="Note").enter(0.46, 0.8, EXPO, dx=60).leave(0.14, 0.28)
        else:
            m = k.text(k.f["note"], s.x0 + 30, y - 44, 40, at="mid", weight=600, color=on(k.accent), w=s.w, name="Note")
            k.nodes.pop()
            k.rect(-6, y - 82, m.x1 + 34 + 6, 82, "accent", name="Note strip").rise(0.4, 0.6).sink(0.05, 0.35)
            k.nodes.append(m.enter(0.55, 0.6, EXPO, dx=-40).leave(0.16, 0.26))


@tpl("end_screen", "End Screen", "cta", "Two framed video slots and a round one, with headings, for the last seconds", "youtube outro watch next placeholders",
     {"title": "Watch next", "first": "Newest film", "second": "Picked for you", "channel": "Subscribe"}, 10, ("#FFC22E", WHITE, "#111820"), ("Outfit", "Outfit"), keep=("first", "second", "channel"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.sheet("panel").enter(0, 0.6, SWIPE, wipe="up", fade=False).leave(0, 0.4, "smooth", fade=False, opacity=0)
    t = k.text(k.f["title"], s.x0, s.y0, k.by(120, 128, 108), at="cap", weight=700, track=-0.03, w=s.w, font="display", name="Heading").rise(0.35, 0.9).leave(0, 0.35, "smooth")
    cap = 40.0
    if k.wide:
        d = min(250.0, s.h * 0.3)
        gap = 56.0
        vw = (s.w - d - 2 * gap) / 2
        vh = vw * 9 / 16
        y = t.y1 + (s.y1 - t.y1 - vh - 70) / 2 + 20
        slots = [(s.x0, y, vw, vh, k.f["first"]), (s.x0 + vw + gap, y, vw, vh, k.f["second"])]
        cx, cy = s.x1 - d / 2, y + vh / 2
    else:
        gap, d, y = 104.0, 230.0, t.y1 + 80
        side = k.dh < 1500  # no room for two stacked slots worth clicking
        vw = (s.w - 36) / 2 if side else min(s.w, (s.y1 - t.y1 - 160 - d - 2 * gap) / 2 * 16 / 9)
        vh = vw * 9 / 16
        slots = [(s.x0, y, vw, vh, k.f["first"]), (s.x0 + vw + 36 if side else s.x0, y if side else y + vh + gap, vw, vh, k.f["second"])]
        cx, cy = s.x0 + d / 2, y + (1 if side else 2) * (vh + gap) + d / 2 + 6
    for i, (x, yy, w, h, label) in enumerate(slots):
        k.rect(x, yy, w, h, "ink/0.07", 14, stroke="ink/0.6", sw=4, name=f"Video slot {i + 1}").enter(0.45 + 0.1 * i, 0.8, EXPO, dy=70, scale=0.94).leave(0, 0.35, "smooth")
        if label:
            k.text(label, x + 2, yy + h + 30, cap, at="cap", weight=500, lines=2, lh=1.16, color="ink/0.9", w=w, name=f"Slot {i + 1} label").enter(0.62 + 0.1 * i, 0.7, EXPO, dy=30).leave(0, 0.35, "smooth")
    k.shape("ellipse", cx - d / 2, cy - d / 2, d, d, fill="accent/0.16", stroke="accent", sw=6, name="Channel slot").enter(0.65, 0.7, SPRING, scale=0.4).leave(0, 0.35, "smooth")
    if k.f["channel"]:
        if k.wide:
            k.text(k.f["channel"], cx, cy + d / 2 + 34, cap, align="center", at="cap", weight=600, color="accent", w=d + gap, name="Channel label").enter(0.8, 0.7, EXPO, dy=30).leave(0, 0.35, "smooth")
        else:
            k.text(k.f["channel"], cx + d / 2 + 44, cy, 56, at="mid", weight=600, color="accent", w=s.w - d - 50, name="Channel label").enter(0.8, 0.7, EXPO, dx=-30).leave(0, 0.35, "smooth")


@tpl("sale_offer", "Sale Offer", "cta", "A discount fills the frame with a strip for the condition", "discount percent sale promo shop offer",
     {"offer": "30% off", "text": "Everything made of wool", "code": "WINTER30"}, 4.5, ("#F0322B", WHITE, "#FFD84A"), ("Anton", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.sheet("accent").enter(0, 0.6, SWIPE, wipe="right", fade=False).leave(0, 0.5, SWIPE, wipe="left", fade=False)
    ink = on(k.accent)
    strip = 128.0
    n = k.text(k.f["offer"], s.cx, s.cy - 60, k.by(470, 420, 380), align="center", at="mid", weight=400, case="upper", color=ink, lines=1 if k.wide else 2, lh=1.02, w=s.w, h=s.h * 0.66, font="display", name="Offer")
    parts = k.f["offer"].split()
    if not k.wide and len(parts) == 2:  # stack the number over the word and let it fill the width
        k.drop(n)
        n = k.text("\n".join(parts), s.cx, s.cy - 60, 560, align="center", at="mid", weight=400, case="upper", color=ink, lines=2, lh=1.12, w=s.w * 0.94, h=s.h * 0.62, font="display", name="Offer")
    n.enter(0.3, 0.75, "spring(200,21)", scale=1.5, blur=14).leave(0.4, 0.3, scale=0.9)
    label = ", ".join(q for q in (k.f["text"], f"code {k.f['code']}" if k.f["code"] else "") if q)
    if label:
        y = n.y1 + 90
        r = k.rect(-60, y, k.dw + 120, strip, "panel", name="Strip").turn(-2.5)
        r.free = True
        r.enter(0.55, 0.6, SWIPE, wipe="right", fade=False).leave(0.3, 0.4, SWIPE, wipe="left", fade=False)
        z = k.by(58, 58)
        a = k.text(label, s.cx, y + strip / 2, z, align="center", at="mid", weight=800, color=on(k.panel), w=s.w, name="Condition", spans=[{"match": k.f["code"], "underline": True}] if k.f["code"] else [])
        a.about(s.cx, y + strip / 2).turn(-2.5).enter(0.75, 0.7, EXPO, dx=-120).leave(0.44, 0.25)


@tpl("coupon", "Coupon", "cta", "A ticket with a perforated edge and a code", "voucher code ticket discount gift",
     {"title": "Free delivery", "text": "On your first order, until 31 May", "code": "HELLO"}, 5, ("#1D7A5F", "#17241F", "#FBF6E9"), ("DM Serif Display", "Manrope"), at="center")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    w, h = k.by(1120, s.w, s.w), k.by(400, 780, 420)
    x, y = s.cx - w / 2, s.cy - h / 2
    r, nt = 26.0, 30.0
    if k.tall:
        cut = h * 0.66
        d = (
            f"M{r} 0 L{w - r} 0 Q{w} 0 {w} {r} L{w} {cut - nt} C{w - nt * 1.33} {cut - nt} {w - nt * 1.33} {cut + nt} {w} {cut + nt} L{w} {h - r} Q{w} {h} {w - r} {h} "
            f"L{r} {h} Q0 {h} 0 {h - r} L0 {cut + nt} C{nt * 1.33} {cut + nt} {nt * 1.33} {cut - nt} 0 {cut - nt} L0 {r} Q0 0 {r} 0 Z"
        )
    else:
        cut = w * 0.66
        d = (
            f"M{r} 0 L{cut - nt} 0 C{cut - nt} {nt * 1.33} {cut + nt} {nt * 1.33} {cut + nt} 0 L{w - r} 0 Q{w} 0 {w} {r} L{w} {h - r} Q{w} {h} {w - r} {h} "
            f"L{cut + nt} {h} C{cut + nt} {h - nt * 1.33} {cut - nt} {h - nt * 1.33} {cut - nt} {h} L{r} {h} Q0 {h} 0 {h - r} L0 {r} Q0 0 {r} 0 Z"
        )
    out: D = {"dy": 80}
    k.path(d, x, y, w, h, fill="panel", name="Ticket", shadow="float").enter(0, 0.8, "spring(170,20)", dy=160, rot=-7).leave(0, 0.38, "out_quart", rot=4, **out)
    if k.tall:
        k.path(f"M0 0 L{w - 2 * nt - 40} 0", x + nt + 20, y + cut, w - 2 * nt - 40, 2, stroke="ink/0.4", sw=4, dash=[14, 14], cap="butt", name="Perforation").enter(0.35, 0.6, SWIPE, wipe="right", fade=False).leave(0.03, 0.3, **out)
        a, b, c, e = (x + 64, y + 72, w - 128), (x + w / 2, y + cut + (h - cut) / 2), w - 160, "center"
    else:
        k.path(f"M0 0 L0 {h - 2 * nt - 40}", x + cut, y + nt + 20, 2, h - 2 * nt - 40, stroke="ink/0.4", sw=4, dash=[14, 14], cap="butt", name="Perforation").enter(0.35, 0.6, SWIPE, wipe="down", fade=False).leave(0.03, 0.3, **out)
        a, b, c, e = (x + 60, y + 0, cut - 120), (x + cut + (w - cut) / 2, y + h / 2), w - cut - 70, "center"
    kw: D = {"weight": 400, "lines": 3, "lh": 1.02, "w": a[2], "h": 260 if not k.tall else 330, "font": "display", "color": "accent"}
    t = k.text(k.f["title"], a[0], 500, k.by(116, 140, 96), at="cap", **kw)
    u = k.text(k.f["text"], a[0], 500, 38, at="cap", weight=500, lines=3, lh=1.32, w=a[2]) if k.f["text"] else None
    k.nodes[2:] = []
    block = t.h + (u.h + 44 if u else 0)
    yy = a[1] if k.tall else y + (h - block) / 2
    k.text(k.f["title"], a[0], yy, k.by(116, 140, 96), at="cap", name="Title", **kw).enter(0.3, 0.75, EXPO, dy=36).leave(0.03, 0.3, **out)
    if u:
        k.text(k.f["text"], a[0] + 2, yy + t.h + 44, 38, at="cap", weight=500, lines=3, lh=1.32, color="ink/0.84", w=a[2], name="Text").enter(0.4, 0.75, EXPO, dy=30).leave(0.03, 0.3, **out)
    if k.f["code"]:
        k.label(k.f["code"], b[0], b[1], k.by(58, 76, 50), fill="accent", align=e, weight=800, track=0.04, px=34, h=k.by(104, 128, 96), r=12, w=c - 68, name="Code").enter(0.55, 0.6, SPRING, scale=0.6).leave(0.03, 0.3, **out)


@tpl("cta_button", "Action Button", "cta", "One line of text over a button that gets pressed", "button click buy order book now",
     {"text": "Seats are going fast", "button": "Book a seat"}, 4, ("#1E6BFF", WHITE, "#101114"), ("Outfit", "Outfit"), at="lower_third", keep=("button",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.6, 0.55)
    h, z = k.by(132, 148), k.by(58, 66)
    b = k.label(k.f["button"], s.cx, s.cy, z, fill="accent", align="center", weight=700, px=64, h=h, r=24, name="Button", shadow=None)
    b.enter(0.18, 0.65, SPRING, scale=0.6).leave(0, 0.32, scale=0.85)
    _press(b, 1.15)
    if k.f["text"]:
        t = k.text(k.f["text"], s.cx, b.y0 - 48, k.by(62, 72, 62), align="center", weight=700, track=-0.02, shadow="soft", w=s.w, name="Text")
        t.enter(0, 0.7, EXPO, dy=40).leave(0.05, 0.3)
    _tap(k, s.cx + b.w * 0.22, s.cy + h * 0.12, 1.15)


# ================================================================================================ badges and stickers


@tpl("badge_new", "Starburst New", "badge", "A burst turns slowly behind a short word", "new starburst sticker label product",
     {"text": "New"}, 4, ("#FF3B2F", WHITE, "#101114"), ("Archivo Black", "Archivo"), at="top_right")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    d = k.by(330, 360, 330)
    b = k.shape("burst", s.cx - d / 2, s.cy - d / 2, d, d, fill="accent", sides=16, inner=0.84, r=10, name="Burst", shadow="float")
    b.put("transform.rotation", {"expr": "12*t"}).enter(0, 0.7, BOUNCY, scale=0, rot=-120).leave(0, 0.32, scale=0)
    k.text(k.f["text"], s.cx, s.cy, d * 0.36, align="center", at="mid", weight=400, case="upper", track=-0.01, color=on(k.accent), lines=2 if " " in k.f["text"] else 1, lh=0.95, w=d * 0.68, font="display", name="Word").turn(-9).enter(0.12, 0.6, BOUNCY, scale=0).leave(0.02, 0.28, scale=0)


@tpl("badge_sale", "Sale Seal", "badge", "A scalloped seal with the discount and a small line", "sale discount percent seal sticker",
     {"value": "-50%", "text": "this week"}, 4, ("#FFD21F", INK, "#101114"), ("Archivo Black", "Archivo"), at="top_right")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    d = k.by(370, 410, 370)
    n = 18
    pts = []
    for i in range(n * 6):
        a = math.tau * i / (n * 6)
        r = d / 2 * (0.955 + 0.045 * math.cos(a * n))
        pts.append(f"{d / 2 + math.sin(a) * r:.2f} {d / 2 - math.cos(a) * r:.2f}")
    k.path("M" + " L".join(pts) + " Z", s.cx - d / 2, s.cy - d / 2, d, d, fill="accent", name="Seal", shadow="float").enter(0, 0.75, SPRING, scale=0.2, rot=-90).leave(0, 0.32, scale=0.3, rot=40)
    q = d * 0.86
    k.shape("ellipse", s.cx - q / 2, s.cy - q / 2, q, q, fill="clear", stroke="ink", sw=3.5, name="Ring").key("shape.trim", [(0.25, [0, 0]), (0.95, [0, 1])], "in_out_cubic").leave(0.02, 0.28, scale=0.3)
    up = 24 if k.f["text"] else 0
    v = k.text(k.f["value"], s.cx, s.cy - up, d * 0.27, align="center", at="mid", weight=400, track=-0.045, w=d * 0.64, font="display", name="Value").enter(0.2, 0.6, SPRING, scale=0.4).leave(0.02, 0.28, scale=0.3)
    if k.f["text"]:
        k.text(k.f["text"], s.cx, v.last + 34, d * 0.1, align="center", at="cap", weight=700, lines=2, lh=1.05, w=d * 0.56, name="Small line").enter(0.35, 0.55, EXPO, dy=24).leave(0.04, 0.25)
    for m in k.nodes:
        if m.d["name"] in ("Value", "Small line"):
            m.about(s.cx, s.cy).turn(-8)


@tpl("tag_label", "Swinging Tag", "badge", "A price tag swings from its string", "price tag label hang shop",
     {"text": "From $12"}, 4, ("#FF6A3D", WHITE, "#101114"), ("Outfit", "Outfit"), at="top_left")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = k.by(118, 132), k.by(60, 68)
    tw = min(k.width(k.f["text"], z, weight=700), s.w * 0.7)
    w = 104 + tw + 48
    x, y = s.cx - w / 2, s.cy - h / 2
    c = h * 0.36
    hx, hy = 58.0, h / 2
    d = f"M{c} 0 L{w - 16} 0 Q{w} 0 {w} 16 L{w} {h - 16} Q{w} {h} {w - 16} {h} L{c} {h} L6 {h / 2 + 14} Q0 {h / 2} 6 {h / 2 - 14} Z " + _circ(hx, hy, 14, True)
    k.path(d, x, y, w, h, fill="accent", name="Tag", shadow="float")
    k.text(k.f["text"], x + 104, s.cy, z, at="mid", weight=700, track=-0.015, color=on(k.accent), w=tw + 4, name="Text")
    for n in k.nodes:
        n.about(x + hx, y + hy)
        n.put("transform.rotation", {"expr": "26*exp(-1.9*t)*cos(5.2*t) + 5"})
        n.enter(0, 0.3, "out_cubic", scale=0.6).leave(0, 0.3, dy=-120)


@tpl("sticker", "Cut-out Sticker", "badge", "Thick-edged lettering slapped on at an angle", "sticker text fun cartoon reaction",
     {"text": "Wait, what?"}, 3, ("#FF2D6B", WHITE, "#101114"), ("Titan One", "Fredoka"), own_font=True, at="center")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    u = k.u
    n = k.text(k.f["text"], s.cx, s.cy, k.by(170, 160, 150), align="center", at="mid", weight=400, color="accent", lines=k.by(2, 3, 3), lh=1.02, w=s.w - 80, font="display", name="Sticker",
               strokes=[{"color": "#FFFFFF", "width": 17 * u}], shadows=[{"color": "#00000066", "blur": 22 * u, "dx": 0, "dy": 10 * u}])  # fmt: skip
    n.x0, n.x1, n.y0, n.y1 = n.x0 - 24, n.x1 + 24, n.y0 - 24, n.y1 + 24
    n.turn(-6).enter(0, 0.55, BOUNCY, scale=0.3, rot=16).leave(0, 0.28, scale=0.5, rot=-10)


@tpl("live", "Live Badge", "badge", "Live marker with a breathing dot and the viewer count", "live stream on air broadcast",
     {"text": "Live", "viewers": "2,418"}, 5, ("#E5202B", WHITE, "#111214"), ("Archivo", "Archivo"), at="top_left", keep=("text",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = k.by(76, 88), k.by(42, 48)
    tw = min(k.width(k.f["text"], z, weight=800), s.w * 0.45)
    w = 26 + 22 + 16 + tw + 28
    x, y = s.x0, s.y0
    k.rect(x, y, w, h, "accent", 12, pivot="l", name="Badge").enter(0, 0.6, SWIPE, wipe="right", fade=False).leave(0, 0.35, SWIPE, wipe="right", fade=False)
    dot = k.shape("ellipse", x + 26, y + h / 2 - 11, 22, 22, fill="ink", name="Dot").enter(0.25, 0.4, SPRING, scale=0).leave(0.1, 0.2)
    dot.put("opacity", {"expr": "0.62 + 0.38*cos(tau*t*0.8)"})
    k.text(k.f["text"], x + 64, y + h / 2, z, at="mid", weight=800, w=tw + 4, name="Text").enter(0.22, 0.6, EXPO, dx=-30).leave(0.12, 0.2)
    if k.f["viewers"]:
        v = number(k.f["viewers"])
        vw = k.width(k.f["viewers"], z, weight=600)
        k.rect(x + w + 10, y, vw + 118, h, "panel/0.78", 12, pivot="l", name="Viewers panel").enter(0.18, 0.6, SWIPE, wipe="right", fade=False).leave(0, 0.3, SWIPE, wipe="right", fade=False)
        k.icon("eye", x + w + 54, y + h / 2, z * 1.02, "ink").enter(0.45, 0.4, "smooth").leave(0.1, 0.18)
        n = k.text(k.f["viewers"], x + w + 92, y + h / 2, z, at="mid", weight=600, features=["tnum"], w=vw + 40, name="Viewers").enter(0.45, 0.4, "smooth").leave(0.1, 0.18)
        n.put("text.counter", v.counter(0.45 * k.tf, max(1.0, k.dur - 0.9), v.v * 0.985, "linear"))


@tpl("rec", "Camera Recording", "badge", "Viewfinder corners, a blinking REC and a running timecode", "camcorder recording viewfinder overlay vhs",
     {"text": "REC", "start": "00:14:07"}, 6, ("#FF2A2A", WHITE, "#101114"), ("JetBrains Mono", "JetBrains Mono"), keep=("text", "start"), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    ix, iy = k.by(70, 60), k.by(60, 150, 60)
    w, h, a = k.dw - 2 * ix, k.dh - 2 * iy, 90.0
    d = f"M0 {a} L0 0 L{a} 0 M{w - a} 0 L{w} 0 L{w} {a} M{w} {h - a} L{w} {h} L{w - a} {h} M{a} {h} L0 {h} L0 {h - a}"
    f = k.path(d, ix, iy, w, h, stroke="ink/0.9", sw=5, cap="butt", join="miter", name="Frame corners").enter(0, 0.5, EXPO, scale=1.05).leave(0, 0.25)
    f.fixed = f.free = True
    c = 34.0
    m = k.path(f"M{c} 0 L{c} {2 * c} M0 {c} L{2 * c} {c}", k.dw / 2 - c, k.dh / 2 - c, 2 * c, 2 * c, stroke="ink/0.75", sw=3, cap="butt", name="Centre mark").enter(0.15, 0.3).leave(0, 0.2)
    m.fixed = m.free = True
    z = k.by(44, 48)
    y = iy + 74
    dot = k.shape("ellipse", ix + 50, y - 17, 34, 34, fill="accent", name="Red dot", shadow="soft").leave(0, 0.2)
    dot.put("opacity", {"expr": "1 if fract(t*0.9) < 0.6 else 0"})
    k.text(k.f["text"], ix + 104, y, z, at="mid", weight=700, shadow="soft", w=400, name="Rec").enter(0.1, 0.2).leave(0, 0.2)
    hh, mm, ss = (int(q) for q in (["0", "0", "0", *re.findall(r"\d+", k.f["start"])])[-3:])
    n = max(1, math.ceil(k.dur))
    for i in range(n):  # one short clip per second: a clock cannot be counted by a plain number
        t = hh * 3600 + mm * 60 + ss + i
        q = k.text(f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}", k.dw - ix - 50, y, z, align="right", at="mid", weight=500, features=["tnum"], shadow="soft", w=500, name="Timecode")
        q.span(float(i), min(1.0, k.dur - i))


@tpl("seal", "Rotating Seal", "badge", "Words travel around a circle with a mark in the middle", "stamp circle rotating quality craft logo",
     {"text": "Made by hand in small batches", "icon": "check"}, 5, ("#F4E9D8", "#1C2B26", "#1C2B26"), ("Archivo", "Archivo"), at="top_right", keep=("icon",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    d = k.by(340, 380, 340)
    cx, cy, u = s.cx, s.cy, k.u
    k.shape("ellipse", cx - d / 2, cy - d / 2, d, d, fill="accent", name="Disc", shadow="float").enter(0, 0.7, SPRING, scale=0.3).leave(0, 0.32, scale=0.5)
    r = d * 0.36
    z = d * 0.112
    ring = math.tau * r
    base = f"{k.f['text']} \u2022 "
    wide = k.width(base.replace(" ", "\u00a0"), z, weight=700, case="upper")
    m = max(1, round(ring / wide))
    text = (base * m).strip()
    track = 0.0
    raw = k.width(text, z, weight=700, case="upper")
    count = len(text)
    z = z * min(1.0, ring * 0.985 / raw)
    track = max(0.0, (ring * 0.985 - raw * min(1.0, ring * 0.985 / raw)) / count / z)
    R = r * u
    off = d / 2 * u
    q = 0.5523 * R
    p = f"M{off:.2f} {off - R:.2f} C{off + q:.2f} {off - R:.2f} {off + R:.2f} {off - q:.2f} {off + R:.2f} {off:.2f} C{off + R:.2f} {off + q:.2f} {off + q:.2f} {off + R:.2f} {off:.2f} {off + R:.2f} C{off - q:.2f} {off + R:.2f} {off - R:.2f} {off + q:.2f} {off - R:.2f} {off:.2f} C{off - R:.2f} {off - q:.2f} {off - q:.2f} {off - R:.2f} {off:.2f} {off - R:.2f}"
    t = k.text(text, cx, cy, z, weight=700, case="upper", track=round(track, 4), w=99999, name="Circular text", path=p)
    assert t.lay is not None
    t.d["transform"] = {"x": round(cx * u, 2), "y": round(cy * u, 2), "anchor": [round(off / t.lay.w, 5), round(off / t.lay.h, 5)], "rotation": {"expr": "14*t"}}
    t.free = True
    t.enter(0.2, 0.7, "smooth", rot=-70).leave(0.02, 0.25, "smooth")
    k.icon(k.f["icon"] if k.f["icon"] in ICONS else "check", cx, cy, d * 0.27, "ink").enter(0.35, 0.6, SPRING, scale=0).leave(0.02, 0.26, scale=0.4)


@tpl("ribbon", "Corner Ribbon", "badge", "A diagonal ribbon across the top corner", "corner banner ribbon label exclusive",
     {"text": "Exclusive"}, 5, ("#E4002B", WHITE, "#101114"), ("Archivo", "Archivo"), params={"corner": "right"})  # fmt: skip
def _(k: Kit) -> None:
    left = str(k.p["corner"]).endswith("left")
    h, z = k.by(84, 96), k.by(44, 50)
    c = k.by(330, 370, 330)
    sg = 1 if left else -1
    cx, cy = (c / 2 if left else k.dw - c / 2), c / 2
    ln = c * 1.4142 + 2 * h
    r = k.rect(cx - ln / 2, cy - h / 2, ln, h, "accent", name="Ribbon", shadow="float").turn(-45 * sg)
    n = k.text(k.f["text"], cx, cy, z, align="center", at="mid", weight=800, w=c * 1.4142 - h * 1.2, name="Text").about(cx, cy).turn(-45 * sg)
    for q in (r, n):
        q.fixed = q.free = True
    r.enter(0, 0.7, SWIPE, wipe="right", fade=False).leave(0, 0.4, SWIPE, wipe="left", fade=False)
    n.enter(0.32, 0.6, EXPO, dx=-50, dy=50 * sg).leave(0.12, 0.25)


@tpl("sound_on", "Sound On", "badge", "A speaker with waves asks viewers to unmute", "audio unmute volume reels stories",
     {"text": "Sound on"}, 3.5, ("#FFFFFF", INK, "#101114"), ("Outfit", "Outfit"), at="top", keep=("text",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    h, z = k.by(100, 112), k.by(48, 54)
    tw = min(k.width(k.f["text"], z, weight=700), s.w - 170)
    w = 36 + 66 + 20 + tw + 44
    x, y = s.cx - w / 2, s.cy
    k.rect(x, y - h / 2, w, h, "accent", h / 2, name="Pill", shadow="float").enter(0, 0.6, SPRING, scale=0.5).leave(0, 0.3, scale=0.7)
    c = x + 36 + 33
    k.icon("sound", c, y, 66, "ink", name="Speaker").enter(0.12, 0.5, SPRING, scale=0.3).leave(0.02, 0.25)
    v = k.icon("waves", c, y, 66, "ink", name="Waves").enter(0.3, 0.4, SWIPE, wipe="right", fade=False).leave(0.02, 0.25)
    v.put("opacity", {"expr": "0.35 + 0.65*abs(cos(tau*t*0.6))"})
    k.text(k.f["text"], x + 122, y, z, at="mid", weight=700, track=-0.01, w=tw + 4, name="Text").enter(0.18, 0.6, EXPO, dx=-26).leave(0.02, 0.25)


# ================================================================================================ hooks for shorts


@tpl("hook_box", "Hook Boxes", "hook", "The opening line in rounded white boxes, one per line", "tiktok reels shorts caption hook text box",
     {"text": "I repaired this boat with a kitchen knife"}, 3.5, ("#FFFFFF", INK, "#FF3B5C"), ("Montserrat", "Montserrat"), at="upper_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    u, z = k.u, k.by(72, 78, 72)
    n = k.text(k.f["text"], s.cx, s.cy, z, align="center", at="mid", weight=800, track=-0.02, color=on(k.accent) if contrast(k.ink, k.accent) < 3 else "ink", lines=5, lh=1.44, w=k.by(s.w * 0.6, s.w - 80, s.w * 0.86), name="Hook",
               box={"color": k.accent, "mode": "line", "pad_x": 27 * u, "pad_y": 9 * u, "radius": 20 * u})  # fmt: skip
    n.x0, n.x1, n.y0, n.y1 = n.x0 - 27, n.x1 + 27, n.y0 - 24, n.y1 + 30
    n.enter(0, 0.55, SPRING, unit="line", scale=0.55, st=0.09).leave(0, 0.28, scale=0.8)


@tpl("hook_question", "Big Question", "hook", "A question with an oversized mark tilting behind it", "question curiosity hook intro shorts",
     {"text": "Why is every ferry painted white?"}, 3.5, ("#FFD21F", WHITE, "#101114"), ("Archivo Black", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.5)
    t = k.f["text"].rstrip()
    q = k.text("?", s.cx + k.by(s.w * 0.3, s.w * 0.2, s.w * 0.26), s.cy, k.by(1000, 1150, 900), align="center", at="mid", weight=400, color="accent", font="display", w=4000, name="Question mark")
    q.free = True
    q.turn(11).enter(0, 0.85, SPRING, scale=0.4, rot=-40).leave(0, 0.32, scale=0.8, rot=12)
    n = k.text(t, s.x0, s.cy, k.by(130, 122, 116), at="mid", weight=400, track=-0.03, lines=k.by(4, 6, 5), lh=1.02, w=k.by(s.w * 0.66, s.w, s.w * 0.94), font="display", name="Question", strokes=[{"color": "#0E0F11", "width": 11 * k.u}])
    n.enter(0.18, 0.7, EXPO, unit="word", dy=54, st=0.06).leave(0.04, 0.3, dy=-30)


@tpl("ranking", "Ranking Number", "hook", "The rank lands big, its name slides out on a strip", "top list countdown number place tier",
     {"title": "Night train to Bergen", "number": "3", "note": "14 hours, one tunnel"}, 4, ("#FFD21F", WHITE, "#101114"), ("Anton", "Archivo"), at="upper_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    nz = k.by(330, 360, 320)
    num = k.text(k.f["number"], s.x0 + 50, s.cy, nz, at="mid", weight=400, w=500, font="display", color=on(k.accent), name="Rank")
    k.nodes.clear()
    bw, bh = num.w + 100, num.cap + 90
    x, y = s.x0, s.cy - bh / 2
    pad = 36.0
    room = s.x1 - x - bw - 2 * pad
    t = k.text(k.f["title"], x + bw + pad, 500, k.by(84, 80, 72), at="cap", weight=800, track=-0.03, lines=2, lh=1.04, w=room)
    m = k.text(k.f["note"], x + bw + pad, 500, k.by(42, 42, 38), at="cap", weight=500, lines=2, lh=1.2, w=room) if k.f["note"] else None
    k.nodes.clear()
    w = bw + max(t.w, m.w if m else 0) + 2 * pad + 8
    body = t.h + (m.h + 32 if m else 0)
    k.rect(x + bw, y + bh / 2 - (body + 2 * pad) / 2, w - bw, body + 2 * pad, "panel/0.92", pivot="l", name="Strip").enter(0.3, 0.6, SWIPE, wipe="right", fade=False).leave(0.04, 0.35, SWIPE, wipe="right", fade=False)
    yy = y + bh / 2 - body / 2
    k.text(k.f["title"], x + bw + pad, yy, k.by(84, 80, 72), at="cap", weight=800, track=-0.03, lines=2, lh=1.04, w=room, name="Title").enter(0.45, 0.7, EXPO, dx=-60).leave(0.14, 0.22)
    if m:
        k.text(k.f["note"], x + bw + pad + 2, yy + t.h + 32, k.by(42, 42, 38), at="cap", weight=500, lines=2, lh=1.2, w=room, color="ink/0.86", name="Note").enter(0.54, 0.7, EXPO, dx=-60).leave(0.14, 0.22)
    k.rect(x, y, bw, bh, "accent", name="Block").enter(0, 0.4, QUINT, scale=0.6).leave(0, 0.3, scale=0.7)
    k.text(k.f["number"], x + bw / 2, s.cy, nz, align="center", at="mid", weight=400, w=500, font="display", color=on(k.accent), name="Rank").enter(0.05, 0.45, "linear", scale=[[0, 2.2, "in_quart"], [0.55, 0.95, "out_quad"], [1, 1]], fade=False, opacity=[[0, 0], [0.4, 1]]).leave(0, 0.3, scale=0.7)


@tpl("pov", "POV Line", "hook", "A small POV tag above the situation", "pov point of view meme shorts scenario",
     {"text": "you let the new guy steer", "tag": "POV"}, 3.5, ("#C6F432", WHITE, "#101114"), ("Montserrat", "Montserrat"), keep=("tag",), at="upper_third")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z = k.by(84, 90, 84)
    n = k.text(k.f["text"], s.cx, 500, z, align="center", at="cap", weight=800, track=-0.025, lines=5, lh=1.1, w=k.by(s.w * 0.62, s.w, s.w * 0.92), shadow="soft", name="Situation", strokes=[{"color": "#0E0F11", "width": 6 * k.u}])
    k.label(k.f["tag"], s.cx, 500 - 84, k.by(52, 58), fill="accent", align="center", weight=900, px=26, h=k.by(84, 94), r=14, name="Tag").turn(-3).enter(0, 0.5, SPRING, scale=0.3).leave(0, 0.26, scale=0.6)
    n.enter(0.16, 0.6, EXPO, unit="word", dy=36, st=0.05).leave(0.03, 0.26)


@tpl("meme", "Meme Top and Bottom", "hook", "Classic white capitals with a black edge, top and bottom", "meme impact funny top bottom text",
     {"top": "Said he knew the way", "bottom": "Third time past the goat"}, 3.5, ("#FFFFFF", WHITE, "#000000"), ("Anton", "Anton"), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    kw: D = {"align": "center", "weight": 400, "case": "upper", "lines": 3, "lh": 1.14, "font": "display", "w": s.w, "strokes": [{"color": "#000000", "width": 8 * k.u}]}
    z = k.by(118, 118, 110)
    a = k.text(k.f["top"], s.cx, s.y0 if not k.wide else k.dh * 0.065, z, at="cap", name="Top", **kw)
    a.enter(0, 0.3, "spring(320,24)", scale=1.25).leave(0, 0.15)
    if k.f["bottom"]:
        b = k.text(k.f["bottom"], s.cx, s.y1 if not k.wide else k.dh * 0.935, z, at="last", name="Bottom", **kw)
        b.enter(0.7, 0.3, "spring(320,24)", scale=1.25).leave(0, 0.15)


@tpl("hook_tape", "Crossed Tape", "hook", "Two strips of running tape cross the frame", "caution tape warning wait for it stop",
     {"text": "Wait for it"}, 3.5, ("#FFD400", INK, "#101114"), ("Archivo Black", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    h, z = k.by(132, 138), k.by(74, 78)
    ln = math.hypot(k.dw, k.dh) + 300
    one = f"{k.f['text']}   \u2022   "
    per = k.width(one.replace(" ", "\u00a0"), z, weight=400, case="upper", font="display")
    reps = max(2, math.ceil(ln / per) + 2)
    cx, cy = k.dw / 2, k.dh * k.by(0.5, 0.44, 0.48)
    tilt = k.by(9, 17, 12)
    for i, (rot, fill, ink) in enumerate(((tilt, "panel", "accent"), (-tilt, "accent", "ink"))):
        sg = -1 if i else 1
        r = k.rect(cx - ln / 2, cy - h / 2, ln, h, fill, name=f"Tape {i + 1}", shadow="float").turn(rot)
        r.enter(0.12 * i, 0.6, SWIPE, wipe="right" if i else "left", fade=False).leave(0.06 * (1 - i), 0.4, SWIPE, wipe="left" if i else "right", fade=False)
        t = k.text((one * reps).replace(" ", "\u00a0"), cx, cy, z, align="center", at="mid", weight=400, case="upper", color=ink if fill == "panel" else on(k.accent), font="display", w=99999, name=f"Tape text {i + 1}").turn(rot)
        a = math.radians(rot)
        px = {"expr": f"value + {sg * 120 * math.cos(a) * k.u:.2f}*(t - {k.dur / 2:.2f})", "value": t.d["transform"]["x"]}
        py = {"expr": f"value + {sg * 120 * math.sin(a) * k.u:.2f}*(t - {k.dur / 2:.2f})", "value": t.d["transform"]["y"]}
        t.put("transform.x", px).put("transform.y", py)
        t.enter(0.2 + 0.12 * i, 0.5, SWIPE, wipe="right" if i else "left", fade=False).leave(0.1 + 0.06 * (1 - i), 0.36, SWIPE, wipe="left" if i else "right", fade=False)
        for q in (r, t):
            q.fixed = q.free = True


@tpl("before_after", "Before / After Split", "hook", "A divider sweeps across and settles between two labels; two pictures compared: op before_after", "comparison split reveal transformation",
     {"before": "Before", "after": "After"}, 4, ("#FFFFFF", INK, "#101114"), ("Archivo", "Archivo"), keep=("after",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    z, h = k.by(56, 60), k.by(94, 100)
    m = k.dw / 2
    ln = k.vline(m, -10, k.dh + 10, 7, pivot="c", name="Divider")
    ln.fixed = ln.free = True
    ln.key("transform.x", [(0, -30), (0.45, k.dw * 0.74, "in_out_cubic"), (1.1, m)], "in_out_cubic", px=True).leave(0, 0.4, SWIPE, sy=0, fade=False)
    d = k.path("M20 34 L6 48 L20 62 M76 34 L90 48 L76 62", m - 48, k.dh / 2 - 48, 96, 96, stroke=INK, sw=8, name="Handle arrows")
    k.nodes.pop()
    o = k.shape("ellipse", m - 48, k.dh / 2 - 48, 96, 96, fill="accent", name="Handle", shadow="float")
    k.nodes.append(d)
    for n in (o, d):
        n.fixed = n.free = True
        n.enter(0.95, 0.45, SPRING, scale=0).leave(0, 0.26, scale=0)
    y = s.y0 + h / 2 if not k.wide else s.y1 - h / 2
    a = k.label(k.f["before"], s.x0, y, z, fill="panel/0.88", color="#FFFFFF", weight=700, px=30, h=h, r=12, w=m - s.x0 - 100, name="Before")
    b = k.label(k.f["after"], s.x1, y, z, fill="accent", align="right", weight=700, px=30, h=h, r=12, w=m - s.x0 - 100, name="After")
    a.enter(0.3, 0.7, EXPO, dx=-90).leave(0.03, 0.3, dx=-60)
    b.enter(0.75, 0.7, EXPO, dx=90).leave(0.03, 0.3, dx=60)


@tpl("day_counter", "Day Counter", "hook", "The word Day and a number that ticks up to today", "challenge series day progress diary",
     {"number": "41", "word": "Day", "note": "Still no wind"}, 3.5, ("#FF5A36", WHITE, "#101114"), ("Anton", "Archivo"), keep=("word",), at="center")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.dim(0.45)
    z = k.by(400, 380, 350)
    v = number(k.f["number"])
    a = k.width(k.f["word"], z, weight=400, case="upper", font="display")
    b = k.width(k.f["number"], z, weight=400, font="display")
    f = min(1.0, s.w / (a + b + z * 0.2))
    z, a, b = z * f, a * f, b * f
    x = s.cx - (a + b + z * 0.2) / 2
    y = s.cy - (40 if k.f["note"] else 0)
    w = k.text(k.f["word"], x, y, z, at="mid", weight=400, case="upper", font="display", w=a + 20, name="Word").rise(0, 0.9).sink(0.05, 0.4)
    n = k.text(k.f["number"], x + a + z * 0.2, y, z, at="mid", weight=400, color="accent", features=["tnum"], font="display", w=b + 40, name="Number")
    n.put("text.counter", v.counter(0.2 * k.tf, 0.9 * k.tf, max(0.0, v.v - 12), "out_cubic")).rise(0.08, 0.9).sink(0, 0.4)
    if k.f["note"]:
        k.text(k.f["note"], s.cx, w.last + 70, k.by(56, 60), align="center", at="cap", weight=600, w=s.w, name="Note").rise(0.5, 0.75).sink(0, 0.35)


# ================================================================================================ film


@tpl("credits_roll", "Credits Roll", "film", "Roles and names roll up the frame at an even speed", "end credits crew cast scroll",
     {"title": "The orchard keeper", "credits": ["Directed by=Ilse Brandt", "Written by=Tomas Rey", "Camera=June Park", "Sound=Ade Bello", "Editing=Lena Voss", "Music=The Slow Boats"]}, 12, ("#D8B26E", "#F4F0E8", "#060607"), ("Cinzel", "Manrope"), settle=1.0)  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    rows = k.pairs("credits", 60)
    k.fill("panel").enter(0, 0.6, "smooth").leave(0, 0.6, "smooth")
    z = k.by(46, 42, 42)
    lh = 1.9
    n = len(rows)
    y = 0.0
    top: Node | None = None
    if k.f["title"]:
        top = k.text(k.f["title"], s.cx, 0, k.by(104, 92, 88), align="center", at="cap", weight=600, lines=3, lh=1.2, w=s.w, font="display", name="Film title")
        y = top.last + 190
    gap = 28.0
    base: D = {"at": "cap", "lines": n, "lh": lh, "balance": False}
    left = k.text("\n".join(a for a, _ in rows), s.cx - gap, y, z, align="right", weight=400, color="ink/0.72", w=s.w / 2 - gap, name="Roles", **base)
    right = k.text("\n".join(b or " " for _, b in rows), s.cx + gap, y, min(z, left.size), weight=600, w=s.w / 2 - gap, name="Names", **base)
    if right.size < left.size - 0.3:  # keep both columns on the same lines
        k.drop(left)
        left = k.text("\n".join(a for a, _ in rows), s.cx - gap, y, right.size, align="right", weight=400, color="ink/0.72", w=s.w / 2 - gap, name="Roles", **base)
    ns = [q for q in (top, left, right) if q]
    end = max(q.y1 for q in ns)
    for q in ns:
        c = q.d["transform"]["y"]
        q.put("transform.y", {"kf": [{"t": 0, "v": round(c + (k.dh + 20) * k.u, 2), "ease": "linear"}, {"t": round(k.dur, 4), "v": round(c - (end + 20) * k.u, 2)}]})
        q.fixed = q.free = True
        q.leave(0, 0.3, "smooth")


@tpl("cast_card", "Cast Card", "film", "An actor and their role, set quietly in one corner", "opening credits starring actor name elegant",
     {"name": "Ilse Brandt", "role": "as Marguerite"}, 4, ("#E9D9B8", WHITE, "#101114"), ("Instrument Serif", "Instrument Serif"), at="bottom_right")  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.55, 0.45)
    r = k.text(k.f["role"], s.x1, s.y1, k.by(58, 64), align="right", at="last", weight=400, italic=True, color="accent", w=s.w, name="Role") if k.f["role"] else None
    n = k.text(k.f["name"], s.x1, r.y0 - 34 if r else s.y1, k.by(112, 116, 108), align="right", at="last", weight=400, track=-0.01, w=s.w, font="display", name="Name")
    n.enter(0, 0.95, "out_cubic", unit="char", blur=12, st=0.028).leave(0.06, 0.5, "smooth")
    if r:
        r.enter(0.55, 0.9, "smooth", blur=6).leave(0, 0.5, "smooth")


@tpl("film_subtitle", "Cinema Subtitle", "film", "Letterbox bars close in and a quiet subtitle sits on the lower one", "letterbox cinematic translation foreign film",
     {"text": "You said the bridge would hold.", "ratio": "2.39"}, 4, ("#F6E7A8", "#F6E7A8", "#000000"), ("Manrope", "Manrope"), keep=("ratio",))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    rt = max(0.5, min(4.0, number(k.f["ratio"]).v))
    bar = max(0.0, (k.dh - k.dw / rt) / 2) if k.wide else k.dh * 0.12
    if bar > 4:
        for i, y in enumerate((-4, k.dh - bar)):
            b = k.rect(-4, y, k.dw + 8, bar + 4, "panel", name=("Top bar", "Bottom bar")[i])
            b.fixed = b.free = True
            b.enter(0, 0.9, "in_out_quart", dy=(-1 if i == 0 else 1) * (bar + 8), fade=False).leave(0, 0.5, "in_out_quart", dy=(-1 if i == 0 else 1) * (bar + 8), fade=False)
    z = k.by(50, 54, 50)
    y = k.dh - bar - 46 if k.wide else k.dh - max(bar, k.dh * 0.2) - 60
    k.text(k.f["text"], s.cx, y, z, align="center", at="last", weight=500, lines=2 if k.wide else 4, lh=1.32, w=k.by(s.w * 0.7, s.w, s.w * 0.92), shadow="soft", strokes=[{"color": "#000000B0", "width": 2.5 * k.u}], name="Subtitle").enter(0.45, 0.35, "smooth").leave(0.1, 0.25, "smooth")


@tpl("warning", "Content Warning", "film", "Full black card with a sign and a short notice", "viewer discretion advisory flashing lights notice",
     {"title": "Contains flashing lights", "text": "The scene at 12 minutes may affect viewers with photosensitive epilepsy."}, 5, ("#FFC22E", WHITE, "#0A0B0D"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.fill("panel").enter(0, 0.4, "smooth").leave(0, 0.45, "smooth")
    z = k.by(92, 88, 82)
    ic = 150.0
    w = k.by(min(s.w, 1240), s.w, s.w)
    kw: D = {"weight": 800, "track": -0.03, "lines": 3, "lh": 1.04, "font": "display"}
    if k.wide:
        x = s.cx - w / 2
        tx = x + ic + 64
        t = k.text(k.f["title"], tx, 0, z, at="cap", w=w - ic - 64, **kw)
        b = k.text(k.f["text"], tx, 0, 44, at="cap", weight=400, lines=5, lh=1.38, w=w - ic - 64) if k.f["text"] else None
        k.nodes[1:] = []
        y = s.cy - (t.h + (b.h + 50 if b else 0)) / 2
        iy, ix = y + ic / 2 - 8, x + ic / 2
        used = max(t.w, b.w if b else 0) + ic + 64
        dx = (w - used) / 2
        tx, ix = tx + dx, ix + dx
        tw = w - ic - 64
    else:
        tx, tw = s.x0, s.w
        t = k.text(k.f["title"], tx, 0, z, at="cap", w=tw, **kw)
        b = k.text(k.f["text"], tx, 0, 48, at="cap", weight=400, lines=8, lh=1.38, w=tw) if k.f["text"] else None
        k.nodes[1:] = []
        y = s.cy - (ic + 70 + t.h + (b.h + 54 if b else 0)) / 2
        ix, iy = s.x0 + ic / 2, y + ic / 2
        y += ic + 70
    k.icon("warning", ix, iy, ic, "accent", name="Sign").enter(0.25, 0.6, EXPO, scale=0.7).leave(0.05, 0.35, "smooth")
    k.text(k.f["title"], tx, y, z, at="cap", w=tw, name="Title", **kw).enter(0.35, 0.75, EXPO, unit="line", dy=34, st=0.07).leave(0.05, 0.35, "smooth")
    if b:
        k.text(k.f["text"], tx + 2, y + t.h + (50 if k.wide else 54), k.by(44, 48), at="cap", weight=400, lines=8, lh=1.38, w=tw, color="ink/0.86", name="Text").enter(0.55, 0.7, "smooth", dy=20).leave(0.05, 0.35, "smooth")


@tpl("disclaimer", "Small Print", "film", "One quiet line of small print at the foot of the frame", "legal notice fine print dramatisation ad terms",
     {"text": "Professional driver, closed road. Do not attempt."}, 5, ("#FFFFFF", WHITE, "#101114"), ("Archivo", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.scrim("bottom", 0.5, 0.2 if k.wide else 0.3)
    k.text(k.f["text"], s.cx, k.by(k.dh * 0.95, s.y1, k.dh * 0.95), k.by(30, 32), align="center", at="last", weight=500, track=0.005, lines=3, lh=1.32, color="ink/0.95", w=s.w, name="Small print").enter(0.1, 0.5, "smooth").leave(0, 0.4, "smooth")


@tpl("the_end", "The End", "film", "Two words close the film as the picture falls to black", "finale closing ending fin black",
     {"text": "The end", "note": ""}, 5, ("#F4E7C8", "#F4E7C8", "#050506"), ("Playfair Display", "Playfair Display"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    k.fill("panel").enter(0, 1.1, "smooth").leave(0, 0.02)
    n = k.text(k.f["text"], s.cx, s.cy, k.by(220, 196, 190), align="center", at="mid", weight=400, italic=True, track=-0.02, lines=2, lh=1.1, w=s.w, font="display", name="Words")
    n.enter(0.7, 1.15, "out_cubic", unit="char", blur=18, st=0.05).leave(0, 0.6, "smooth")
    n.put("transform.scale", {"expr": "1 + 0.03*p", "value": 1})
    if k.f["note"]:
        k.text(k.f["note"], s.cx, n.last + 90, k.by(44, 46), align="center", at="cap", weight=400, color="ink/0.8", lines=2, lh=1.3, w=s.w * 0.8, name="Note").enter(1.1, 0.8, "smooth").leave(0, 0.5, "smooth")


@tpl("letterbox_title", "Letterbox Title", "film", "Bars close to a wide frame and the title opens between them", "cinematic bars opening trailer scope",
     {"text": "Low tide"}, 4.5, ("#FFFFFF", WHITE, "#000000"), ("Barlow Condensed", "Archivo"))  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    bar = k.by(k.dh * 0.13, k.dh * 0.24, k.dh * 0.17)
    k.dim(0.3)
    for i, y in enumerate((-4, k.dh - bar)):
        b = k.rect(-4, y, k.dw + 8, bar + 4, "panel", name=("Top bar", "Bottom bar")[i])
        b.fixed = b.free = True
        sg = -1 if i == 0 else 1
        b.enter(0, 0.95, "in_out_quart", dy=sg * (bar + 8), fade=False).leave(0, 0.5, "in_out_quart", dy=sg * (bar + 8), fade=False)
    n = k.text(k.f["text"], s.cx, k.dh / 2, k.by(300, 250, 240), align="center", at="mid", weight=700, case="upper", track=0.02, lines=k.by(1, 3, 2), lh=0.96, w=s.w, h=(k.dh - 2 * bar) * 0.8, font="display", name="Title")
    n.enter(0.45, 0.95, "in_out_quart", wipe="h", fade=False).leave(0.1, 0.45, "in_out_quart", wipe="h", fade=False)
    n.put("transform.scale", {"expr": "1 + 0.03*p", "value": 1})


# ================================================================================================ public


def _fields(t: Template, text: Any) -> D:
    names = list(t.fields)
    if text is None:
        return dict(t.fields)
    if isinstance(text, (list, tuple)):
        text = {next((n for n in names if isinstance(t.fields[n], list)), names[0]): list(text)}
    if isinstance(text, (str, int, float)):
        parts = [p.strip() for p in str(text).split("|")]
        got: D = {}
        for i, n in enumerate(names):
            if not parts:
                break
            if isinstance(t.fields[n], list):
                if i == len(names) - 1:
                    got[n], parts = parts, []
                else:
                    tail = len(names) - 1 - i
                    cut = max(1, len(parts) - tail) if i == 0 and len(parts) > tail + 1 else len(parts)
                    got[n], parts = parts[:cut], parts[cut:]
            else:
                got[n] = parts.pop(0)
        if parts:
            raise UserError(f"{t.id} takes {len(names)} fields and got {len(parts)} too many", f"Order: {' | '.join(names)}")
        text = got
    if not isinstance(text, dict):
        raise UserError(f"text must be a string or an object, got {type(text).__name__}", f"Fields of {t.id}: {', '.join(names)}")
    bad = [q for q in text if q not in t.fields]
    if bad:
        raise UserError(f"Title {t.id!r} has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(names)}")
    out: D = {}
    for n in names:
        v = text.get(n)
        if v is None:
            v = t.fields[n] if n in t.keep else [] if isinstance(t.fields[n], list) else ""
        if isinstance(v, str) and isinstance(t.fields[n], list):  # "Mon=420|Tue=510" where a list belongs
            v = [q.strip() for q in re.split(r"[|\n]", v) if q.strip()]
        out[n] = v if isinstance(v, (list, dict)) else str(v).strip()
    for n in names:
        if not out[n] and (n == names[0] or (isinstance(t.fields[n], list) and n not in t.optional)):
            raise UserError(f"Title {t.id!r} needs {n!r}", f"For example {n}={t.fields[n]!r}. All fields: {', '.join(names)}")
    return out


def _misfit(t: Template, values: D, e: UserError) -> UserError:
    """An error from inside a title, with the field it is about and how that field is written."""
    for n, v in values.items():
        want = t.fields[n]
        if isinstance(want, list) and want and all("=" in str(q) for q in want):
            for i, q in enumerate(v if isinstance(v, list) else [v], 1):
                if not all(pair(q)):
                    return UserError(f"{t.id}: item {i} of {n!r} is {q!r}, and every item needs two parts", f'Write "name=value": {{"{n}": {json.dumps(want[:3], ensure_ascii=False)}}}')
    return UserError(f"{t.id}: {e.message}", f"{e.hint or ''}. The fields as they should look: {json.dumps(t.fields, ensure_ascii=False)}".lstrip(". "))


def _palette(t: Template, doc: Project, colors: list[str] | None) -> list[str]:
    pal = [*t.colors[:3], (t.colors[3:] or t.colors[:1])[0]]
    given = list(colors or [])
    if given:
        for c in given:
            if c is not None:
                parse_color(c)
        for i, c in enumerate(given[:4]):
            if c is not None:
                pal[i] = to_hex(parse_color(c))
        if len(given) < 4 and len(t.colors) < 4:
            pal[3] = pal[0]
        elif len(given) < 4 and given[0] is not None:
            pal[3] = shade(pal[0], 0.35)
        return pal
    brand = doc.brand.get("colors") if doc.brand else None
    if isinstance(brand, dict):
        first = next((brand[q] for q in ("accent", "primary", "main") if q in brand), None) or next(iter(brand.values()), None)
        second = brand.get("secondary") or brand.get("accent2")
    else:
        first, second = (brand[0] if brand else None), (brand[1] if brand and len(brand) > 1 else None)
    if first:
        pal[0] = to_hex(parse_color(first))
        pal[3] = to_hex(parse_color(second)) if second else shade(pal[0], 0.35) if len(t.colors) > 3 else pal[0]
    return pal


def _fonts(t: Template, doc: Project, params: D) -> tuple[str, str]:
    head, body = t.fonts if t.own_font or not doc.font else (doc.font if q == "Inter" else q for q in t.fonts)
    brand = (doc.brand.get("fonts") if doc.brand else None) or {}
    if brand and not t.own_font:
        if isinstance(brand, (list, tuple)):
            brand = {"heading": brand[0], "body": brand[-1]}
        elif isinstance(brand, str):
            brand = {"heading": brand, "body": brand}
        brand = {q: v.get("family") if isinstance(v, dict) else v for q, v in brand.items()}
        head = next((brand[q] for q in ("heading", "display", "title", "headline", "primary") if brand.get(q)), head)
        body = next((brand[q] for q in ("body", "text", "secondary") if brand.get(q)), body)
    return str(params.get("font") or head), str(params.get("body_font") or params.get("font") or body)


COMMON = ("font", "body_font")
SPOKEN = {"when": None, "room": 0.0}  # filled in by op title from the transcript: when each word is said, and how early the title may begin


def _spot(where: Any, width: float = 0, height: float = 0) -> tuple[float, float]:
    """A named spot, [x, y] in canvas pixels like everywhere else, or [x, y] as fractions of the frame."""
    from ..ops.fields import POSITIONS

    if isinstance(where, (list, tuple)):  # "50%" works here as it does for clips
        where = [float(q.strip()[:-1]) / 100 if isinstance(q, str) and re.fullmatch(r"\s*-?[\d.]+\s*%\s*", q) else q for q in where]
    if isinstance(where, str):
        key = where.strip().lower().replace(" ", "_").replace("-", "_")
        if key in POSITIONS:
            return POSITIONS[key]
    elif isinstance(where, (list, tuple)) and len(where) == 2 and all(isinstance(q, (int, float)) and -0.5 <= q <= 1.5 for q in where):
        return float(where[0]), float(where[1])
    elif width and height and isinstance(where, (list, tuple)) and len(where) == 2 and all(isinstance(q, (int, float)) for q in where):
        x, y = where[0] / width, where[1] / height
        if -0.5 <= x <= 1.5 and -0.5 <= y <= 1.5:
            return x, y
        raise UserError(f"Position {list(where)} is far outside the {width:g}x{height:g} frame", "Use canvas pixels, fractions 0..1 or a name such as lower_third")
    raise UserError(f"Unknown position {where!r}", f"Use {', '.join(POSITIONS)}, or [x, y] in canvas pixels")


def build(
    template: str, doc: Project, seq: Sequence, text: Any = None, duration: float | None = None, colors: list[str] | None = None, position: Any = None, scale: float = 1.0,
    params: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Clips (dicts for Clip.model_validate plus "layer") for a template on this sequence, and {"group", "duration"}.

    text: string for the main field, "|" separates fields; or {field: value}; None shows the sample. colors: [accent, text, panel, second
    accent]. position: a name such as "top_right" or [x, y] in canvas pixels (values up to 1.5 are read as fractions). params: "font", "body_font" and the template's own.
    """
    t = TEMPLATES.get(template)
    if t is None:
        words = [w for w in re.split(r"[\s_]+", str(template).lower()) if len(w) > 1]
        near = [i for i, x in TEMPLATES.items() if any(w in f"{i} {x.name} {x.category} {x.tags}".lower() for w in words)]
        raise UserError(f"No title template {template!r}", f"{'Close: ' + ', '.join(near[:14]) if near else 'Templates: ' + ', '.join(TEMPLATES)}")
    params = params or {}
    how = {"position": position, "scale": float(scale or 1.0), "params": dict(params)}
    known = {**dict.fromkeys(COMMON), **t.params, **(SPOKEN if t.spoken else {})}
    bad = [q for q in params if q not in known]
    if bad:
        raise UserError(f"Title {t.id!r} has no parameter {', '.join(map(repr, bad))}", f"Parameters: {', '.join(known)}")
    if duration is not None and duration < 0.4:
        raise UserError("A title needs at least 0.4 seconds")
    scale = float(scale or 1.0)
    if not 0.2 <= scale <= 4:
        raise UserError("scale must be between 0.2 and 4")
    dur = float(duration or t.dur)
    values = _fields(t, text)
    pal, fonts = _palette(t, doc, colors), _fonts(t, doc, params)
    if "target" in t.params and position is not None:  # callouts point at a place instead of sitting in one
        fx, fy = _spot(position, seq.width, seq.height)
        params = {"target": [0.14 + 0.72 * fx, 0.14 + 0.72 * fy] if isinstance(position, str) else [fx, fy], **params}
        position = None
    elif isinstance(params.get("target"), (list, tuple)):
        params = params | {"target": list(_spot(params["target"], seq.width, seq.height))}

    def make(tf: float, xf: float) -> Kit:
        k = Kit(t, seq.width, seq.height, values, dur, pal, fonts, scale, {**t.params, **params})
        k.plain = next((q for q in reversed(fonts) if q not in t.fonts), doc.font or "Inter")
        k.tf, k.xf = tf, xf
        t.make(k)
        for n in k.nodes:
            if "anim_out" not in n.d and ("start" not in n.d or "on" in n.d):
                n.leave(0, 0.3, "smooth")
        return k

    try:
        k = make(1.0, 1.0)
    except UserError as e:
        raise _misfit(t, values, e) from None
    tf = min(1.0, t.settle * dur / k.settle) if k.settle else 1.0  # short titles arrive faster instead of never settling
    xf = min(1.0, 0.22 * dur / k.exit) if k.exit else 1.0
    if tf < 1 or xf < 1:
        k = make(tf, xf)

    b, s = k.bounds(), k.safe
    where = position if position is not None else t.at
    dx = dy = 0.0
    if where is not None:
        fx, fy = _spot(where, seq.width, seq.height)
        if isinstance(where, str):  # names place the block inside the safe area
            dx = s.x0 + fx * (s.w - b.w) - b.x0
            dy = (max(s.y0, min(k.dh * fy - b.h / 2, s.y1 - b.h)) if "third" in where else s.y0 + fy * (s.h - b.h)) - b.y0
        else:
            dx, dy = fx * k.dw - b.cx, fy * k.dh - b.cy
            if b.h < k.dh * 0.96:  # keep all of it in the frame
                dy = min(max(dy, k.dh * 0.02 - b.y0), k.dh * 0.98 - b.y1)
            dx = min(max(dx, k.dw * 0.02 - b.x0), k.dw * 0.98 - b.x1)
        if b.w >= s.w:
            dx = 0.0
    if dx or dy:
        k.shift(dx, dy)
        for n in k.nodes:
            if n.shade:
                k.reshade(n, Box(b.x0 + dx, b.y0 + dy, b.x1 + dx, b.y1 + dy))

    clips: list[D] = []
    on: list[int | None] = []
    ends: list[float] = []  # last end time per layer, so parts that follow each other share one
    for n in k.nodes:
        d = {q: v for q, v in n.d.items() if q != "_box"}
        d.setdefault("start", 0.0)
        d.setdefault("duration", dur)
        a = d["start"]
        below = max((c["layer"] for c in clips if c["start"] < a + d["duration"] - 1e-6 and c["start"] + c["duration"] > a + 1e-6), default=-1)
        lay = below + 1
        while len(ends) <= lay:
            ends.append(-1e9)
        while ends[lay] > a + 1e-6:
            lay += 1
            if len(ends) <= lay:
                ends.append(-1e9)
        ends[lay] = a + d["duration"]
        on.append(d.pop("on", None))
        clips.append({**d, "layer": lay})
    how |= {"title": t.id, "text": values, "duration": dur, "colors": pal, "size": [seq.width, seq.height], "params": {**how["params"], "font": fonts[0], "body_font": fonts[1]}}
    return clips, {"group": new_id("g"), "duration": dur, "made": how, "on": on}


def listing() -> list[dict[str, Any]]:
    return [
        {"id": t.id, "name": t.name, "category": t.category, "desc": t.desc, "tags": t.tags, "fields": t.fields, "duration": t.dur, **({"params": t.params} if t.params else {}), **({"params_mean": t.about} if t.about else {})}
        for t in TEMPLATES.values()
    ]


from . import spoken_titles  # noqa: E402, F401 - registers its templates
