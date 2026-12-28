"""Footage that does not fill the picture: floating behind glass over its own light, or a speaker who makes room in a window."""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Literal

import numpy as np

from ..core import timeline as tl
from ..core.anim import EvalCtx, num, vec2
from ..core.errors import UserError
from ..core.model import AnimPreset, Background, Border, Clip, Effect, Track, View
from ..core.retime import source_time
from .clips import Ref, picture_box, split
from .registry import Ed, op
from .structure import into

SWIPE = "cubic-bezier(0.76,0,0.18,1)"
KINDS = ("video", "image", "svg", "sequence", "compare", "html")


def _shape(ed: Ed, c: Clip) -> float:
    """Width over height of what a clip shows."""
    a = ed.doc.assets.get(c.asset or "")
    if a and a.width and a.height:
        return a.width / a.height
    s = ed.doc.sequences.get(c.sequence or "") or ed.seq
    return s.width / s.height


def face_of(ed: Ed, c: Clip) -> tuple[float, float, float] | None:
    """The middle and width of the speaker's face in the source picture (0..1), as it mostly is during a clip."""
    lo, hi = tl.source_range(c)
    best: tuple[float, float, float] | None = None
    for d in ed.doc.tracks_data.values():
        if d.get("kind") != "face" or c.asset not in (d.get("asset"), *d.get("copies", ())):
            continue
        ts, ws = d["t"], d.get("w")
        if not ts or not ws or hi < ts[0] - 0.05 or lo > ts[-1] + 0.05:
            continue
        at = np.linspace(max(lo, ts[0]), max(max(lo, ts[0]), min(hi, ts[-1])), 25)
        x, y, w = (float(np.median(np.interp(at, ts, d[f]))) for f in ("x", "y", "w"))
        if best is None or w > best[2]:
            best = (x, y, w)
    return best


def _dim(ed: Ed, c: Clip) -> float:
    """How far the light behind a clip is turned down: a white page would light up the whole room, a night shot needs nothing."""
    if ed.grab is None:
        return 0.55
    alone = c.model_copy(deep=True, update={"background": None, "effects": []})
    t = min(max(c.start + 0.4 * c.duration, c.start), c.end - 1e-3)
    seq = ed.seq.model_copy(update={"id": "_dim", "tracks": [Track(id="v", clips=[alone])], "camera": None, "effects": []})
    f = ed.grab(ed.doc.model_copy(update={"sequences": {**ed.doc.sequences, "_dim": seq}}), "_dim", [t], 96)[0]
    lit = f[..., :3].astype(float).mean(2)
    mean = float(lit[lit > 2].mean()) / 255 if (lit > 2).any() else 0.2
    return round(min(0.9, max(0.35, 1 - 0.15 / max(0.05, mean))), 2)


@op("structure")
def glass(
    ed: Ed, clip: Ref = "main", width: float = 0.78, height: float = 0.74, ratio: float | None = None, x: float = 0.5, y: float = 0.44, radius: float = 34, color: str = "#CFF3FF", push: float = 0.07,
    light: bool | None = None, focus: list[float] | None = None, off: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Put footage behind glass: a floating frame with round corners and a thin glowing edge, over its own blurred light, and a slow push into the
    picture inside it. For 16:9 films over a voice (help("style:glass")). width, height: the most room it takes, as shares of the canvas; the frame
    keeps the shape of the footage unless ratio (width over height) is given. x, y: its middle, 0..1. light: false leaves out the blurred light,
    by itself where a background such as grid_floor lies below. off=true takes the glass away again."""
    W, H = ed.seq.width, ed.seq.height
    u = min(W, H) / 1080
    done = []
    for tr, c in ed.select(clip):
        if c.kind not in KINDS:
            continue
        had = any(e.id.startswith("glass_") for e in c.effects)
        if off and not had:
            continue
        c.effects = [e for e in c.effects if not e.id.startswith("glass_")]
        if off:
            c.made = None
            c.size, c.view, c.border, c.background, c.radius = None, None, None, None, 0.0
            c.crop.left = c.crop.right = c.crop.top = c.crop.bottom = 0.0
            c.transform.x, c.transform.y, c.fit = "50%", "50%", "cover"
            if c.anim_in and c.anim_in.type == "zoom_in_soft":
                c.anim_in = None
            ed.touched.append(c.id)
            done.append(c.id)
            continue
        if c.device is not None:
            raise UserError(f"{c.id} is drawn in a {c.device.type} already", "op device with type=\"none\" first")
        a = ratio or _shape(ed, c)
        w = min(width * W, height * H * a)
        h = w / a
        into(ed, c, (x * W - w / 2, y * H - h / 2, w, h), focus or [0.5, 0.5])
        c.made = {"op": "glass", "args": {"width": width, "height": height, "ratio": ratio, "x": x, "y": y, "radius": radius, "color": color, "push": push, "light": light, "focus": focus}}
        c.radius = round(radius * u, 2)
        c.border = Border(width=round(2.2 * u, 2), color=f"{color[:7]}D0")
        c.effects += [
            Effect(id=f"glass_glow_{c.id}", type="outer_glow", params={"color": color[:7], "size": round(30 * u, 1), "intensity": 0.55, "spread": 0.0, "opacity": 0.5}),
            Effect(id=f"glass_shadow_{c.id}", type="drop_shadow", params={"opacity": 0.6, "blur": round(80 * u, 1), "distance": round(26 * u, 1)}),
        ]
        at, d = float(c.transform.y), c.duration  # type: ignore[arg-type] - into gives plain numbers
        c.transform.y = {"kf": [{"t": 0.0, "v": round(at + 5 * u, 2), "ease": "linear"}, {"t": d, "v": round(at - 5 * u, 2)}]}
        if push:
            c.view = View(zoom={"kf": [{"t": 0.0, "v": 1.0, "ease": "in_out_sine"}, {"t": d, "v": round(1 + push, 4)}]})
        below = any(q.kind in ("generator", "gradient", "solid") and q.start < c.end - 1.5 / ed.fps and q.end > c.start + 1.5 / ed.fps for t in ed.seq.tracks[: ed.seq.tracks.index(tr)] for q in t.clips)
        c.background = Background(type="blur", amount=round(110 * u, 1), dim=_dim(ed, c)) if (light if light is not None else not below) else None
        if not any(q is not c and abs(q.end - c.start) < 1.5 / ed.fps and q.border is not None for q in tr.clips):  # only the first of a run lands
            c.anim_in = AnimPreset(type="zoom_in_soft", duration=0.2, params={"scale": 0.94, "opacity": 1})
        ed.touched.append(c.id)
        done.append(c.id)
    if not done:
        raise UserError("Nothing here is behind glass" if off else "There is no footage to put behind glass", "clip: a video, picture or nested sequence")
    return {"glass": done} if not off else {"without_glass": done}


def _air(ed: Ed, c: Clip, shape: float) -> list[tuple[float, float]]:
    """(clip time, room between the hair and the upper edge of the footage as a share of its height) during a clip. shape: width over height."""
    out = []
    for i in range(25):
        t = c.duration * i / 24
        s = source_time(c, min(t, c.duration - 1e-3))
        for d in ed.doc.tracks_data.values():
            if d.get("kind") == "face" and c.asset in (d.get("asset"), *d.get("copies", ())) and d["t"] and d.get("w") and d["t"][0] - 0.05 <= s <= d["t"][-1] + 0.05:
                y, w = np.interp(s, d["t"], d["y"]), np.interp(s, d["t"], d["w"])
                out.append((t, float(y - max(0.8 * w * shape, 1.08 * np.interp(s, d["t"], d["h"]) if d.get("h") else 0.0))))
    return out


@op("structure")
def frame_face(ed: Ed, clip: Ref = "main", x: float = 0.5, y: float = 0.5, width: float | None = None, push: float = 0.05, room: bool | None = None) -> dict[str, Any]:
    """Frame a speaker by the face: its middle stands at x, y (0..1 of the canvas) and it is ``width`` wide (0..1; omitted: as large as the footage
    shows it, and the same in all the shots named). push: how much it grows during the shot, 0.03 to 0.08, or below 0 to pull back. Footage whose head stands too
    high for a title gets plain room above, made from its own upper edge (room=false: never). Needs media_tool detect_faces. From one shot to
    the next a face either keeps its size or changes it by 1.6 times or more; the answer gives the step."""
    W, H = ed.seq.width, ed.seq.height
    done: list[dict[str, Any]] = []
    shots = [c for _, c in sorted(ed.select(clip), key=lambda q: q[1].start) if c.kind in ("video", "image") and not any(k.type == "asset" for k in c.masks)]
    if width is None and len(shots) > 1:  # people lean in and back between two takes; together they get one size
        own = [f[2] * max(1.0, (H / q.height) / (W / q.width)) for c in shots if (f := face_of(ed, c)) and (q := ed.asset(c.asset or "")) and q.width and q.height]
        width = max(own) if own and 1.02 < max(own) / min(own) < 1.35 else None
    for c in shots:
        face = face_of(ed, c)
        a = ed.asset(c.asset or "")
        if face is None:
            raise UserError(f"No face is known in {a.name} during {c.id}", f"media_tool(tool='detect_faces', asset='{a.id}') first")
        if c.device or c.border or c.view:
            raise UserError(f"{c.id} is in a frame already", "op frame_face is for footage that fills the picture")
        fx, fy, fw = face
        k = max(W / a.width, H / a.height)
        w, h = a.width * k, a.height * k
        low, high = sorted((1.0, 1.0 + push))
        z = max(1.0, width * W / (fw * w)) if width else 1.0
        z /= low if push < 0 else 1.0
        # as far as the picture reaches; above the head it may be continued
        px = min(max(x * W, W - (1 - fx) * w * z * low), fx * w * z * low)
        reach = fy * h * z * low
        want = max(y * H, H - (1 - fy) * h * z * low)
        gap = max(0.0, want - reach)
        head = max(0.0, fy - 0.78 * fw * w / h)  # from the upper edge of the footage to the hair, as a share of it
        most = 0.2 * H if head * h * z > 0.03 * H else 0.0
        add = min(gap, most) if room is not False else 0.0
        py = reach + add if gap else want
        c.fit, c.size, c.background = "cover", None, None  # its size is that of the canvas, also when the canvas changes
        c.crop.left = c.crop.right = c.crop.top = c.crop.bottom = 0.0
        c.transform.anchor = [round(fx, 4), round(fy, 4)]
        c.transform.x, c.transform.y = round(px, 2), round(py, 2)
        c.transform.scale = {"kf": [{"t": 0.0, "v": round(z, 4), "ease": "in_out_sine"}, {"t": c.duration, "v": round(z * (1 + push), 4)}]} if push else round(z, 4)
        c.name = c.name or "Speaker"
        info: dict[str, Any] = {"clip": c.id, "face": [round(px / W, 3), round(py / H, 3)], "face_width": round(fw * w * z / W, 3), "enlarged": round(k * z * high, 2)}
        air = _air(ed, c, w / h) if add > 1 else []
        if hair := [t for t, q in air if q < -0.02]:
            ed.warn(f"The hair of {c.id} reaches the upper edge of the footage from {hair[0]:.1f}s to {hair[-1]:.1f}s of the clip, so the room above shows it again as a dark patch: begin the shot later, or room=false")
        if add > 1:
            c.background = Background(type="edge", amount=round(max(6.0, 0.7 * min((q for _, q in air), default=0.02) * h * z), 1))  # the room is made from what lies above the hair
            info["room_above"] = round(add)
        ed.touched.append(c.id)
        done.append(info)
    if not done:
        raise UserError("There is no footage of a speaker there", "clip: the shot, or \"main\"")
    for one, two in pairwise(done):
        step = max(two["face_width"], one["face_width"]) / max(1e-6, min(two["face_width"], one["face_width"]))
        two["step"] = round(step, 2)
        if 1.08 < step < 1.6:
            ed.warn(f"The face changes its size {step:.2f} times from {one['clip']} to {two['clip']}: that reads as a mistake. Keep the size, or make the step 1.6 times or more")
    if (much := max(q["enlarged"] for q in done)) > 1.4:
        ed.warn(f"The footage is shown at up to {much:.1f} times its size and will look soft: a smaller width, or help(\"enlarge\")")
    return {"framed": done}


PLACES = {"top": (0.075, 0.13, 0.85, 0.335), "left": (0.045, 0.1, 0.43, 0.8), "right": (0.525, 0.1, 0.43, 0.8), "center": (0.2, 0.15, 0.6, 0.5)}


@op("structure")
def window(ed: Ed, at: Any, until: Any = None, clip: str | None = None, place: Literal["top", "left", "right", "center"] | list[float] | None = None, radius: float = 40, move: float = 0.5, zoom: float = 1.0, focus: list[float] | None = None, ground: str = "blur") -> dict[str, Any]:
    """The speaker makes room: the footage shrinks into a rounded window and opens again, while the words go on. at: when the window stands, so the
    move begins ``move`` seconds earlier; until: when it begins to open again (omitted: it stays until the clip ends). place: top, left, right, center (omitted: top, in a wide picture left) or
    [x, y, w, h] as shares of the canvas. The face stays in the middle of the window (media_tool detect_faces, or focus=[x, y] of the
    picture). ground: "blur" = the footage itself, blurred and dark, or a colour. Lists beside it: op title with opening_list."""
    t0 = ed.time(at)
    t1 = ed.time(until) if until is not None else None
    main = ed.find(clip)[1] if clip else next((c for t in ed.seq.tracks if t.type == "video" for c in t.clips if c.kind in ("video", "image") and c.enabled and c.start <= t0 < c.end), None)
    if main is None:
        raise UserError("No footage is on screen at that time", "clip: the shot of the speaker")
    if main.device or main.view or main.border:
        raise UserError(f"{main.id} is in a frame already", "op window is for footage that fills the picture")
    if t1 is not None and t1 + 0.7 * move > main.end:  # no room to open again: the next shot does it, with its cut
        t1, until = None, None
    a = max(main.start, t0 - move)
    b = min(main.end, t1 + move) if t1 is not None else main.end
    if b - a < 2 * move:
        raise UserError(f"The window would be open for only {b - a:.2f}s", "until: at least a second later")
    if any(c is not main and any(k.type == "asset" for k in c.masks) and c.asset == main.asset and c.start < b and c.end > a for t in ed.seq.tracks for c in t.clips):
        raise UserError("The person is cut out in front of a title at that time, and the cut-out would not shrink along", "Put the window beside such a title, not under it")
    c = main
    if a > c.start + 1.5 / ed.fps:
        c = ed.find(split(ed, a, c.id)["new_clips"][0])[1]
    if b < c.end - 1.5 / ed.fps:
        split(ed, b, c.id)
        c = ed.find(c.id)[1]
    if isinstance(place, list) and (len(place) != 4 or not all(0 <= v <= 1 for v in place)):
        raise UserError("place needs [x, y, w, h], each 0..1 of the canvas", f"or {', '.join(PLACES)}")
    face, d = face_of(ed, c), c.duration
    ends = []
    for t in (0.0, d):
        x, y, w, h = picture_box(ed, c, t)
        ctx = EvalCtx(t=t, dur=d, T=c.start + t, fps=ed.fps, w=ed.seq.width, h=ed.seq.height)
        ax, ay = vec2(c.transform.anchor, ctx)
        cut = [num(v, ctx) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom)]
        ends.append([ax, ay, (x + ax * w) / ed.seq.width, (y + ay * h) / ed.seq.height, w / _cover(ed, c)[0], *cut])
    opens = t0 - move < c.start - 1.5 / ed.fps  # it begins inside the window
    c.made = {"op": "window", "place": place, "radius": radius, "zoom": zoom, "focus": focus or ([face[0], face[1] + 0.04] if face else [0.5, 0.42]), "ground": ground, "ends": ends,
              "stands": 0.0 if opens else min(d, t0 - c.start), "leaves": None if t1 is None else t1 - c.start, "length": d}  # fmt: skip
    box = _into_window(ed, c)
    ed.tie(c, "start", at, round(c.start - t0, 6))
    if until is not None:
        ed.tie(c, "end", until, round(c.end - (t1 or 0.0), 6))
    ed.touched.append(c.id)
    return {"clip": c.id, "window": [round(v) for v in box], "from": round(c.start, 3), "to": round(c.end, 3), **({} if face or focus else {"note": "No face is known here: media_tool detect_faces, or focus=[x, y]"})}


def _cover(ed: Ed, c: Clip) -> tuple[float, float]:
    """Size of a clip's picture where it just fills the canvas, px."""
    a, W, H = _shape(ed, c), ed.seq.width, ed.seq.height
    return (W, W / a) if W / a >= H else (H * a, H)


def _into_window(ed: Ed, c: Clip) -> tuple[float, float, float, float]:
    """Set a clip on its way into the window it was given, on the canvas as it is now. Returns the window, px."""
    m = c.made or {}
    W, H, u = ed.seq.width, ed.seq.height, min(ed.seq.width, ed.seq.height) / 1080
    place = m["place"] or ("left" if W > 1.2 * H else "top")
    q = PLACES[place] if isinstance(place, str) else tuple(place)
    wx, wy, ww, wh = q[0] * W, q[1] * H, q[2] * W, q[3] * H
    cw, ch = _cover(ed, c)
    pw, ph = cw * m["ends"][0][4], ch * m["ends"][0][4]  # the size the picture has when the move begins is its size; everything after is a scale of it
    k = max(ww / pw, wh / ph) * max(1.0, m["zoom"])
    fx, fy = m["focus"]
    sw, sh = ww / (pw * k), wh / (ph * k)
    left, top = max(0.0, min(1 - sw, fx - sw / 2)), max(0.0, min(1 - sh, fy - sh / 2))
    stand = {"scale": k, "x": wx + ww / 2 + (0.5 - left - sw / 2) * pw * k, "y": wy + wh / 2 + (0.5 - top - sh / 2) * ph * k, "left": left, "top": top, "right": 1 - left - sw, "bottom": 1 - top - sh, "radius": m["radius"] * u / k}

    def full(e: list[float]) -> dict[str, float]:
        ax, ay, x, y, size, *cut = e
        w, h = cw * size, ch * size
        return {"scale": w / pw, "x": x * W + (0.5 - ax) * w, "y": y * H + (0.5 - ay) * h, **dict(zip(("left", "top", "right", "bottom"), cut)), "radius": 0.0}

    states = [(0.0, stand if not m["stands"] else full(m["ends"][0])), *([(m["stands"], stand)] if m["stands"] else [])]
    if m["leaves"] is not None:
        states += [(max(states[-1][0], m["leaves"]), stand), (c.duration, full(m["ends"][1]))]

    def keys(f: str) -> Any:
        return {"kf": [{"t": round(t, 4), "v": round(s[f], 5), "ease": SWIPE} for t, s in states]} if len(states) > 1 else round(states[0][1][f], 5)

    c.fit, c.size = "cover", [round(pw, 3), round(ph, 3)]
    c.transform.anchor = [0.5, 0.5]
    c.transform.scale, c.transform.x, c.transform.y, c.radius = keys("scale"), keys("x"), keys("y"), keys("radius")
    c.crop.left, c.crop.top, c.crop.right, c.crop.bottom = keys("left"), keys("top"), keys("right"), keys("bottom")
    c.background = Background(type="blur", amount=90 * u, dim=0.55) if m["ground"] == "blur" else Background(type="color", color=m["ground"])
    return wx, wy, ww, wh


def framed(c: Clip) -> bool:
    """Whether a clip stands in glass or in a window, which are laid out for one shape of the canvas."""
    m = c.made or {}
    return m.get("op") == "glass" and c.border is not None or m.get("op") == "window" and c.size is not None and abs(m["length"] - c.duration) < 0.1


def again(ed: Ed, c: Clip) -> None:
    """The same frame for a canvas that has another shape now."""
    if c.made and c.made.get("op") == "window":
        c.made = {**c.made, "ends": [[0.5, 0.5, 0.5, 0.5, 1.0, *e[5:]] if e[4] < 0.999 else e for e in c.made["ends"]]}  # what had bars fills the new shape
        _into_window(ed, c)
    else:
        first = c.anim_in
        glass(ed, c.id, **(c.made or {})["args"])
        c.anim_in = first
