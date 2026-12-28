"""Motion graphics: visualisers of the sound, Lottie files, shape operators, focus, burn-ins."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core import anim
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import Camera, PathOp, ShapeSpec, Track
from ..render import burnin
from ..render import lottie as lt
from ..render import sound as snd
from ..render.registry import registry
from .fields import POSITIONS, tidy
from .registry import Ed, op

VISUALS: dict[str, tuple[str, str | None]] = {
    "bars": ("spectrum_bars", None), "mirrored": ("spectrum_bars", "mirrored"), "podcast": ("spectrum_bars", "podcast"), "led": ("spectrum_bars", "led"),
    "line": ("spectrum_line", None), "mirrored_line": ("spectrum_line", "mirrored"), "mountains": ("spectrum_line", "mountains"),
    "waveform": ("waveform", None), "waveform_bars": ("waveform", "podcast"), "voice_message": ("waveform", "voice_message"),
    "round": ("spectrum_round", None), "ring": ("spectrum_round", "ring"), "scope": ("oscilloscope", None),
}  # fmt: skip


def _sounding(ed: Ed) -> list[Track]:
    """Tracks something can be heard on."""
    heard = lambda c: c.enabled and not c.audio.mute and (c.kind == "sequence" or (c.kind in ("video", "audio") and c.asset in ed.doc.assets and (ed.doc.assets[c.asset].has_audio or ed.doc.assets[c.asset].kind == "audio")))  # noqa: E731
    return [t for t in ed.seq.tracks if not t.muted and any(heard(c) for c in t.clips)]


@op("looks")
def visualizer(
    ed: Ed, style: str = "bars", source: str | list[str] = "mix", at: Any = 0, duration: Any = None, size: list[Any] | None = None, position: str | None = None,
    preset: str | None = None, track: str | None = None, **fields: Any,
) -> dict[str, Any]:  # fmt: skip
    """Show the real sound (audiogram). style: bars, mirrored, podcast, led, line, mirrored_line, mountains, waveform, waveform_bars, voice_message
    (whole clip, played part coloured), round, ring, scope. source: "mix", "voice", a bus ("music"), track id or name, or a list.
    duration default: to the end of the sequence. size [w, h] px. Further fields are either parameters of the generator (color, color2, bars, glow,
    low, high, release, ...; catalog(kind="generators", id="spectrum_bars") lists them) or clip fields (x, y, opacity, anim_in, ...).
    round takes image=<asset> for a picture in the middle."""
    from .clips import add

    if style not in VISUALS and style not in registry().generators:
        raise UserError(f"Unknown visualiser {style!r}", f"Styles: {', '.join(VISUALS)}")
    gid, base = VISUALS.get(style, (style, None))
    spec = registry().get("generator", gid)
    if not spec.raw.get("sound"):
        raise UserError(f"Generator {gid} does not listen to the sound", f"Styles: {', '.join(VISUALS)}")
    refs = snd.refs_of(source)
    heard = _sounding(ed)
    names = ", ".join(f"{t.id} ({t.name})" for t in heard)
    got: set[str] = set()
    if refs:
        got = {t.id for t in snd.tracks_for(ed.seq, refs)}
        if not got:
            snd.pick(ed.seq, ed.seq, source)
        if not got & {t.id for t in heard}:
            ed.warn(f"Nothing is heard on source {source!r}, so the picture will stay flat. " + (f"There is sound on {names}." if heard else "No track has sound yet."))
    elif not heard:
        ed.warn("No track has sound yet, so the picture will stay flat until one has")
    params: dict[str, Any] = {"source": source} if refs else {}
    if preset or base:
        params["preset"] = preset or base
    params |= {k: fields.pop(k) for k in list(fields) if k in spec.params}
    W, H = ed.seq.width, ed.seq.height
    if size is None:
        short = min(W, H)
        size = [round(short * 0.8), round(short * 0.8)] if gid == "spectrum_round" else [round(W * 0.8), round(short * (0.26 if W > H else 0.3))]
    start = ed.time(at)
    if duration is None:
        duration = max(1.0, ed.seq.end() - start)
    r = add(ed, generator={"type": gid, "params": params}, at=at, duration=duration, size=size, position=position, track=track, **{"name": f"Sound {style}", **fields})
    return {**r, "generator": gid, "listens_to": "mix" if not refs else sorted(got)}


@op("looks")
def lottie(
    ed: Ed, clip: str, text: dict[str, str] | None = None, colors: dict[str, str] | None = None, speed: float | None = None, loop: bool | None = None, animation: str | None = None,
    clear: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Change a Lottie clip (put one on the timeline with add(asset=...)). text: {"layer name or present words": "new words"}. colors:
    {"#OldColour": "#New"} changes that colour everywhere, {"layer name": "#New"} paints a whole layer. speed and loop as for any clip.
    animation: which one, for a .lottie file with several. clear=true first drops earlier changes. Without anything to change it lists what
    can be changed."""
    tr, c = ed.find(clip)
    if c.kind != "html" or not c.html or not c.html.lottie:
        raise UserError(f"{c.id} is not a Lottie clip", 'Import the .json or .lottie file, then {"op":"add","asset":"<id>"}')
    old = c.html.lottie
    spec: dict[str, Any] = {"path": old["path"]} if clear else dict(old)
    if text:
        spec["text"] = {**(spec.get("text") or {}), **text}
    if colors:
        spec["colors"] = {**(spec.get("colors") or {}), **colors}
    if animation is not None:
        spec["animation"] = animation
    lt.head(spec)  # refuses names that are not in the file
    c.html = c.html.model_copy(update={"lottie": spec})
    if speed is not None:
        if speed <= 0:
            raise UserError("speed must be above 0", "Use op reverse to play backwards")
        c.retime.speed = float(speed)
    if loop is not None:
        c.retime.loop = loop
    ed.touched.append(c.id)
    info = lt.facts(spec["path"])
    return {"clip": c.id, "length": round(info["duration"] / c.retime.speed, 3), "loop": c.retime.loop, "in_the_file": {k: v for k, v in info["info"].items() if k in ("texts", "colors", "animations", "markers")}}


@op("looks")
def shape_operator(ed: Ed, clip: str, type: str, amount: Any = None, shape: Any = None, replace: bool = False, **fields: Any) -> dict[str, Any]:  # noqa: A002
    """Change the outline of a shape clip; operators add up in order. type and amount: offset (px, below 0 shrinks; join miter|round|bevel),
    round (corner radius px, works on any outline), pucker_bloat (-100 spikes .. 100 petals), zigzag (height px; ridges per side, smooth=true for
    waves), twist (degrees), morph (0..1 towards shape), or a merge with shape: union, subtract, intersect, exclude. shape: "ellipse" or any
    shape fields {"shape":"path","d":"M..."}; its place is x, y px from the centre, with rotation and scale. Every number can be animated:
    {"op":"shape_operator","clip":"c_1","type":"morph","shape":"heart","amount":{"from":0,"to":1,"ease":"in_out_cubic"}}.
    replace=true drops the operators there were. Later: set(clip, "shape.operators.0.amount"=30)."""
    tr, c = ed.find(clip)
    if c.kind != "shape" or c.shape is None:
        raise UserError(f"{c.id} is a {c.kind} clip, not a shape", 'Shapes: {"op":"add","shape":"star"}')
    if shape is not None:
        fields["shape"] = {"shape": shape} if isinstance(shape, str) else shape
    if amount is not None:
        fields["amount"] = amount
    new = tidy({"type": type, **fields}, ed.fps, c.duration)
    d = c.shape.model_dump(mode="json")
    d["operators"] = [*([] if replace else d["operators"]), new]
    c.shape = ShapeSpec.model_validate(d)
    ed.touched.append(c.id)
    del tr
    return {"clip": c.id, "operators": [o.type for o in c.shape.operators]}


@op("looks")
def merge_shapes(ed: Ed, clip: str, others: str | list[str], mode: Literal["union", "subtract", "intersect", "exclude"] = "union") -> dict[str, Any]:
    """Turn several shape clips into one, as a pathfinder does. The first clip keeps its colour, place and animation; the others become part of
    its outline (subtract cuts them out) and leave the timeline."""
    tr, c = ed.find(clip)
    hits = [h for h in ed.select(others) if h[1].id != c.id]
    if not hits:
        raise UserError("merge_shapes needs at least one other shape clip")
    for _, q in [(tr, c), *hits]:
        if q.kind != "shape" or q.shape is None:
            raise UserError(f"{q.id} is a {q.kind} clip; only shapes can be merged", "For text or pictures use a mask or a track matte")

    def pose(q: Any) -> np.ndarray:
        """Box centre and axes of a shape on the canvas."""
        t, x = q.transform, EvalCtx(dur=q.duration, w=ed.seq.width, h=ed.seq.height)
        if any(anim.is_animated(v) for v in (t.x, t.y, t.scale, t.rotation, t.anchor)) or q.parent or q.follow:
            raise UserError(f"{q.id} moves on its own, so its place inside the other shape is not fixed", "Merge first, or animate x, y, rotation and scale of the operator")
        (sx, sy), (ax, ay), a = anim.vec2(t.scale, x), anim.vec2(t.anchor, x), np.radians(anim.num(t.rotation, x))
        w, h = anim.num(q.shape.w, x, x.w), anim.num(q.shape.h, x, x.h)
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([sx * (-1 if t.flip_h else 1), sy * (-1 if t.flip_v else 1)])
        return np.column_stack([m, np.array([anim.num(t.x, x, x.w), anim.num(t.y, x, x.h)]) + m @ np.array([(0.5 - ax) * w, (0.5 - ay) * h])])

    base = pose(c)
    if abs(np.linalg.det(base[:, :2])) < 1e-9:
        raise UserError(f"{c.id} has no size")
    inv = np.linalg.inv(base[:, :2])
    ops = list(c.shape.operators) if c.shape else []
    for t2, q in hits:
        p = pose(q)
        x, y = inv @ (p[:, 2] - base[:, 2])
        m = inv @ p[:, :2]
        if abs(m[:, 0] @ m[:, 1]) > 1e-3 * np.linalg.norm(m):
            raise UserError(f"{c.id} is stretched and {q.id} is rotated against it", f"Give {c.id} one scale for both directions first")
        kx, ky = float(np.linalg.norm(m[:, 0])), float(np.linalg.norm(m[:, 1])) * (1 if np.linalg.det(m) > 0 else -1)
        ops.append(PathOp(type=mode, shape=q.shape, x=round(float(x), 3), y=round(float(y), 3), rotation=round(float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))), 4), scale=[round(kx, 5), round(ky, 5)]))
        t2.clips.remove(q)
    assert c.shape
    c.shape = c.shape.model_copy(update={"operators": ops})
    ed.touched.append(c.id)
    return {"clip": c.id, "merged": [q.id for _, q in hits], "mode": mode}


@op("looks")
def focus(ed: Ed, on: str | float, at: Any = None, duration: Any = 0.8, aperture: float | None = None, ease: str = "in_out_cubic") -> dict[str, Any]:
    """Pull the camera's focus to a clip (or a z value): what stands nearer or farther blurs. Without at the focus is set for the whole sequence;
    with at it travels there, starting at that time and arriving after duration, for a rack focus. Give clips different transform.z first (px,
    + is closer). aperture: strength of the blur (default 40)."""
    from ..render.compositor import _rot3

    cam = ed.seq.camera or Camera(depth=True)
    t0 = ed.time(at) if at is not None else None
    dur = ed.length(duration, t0 or 0.0)
    end = (t0 or 0.0) + (dur if t0 is not None else 0.0)
    who = None
    if isinstance(on, (int, float)):
        z = float(on)
    else:
        _, c = ed.find(on)
        who = c.id
        T = min(max(end, c.start), c.end) if t0 is not None else c.start
        x = EvalCtx(t=T - c.start, dur=c.duration, T=T, fps=ed.fps, w=ed.seq.width, h=ed.seq.height, clip=lambda *_: 0.0)
        k = EvalCtx(t=T, dur=ed.seq.end(), T=T, fps=ed.fps, w=ed.seq.width, h=ed.seq.height, clip=lambda *_: 0.0)
        z = anim.num(c.transform.z, x)
        if cam.deep():  # depth is measured along the line of sight of a turned camera
            off = np.array([anim.num(c.transform.x, x, x.w) - anim.num(cam.x, k, x.w), anim.num(c.transform.y, x, x.h) - anim.num(cam.y, k, x.h), z])
            z = float((_rot3(np.radians(anim.num(cam.rotate_x, k)), np.radians(anim.num(cam.rotate_y, k)), 0.0) @ off)[2])
    z = round(z, 2)
    d = cam.model_dump(mode="json")
    if t0 is None:
        d["focus"] = z
    else:
        old = cam.focus if anim.is_animated(cam.focus) and "kf" in cam.focus else {"kf": [{"t": 0.0, "v": cam.focus if isinstance(cam.focus, (int, float)) else 0.0}]}
        now = anim.num(old, EvalCtx(t=t0, dur=ed.seq.end()))
        d["focus"] = {"kf": [*(q for q in old["kf"] if q["t"] < t0 - 1e-6), {"v": round(now, 2), "ease": ease, **ed.on_word(at, 0.0), "t": t0}, {"v": z, **(ed.on_word(duration, 0.0) or ed.on_word(at, 0.0, dur)), "t": round(end, 6)}, *(q for q in old["kf"] if q["t"] > end + 1e-6)]}
    if aperture is not None:
        d["aperture"] = aperture
    elif cam.aperture == 0:
        d["aperture"] = 40
    ed.seq.camera = Camera.model_validate(d)
    flat = {anim.max_abs(c.transform.z) for t in ed.seq.tracks if t.type == "video" and not t.pinned for c in t.clips}
    if len(flat) < 2 and not anim.is_animated(cam.rotate_x) and not anim.is_animated(cam.rotate_y) and cam.rotate_x == 0 and cam.rotate_y == 0:
        ed.warn("All clips stand at the same depth, so nothing goes out of focus yet: set z on some, for example set(clip, z=-600) for the background")
    return {"focus": ed.seq.camera.focus, "aperture": ed.seq.camera.aperture, **({"on": who} if who else {})}


@op("text")
def burn_in(
    ed: Ed, show: str | list[str] = "timecode", position: str = "bottom_left", start: str | None = None, drop: bool = False, track: str | None = None, size: float | None = None,
    at: Any = 0, duration: Any = None, **fields: Any,
) -> dict[str, Any]:  # fmt: skip
    """Write running information over the picture for review copies. show: any of timecode (record time, counted from start="01:00:00:00"), frame,
    source_timecode, source_frame, clip, file, date (when it was filmed), time, elapsed, remaining, length, sequence, project; a list puts one per line,
    and a text with fields in braces gives full control: "TC {timecode}  {clip}". drop=true counts drop-frame. track: read clips from this track
    instead of the topmost picture. Extra fields style the text (color, font, opacity, box...)."""
    from .clips import add

    parts = [show] if isinstance(show, str) else show
    for p in parts:
        if "{" not in p and p not in burnin.FIELDS:
            raise UserError(f"Unknown information {p!r}", f"Known: {', '.join(burnin.FIELDS)}")
    text = "\n".join(p if "{" in p else "{" + p + "}" for p in parts)
    live: dict[str, Any] = {k: v for k, v in (("start", start), ("drop", drop or None), ("track", ed.track(track).id if track else None)) if v is not None}
    burnin.check(text, live)
    if start:
        from ..interchange.dispatch import parse_tc

        parse_tc(start, round(ed.fps), drop)
    if position not in POSITIONS:
        raise UserError(f"Unknown position {position!r}", f"Positions: {', '.join(POSITIONS)}")
    short = min(ed.seq.width, ed.seq.height)
    z = size or round(short * 0.034)
    t0 = ed.time(at)
    side = "left" if "left" in position else "right" if "right" in position else "center"
    style = {
        "text": {"text": text, "live": live, "font": "JetBrains Mono", "weight": 600, "size": z, "align": side, "line_height": 1.35, "features": ["tnum"], "max_width": None, "box": {"color": "#000000A6", "pad_x": round(z * 0.5), "pad_y": round(z * 0.28), "radius": round(z * 0.22), "mode": "block"}},
        "name": "Burn-in",
    }  # fmt: skip
    r = add(ed, at=at, duration=duration if duration is not None else max(1 / ed.fps, ed.seq.end() - t0), position=position, margin=0.04, **{**style, **fields})
    ed.track(r["track"]).pinned = True
    return {**r, "text": text}
