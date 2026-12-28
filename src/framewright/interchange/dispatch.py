"""Exchange with other editors: entry point, and the timing, motion and media facts every format needs."""

from __future__ import annotations

import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np

from ..core import anim
from ..core import timeline as tl
from ..core.anim import EvalCtx, is_animated
from ..core.errors import UserError
from ..core.links import reader
from ..core.model import Asset, AudioProps, Clip, Project, Sequence, TextSpec, Track, Transition, new_id
from ..core.retime import is_plain, source_time
from ..core.store import ProjectStore, slugify
from ..core.timecode import to_frame

TIMELINES = {".fcpxml": "fcpxml", ".fcpxmld": "fcpxml", ".xml": "xmeml", ".otio": "otio_io", ".edl": "edl"}
SUBTITLES = {".srt", ".vtt", ".ass", ".txt", ".ttml", ".dfxp"}
DISSOLVES = {"crossfade", "film_dissolve"}
SILENCE = -96.0

# --------------------------------------------------------------------------- frame rates and times


def rate_of(fps: float) -> Fraction:
    """Exact rate: 29.97 -> 30000/1001."""
    n = round(fps * 1.001)
    if n and abs(fps - n / 1.001) < 0.006 and abs(fps - round(fps)) > 0.004:
        return Fraction(n * 1000, 1001)
    return Fraction(round(fps)) if abs(fps - round(fps)) < 0.004 else Fraction(fps).limit_denominator(1001)


def fps_of(rate: Fraction) -> float:
    """The number a project stores for an exact rate."""
    return float(rate) if rate.denominator == 1 else round(float(rate), 3)


class Grid:
    """Frame numbers of one sequence, with exact and stored times."""

    def __init__(self, fps: float):
        self.fps = fps
        self.rate = rate_of(fps)
        self.base = round(fps)
        self.ntsc = self.rate.denominator == 1001

    def f(self, t: float) -> int:
        return to_frame(t, self.fps)

    def s(self, n: int) -> Fraction:
        return Fraction(n) / self.rate

    def t(self, n: float) -> float:
        return round(n / self.fps, 6)

    def tc(self, n: int, sep: str = ":") -> str:
        h, r = divmod(max(0, n), 3600 * self.base)
        m, r = divmod(r, 60 * self.base)
        s, r = divmod(r, self.base)
        return f"{h:02d}:{m:02d}:{s:02d}{sep}{r:02d}"


def parse_tc(s: str, base: int, drop: bool | None = None) -> int:
    """Timecode to a frame count. A ';' or '.' before the frames means drop-frame."""
    m = re.fullmatch(r"\s*(\d+)[:;.](\d+)[:;.](\d+)([:;.])(\d+)\s*", s)
    if not m:
        raise UserError(f"Not a timecode: {s!r}")
    h, mi, sec, f = int(m[1]), int(m[2]), int(m[3]), int(m[5])
    n = (h * 3600 + mi * 60 + sec) * base + f
    if (m[4] in ";.") if drop is None else drop:
        mins = h * 60 + mi
        n -= round(base * 0.066666) * (mins - mins // 10)
    return n


def first_frame(src: float, fps: float) -> int:
    """The media frame on screen at a source time (same rounding as the decoder)."""
    return max(0, math.floor(src * fps + 0.25))


# --------------------------------------------------------------------------- media


@dataclass(frozen=True)
class Media:
    """What another editor reads from the file itself."""

    start: Fraction  # timecode of the first frame, in seconds
    duration: Fraction
    rate: Fraction | None
    channels: int
    sample_rate: int


@lru_cache(512)
def _tags(path: str, mtime: float) -> tuple[str | None, int | None]:
    """Embedded start timecode and, for broadcast WAV, the sample offset."""
    from ..media.probe import ffprobe_json

    try:
        d = ffprobe_json(path)
    except (UserError, subprocess.SubprocessError):
        return None, None
    tc = next((t["timecode"] for t in (s.get("tags", {}) for s in [*d["streams"], d["format"]]) if t.get("timecode")), None)
    ref = next((t["time_reference"] for t in (s.get("tags", {}) for s in [d["format"], *d["streams"]]) if t.get("time_reference")), None)
    return tc, int(ref) if ref and ref.isdigit() else None


def media_of(a: Asset) -> Media:
    au = (a.info.get("audio") or [a.info if a.kind == "audio" else {}])[0]
    sr, ch = int(au.get("sample_rate") or 48000), int(au.get("channels") or 2)
    rate = rate_of(a.fps) if a.kind in ("video", "matte") and a.fps else None
    start = Fraction(0)
    p = Path(a.path)
    if a.kind != "image" and p.exists():
        tc, ref = _tags(a.path, p.stat().st_mtime)
        if tc and rate:
            try:
                start = parse_tc(tc, round(rate)) / rate
            except UserError:
                pass
        elif ref and a.kind == "audio":
            start = Fraction(ref, sr)
    dur = Fraction(round(a.duration * rate)) / rate if rate else Fraction(round(a.duration * sr), sr)
    return Media(start, dur, rate, ch, sr)


def path_from(url: str, base: Path | None = None) -> str:
    """Local path from a file URL, a relative reference or a plain path."""
    if m := re.match(r"file:(?://[^/]*)?(.*)", url, re.IGNORECASE | re.DOTALL):  # editors leave ?, # and ; bare, so no URL parser here
        p = unquote(m[1])
        return p[1:] if re.match(r"/[A-Za-z]:", p) else p if p.startswith("/") or base is None else str((base / p).resolve())
    if re.match(r"https?:", url):
        return url
    p = url if url.startswith("/") else unquote(url)
    return str((base / p).resolve()) if base and not p.startswith("/") else p


def parse_xml(path: Path) -> ET.Element:
    """Root of an XML file. Timelines never declare entities, so a file that does is refused rather than expanded."""
    raw = path.read_bytes()
    if b"<!ENTITY" in raw or "<!ENTITY".encode("utf-16-le") in raw or "<!ENTITY".encode("utf-16-be") in raw:
        raise UserError(f"{path.name} declares XML entities, which no editor writes; not opened")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as e:
        raise UserError(f"{path.name} is not well-formed XML: {e}") from None


def clean(s: str) -> str:
    """Only characters XML 1.0 allows."""
    return re.sub(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", s)


def clip_name(doc: Project, c: Clip) -> str:
    if c.name:
        return clean(c.name)
    if c.kind == "text" and c.text:
        return clean(" ".join(c.text.text.split())[:60]) or "Title"
    if c.asset and c.asset in doc.assets:
        return clean(doc.assets[c.asset].name)
    if c.kind == "sequence":
        return clean(doc.seq(c.sequence).name)
    return c.kind.title()


# --------------------------------------------------------------------------- what a format cannot say


class Lost:
    """Features left behind, each with the clips concerned."""

    def __init__(self) -> None:
        self.items: dict[str, list[str]] = {}

    def add(self, what: str, *ids: str) -> None:
        have = self.items.setdefault(what, [])
        have += [i for i in ids if i not in have]

    def listing(self) -> list[dict[str, Any]]:
        return [{"what": k, "clips": v} for k, v in self.items.items()]


@dataclass(frozen=True)
class Can:
    """What one format carries. Anything else a clip uses is reported or, on request, rendered."""

    name: str
    kinds: frozenset[str]
    does: frozenset[str]
    blends: frozenset[str] = frozenset({"normal"})
    shaky: frozenset[str] = frozenset()  # kinds it carries, but not reliably: rendered when flattening


PICTURE = {
    "effects", "masks", "matte", "motion_blur", "parent", "follow", "background", "border", "radius", "3d", "skew", "corners", "flip", "crop", "view", "device",
    "blend", "preset", "scale_xy", "text", "kind", "track_effects",
}  # fmt: skip
SOUND = {"audio_fx", "pitch", "channel", "stream"}


def _set(v: Any, neutral: float = 0.0) -> bool:
    return is_animated(v) or isinstance(v, (list, tuple)) or (v is not None and v != neutral)


def features(tr: Track, c: Clip) -> dict[str, str]:
    """Everything special about a clip that some format may not carry: key -> description."""
    out: dict[str, str] = {}
    fx = [e.type for e in c.effects if e.enabled]
    if fx:
        out["effects"] = "effects: " + ", ".join(dict.fromkeys(fx))
    if any(e.enabled for e in tr.effects) and tr.type == "video":
        out["track_effects"] = f"track effects of {tr.id}: " + ", ".join(e.type for e in tr.effects if e.enabled)
    tf = c.transform
    for key, on, label in (
        ("masks", bool(c.masks), "masks"), ("matte", c.matte is not None, "track matte"), ("motion_blur", c.motion_blur is not None, "motion blur"),
        ("parent", c.parent is not None, "parenting"), ("follow", c.follow is not None, "motion tracking"),
        ("background", c.background is not None, "background fill behind the clip"), ("border", c.border is not None and _set(c.border.width), "border"), ("device", c.device is not None, "drawn device"),
        ("radius", _set(c.radius), "rounded corners"), ("3d", _set(tf.rotate_x) or _set(tf.rotate_y) or _set(tf.z), "3D rotation and depth"),
        ("skew", _set(tf.skew_x) or _set(tf.skew_y), "skew"), ("corners", tf.corners is not None, "corner pin"), ("flip", tf.flip_h or tf.flip_v, "flip"),
        ("crop", any(_set(v) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom)), "crop"),
        ("view", c.view is not None and _set(c.view.zoom, 1.0), "zoom inside the clip's window"),
        ("sampling", c.retime.sampling != "nearest" and not is_plain(c.retime), f"{c.retime.sampling} slow motion"),
    ):  # fmt: skip
        if on:
            out[key] = label
    blend = c.blend if c.blend != "normal" else tr.blend
    if blend != "normal":
        out["blend"] = f"blend mode {blend}"
    presets = [p for p in (c.anim_in, c.anim_out, c.anim_loop) if p]
    if presets and (rest := _preset_rest(c, presets)):
        out["preset"] = rest
    if c.kind == "text" and c.text and (rest := _text_rest(c)):
        out["text"] = rest
    if c.kind == "captions":
        out["text"] = "caption styling and word animation"
    if c.kind in ("video", "audio", "sequence") and not c.audio.mute:
        a = c.audio
        if any(x.enabled for x in a.fx):
            out["audio_fx"] = "audio effects: " + ", ".join(dict.fromkeys(x.type for x in a.fx if x.enabled))
        if _set(a.pitch):
            out["pitch"] = "pitch shift"
        if a.channel != "stereo":
            out["channel"] = f"audio channel choice ({a.channel})"
        if a.stream:
            out["stream"] = "second audio stream"
        if _set(a.pan) or _set(tr.pan):
            out["pan"] = "pan"
        if not a.keep_pitch and not is_plain(c.retime):
            out["keep_pitch"] = "pitch that follows the speed"
    return out


def _preset_rest(c: Clip, presets: list[Any]) -> str | None:
    """Parts of animation presets that are not position, scale, rotation or opacity."""
    from ..library.animations import clip_mod

    if any(p.unit != "all" for p in presets):
        return "text animation per letter, word or line: " + ", ".join(p.type for p in presets if p.unit != "all")
    miss: set[str] = set()
    for i in range(60):
        m = clip_mod((c.anim_in, c.anim_out, c.anim_loop), EvalCtx(t=c.duration * i / 59, dur=c.duration))
        miss |= {n for n, on in (("blur", m.blur), ("skew", m.skew), ("3D turn", m.rx or m.ry), ("flash", m.bright), ("wipe", any(m.wipe)), ("colour", m.color)) if on}
    return f"{', '.join(sorted(miss))} of the animation preset ({', '.join(p.type for p in presets)})" if miss else None


def _text_rest(c: Clip) -> str | None:
    t = c.text
    assert t
    has = [
        n for n, on in (
            ("gradient", t.gradient), ("more than one outline", len(t.strokes) > 1), ("more than one shadow", len(t.shadows) > 1), ("glow", t.glow), ("box", t.box),
            ("curve", _set(t.curve) or t.path), ("vertical text", t.vertical), ("3D extrusion", t.extrude), ("counter", t.counter), ("typewriter", t.typewriter),
            ("texture", t.texture), ("underline", t.underline or t.strike), ("animated style", is_animated(t.size) or is_animated(t.color) or is_animated(t.letter_spacing)),
            ("highlight", any(s.highlight or s.gradient or s.strokes for s in t.spans)),
        ) if on
    ]  # fmt: skip
    return "title styling: " + ", ".join(has) if has else None


def leftovers(can: Can, tr: Track, c: Clip) -> dict[str, str]:
    """Features of the clip this format has no way to write."""
    out = {k: v for k, v in features(tr, c).items() if k not in can.does}
    if "blend" in out and (c.blend if c.blend != "normal" else tr.blend) in can.blends:
        del out["blend"]
    if c.kind not in can.kinds and c.kind != "null":
        out["kind"] = f"{c.kind} clips"
    return out


def report_sequence(lost: Lost, seq: Sequence) -> None:
    """Things that belong to tracks and to the whole sequence."""
    every = [c.id for t in seq.tracks for c in t.clips]
    pics = [c.id for t in seq.tracks if t.type == "video" for c in t.clips]
    if any(e.enabled for e in seq.effects):
        lost.add("effects over the whole picture: " + ", ".join(e.type for e in seq.effects if e.enabled), *pics)
    if seq.camera:
        deep = seq.camera.rotate_x or seq.camera.rotate_y or seq.camera.aperture
        lost.add("sequence camera moves" + (", with its tilt, orbit and focus blur" if deep else ""), *pics)
    for t in seq.tracks:
        for c in t.clips:
            if "clip(" in c.model_dump_json(exclude={"html"}):
                lost.add("links to other clips in expressions (written as fixed or sampled values)", c.id)
            if c.text and c.text.live is not None:
                lost.add("text that updates itself, such as timecode (it stays as it reads at the start)", c.id)
            if c.shape and c.shape.operators:
                lost.add("shape operators (merge, offset, twist, morph...)", c.id)
            if c.html and c.html.scene:
                lost.add("the 3D scene as an editable object", c.id)
        if t.sends and t.clips:
            lost.add(f"sends of track {t.id} to shared effects", *(c.id for c in t.clips))
        if t.surround is not None and t.clips:
            lost.add(f"surround position of track {t.id}", *(c.id for c in t.clips))
    if seq.master_fx:
        lost.add("master audio effects", *every)
    for b in seq.buses:
        if b.fx:
            lost.add(f"audio effects of bus {b.name}", *(c.id for t in seq.tracks if t.bus == b.name for c in t.clips))
    for t in seq.tracks:
        ids = [c.id for c in t.clips]
        if t.audio_fx and ids:
            lost.add(f"audio effects of track {t.id}", *ids)
        if t.duck and ids:
            lost.add(f"automatic ducking of track {t.id}", *ids)


# --------------------------------------------------------------------------- the timeline, frame by frame


@dataclass
class Cut:
    """A clip placed on whole frames, with the transitions that touch it."""

    clip: Clip
    track: Track
    f0: int
    f1: int
    head: Mix | None = None
    tail: Mix | None = None

    @property
    def n(self) -> int:
        return self.f1 - self.f0


@dataclass
class Mix:
    """A transition: frames f0..f1 over a cut, or over a clip's own edge when one side is empty."""

    f0: int
    f1: int
    spec: Transition
    a: Cut | None
    b: Cut | None

    @property
    def cut(self) -> int:
        return self.b.f0 if self.b else self.a.f1 if self.a else self.f0


def lay_out(seq: Sequence, tr: Track, kinds: frozenset[str] | None = None) -> list[Cut]:
    """Clips of a track in order, on the frame grid, with transitions resolved the way the renderer does."""
    g = Grid(seq.fps)
    cuts: list[Cut] = []
    for c in sorted(tr.clips, key=lambda c: c.start):
        if kinds is not None and c.kind not in kinds:
            continue
        f0, f1 = g.f(c.start), max(g.f(c.start) + 1, g.f(c.end))
        if cuts and f0 < cuts[-1].f1:
            f0 = cuts[-1].f1
        if f1 > f0:
            cuts.append(Cut(c, tr, f0, f1))
    live = [q for q in cuts if q.clip.enabled]
    for i, q in enumerate(live):
        prev = live[i - 1] if i and q.f0 - live[i - 1].f1 <= 1 else None
        tn = q.clip.transition_in
        if tn and (d := g.f(tn.duration)) > 0:
            if prev:
                prev.f1 = q.f0
            a = q.f0 - (round(d * tn.align) if prev else 0)
            lo = (prev.tail.f1 if prev.tail else prev.head.f1 if prev.head else prev.f0) if prev else q.f0
            m = Mix(max(a, lo), min(a + d, q.f1), tn, prev, q)
            if m.f1 > m.f0:
                q.head = m
                if prev:
                    prev.tail = m
        nxt = live[i + 1] if i + 1 < len(live) and live[i + 1].f0 - q.f1 <= 1 else None
        to = q.clip.transition_out
        if to and not (nxt and nxt.clip.transition_in) and (d := g.f(to.duration)) > 0:
            q.tail = Mix(max(q.f1 - d, q.head.f1 if q.head else q.f0), q.f1, to, q, None)
    return cuts


def spare(doc: Project, q: Cut, g: Grid) -> bool:
    """Whether the media covers the frames its transitions borrow beyond the cut."""
    head, tail = tl.handles(doc, q.clip)
    need_h = q.f0 - q.head.f0 if q.head and q.head.a else 0
    need_t = q.tail.f1 - q.f1 if q.tail and q.tail.b else 0
    return head + 0.5 / g.fps >= need_h / g.fps and tail + 0.5 / g.fps >= need_t / g.fps


def unloop(doc: Project, seq: Sequence) -> Sequence:
    """Looping clips written out as repeated clips, which every editor understands."""
    if not any(c.retime.loop and c.asset for t in seq.tracks for c in t.clips):
        return seq
    seq = seq.model_copy(deep=True)
    g = Grid(seq.fps)
    for tr in seq.tracks:
        out: list[Clip] = []
        for c in tr.clips:
            a = doc.assets.get(c.asset or "")
            r = c.retime
            once = ((a.duration - c.src_in) / r.speed) if a and a.duration and not r.ramp and r.remap is None and not r.reverse and r.freeze is None else 0
            if not r.loop or once <= 1 / g.fps or c.duration <= once + 0.5 / g.fps:
                out.append(c)
                continue
            f0, end, k = g.f(c.start), g.f(c.end), 0
            while (lo := f0 + round(k * once * g.fps)) < end:
                hi = min(end, f0 + round((k + 1) * once * g.fps))
                p = tl.shift_keys(c, g.t(f0) - g.t(lo))
                p.start, p.duration = g.t(lo), round(g.t(hi) - g.t(lo), 6)
                p.retime.loop = False
                if k:
                    p.id, p.transition_in, p.anim_in, p.audio.fade_in = f"{c.id}_{k + 1}", None, None, 0.0
                if hi < end:
                    p.transition_out, p.anim_out, p.audio.fade_out = None, None, 0.0
                out.append(p)
                k += 1
        tr.clips = out
    return seq


# --------------------------------------------------------------------------- curves


def simplify(t: np.ndarray, v: np.ndarray, tol: list[float]) -> list[int]:
    """Fewest samples whose straight lines stay within tol of every sample (Ramer-Douglas-Peucker)."""
    w = v / np.asarray(tol)
    keep = {0, len(t) - 1}
    todo = [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        x = ((t[a + 1 : b] - t[a]) / max(1e-12, t[b] - t[a]))[:, None]
        err = np.abs(w[a] + (w[b] - w[a]) * x - w[a + 1 : b]).max(1)
        i = int(err.argmax())
        if err[i] > 1:
            m = a + 1 + i
            keep.add(m)
            todo += [(a, m), (m, b)]
    return sorted(keep)


def _key_times(o: Any, acc: set[float]) -> None:
    if isinstance(o, dict):
        for k in o.get("kf") or []:
            acc.add(float(k["t"]))
        for v in o.values():
            _key_times(v, acc)
    elif isinstance(o, list):
        for v in o:
            _key_times(v, acc)


def sample_times(c: Clip, fps: float, *values: Any) -> np.ndarray:
    """Every frame of the clip plus the exact keyframe times inside it."""
    n = max(1, round(c.duration * fps))
    step = max(1, n // 20000)
    ts = {min(c.duration, i / fps) for i in range(0, n + 1, step)} | {c.duration}
    keys: set[float] = set()
    for v in values:
        _key_times(v, keys)
    ts |= {k for k in keys if 0 <= k <= c.duration}
    return np.array(sorted(ts))


Curve = list[tuple[float, tuple[float, ...]]]  # one entry = constant


def curve(ts: np.ndarray, v: np.ndarray, tol: list[float]) -> Curve:
    if np.all(np.abs(v - v[0]) <= np.asarray(tol) * 0.5):
        return [(float(ts[0]), tuple(map(float, v[0])))]
    return [(float(ts[i]), tuple(map(float, v[i]))) for i in simplify(ts, v, tol)]


@dataclass
class Motion:
    """Placement in canvas pixels: centre, scale against the media's own pixels, degrees clockwise, opacity."""

    pos: Curve
    scale: Curve
    rot: Curve
    opacity: Curve
    crop: Curve  # left, top, right, bottom as fractions

    def still(self) -> bool:
        return all(len(x) == 1 for x in (self.pos, self.scale, self.rot, self.opacity))


def box_size(c: Clip, seq: Sequence, mw: float, mh: float, ctx: EvalCtx) -> tuple[float, float]:
    """Size on the canvas before the transform's scale (as the renderer computes it)."""
    if c.kind in ("text", "captions", "shape", "chart", "slide"):
        return mw, mh
    if c.size is not None:
        v = anim.evaluate(c.size, ctx)
        v = v if isinstance(v, (list, tuple)) else [v, None]
        w = None if v[0] is None else anim.num(v[0], ctx, seq.width)
        h = None if len(v) < 2 or v[1] is None else anim.num(v[1], ctx, seq.height)
        if w is None and h is None:
            return mw, mh
        return (w if w is not None else (h or 1) * mw / mh), (h if h is not None else (w or 1) * mh / mw)
    if c.fit == "none":
        return mw, mh
    if c.fit == "fill":
        return seq.width, seq.height
    f = (min if c.fit == "contain" else max)(seq.width / mw, seq.height / mh)
    return mw * f, mh * f


def motion(seq: Sequence, tr: Track, c: Clip, mw: float, mh: float, origin: tuple[float, float] = (0.5, 0.5)) -> Motion:
    """Transform, presets, opacity and crop as straight-line keyframes, whatever easing or expression made them.
    ``origin`` is the point of the picture whose position is given."""
    from ..library.animations import clip_mod

    tf = c.transform
    vals = [tf.model_dump(mode="json"), c.opacity, c.size, c.crop.model_dump(mode="json")]
    presets = (c.anim_in, c.anim_out, c.anim_loop) if not any(p and p.unit != "all" for p in (c.anim_in, c.anim_out, c.anim_loop)) else (None, None, None)
    moving = any(presets) or is_animated(tr.opacity) or "kf" in json.dumps(vals) or "expr" in json.dumps(vals)
    ts = sample_times(c, seq.fps, *vals) if moving else np.array([0.0])
    rows = []
    ux, uy = (seq.width, seq.height) if c.kind != "text" else (seq.height * 0.06, seq.height * 0.06)
    for t in ts:
        ctx = EvalCtx(t=float(t), dur=c.duration, T=c.start + float(t), fps=seq.fps, w=seq.width, h=seq.height, clip=reader(seq))
        m = clip_mod(presets, ctx)
        x, y = anim.num(tf.x, ctx, seq.width) + m.x * ux, anim.num(tf.y, ctx, seq.height) + m.y * uy
        sx, sy = anim.vec2(tf.scale, ctx)
        sx, sy = sx * m.sx, sy * m.sy
        rot = anim.num(tf.rotation, ctx) + m.rot
        bw, bh = box_size(c, seq, mw, mh, ctx)
        ax, ay = anim.vec2(tf.anchor, ctx)
        dx, dy, r = (origin[0] - ax) * bw * sx, (origin[1] - ay) * bh * sy, math.radians(rot)
        op = max(0.0, min(1.0, anim.num(c.opacity, ctx))) * m.opacity * anim.num(tr.opacity, EvalCtx(t=ctx.T, dur=seq.end(), T=ctx.T, fps=seq.fps, clip=reader(seq)))
        crop = [max(0.0, min(1.0, anim.num(v, ctx))) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom)]
        rows.append([x + dx * math.cos(r) - dy * math.sin(r), y + dx * math.sin(r) + dy * math.cos(r), sx * bw / mw, sy * bh / mh, rot, op, *crop])
    v = np.array(rows)
    return Motion(
        curve(ts, v[:, 0:2], [0.3, 0.3]), curve(ts, v[:, 2:4], [0.0015, 0.0015]), curve(ts, v[:, 4:5], [0.08]), curve(ts, v[:, 5:6], [0.004]),
        curve(ts, v[:, 6:10], [0.0008] * 4),
    )  # fmt: skip


def level(seq: Sequence, tr: Track, c: Clip, fades: bool = False) -> Curve:
    """Clip, track, bus and master gain together in dB, since other editors keep it on the clip."""
    bus = next((b for b in seq.buses if b.name == tr.bus), None)
    parts = [tr.gain_db, seq.master_gain_db, bus.gain_db if bus else 0.0]
    vals = [c.audio.gain_db, *parts]
    if not any(is_animated(v) for v in vals) and not (fades and (c.audio.fade_in or c.audio.fade_out)):
        return [(0.0, (float(sum(v or 0 for v in vals)),))]
    from ..audio.engine import fade_curve

    a = c.audio
    ts = sample_times(c, seq.fps, a.gain_db)
    if fades:
        edge = [t for f, at in ((a.fade_in, 0.0), (a.fade_out, c.duration - a.fade_out)) if f for t in np.linspace(at, at + f, 9)]
        ts = np.unique(np.clip(np.concatenate([ts, edge]), 0, c.duration))
    rows = []
    for t in ts:
        here, whole = EvalCtx(t=float(t), dur=c.duration, T=c.start + float(t), fps=seq.fps, clip=reader(seq)), EvalCtx(t=c.start + float(t), dur=seq.end(), T=c.start + float(t), fps=seq.fps)
        db = anim.num(a.gain_db, here) + sum(anim.num(p, whole) for p in parts)
        k = 1.0
        if fades and a.fade_in:
            k *= float(fade_curve(a.fade_curve, np.array([t / a.fade_in]))[0])
        if fades and a.fade_out:
            k *= float(fade_curve(a.fade_curve, np.array([(c.duration - t) / a.fade_out]))[0])
        rows.append([max(SILENCE, db + 20 * math.log10(max(1e-5, k)))])
    return curve(ts, np.array(rows), [0.25])


def set_text(spec: TextSpec, ctx: EvalCtx, text: str | None = None) -> tuple[Any, str]:
    """A title laid out, and its words with the line breaks the wrapping made (other editors do not wrap the same way)."""
    from ..render.text import _apply_case, current_text, layout_text

    raw = current_text(spec, ctx) if text is None else text
    lay = layout_text(spec, ctx, raw)
    chars = list(_apply_case(raw, spec.case))
    pos = 0
    for i in range(len(lay.lines)):
        left = sum(not ch.isspace() for w in lay.words if w.line == i for ch in w.text)
        if not left:
            continue
        while pos < len(chars) and chars[pos].isspace():
            pos += 1
        if i and pos:
            if chars[pos - 1].isspace():
                chars[pos - 1] = "\n"
            else:
                chars.insert(pos, "\n")
                pos += 1
        while pos < len(chars) and left:
            left -= not chars[pos].isspace()
            pos += 1
    return lay, "".join(chars)


def fonts_to_install(seqs: list[Sequence], doc: Project | None = None) -> dict[str, str]:
    """Fonts of the titles that only Framewright has: other programs see just what is installed in macOS."""
    from ..render.fonts import SYSTEM_DIRS, get_font

    out: dict[str, str] = {}
    for c in (c for s in seqs for t in s.tracks for c in t.clips if c.enabled):
        looks = [(c.text.font, c.text.weight, c.text.italic), *((s.font, s.weight or c.text.weight, bool(s.italic)) for s in c.text.spans if s.font)] if c.kind == "text" and c.text else []
        if c.kind == "captions" and c.captions:
            from ..library.captions import STYLES, resolve_style

            looks = [(resolve_style(c.captions, doc)["font"] if doc or c.captions.style in STYLES else c.captions.overrides.get("font") or "Inter", 700, False)]
        for family, weight, italic in looks:
            try:
                info = get_font(family, weight, italic).info
            except UserError:
                continue
            if not any(Path(info.path).is_relative_to(d) for d in SYSTEM_DIRS):
                out[info.family] = info.path
    return out


def within(doc: Project, seq: Sequence, seen: list[Sequence] | None = None) -> list[Sequence]:
    """A sequence and everything nested in it."""
    seen = seen if seen is not None else []
    if seq not in seen:
        seen.append(seq)
        for c in (c for t in seq.tracks for c in t.clips if c.kind == "sequence"):
            within(doc, doc.seq(c.sequence), seen)
    return seen


def pan_of(tr: Track, c: Clip) -> float:
    """Static balance of clip and track together."""
    return max(-1.0, min(1.0, sum(anim.num(p, EvalCtx(dur=c.duration)) for p in (c.audio.pan, tr.pan))))


def time_map(c: Clip, fps: float) -> list[tuple[float, float]]:
    """Clip time -> source time as straight segments (two points for constant speed, reverse and freeze)."""
    r = c.retime
    if r.freeze is not None:
        return [(0.0, r.freeze), (c.duration, r.freeze)]
    if r.remap is None and not r.ramp:
        return [(0.0, source_time(c, 0.0, None, 0.0)), (c.duration, source_time(c, c.duration, None, 0.0))]
    ts = sample_times(c, fps, r.remap)
    v = np.array([[source_time(c, float(t), None, 0.0)] for t in ts])
    return [(float(ts[i]), float(v[i, 0])) for i in simplify(ts, v, [0.1 / fps])]


def retime_from(points: list[tuple[float, float]], dur: float, fps: float) -> dict[str, Any]:
    """Clip fields for a piecewise-linear time map: plain speed where possible, else source-time keyframes."""
    ts, vs = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    keep = [0.0, *[float(t) for t in ts if 1e-6 < t < dur - 1e-6], dur]
    slope0 = (vs[1] - vs[0]) / max(1e-12, ts[1] - ts[0]) if len(ts) > 1 else 1.0
    slope1 = (vs[-1] - vs[-2]) / max(1e-12, ts[-1] - ts[-2]) if len(ts) > 1 else 1.0

    def at(t: float) -> float:
        if t < ts[0]:
            return float(vs[0] + (t - ts[0]) * slope0)
        return float(vs[-1] + (t - ts[-1]) * slope1) if t > ts[-1] else float(np.interp(t, ts, vs))

    v = [at(t) for t in keep]
    speed = (v[-1] - v[0]) / max(1e-9, dur)
    tol = 0.3 / fps
    if all(abs(v[0] + speed * t - x) <= tol for t, x in zip(keep, v)):
        if abs(v[-1] - v[0]) <= tol and abs(speed) < 0.01:
            return {"src_in": round(max(0.0, v[0]), 6), "retime": {"freeze": round(max(0.0, v[0]), 6)}}
        s = abs(speed)
        s = round(s, 6) if abs(s - 1) * dur > tol else 1.0
        return {"src_in": round(max(0.0, min(v[0], v[-1])), 6), **({"retime": {"speed": s, "reverse": speed < 0}} if s != 1.0 or speed < 0 else {})}
    return {"src_in": round(max(0.0, v[0]), 6), "retime": {"remap": {"kf": [{"t": round(t, 6), "v": round(x - v[0], 6)} for t, x in zip(keep, v)]}}}


def keyed(points: Curve, i: int | None = None) -> Any:
    """Curve -> model value (constant or linear keyframes)."""

    def pick(v: tuple[float, ...]) -> Any:
        r = [round(x, 5) for x in v]
        return r[i] if i is not None else r[0] if len(r) == 1 or (len(r) == 2 and r[0] == r[1]) else r

    if len(points) == 1 or all(pick(v) == pick(points[0][1]) for _, v in points):
        return pick(points[0][1])
    return {"kf": [{"t": round(t, 6), "v": pick(v)} for t, v in points]}


def sounding(doc: Project, seq: Sequence, tr: Track, c: Clip) -> bool:
    """Whether the clip has sound that is heard."""
    if c.audio.mute or tr.muted or (any(t.solo for t in seq.tracks) and not tr.solo):
        return False
    if c.kind == "sequence":
        sub = doc.seq(c.sequence)
        return any(sounding(doc, sub, t, q) for t in sub.tracks for q in t.clips)
    return c.kind in ("video", "audio") and bool(c.asset) and doc.asset(c.asset or "").has_audio


def showing(seq: Sequence, tr: Track) -> bool:
    return tr.type == "video" and not tr.hidden and (tr.solo or not any(t.solo for t in seq.tracks if t.type == "video"))


# --------------------------------------------------------------------------- flatten


def hidden(doc: Project, seq: Sequence) -> set[str]:
    """Clips of media with covered private places, also those that only play its sound or are switched off: another editor would open the file itself, without the covers."""
    from ..media.shown import shown

    return {c.id for s in within(doc, seq) for tr in s.tracks for c in tr.clips if c.asset in doc.assets and shown(doc, doc.assets[c.asset]).covers}


def flatten(doc: Project, seq_id: str, can: Can, wanted: bool | list[str], folder: Path, progress: Callable[[float, str], None], cancelled: Callable[[], bool]) -> tuple[Project, list[dict[str, Any]]]:
    """Render what the format cannot say (or the clips named) to files, and put those in the clips' place."""
    must = hidden(doc, doc.seq(seq_id))
    from ..media.probe import probe
    from ..render.export import export

    doc = doc.model_copy(deep=True)
    jobs: list[tuple[Sequence, Track, Clip, bool]] = []
    seen: set[str] = set()

    def collect(s: Sequence) -> None:
        if s.id in seen:
            return
        seen.add(s.id)
        for tr in s.tracks:
            for c in tr.clips:
                left = leftovers(can, tr, c)
                named = isinstance(wanted, list) and c.id in wanted or c.id in must
                pic = tr.type == "video" and (named or c.kind in can.shaky or bool(set(left) & PICTURE))
                if c.enabled and c.kind not in ("adjustment", "null") and (named or (wanted is True and (pic or set(left) & SOUND))):
                    jobs.append((s, tr, c, pic))
                elif c.kind == "sequence" and "sequence" in can.kinds:
                    collect(doc.seq(c.sequence))

    collect(doc.seq(seq_id))
    if isinstance(wanted, list) and (bad := set(wanted) - {c.id for _, _, c, _ in jobs}):
        raise UserError(f"Cannot flatten {', '.join(sorted(bad))}", "They are not on this timeline, are switched off, or are adjustment layers")
    made: list[dict[str, Any]] = []
    for s in within(doc, doc.seq(seq_id)):  # nothing to render, and the file itself must not be named
        for tr in s.tracks:
            tr.clips = [c for c in tr.clips if c.enabled or c.id not in must]
    for i, (s, tr, c, pic) in enumerate(jobs):
        g = Grid(s.fps)
        cut = next((q for q in lay_out(s, tr) if q.clip is c), None)
        if cut is None:
            if c.id in must:
                tr.clips.remove(c)
            continue
        tmp, lo, hi, head = _alone(doc, s, tr, c, cut, g)
        loud = sounding(doc, s, tr, c)
        if not pic and not loud:
            if c.id in must:
                tr.clips.remove(c)
            continue
        out = folder / f"{slugify(clip_name(doc, c))}-{c.id}.{'mov' if pic else 'wav'}"
        folder.mkdir(parents=True, exist_ok=True)
        say = lambda f, m, i=i, c=c: progress((i + f) / len(jobs), f"rendering {c.id}: {m}")
        r = export(tmp, s.id, str(out), "prores_4444" if pic else "wav", {"no_audio": True} if pic and not loud else {}, lo, hi, say, cancelled)
        a = probe(r["path"])
        doc.assets[a.id] = a
        made.append({"clip": c.id, "file": r["path"]})
        keep = AudioProps(gain_db=c.audio.gain_db, pan=c.audio.pan, mute=c.audio.mute or not loud, fade_in=c.audio.fade_in, fade_out=c.audio.fade_out, fade_curve=c.audio.fade_curve, lead=c.audio.lead, tail=c.audio.tail)
        new = Clip(id=c.id, kind="video" if pic else "audio", name=c.name or clip_name(doc, c), start=c.start, duration=c.duration, note=c.note, label=c.label, asset=a.id, src_in=head, transition_in=c.transition_in, transition_out=c.transition_out, audio=keep)
        if pic:
            new.blend = c.blend if c.blend in can.blends else "normal"
        elif tr.type == "audio":
            pass
        else:  # the picture stays editable, only its sound is replaced
            new.id = f"{c.id}_sound"
            side = next((t for t in s.tracks if t.id == f"{tr.id}_sound"), None)
            if side is None:
                side = Track(id=f"{tr.id}_sound", type="audio", name=f"{tr.name or tr.id} sound", gain_db=tr.gain_db, pan=tr.pan, bus=tr.bus or "dialogue")
                s.tracks.append(side)
            side.clips.append(new)
            c.audio = AudioProps(mute=True)
            continue
        tr.clips[tr.clips.index(c)] = new
    return doc, made


def _alone(doc: Project, s: Sequence, tr: Track, c: Clip, cut: Cut, g: Grid) -> tuple[Project, float, float, float]:
    """The project with only this clip switched on, the range to render and the spare time before it."""
    head = max(cut.f0 - cut.head.f0 if cut.head else 0, math.ceil(c.audio.lead * g.fps))
    tail = max(cut.tail.f1 - cut.f1 if cut.tail else 0, math.ceil(c.audio.tail * g.fps))
    have = tl.handles(doc, c)
    head = 0 if c.anim_in else min(head, cut.f0, math.floor(min(1e6, have[0]) * g.fps + 0.01))
    tail = 0 if c.anim_out else min(tail, math.floor(min(1e6, have[1]) * g.fps + 0.01))
    tmp = doc.model_copy(deep=True)
    ts = tmp.sequences[s.id]
    ts.effects, ts.camera, ts.markers, ts.loudness, ts.master_fx, ts.master_gain_db, ts.buses, ts.duration = [], None, [], None, [], 0.0, [], None
    for t in ts.tracks:
        mine = t.id == tr.id
        t.hidden = t.muted = t.solo = False
        t.opacity, t.blend, t.gain_db, t.pan, t.audio_fx, t.duck = 1.0, "normal", 0.0, 0.0, [], None
        if not mine:
            t.effects = []
        for i, q in enumerate(t.clips):
            if not mine or q.id != c.id:
                q.enabled = False
                continue
            if q.kind == "captions" and q.captions and q.captions.source == "timeline":
                from ..library.captions import words_for

                words = [w.model_copy(update={"t0": round(w.t0 - c.start, 4), "t1": round(w.t1 - c.start, 4)}) for w in words_for(doc, s, c)]
                q.captions = q.captions.model_copy(update={"source": "words", "words": words})
            if head:
                q = tl.head_cut(q, -head / g.fps, g.fps)
            if tail:
                q = tl.tail_cut(q, -tail / g.fps)
            q.transition_in = q.transition_out = None
            q.blend = "normal"
            q.audio = q.audio.model_copy(update={"gain_db": 0.0, "pan": 0.0, "fade_in": 0.0, "fade_out": 0.0, "lead": 0.0, "tail": 0.0})
            t.clips[i] = q
    return tmp, g.t(cut.f0 - head), g.t(cut.f1 + tail), round(head / g.fps, 6)


# --------------------------------------------------------------------------- reading


class Draft:
    """Sequences being read from a file: media is found first, then everything lands in the project as one undoable step."""

    def __init__(self, st: ProjectStore, source: Path, folders: list[str] | None = None):
        self.st, self.source = st, source
        self.folders = [Path(f).expanduser() for f in folders or []]
        for f in self.folders:
            if not f.is_dir():
                raise UserError(f"Media folder not found: {f}")
        self.assets: dict[str, Asset] = {}
        self.seqs: dict[str, Sequence] = {}
        self.skipped = Lost()
        self.missing: list[dict[str, Any]] = []
        self.found: list[dict[str, str]] = []
        self.data: dict[str, dict[str, Any]] = {}
        self._by_ref: dict[str, Asset] = {}
        self._index: dict[str, list[Path]] | None = None

    def asset(self, aid: str) -> Asset:
        return self.assets.get(aid) or self.st.doc.assets[aid]

    def _candidates(self, name: str) -> list[Path]:
        if self._index is None:
            self._index = {}
            for d in [self.source.parent / f"{self.source.stem} media", *self.folders]:
                for p in sorted(d.rglob("*")) if d.is_dir() else []:
                    if p.is_file() and not p.name.startswith("."):
                        self._index.setdefault(p.name.lower(), []).append(p)
                        self._index.setdefault(p.stem.lower(), []).append(p)
        near = self.source.parent / name
        return [*([near] if near.is_file() else []), *self._index.get(name.lower(), []), *self._index.get(Path(name).stem.lower(), [])]

    def media(self, ref: str, name: str = "", duration: float = 0.0, **facts: Any) -> Asset:
        """The asset for a file reference: the file itself, one found by name and length, or an offline placeholder."""
        if ref in self._by_ref:
            return self._by_ref[ref]
        path = path_from(ref, self.source.parent) if ref else ""
        title = Path(path).name or name
        got: Asset | None = next((a for a in self.st.doc.assets.values() if a.path == path), None)
        if got is None and path and Path(path).is_file():
            got = self._probe(path)
        if got is None:
            odd = []
            for p in dict.fromkeys(self._candidates(title) if title else []):
                a = self._probe(str(p))
                if a is None:
                    continue
                if duration and a.duration and abs(a.duration - duration) > max(0.12, 2 / (a.fps or 25)):
                    odd.append(f"{p} lasts {a.duration:.2f}s, not {duration:.2f}s")
                    continue
                got = a
                self.found.append({"name": title, "path": str(p)})
                break
            if got is None:
                kind = facts.pop("kind", None) or ("image" if facts.get("still") else "audio" if facts.get("width") == 0 and facts.get("has_audio") else "video")
                facts.pop("still", None)
                got = Asset(kind=kind, path=path or title or name or "missing", name=title or name or "missing media", duration=round(duration, 6), **facts)
                self.missing.append({"asset": got.id, "name": got.name, "path": got.path, **({"rejected": odd} if odd else {})})
        same = next((a for a in [*self.st.doc.assets.values(), *self.assets.values()] if a.path == got.path), None)
        got = same or got
        if got.id not in self.st.doc.assets:
            self.assets[got.id] = got
        self._by_ref[ref] = got
        return got

    @staticmethod
    def _probe(path: str) -> Asset | None:
        from ..media.probe import probe

        try:
            return probe(path)
        except UserError:
            return None

    def sequence(self, name: str, width: int, height: int, rate: Fraction) -> Sequence:
        s = Sequence(id=new_id("s"), name=self.unique(name), width=max(16, width // 2 * 2), height=max(16, height // 2 * 2), fps=fps_of(rate))
        s.loudness = None
        self.seqs[s.id] = s
        return s

    def _usable_font(self, c: Clip) -> None:
        from ..render.fonts import get_font

        for part in [c.text, *c.text.spans] if c.text else []:
            if part.font:
                try:
                    get_font(part.font, part.weight or 400, bool(part.italic))
                except UserError:
                    self.skipped.add(f"font {part.font} (not on this Mac; Inter is used)", c.id)
                    part.font = "Inter"

    def unique(self, name: str) -> str:
        have = {s.name for s in [*self.st.doc.sequences.values(), *self.seqs.values()]}
        base = name = (name or self.source.stem).strip() or "Imported"
        n = 2
        while name in have:
            name, n = f"{base} {n}", n + 1
        return name

    def commit(self, main: Sequence) -> dict[str, Any]:
        for s in self.seqs.values():
            for tr in s.tracks:
                tl.sort(tr)
                for c in tr.clips:
                    self._usable_font(c)
        with self.st.edit(f"import {self.source.name}") as doc:
            doc.assets.update(self.assets)
            doc.tracks_data.update({k: v for k, v in self.data.items() if k not in doc.tracks_data})
            doc.sequences.update(self.seqs)
        problems = [p for p in tl.validate(self.st.doc) if any(c.id in p for s in self.seqs.values() for t in s.tracks for c in t.clips)]
        return {
            "sequence": main.id, "name": main.name, "size": f"{main.width}x{main.height}", "fps": main.fps, "duration": round(main.end(), 3),
            "clips": sum(len(t.clips) for t in main.tracks), "tracks": [f"{t.id} ({t.type}, {len(t.clips)})" for t in main.tracks],
            **({"nested_sequences": [f"{s.id} ({s.name})" for s in self.seqs.values() if s is not main]} if len(self.seqs) > 1 else {}),
            "not_imported": self.skipped.listing(),
            **({"relinked": self.found} if self.found else {}),
            **({"missing_media": self.missing, "hint": "Delete the sequence and import again with options.media_folders to look for the files there."} if self.missing else {}),
            **({"problems": problems} if problems else {}),
            "next": f"Pass sequence={main.id!r} to work on it.",
        }  # fmt: skip


@dataclass(order=True)
class Item:
    """A clip read from a file, with the layer it belongs to (higher draws on top)."""

    layer: tuple[int, ...]
    start: float
    clip: Clip = field(compare=False)
    sound: bool = field(compare=False, default=False)
    meta: dict[str, Any] = field(compare=False, default_factory=dict)


def fill_tracks(seq: Sequence, items: list[Item]) -> None:
    """Spread items over tracks: one per layer, more where a layer overlaps itself."""
    for sound in (False, True):
        layers = sorted({i.layer for i in items if i.sound == sound}, key=lambda x: (*x, 0, 0, 0, 0)[:6], reverse=sound)
        for lay in layers:
            rows: list[Track] = []
            for it in sorted((i for i in items if i.sound == sound and i.layer == lay), key=lambda i: i.start):
                tr = next((t for t in rows if not tl.overlaps(t, it.clip.start, it.clip.end) and t.bus == it.meta.get("bus", t.bus)), None)
                if tr is None:
                    n = sum(1 for t in seq.tracks if (t.type == "audio") == sound) + 1
                    tr = Track(id=f"{'a' if sound else 'v'}{n}", type="audio" if sound else "video", name=str(it.meta.get("track") or ("Main" if n == 1 and not sound else f"{'Audio' if sound else 'Video'} {n}")), bus=it.meta.get("bus"))
                    rows.append(tr)
                    seq.tracks.append(tr)
                tr.clips.append(it.clip)
    if not seq.tracks:
        seq.tracks.append(Track(id="v1", name="Main"))


# --------------------------------------------------------------------------- entry point

OPTIONS = {
    "export": {
        "fcpxml": {"flatten"}, "xmeml": {"flatten"}, "otio_io": {"flatten"}, "edl": {"flatten", "track"}, "csv": {"list"}, "cube": {"look", "size", "clip", "input"},
        "zip": {"trim", "handles", "all_media", "originals"}, "subtitles": set(),
    },
    "import": {"fcpxml": {"media_folders", "name"}, "xmeml": {"media_folders", "name"}, "otio_io": {"media_folders", "name"}, "edl": {"media_folders", "name", "fps"}, "zip": {"name"}, "subtitles": {"style", "at"}},
}  # fmt: skip


def run(eng: Any, project: str, action: str, path: str, sequence: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    o = dict(options or {})
    from . import languages

    if languages.is_texts(action, path, o):
        return languages.run(eng, project, action, path, sequence, o)
    p = Path(path).expanduser()
    ext = p.suffix.lower()
    if ext == ".psd":  # layered Photoshop files check their own options
        from . import psd

        return (psd.export_psd if action == "export" else psd.import_psd)(eng, project, str(p), sequence, o)
    kind = TIMELINES.get(ext) or {".zip": "zip", ".csv": "csv", ".cube": "cube"}.get(ext) or ("subtitles" if ext in SUBTITLES else None)
    allowed = OPTIONS.get(action, {})
    if kind is None or kind not in allowed:
        raise UserError(f"Cannot {action} {ext or 'a file without extension'}", f"{action} works with " + ", ".join(sorted({*(e for e, k in TIMELINES.items() if k in allowed), *(e for e in (".zip", ".csv", ".cube") if e[1:] in allowed), ".psd", *(SUBTITLES if "subtitles" in allowed else ())})))
    if bad := set(o) - allowed[kind]:
        raise UserError(f"Unknown option {', '.join(sorted(map(repr, bad)))} for {action} {ext}", f"Options: {', '.join(sorted(allowed[kind])) or 'none'}")
    if action == "import":
        if not p.exists():
            raise UserError(f"File not found: {p}")
        return _import(eng, project, kind, p, sequence, o)
    st = eng.store(project)
    p.parent.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        from . import bundle

        j = eng.submit("bundle", f"bundle {st.doc.name}", lambda j: bundle.pack(st, p, o, lambda f, m: eng.update(j, f, m), j.cancel.is_set), st.doc.id)
        return eng.wait(j, 240)
    if kind == "cube":
        from ..library.luts import write_cube

        if o.get("clip"):
            return _grade(eng, st.doc, sequence, p, o)
        if not o.get("look"):
            raise UserError("A .cube export needs options.look or options.clip", 'e.g. options={"look": "teal_and_orange"} (catalog(kind="luts") lists them), or {"clip": id} for the colour effects of a clip')
        return {"path": str(write_cube(o["look"], p, st.doc, **({"size": int(o["size"])} if o.get("size") else {})))}
    seq = st.doc.seq(sequence)
    if kind == "subtitles":
        from .subtitles import write

        return write(st.doc, seq, str(p))
    if kind == "csv":
        from .markers import write_csv

        return write_csv(st.doc, seq, p, o.get("list", "markers"))
    if seq.end() <= 0:
        raise UserError("The sequence is empty: nothing to export")
    return _export(eng, st, seq, kind, p, o)


def _grade(eng: Any, doc: Project, sequence: str | None, p: Path, o: dict[str, Any]) -> dict[str, Any]:
    """The colour effects of one clip as a .cube."""
    from ..library.luts import SIZE, write_grade
    from ..photo.base import gpu

    if o.get("look"):
        raise UserError("options.look and options.clip are two different LUTs", "Export them one after the other")
    seq = doc.seq(sequence)
    hit = seq.find(str(o["clip"]))
    if hit is None:
        graded = [f"{c.id} ({c.name or c.kind})" for t in seq.tracks for c in t.clips if c.effects]
        raise UserError(f"No clip {o['clip']!r} in {seq.name}", f"Clips with effects: {', '.join(graded[:20]) or 'none'}")
    track, c = hit
    asset = doc.assets.get(c.asset or "")
    space = str((asset.color or {}).get("space", "auto")) if asset else "auto"
    space = None if space in ("auto", "rec709", "srgb") else space
    r = gpu(eng, lambda q: write_grade(q, doc, c, p, int(o.get("size") or SIZE), space if o.get("input") else None))
    notes = []
    if space and not o.get("input"):
        notes.append(f"The footage is {space} and becomes Rec.709 before these effects. This LUT expects Rec.709; options.input=true puts the conversion into it, for use on the camera file itself")
    if o.get("input") and not space:
        notes.append("The footage is Rec.709 already, so there was no input conversion to add")
    if any(e.enabled for e in track.effects) or any(e.enabled for e in seq.effects):
        notes.append("Effects on the track and on the whole sequence are not in it")
    return r | ({"notes": notes} if notes else {})


def _export(eng: Any, st: ProjectStore, seq: Sequence, kind: str, p: Path, o: dict[str, Any]) -> dict[str, Any]:
    from importlib import import_module

    mod = import_module(f".{kind}", __package__)
    wanted = o.pop("flatten", False)
    doc = st.doc.model_copy(deep=True)
    if not isinstance(wanted, bool) and not (isinstance(wanted, list) and all(isinstance(x, str) for x in wanted)):
        raise UserError("options.flatten is true or a list of clip ids")

    def write(d: Project, made: list[dict[str, Any]]) -> dict[str, Any]:
        lost, warnings = Lost(), []
        for x in made:
            if not Path(x["file"]).exists():
                raise UserError(f"Rendered file is missing: {x['file']}")
        extra = mod.write(d, d.seq(seq.id), p, lost, warnings, o) or {}
        out = {"path": str(p), **extra, "not_carried_over": lost.listing()}
        if any(c.kind == "captions" for t in seq.tracks for c in t.clips) and not any(m["clip"] == c.id for m in made for t in seq.tracks for c in t.clips if c.kind == "captions"):
            out |= _side_srt(d, seq, p)
        if must:
            out["private"] = "Clips with covered private places were rendered with their covers; the ones that are switched off were left out. The original files show what is below the covers, so do not pass those on"
        if made:
            out["flattened"] = made
        elif lost.items and mod.CAN.name != "OTIO":
            out["hint"] = 'options={"flatten": true} renders clips the format cannot describe to ProRes 4444 files beside the XML and uses those.'
        if kind in ("fcpxml", "xmeml") and (fonts := fonts_to_install(within(d, d.seq(seq.id)), d)):
            out["install_fonts"] = fonts
            warnings.append("The titles use fonts that are not installed in macOS: open the files under install_fonts, or the editor will substitute another font")
        if warnings:
            out["warnings"] = warnings
        return out

    if must := hidden(doc, doc.seq(seq.id)):
        wanted = wanted or sorted(q.id for t in seq.tracks for q in t.clips if q.id in must)
        wanted = [q for q in wanted if any(q == c.id and c.enabled for t in seq.tracks for c in t.clips)] if isinstance(wanted, list) else wanted
        if not wanted:
            wanted = [q.id for t in seq.tracks for q in t.clips if q.enabled and q.kind == "sequence"]
    if not wanted and not must:
        return write(doc, [])

    def go(j: Any) -> dict[str, Any]:
        d, made = flatten(doc, seq.id, mod.CAN, wanted, p.parent / f"{p.stem} media", lambda f, m: eng.update(j, f * 0.98, m), j.cancel.is_set)
        return write(d, made)

    return eng.wait(eng.submit("interchange", f"export {p.name}", go, doc.id, heavy=True), 240)


def _side_srt(doc: Project, seq: Sequence, p: Path) -> dict[str, Any]:
    from .subtitles import write

    try:
        return {"captions_file": write(doc, doc.seq(seq.id), str(p.with_name(f"{p.stem}.captions.srt")))["path"]}
    except UserError:
        return {}


def _import(eng: Any, project: str, kind: str, p: Path, sequence: str | None, o: dict[str, Any]) -> dict[str, Any]:
    if kind == "zip":
        from . import bundle

        r = bundle.unpack(eng, p, o.get("name"))
        eng.emit(type="projects")
        return r
    st = eng.store(project)
    if kind == "subtitles":
        r = _captions(st, p, sequence, o)
    else:
        from importlib import import_module

        d = Draft(st, p, o.get("media_folders"))
        main = import_module(f".{kind}", __package__).read(d, p, o)
        if o.get("name"):
            main.name = d.unique(str(o["name"]))
        r = d.commit(main)
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return r


def _captions(st: ProjectStore, p: Path, sequence: str | None, o: dict[str, Any]) -> dict[str, Any]:
    """Subtitle file -> a captions clip on its own track."""
    from .subtitles import read

    if p.suffix.lower() == ".txt":
        raise UserError("A .txt file has no times", "Import .srt, .vtt or .ass")
    cues = read(str(p))
    at = float(o.get("at", 0.0))
    with st.edit(f"import {p.name}") as doc:
        seq = doc.seq(sequence)
        g = Grid(seq.fps)
        end = max(w.t1 for w in cues)
        start, dur = g.t(g.f(at)), g.t(math.ceil(end * g.fps))
        above = max((i for i, t in enumerate(seq.tracks) if t.type == "video" and t.clips), default=-1) + 1
        tr = tl.free_track(seq, start, start + dur, "video", above)
        c = Clip.model_validate({"kind": "captions", "name": p.stem, "start": start, "duration": dur, "captions": {"source": "cues", "cues": [w.model_dump() for w in cues], "style": o.get("style", "netflix")}})
        tr.clips.append(c)
        tl.sort(tr)
        out = {"clip": c.id, "track": tr.id, "sequence": seq.id, "cues": len(cues), "from": start, "to": round(start + dur, 3)}
    return out
