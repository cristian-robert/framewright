"""Final Cut Pro 7 XML (xmeml 5): the timeline format of Premiere Pro, also read by DaVinci Resolve.

Laid out the way Premiere writes it: clip items count in sequence frames, media in its own rate, stereo sound as a linked pair.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.links import reader
from ..core.model import Clip, Marker, Project, Sequence, Track, Transition
from ..core.retime import is_plain
from . import dispatch as dx
from .dispatch import Can, Curve, Cut, Draft, Grid, Item, Lost, Mix

BLENDS = {"add": "add", "subtract": "subtract", "difference": "difference", "multiply": "multiply", "screen": "screen", "hard_light": "hardlight", "soft_light": "softlight", "darken": "darken", "lighten": "lighten"}
CAN = Can("Premiere XML", frozenset({"video", "image", "audio", "text", "solid", "sequence", "null"}), frozenset({"crop"}), frozenset({"normal", *BLENDS}), frozenset({"text"}))
TICKS = 254016000000  # Premiere's clock, per second
LOUDEST = 3.98109  # +12 dB, the top of the Audio Levels filter; Premiere accepts up to +15 dB, Resolve anything
FOREIGN = {".webm", ".mkv", ".ogg", ".opus", ".flv", ".avif", ".jxl", ".svg"}


def sub(parent: ET.Element, tag: str, text: Any = None, **attrs: str) -> ET.Element:
    el = ET.SubElement(parent, tag, attrs)
    if text is not None:
        el.text = "TRUE" if text is True else "FALSE" if text is False else str(text)
    return el


def num(x: float) -> str:
    return f"{x:.6g}" if abs(x) > 1e-9 else "0"


def rate(parent: ET.Element, r: Fraction) -> None:
    el = sub(parent, "rate")
    sub(el, "timebase", round(r))
    sub(el, "ntsc", r.denominator == 1001)


def url(path: str) -> str:
    """As Premiere writes it: only spaces, %, control characters and non-ASCII are escaped (it does not decode the others back)."""
    return "file://localhost" + "".join(quote(ch) if ch in " %" or not " " < ch < "\x7f" else ch for ch in path)


# --------------------------------------------------------------------------- writing


class Writer:
    def __init__(self, doc: Project, lost: Lost, warnings: list[str]):
        self.doc, self.lost, self.warnings = doc, lost, warnings
        self.files: dict[str, str] = {}
        self.masters: dict[str, str] = {}
        self.seqs: dict[str, str] = {}
        self.busy: list[str] = []
        self.n = 0

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def next_id(self) -> str:
        self.n += 1
        return f"clipitem-{self.n}"

    # ---- media

    def file(self, parent: ET.Element, aid: str) -> None:
        """Full description the first time, a reference afterwards."""
        if aid in self.files:
            sub(parent, "file", id=self.files[aid])
            return
        self.files[aid] = fid = f"file-{len(self.files) + 1}"
        a = self.doc.asset(aid)
        m = dx.media_of(a)
        p = Path(a.path)
        if p.suffix.lower() in FOREIGN:
            self.warn(f"{a.name}: Premiere Pro cannot open {p.suffix} files; convert it (quick convert) and relink")
        if not p.exists():
            self.warn(f"{a.name}: file not found at {a.path}; it will show as offline media")
        still = a.kind == "image"
        r = m.rate or Fraction(30)
        el = sub(parent, "file", id=fid)
        sub(el, "name", dx.clean(a.name))
        sub(el, "pathurl", url(a.path))
        rate(el, r)
        if not still:
            sub(el, "duration", round(m.duration * r))
        tc = sub(el, "timecode")
        rate(tc, r)
        first = round(m.start * r)
        sub(tc, "string", Grid(float(r)).tc(first))
        sub(tc, "frame", first)
        sub(tc, "displayformat", "NDF")
        media = sub(el, "media")
        if a.kind != "audio":
            sc = sub(sub(media, "video"), "samplecharacteristics")
            rate(sc, r)
            w, h = (a.height, a.width) if a.rotation in (90, 270) else (a.width, a.height)  # the stored picture, before its rotation flag
            for k, v in (("width", w), ("height", h), ("anamorphic", False), ("pixelaspectratio", "square"), ("fielddominance", "none")):
                sub(sc, k, v)
        if a.has_audio:
            au = sub(media, "audio")
            sc = sub(au, "samplecharacteristics")
            sub(sc, "depth", 16)
            sub(sc, "samplerate", m.sample_rate)
            sub(au, "channelcount", m.channels)

    def nested(self, parent: ET.Element, sid: str) -> None:
        if sid in self.seqs:
            sub(parent, "sequence", id=self.seqs[sid])
            return
        if sid in self.busy:
            raise UserError("Sequences are nested in a loop")
        parent.append(self.sequence(self.doc.seq(sid)))

    # ---- filters

    @staticmethod
    def effect(parent: ET.Element, name: str, eid: str, category: str, kind: str, media: str = "video") -> ET.Element:
        ef = sub(parent, "effect")
        for k, v in (("name", name), ("effectid", eid), ("effectcategory", category), ("effecttype", kind), ("mediatype", media)):
            sub(ef, k, v)
        return ef

    @staticmethod
    def param(ef: ET.Element, pid: str, name: str, value: Any, lo: Any = None, hi: Any = None, at: int = 0, g: Grid | None = None) -> ET.Element:
        """value: a constant, (horiz, vert), or a curve whose times start at clip frame ``at``."""
        p = sub(ef, "parameter")
        sub(p, "parameterid", pid)
        sub(p, "name", name)
        if lo is not None:
            sub(p, "valuemin", lo)
            sub(p, "valuemax", hi)

        def put(el: ET.Element, v: Any) -> None:
            if isinstance(v, tuple) and len(v) == 2:
                box = sub(el, "value")
                sub(box, "horiz", num(v[0]))
                sub(box, "vert", num(v[1]))
            else:
                x = v[0] if isinstance(v, tuple) else v
                sub(el, "value", x if isinstance(x, (bool, str)) else num(x))

        if isinstance(value, list) and len(value) > 1 and g:
            put(p, value[0][1])
            last = -1
            for t, v in value:
                w = max(last + 1, at + round(t * g.fps))
                last = w
                k = sub(p, "keyframe")
                sub(k, "when", w)
                put(k, v)
        else:
            put(p, value[0][1] if isinstance(value, list) else value)
        return p

    def filters(self, el: ET.Element, seq: Sequence, tr: Track, c: Clip, w: float, h: float, at: int, g: Grid, unit: tuple[float, float] | None = None) -> None:
        """Crop, Basic Motion and Opacity. The centre counts in ``unit`` (the picture's own size unless given)."""
        m = dx.motion(seq, tr, c, w, h)
        uw, uh = unit or (w, h)
        if any(any(v) for _, v in m.crop):
            ef = self.effect(sub(el, "filter"), "Crop", "crop", "motion", "motion")
            for i, side in ((0, "left"), (2, "right"), (1, "top"), (3, "bottom")):
                self.param(ef, side, side, [(t, (v[i] * 100,)) for t, v in m.crop], 0, 100, at, g)
        if any(abs(v[0] - v[1]) > 0.002 * max(abs(v[0]), 0.01) for _, v in m.scale):
            self.lost.add("different width and height scale (the width's scale is used for both)", c.id)
        here = (seq.width / 2, seq.height / 2)
        neutral = m.still() and m.scale[0][1] == (1.0, 1.0) and m.rot[0][1] == (0.0,) and all(abs(a - b) < 0.01 for a, b in zip(m.pos[0][1], here))
        if not neutral:
            self.placement(el, m, here, uw, uh, at, g)
        if len(m.opacity) > 1 or m.opacity[0][1][0] < 0.999:
            ef = self.effect(sub(el, "filter"), "Opacity", "opacity", "motion", "motion")
            self.param(ef, "opacity", "opacity", [(t, (v[0] * 100,)) for t, v in m.opacity], 0, 100, at, g)

    def placement(self, el: ET.Element, m: dx.Motion, here: tuple[float, float], uw: float, uh: float, at: int, g: Grid) -> None:
        ef = self.effect(sub(el, "filter"), "Basic Motion", "basic", "motion", "motion")
        self.param(ef, "scale", "Scale", [(t, (v[0] * 100,)) for t, v in m.scale], 0, 1000, at, g)
        self.param(ef, "rotation", "Rotation", m.rot, -8640, 8640, at, g)
        # The centre is an offset from the middle of the frame, in units of the picture's own size.
        self.param(ef, "center", "Center", [(t, ((v[0] - here[0]) / uw, (v[1] - here[1]) / uh)) for t, v in m.pos], None, None, at, g)
        self.param(ef, "centerOffset", "Anchor Point", (0.0, 0.0))
        self.param(ef, "antiflicker", "Anti-flicker Filter", 0, "0.0", "1.0")

    def levels(self, el: ET.Element, seq: Sequence, tr: Track, c: Clip, at: int, g: Grid) -> None:
        pts = dx.level(seq, tr, c, fades=True)
        if any(v[0] > 15.01 for _, v in pts):
            self.lost.add("gain above +15 dB (Premiere stops there)", c.id)
        gain: Curve = [(t, (0.0 if v[0] <= dx.SILENCE + 0.5 else 10 ** (v[0] / 20),)) for t, v in pts]
        if len(gain) > 1 or abs(gain[0][1][0] - 1) > 1e-4:
            ef = self.effect(sub(el, "filter"), "Audio Levels", "audiolevels", "audiolevels", "audiolevels", "audio")
            self.param(ef, "level", "Level", gain, 0, LOUDEST, at, g)

    def remap(self, el: ET.Element, c: Clip, g: Grid, total: float, media: str) -> tuple[int, int, tuple[float, float] | None]:
        """Time Remap filter. Returns the clip's in point and length in retimed frames, and its source range in seconds
        when that is what Premiere's tick fields hold (constant forward speed)."""
        ticks = None
        r = c.retime
        n = max(1, round(c.duration * g.fps))
        pts = [(t * g.fps, v * g.fps) for t, v in dx.time_map(c, g.fps)]
        end = max(total * g.fps, max(v for _, v in pts))
        if r.freeze is not None:
            at, size, speed = 0, n, 0.0
            keys = [(0.0, pts[0][1]), (float(n), pts[0][1])]
            marks = {0: "speedkfin", len(keys) - 1: "speedkfout"}
        elif len(pts) == 2:
            v = max(0.001, abs(pts[1][1] - pts[0][1]) / max(1e-9, pts[1][0]))
            speed = v * 100
            if pts[1][1] < pts[0][1]:
                exact = (end - pts[0][1]) / v
                at = round(exact)
                line = lambda w: end - (w - at + exact) * v
            else:
                # Premiere takes the speed from value / when, so the graph runs through zero, and it shows source
                # frame ceil(in * speed) first. The exact start travels in the tick fields.
                at = math.floor(dx.first_frame(pts[0][1] / g.fps, g.fps) / v + 1e-6)
                line = lambda w: w * v
                ticks = (pts[0][1] / g.fps, pts[1][1] / g.fps)
            size = max(1, math.floor(end / v), at + n)
            keys = [(float(w), line(w)) for w in ((0, at, at + n, size) if at else (0, n, size))]
            marks = {0: "speedkfstart", 1: "speedkfin", 2: "speedkfout", 3: "speedkfend"} if at else {0: "speedkfin", 1: "speedkfout", 2: "speedkfend"}
        else:
            v0 = max(0.01, (pts[1][1] - pts[0][1]) / max(1e-9, pts[1][0] - pts[0][0])) if pts[1][1] > pts[0][1] else 1.0
            v1 = (pts[-1][1] - pts[-2][1]) / max(1e-9, pts[-1][0] - pts[-2][0])
            at = round(pts[0][1] / v0)
            keys = [(at + t, v) for t, v in pts]
            marks = {0: "speedkfin", len(keys) - 1: "speedkfout"}
            if at:
                keys.insert(0, (0.0, 0.0))
                marks = {0: "speedkfstart", 1: "speedkfin", len(keys) - 1: "speedkfout"}
            if v1 > 0.01 and end > pts[-1][1] + 1:
                keys.append((keys[-1][0] + (end - pts[-1][1]) / v1, end))
                marks[len(keys) - 1] = "speedkfend"
            size, speed = round(keys[-1][0]), (pts[-1][1] - pts[0][1]) / max(1e-9, pts[-1][0]) * 100
        ef = self.effect(sub(el, "filter"), "Time Remap", "timeremap", "motion", "motion", media)
        self.param(ef, "variablespeed", "variablespeed", 0 if len(pts) == 2 and r.freeze is None else 1, 0, 1)
        self.param(ef, "speed", "speed", round(abs(speed), 4), -100000, 100000)
        self.param(ef, "reverse", "reverse", r.reverse and r.freeze is None)
        self.param(ef, "frameblending", "frameblending", r.sampling != "nearest")
        p = sub(ef, "parameter")
        for k, v in (("parameterid", "graphdict"), ("name", "graphdict"), ("valuemin", 0), ("valuemax", math.ceil(end)), ("value", 0)):
            sub(p, k, v)
        last = -1
        for i, (w, v) in enumerate(keys):
            when = round(w)
            if when <= last:  # two speed flags on one frame: keep the first keyframe
                continue
            last = when
            k = sub(p, "keyframe")
            sub(k, "when", when)
            sub(k, "value", f"{max(0.0, v):.4f}".rstrip("0").rstrip("."))
            if i in marks:
                sub(k, "speedvirtualkf", True)
                sub(k, marks[i], True)
        sub(sub(p, "interpolation"), "name", "FCPCurve")
        return at, max(size, at + n), ticks

    # ---- items

    def item(self, q: Cut, g: Grid, seq: Sequence, cid: str, sound: int | None) -> ET.Element:
        """A clipitem. sound: None for the picture, else the source channel (1 or 2)."""
        c = q.clip
        el = ET.Element("clipitem", id=cid)
        a = self.doc.asset(c.asset) if c.asset else None
        if sound:
            el.set("premiereChannelType", "mono" if a and dx.media_of(a).channels == 1 else "stereo")
        sub_seq = self.doc.seq(c.sequence) if c.kind == "sequence" else None
        master = sub_seq.id if sub_seq else a.id if a else ""
        sub(el, "masterclipid", self.masters.setdefault(master, f"masterclip-{len(self.masters) + 1}"))
        sub(el, "name", dx.clip_name(self.doc, c))
        loud, seen = dx.sounding(self.doc, seq, q.track, c), dx.showing(seq, q.track)
        sub(el, "enabled", c.enabled and (loud if sound else seen))
        still = a is not None and a.kind == "image"
        filters = ET.Element("filters")
        ticks: tuple[float, float] | None = None
        if still:
            total, at, size, shift = c.duration, 0, q.n, 0.0
        else:
            m = dx.media_of(a) if a else None
            total = float(m.duration) if m else sub_seq.end() if sub_seq else 0.0
            if is_plain(c.retime):
                grid = float(m.rate) if m and m.rate else g.fps
                src = dx.first_frame(c.src_in, grid) / grid
                at, size = round(src * g.fps), max(1, round(total * g.fps))
                shift = src - at / g.fps
                size = max(size, at + q.n)
            else:
                at, size, ticks = self.remap(filters, c, g, total, "audio" if sound else "video")
                shift = 0.0
        head = q.f0 - q.head.f0 if q.head and q.head.a else 0
        tail = q.tail.f1 - q.f1 if q.tail and q.tail.b else 0
        i0, i1 = max(0, at - head), at + q.n + tail
        sub(el, "duration", size)
        rate(el, g.rate)
        sub(el, "start", -1 if q.head else q.f0)
        sub(el, "end", -1 if q.tail else q.f1)
        sub(el, "in", i0)
        sub(el, "out", i1)
        for tag, f in (("pproTicksIn", i0), ("pproTicksOut", i1)):
            x = float(g.s(f)) + shift if ticks is None else ticks[0] + (f - at) / q.n * (ticks[1] - ticks[0])
            sub(el, tag, round(Fraction(max(0.0, x)).limit_denominator(10**9) * TICKS))
        if not sound:
            sub(el, "alphatype", "straight" if a and a.has_alpha else "none")
        if still:
            sub(el, "stillframe", True)
        if a:
            self.file(el, a.id)
        else:
            self.nested(el, c.sequence or "")
        if not sound:
            blend = c.blend if c.blend != "normal" else q.track.blend
            if blend in BLENDS:
                sub(el, "compositemode", BLENDS[blend])
            w, h = (sub_seq.width, sub_seq.height) if sub_seq else (a.width, a.height) if a else (seq.width, seq.height)
            self.filters(el, seq, q.track, c, w or seq.width, h or seq.height, at, g)
        else:
            st = sub(el, "sourcetrack")
            sub(st, "mediatype", "audio")
            sub(st, "trackindex", sound)
            self.levels(el, seq, q.track, c, at, g)
        el.extend(filters)
        return el

    @staticmethod
    def note(el: ET.Element, c: Clip) -> None:
        if c.note:
            sub(sub(el, "logginginfo"), "lognote", dx.clean(c.note))

    def generator(self, q: Cut, g: Grid, seq: Sequence, cid: str) -> ET.Element:
        """Colour mattes and titles."""
        c = q.clip
        el = ET.Element("generatoritem", id=cid)
        sub(el, "name", dx.clip_name(self.doc, c))
        sub(el, "enabled", c.enabled and dx.showing(seq, q.track))
        sub(el, "duration", q.n)
        sub(el, "start", -1 if q.head else q.f0)
        sub(el, "end", -1 if q.tail else q.f1)
        sub(el, "in", 0)
        sub(el, "out", q.n)
        rate(el, g.rate)
        ctx = EvalCtx(t=c.duration / 2, dur=c.duration, T=c.start, fps=seq.fps, w=seq.width, h=seq.height, clip=reader(seq))

        def colour(p: ET.Element, v: Any) -> None:
            r, gr, b, a = (round(x * 255) for x in parse_color(anim.evaluate(v, ctx)))
            box = sub(p, "value")
            for k, x in (("alpha", a), ("red", r), ("green", gr), ("blue", b)):
                sub(box, k, x)

        if c.kind == "solid":
            ef = self.effect(el, "Color", "Color", "Matte", "generator")
            p = sub(ef, "parameter")
            sub(p, "parameterid", "fillcolor")
            sub(p, "name", "Color")
            colour(p, c.color)
            self.filters(el, seq, q.track, c, seq.width, seq.height, 0, g)
            return el
        t = c.text
        assert t
        lay, text = dx.set_text(t, ctx)
        sub(el, "alphatype", "black")
        ef = self.effect(el, "Text", "Text", "Text", "generator")
        bold, italic = t.weight >= 600, t.italic
        align = {"left": 1, "right": 3}.get(t.align, 2)
        self.param(ef, "str", "Text", dx.clean(text).replace("\n", "\r"))
        self.param(ef, "fontname", "Font", t.font)
        self.param(ef, "fontsize", "Size", round(lay.size, 1), 0, 1000)
        self.param(ef, "fontstyle", "Style", 1 + bold + 2 * italic, 1, 4)
        self.param(ef, "fontalign", "Alignment", align, 1, 3)
        p = sub(ef, "parameter")
        sub(p, "parameterid", "fontcolor")
        sub(p, "name", "Font Color")
        colour(p, t.color)
        self.param(ef, "origin", "Origin", (0.0, 0.0))
        rest = [n for n, on in (("outline", t.strokes), ("shadow", t.shadows), ("styled words", t.spans), ("letter spacing", dx._set(t.letter_spacing)), ("weight", t.weight not in (400, 700))) if on]
        if rest:
            self.lost.add(f"title {', '.join(rest)}", c.id)
        self.filters(el, seq, q.track, c, max(1.0, lay.w), max(1.0, lay.h), 0, g, (seq.width, seq.height))
        return el

    def transition(self, m: Mix, g: Grid, media: str) -> ET.Element:
        if media == "video" and m.spec.type not in dx.DISSOLVES:
            q = m.b or m.a
            self.lost.add(f"transition {m.spec.type} (written as a cross dissolve)", q.clip.id if q else "")
        el = ET.Element("transitionitem")
        sub(el, "start", m.f0)
        sub(el, "end", m.f1)
        edge = "start-black" if not m.a else "end-black" if not m.b else "start" if m.f0 == m.cut else "end" if m.f1 == m.cut else "center"
        sub(el, "alignment", edge)
        sub(el, "cutPointTicks", round(g.s(m.cut - m.f0) * TICKS))
        rate(el, g.rate)
        if media == "video":
            ef = self.effect(el, "Cross Dissolve", "Cross Dissolve", "Dissolve", "transition")
            for k, v in (("wipecode", 0), ("wipeaccuracy", 100), ("startratio", 0), ("endratio", 1), ("reverse", False)):
                sub(ef, k, v)
        else:
            ef = sub(el, "effect")
            for k, v in (("name", "Cross Fade (+3dB)"), ("effectid", "KGAudioTransCrossFade3dB"), ("effecttype", "audiotransition"), ("mediatype", "audio"), ("wipecode", 0), ("wipeaccuracy", 100), ("startratio", 0), ("endratio", 1), ("reverse", False)):
                sub(ef, k, v)
        return el

    # ---- sequence

    def sequence(self, seq: Sequence) -> ET.Element:
        self.busy.append(seq.id)
        self.seqs[seq.id] = f"sequence-{len(self.seqs) + 1}"
        seq = dx.unloop(self.doc, seq)
        g = Grid(seq.fps)
        dx.report_sequence(self.lost, seq)
        used = [c for t in seq.tracks for c in t.clips]
        if any(c.kind == "text" for c in used):
            self.warn('Titles are written as Final Cut Pro 7 text generators, which keep only the basics; options={"flatten": true} renders them instead')
        if not g.ntsc and any(c.asset and (r := dx.media_of(self.doc.asset(c.asset)).rate) and r.denominator == 1001 for c in used):
            self.warn("23.976/29.97 media on a whole-number frame rate: DaVinci Resolve reads these in points 0.1% early from .xml; give Resolve the .fcpxml")
        el = ET.Element("sequence", id=self.seqs[seq.id], explodedTracks="true")
        end = max(g.f(seq.end()), *(g.f(c.end) for t in seq.tracks for c in t.clips), 1)
        sub(el, "duration", end)
        rate(el, g.rate)
        sub(el, "name", dx.clean(seq.name))
        media = sub(el, "media")
        video = sub(media, "video")
        sc = sub(sub(video, "format"), "samplecharacteristics")
        rate(sc, g.rate)
        for k, v in (("width", seq.width), ("height", seq.height), ("anamorphic", False), ("pixelaspectratio", "square"), ("fielddominance", "none"), ("colordepth", 24)):
            sub(sc, k, v)
        audio = sub(media, "audio")
        sub(audio, "numOutputChannels", 2)
        sc = sub(sub(audio, "format"), "samplecharacteristics")
        sub(sc, "depth", 16)
        sub(sc, "samplerate", 48000)
        outs = sub(audio, "outputs")
        for i in (1, 2):
            grp = sub(outs, "group")
            for k, v in (("index", i), ("numchannels", 1), ("downmix", 0)):
                sub(grp, k, v)
            sub(sub(grp, "channel"), "index", i)

        sounds: list[tuple[Track, list[tuple[Cut, str | None, int, int]]]] = []
        for vi, tr in enumerate((t for t in seq.tracks if t.type == "video"), 1):
            for c in tr.clips:
                if c.kind not in CAN.kinds:
                    self.lost.add(f"{c.kind} clips (left out)", c.id)
            cuts = dx.lay_out(seq, tr, CAN.kinds - {"null"})
            box = sub(video, "track")
            heard: list[tuple[Cut, str | None, int, int]] = []
            for q in cuts:
                for what in dx.leftovers(CAN, tr, q.clip).values():
                    self.lost.add(what, q.clip.id)
                if not dx.spare(self.doc, q, g):
                    self.warn(f"Clip {q.clip.id} has less spare media than its transition needs; the editor may shorten the transition")
                cid = self.next_id()
                if q.head:
                    box.append(self.transition(q.head, g, "video"))
                box.append(self.generator(q, g, seq, cid) if q.clip.kind in ("text", "solid") else self.item(q, g, seq, cid, None))
                k = len(box)  # links count transitions too
                if q.tail and not q.tail.b:
                    box.append(self.transition(q.tail, g, "video"))
                a = self.doc.asset(q.clip.asset) if q.clip.asset and q.clip.kind == "video" else None
                if (a and a.has_audio or q.clip.kind == "sequence") and dx.sounding(self.doc, seq, tr, q.clip):
                    heard.append((q, cid, vi, k))
                else:
                    self.note(box[k - 1], q.clip)
            sub(box, "enabled", dx.showing(seq, tr) or not cuts)
            sub(box, "locked", tr.locked)
            if heard:
                sounds.append((tr, heard))
        for tr in (t for t in seq.tracks if t.type == "audio"):
            cuts = dx.lay_out(seq, tr, frozenset({"audio"}))
            for q in cuts:
                for what in dx.leftovers(CAN, tr, q.clip).values():
                    self.lost.add(what, q.clip.id)
            if cuts:
                sounds.append((tr, [(q, None, 0, 0) for q in cuts]))
        ai = 0
        for tr, heard in sounds:
            pair = []
            for ch in (1, 2):
                ai += 1
                box = sub(audio, "track", currentExplodedTrackIndex=str(ch - 1), totalExplodedTrackCount="2", premiereTrackType="Stereo")
                pair.append((box, ai))
            for q0, vid, vtrack, vclip in heard:
                q = self._long(q0, g)
                mono = bool(q.clip.asset) and dx.media_of(self.doc.asset(q.clip.asset or "")).channels == 1
                ids = [self.next_id() for _ in range(1 if mono else 2)]
                els, spots = [], []
                for (box, n), ch, cid in zip(pair, (1, 2), ids):
                    if q.head and q.head.spec.audio:
                        box.append(self.transition(q.head, g, "audio"))
                    e = self.item(q, g, seq, cid, ch)
                    box.append(e)
                    els.append(e)
                    spots.append((cid, "audio", n, len(box)))
                    if q.tail and not q.tail.b and q.tail.spec.audio:
                        box.append(self.transition(q.tail, g, "audio"))
                links = [*([(vid, "video", vtrack, vclip)] if vid else []), *spots]
                owner = next((x for x in video.iter("clipitem") if x.get("id") == vid), None) if vid else None
                for target in [*([owner] if owner is not None else []), *els]:
                    for ref, kind, ti, ci in links:
                        ln = sub(target, "link")
                        for tag, v in (("linkclipref", ref), ("mediatype", kind), ("trackindex", ti), ("clipindex", ci)):
                            sub(ln, tag, v)
                        if kind == "audio":
                            sub(ln, "groupindex", 1)
                    self.note(target, q0.clip)
            for (box, i) in pair:
                sub(box, "enabled", not tr.muted)
                sub(box, "locked", tr.locked)
                sub(box, "outputchannelindex", 2 - i % 2)
        tc = sub(el, "timecode")
        rate(tc, g.rate)
        for k, v in (("string", "00:00:00:00"), ("frame", 0), ("displayformat", "NDF")):
            sub(tc, k, v)
        for m in sorted(seq.markers, key=lambda m: m.t):
            self.marker(el, m, g)
        self.busy.pop()
        return el

    @staticmethod
    def _long(q: Cut, g: Grid) -> Cut:
        """Split edits: the sound item starts earlier and ends later than the picture."""
        lead, tail = g.f(q.clip.audio.lead), g.f(q.clip.audio.tail)
        head = q.head if q.head and q.head.spec.audio and not lead else None
        after = q.tail if q.tail and q.tail.spec.audio and not tail else None
        if not lead and not tail:
            return Cut(q.clip, q.track, q.f0, q.f1, head, after)
        c = q.clip
        if lead:
            c = dx.tl.head_cut(c, -lead / g.fps, g.fps)
        if tail:
            c = dx.tl.tail_cut(c, -tail / g.fps)
        return Cut(c, q.track, q.f0 - lead, q.f1 + tail, head, after)

    def marker(self, parent: ET.Element, m: Marker, g: Grid) -> None:
        if m.kind == "chapter":
            self.lost.add(f"chapter markers (plain markers): {m.name}")
        el = sub(parent, "marker")
        sub(el, "comment", dx.clean(m.note))
        sub(el, "name", dx.clean(m.name))
        f = g.f(m.t)
        sub(el, "in", f)
        sub(el, "out", f + g.f(m.duration) if g.f(m.duration) > 0 else -1)
        r, gr, b, _ = (round(x * 255) for x in parse_color(m.color))
        box = sub(el, "color")
        for k, x in (("alpha", 0), ("red", r), ("green", gr), ("blue", b)):
            sub(box, k, x)


def write(doc: Project, seq: Sequence, path: Path, lost: Lost, warnings: list[str], options: dict[str, Any]) -> dict[str, Any]:
    root = ET.Element("xmeml", version="5")
    root.append(Writer(doc, lost, warnings).sequence(seq))
    ET.indent(root, "\t")
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(root, encoding="unicode").replace("\r", "&#13;") + "\n", encoding="utf-8")
    return {"format": "Final Cut Pro 7 XML (xmeml 5)"}


# --------------------------------------------------------------------------- reading


class Reader:
    def __init__(self, d: Draft, root: ET.Element):
        self.d, self.root = d, root
        self.defs = {(e.tag, e.get("id")): e for e in root.iter() if e.get("id") and e.tag in ("file", "sequence", "clip") and len(e)}
        self.nested: dict[str, Sequence] = {}

    def full(self, e: ET.Element | None) -> ET.Element | None:
        if e is None:
            return None
        return self.defs.get((e.tag, e.get("id")), e) if not len(e) else e

    @staticmethod
    def rate(e: ET.Element | None, default: Fraction) -> Fraction:
        r = e.find("rate") if e is not None else None
        if r is None or not (r.findtext("timebase") or "").strip():
            return default
        base = int(float(r.findtext("timebase") or 30))
        return Fraction(base * 1000, 1001) if (r.findtext("ntsc") or "").strip().upper() == "TRUE" else Fraction(base)

    @staticmethod
    def int(e: ET.Element, tag: str, default: int = 0) -> int:
        s = (e.findtext(tag) or "").strip()
        try:
            return round(float(s)) if s else default
        except ValueError:
            return default

    def media(self, f: ET.Element) -> Any:
        full = self.full(f)
        assert full is not None
        r = self.rate(full, Fraction(30))
        v, a = full.find("media/video"), full.find("media/audio")
        sc = v.find("samplecharacteristics") if v is not None else None
        name = full.findtext("name") or ""
        ref = (full.findtext("pathurl") or "").strip()
        n = self.int(full, "duration")
        w, h = (self.int(sc, "width"), self.int(sc, "height")) if sc is not None else (0, 0)
        still = Path(dx.path_from(ref)).suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".psd", ".bmp", ".heic", ".webp"} if ref else False
        return self.d.media(ref or name, name, 0.0 if still else float(n / r), width=w, height=h, fps=dx.fps_of(r) if v is not None and not still else 0.0, has_audio=a is not None, still=still)

    # ---- sequences

    def sequence(self, el: ET.Element) -> Sequence:
        sid = el.get("id") or ""
        if sid and sid in self.nested:
            return self.nested[sid]
        full = self.full(el)
        if full is None or full.find("media") is None:
            raise UserError(f"Sequence {el.findtext('name') or sid} has no content in this file")
        r = self.rate(full, Fraction(30))
        sc = full.find("media/video/format/samplecharacteristics")
        s = self.d.sequence(full.findtext("name") or "", self.int(sc, "width", 1920) if sc is not None else 1920, self.int(sc, "height", 1080) if sc is not None else 1080, r)
        if sid:
            self.nested[sid] = s
        g = Grid(s.fps)
        items: list[Item] = []
        partner: dict[str, list[Clip]] = {}  # picture item id -> clip
        for i, t in enumerate(full.findall("media/video/track")):
            items += self.track(s, t, g, i, False, partner)
        done: set[tuple[Any, ...]] = set()
        for i, t in enumerate(full.findall("media/audio/track")):
            for it in self.track(s, t, g, i, True, partner):
                c = it.clip
                key = (c.asset, c.sequence, round(c.start * s.fps), round(c.duration * s.fps), round(c.src_in * s.fps), it.meta.get("pair"))
                if key in done:  # the other channel of a stereo pair
                    continue
                done.add(key)
                linked = [p for ref in it.meta["links"] for p in partner.get(ref, []) if self._same(p, c, s.fps)]
                twins = [p for ps in partner.values() for p in ps if p.audio.mute and (p.asset, p.sequence) == (c.asset, c.sequence) and max(abs(p.start - c.start), abs(p.duration - c.duration), abs(p.src_in - c.src_in)) < 0.5 / s.fps]
                host = next(iter(linked or twins), None)
                if host is not None:
                    host.audio = c.audio.model_copy(update={"lead": round(max(0.0, host.start - c.start), 6), "tail": round(max(0.0, c.end - host.end), 6)})
                elif c.kind == "sequence":
                    self.d.skipped.add("sound-only nested sequences", c.name or c.id)
                else:
                    items.append(it)
        dx.fill_tracks(s, items)
        for m in full.findall("marker"):
            a, b = self.int(m, "in"), self.int(m, "out", -1)
            col = m.find("color")
            colour = to_hex(tuple(self.int(col, k) / 255 for k in ("red", "green", "blue")) + (1.0,)) if col is not None else "#0A84FF"  # type: ignore[arg-type]
            s.markers.append(Marker(t=g.t(max(0, a)), duration=g.t(b - a) if b > a else 0.0, name=m.findtext("name") or "", note=(m.findtext("comment") or "").strip(), color=colour))
        return s

    @staticmethod
    def _same(p: Clip, c: Clip, fps: float) -> bool:
        """Sound that belongs to a picture: same media, same speed, in sync."""
        if (p.asset, p.sequence) != (c.asset, c.sequence) or p.retime.model_dump() != c.retime.model_dump():
            return p.asset == c.asset and p.sequence == c.sequence and abs(p.start - c.start) < 0.5 / fps and abs(p.duration - c.duration) < 0.5 / fps
        return abs((p.start * p.retime.speed - p.src_in) - (c.start * p.retime.speed - c.src_in)) <= 1.01 / fps * max(1.0, p.retime.speed)

    def track(self, s: Sequence, t: ET.Element, g: Grid, index: int, sound: bool, partner: dict[str, list[Clip]]) -> list[Item]:
        kids = [k for k in t if k.tag in ("clipitem", "generatoritem", "transitionitem")]
        on = (t.findtext("enabled") or "TRUE").strip().upper() != "FALSE"
        out: list[Item] = []
        spots: dict[int, tuple[int, int, Clip]] = {}
        for i, k in enumerate(kids):
            if k.tag == "transitionitem":
                continue
            before = kids[i - 1] if i and kids[i - 1].tag == "transitionitem" else None
            after = kids[i + 1] if i + 1 < len(kids) and kids[i + 1].tag == "transitionitem" else None
            f0, f1, i0, i1 = (self.int(k, x, -1) for x in ("start", "end", "in", "out"))
            in0 = max(0, i0)
            if f0 < 0 and before is not None:
                f0 = self.int(before, "start")
            if f1 < 0 and after is not None:
                f1 = self.int(after, "end")
            per = float(self.rate(k, g.rate) / g.rate)  # the item may count its in and out at another rate than the sequence
            if f0 < 0 and f1 >= 0:
                f0 = f1 - round((i1 - in0) / per)
            if f1 < 0:
                f1 = f0 + round((i1 - in0) / per)
            # A transition hides where the cut is; move both sides back to it.
            c0, c1 = f0, f1
            if before is not None and self.int(k, "start", -1) < 0 and i > 1 and kids[i - 2].tag != "transitionitem":
                c0 = self.cut(before, g)
            if after is not None and self.int(k, "end", -1) < 0 and i + 2 < len(kids) and kids[i + 2].tag != "transitionitem":
                c1 = self.cut(after, g)
            if c1 <= c0:
                self.d.skipped.add("items without length", k.findtext("name") or k.get("id") or "?")
                continue
            try:
                c = self.item(s, k, g, sound, c0, c1, in0 + (c0 - f0) * per)
            except UserError as x:
                self.d.skipped.add(f"{k.findtext('name') or k.tag}: {x.message}")
                continue
            if c is None:
                continue
            c.enabled = on and (k.findtext("enabled") or "TRUE").strip().upper() != "FALSE"
            spots[i] = (c0, c1, c)
            links = [ln.findtext("linkclipref") or "" for ln in k.findall("link")]
            if not sound:
                partner.setdefault(k.get("id") or "", []).append(c)
            out.append(Item((index,) if not sound else (-1 - index,), c.start, c, sound, {"links": links, "pair": tuple(sorted(links)) or None}))
        for i, k in enumerate(kids):
            if k.tag != "transitionitem":
                continue
            a, b = self.int(k, "start"), self.int(k, "end")
            left, right = spots.get(i - 1), spots.get(i + 1)
            name = k.findtext("effect/name") or "Cross Dissolve"
            if not sound and "dissolve" not in name.lower():
                self.d.skipped.add(f"transition {name} (read as a cross dissolve)")
            if b <= a:
                continue
            tn = {"type": "crossfade", "duration": g.t(b - a)}
            if right and a <= right[0] <= b:
                right[2].transition_in = Transition(**tn, align=max(0.0, min(1.0, (right[0] - a) / (b - a))) if left and left[1] == right[0] else 0.5)
            elif left:
                left[2].transition_out = Transition(**tn)
        return out

    def cut(self, t: ET.Element, g: Grid) -> int:
        """Frame of the edit under a transition."""
        a, b = self.int(t, "start"), self.int(t, "end")
        ticks = (t.findtext("cutPointTicks") or "").strip()
        if ticks:
            f = a + round(Fraction(int(ticks), TICKS) * g.rate)
            if a <= f <= b:
                return f
        return {"start": a, "start-black": a, "end": b, "end-black": b}.get((t.findtext("alignment") or "center").strip(), a + (b - a) // 2)

    # ---- one item

    def item(self, s: Sequence, k: ET.Element, g: Grid, sound: bool, f0: int, f1: int, at: float) -> Clip | None:
        d: dict[str, Any] = {"start": g.t(f0), "duration": round(g.t(f1) - g.t(f0), 6), "name": k.findtext("name")}
        effects = [(f.find("effect"), (f.findtext("enabled") or "TRUE").strip().upper() != "FALSE") for f in k.findall("filter")]
        effects = [(e, on) for e, on in effects if e is not None]
        r = self.rate(k, g.rate)
        w, h = s.width, s.height
        if k.tag == "generatoritem":
            ef = k.find("effect")
            if ef is None:
                return None
            d |= self.generated(ef, s)
        else:
            f, seq = k.find("file"), k.find("sequence")
            if seq is not None:
                sub_seq = self.sequence(seq)
                d |= {"kind": "sequence", "sequence": sub_seq.id, "audio": {"mute": True}}
                w, h = sub_seq.width, sub_seq.height
            elif f is not None:
                full = self.full(f)
                src = (full.findtext("mediaSource") or "") if full is not None else ""
                if src and not full.findtext("pathurl"):  # type: ignore[union-attr]
                    return self.synthetic(k, d, src, effects)
                a = self.media(f)
                d |= {"kind": "audio" if sound else "image" if a.kind == "image" else "video", "asset": a.id}
                w, h = a.width or w, a.height or h
                if not sound and a.has_audio:
                    d["audio"] = {"mute": True}  # until a linked sound item turns up
            else:
                raise UserError("no media reference")
        note = k.findtext("comments/mastercomment1") or k.findtext("logginginfo/lognote")
        if note and note.strip():
            d["note"] = note.strip()
        if d["kind"] in ("video", "audio", "sequence"):
            src_t = at / float(r)
            ticks = (k.findtext("pproTicksIn") or "").strip()
            if ticks and abs(int(ticks) / TICKS - self.int(k, "in") / float(r)) < 1.01 / float(r):
                src_t += int(ticks) / TICKS - self.int(k, "in") / float(r)
            d["src_in"] = round(max(0.0, src_t), 6)
            remap = next((e for e, on in effects if on and (e.findtext("effectid") or "") == "timeremap"), None)
            if remap is not None:
                d |= self.speed(remap, at, d["duration"], r, s.fps)
                k_, rt = self.int(k, "in"), d.get("retime") or {}
                if ticks and rt.get("speed") and not rt.get("reverse"):  # the exact source start, free of frame rounding
                    exact = int(ticks) / TICKS + (at - k_) / float(r) * rt["speed"]
                    if abs(exact - d["src_in"]) < (1.01 + rt["speed"]) / float(r):
                        d["src_in"] = round(max(0.0, exact), 6)
        if not sound:
            d["fit"] = "none"
            if (mode := (k.findtext("compositemode") or "normal").strip()) != "normal":
                name = next((a for a, b in BLENDS.items() if b == mode), None)
                if name:
                    d["blend"] = name
                else:
                    self.d.skipped.add(f"composite mode {mode}", k.findtext("name") or "")
        for e, on in effects:
            eid = (e.findtext("effectid") or "").strip()
            if not on or eid == "timeremap":
                continue
            if eid == "basic" and not sound:
                self.motion(e, d, s, w, h, at, r)
            elif eid == "opacity" and not sound:
                v = self.value(e, "opacity", at, r, lambda x: round(float(x) / 100, 5))
                if v is not None:
                    d["opacity"] = v
            elif eid == "crop" and not sound:
                crop = {x: v for x in ("left", "right", "top", "bottom") if (v := self.value(e, x, at, r, lambda y: round(float(y) / 100, 5)))}
                if crop:
                    d["crop"] = crop
            elif eid == "audiolevels":
                v = self.value(e, "level", at, r, lambda x: round(max(dx.SILENCE, 20 * math.log10(max(1.6e-5, float(x)))), 3))
                if v:
                    d.setdefault("audio", {})["gain_db"] = v
            elif eid == "audiopan":
                pass  # the resting pan of a stereo pair
            else:
                self.d.skipped.add(f"effect {e.findtext('name') or eid}", k.findtext("name") or "")
        return Clip.model_validate(d)

    def synthetic(self, k: ET.Element, d: dict[str, Any], src: str, effects: list[tuple[Any, bool]]) -> Clip | None:
        """Premiere's own items: black video, bars, graphics."""
        name = k.findtext("name") or src
        if src == "GraphicAndType":
            words = next((e.findtext("name") for e, _ in effects if e.findtext("effectid") == "GraphicAndType"), None) or name
            self.d.skipped.add("styling of a Premiere graphic (its text is kept as a plain title)", name)
            return Clip.model_validate({**d, "kind": "text", "text": {"text": words.replace("\r", "\n")}})
        if name == "Black Video":
            return Clip.model_validate({**d, "kind": "solid", "color": "#000000"})
        self.d.skipped.add(f"Premiere item {name}")
        return None

    def generated(self, ef: ET.Element, s: Sequence) -> dict[str, Any]:
        eid = ef.findtext("effectid") or ""
        ps = {p.findtext("parameterid"): p for p in ef.findall("parameter")}

        def colour(p: ET.Element | None, default: str) -> str:
            v = p.find("value") if p is not None else None
            return to_hex(tuple(self.int(v, x) / 255 for x in ("red", "green", "blue")) + (1.0,)) if v is not None and len(v) else default  # type: ignore[arg-type]

        text = lambda pid, default="": (ps[pid].findtext("value") if pid in ps else None) or default
        if "str" in ps:
            style = round(float(text("fontstyle", "1")))
            d: dict[str, Any] = {"text": text("str").replace("\r", "\n"), "font": text("fontname", "Inter"), "size": float(text("fontsize", "60")), "weight": 700 if style in (2, 4) else 400, "italic": style in (3, 4), "max_width": None}
            d["align"] = {1: "left", 3: "right"}.get(round(float(text("fontalign", "2"))), "center")
            d["color"] = colour(ps.get("fontcolor"), "#FFFFFF")
            out: dict[str, Any] = {"kind": "text", "text": d}
            v = ps["origin"].find("value") if "origin" in ps else None
            if v is not None and len(v):
                ox, oy = float(v.findtext("horiz") or 0), float(v.findtext("vert") or 0)
                if ox or oy:
                    out["transform"] = {"x": round(s.width * (0.5 + ox), 2), "y": round(s.height * (0.5 + oy), 2)}
            return out
        if eid != "Color":
            self.d.skipped.add(f"generator {ef.findtext('name') or eid} (read as a solid colour)")
        return {"kind": "solid", "color": colour(ps.get("fillcolor"), "#000000")}

    def value(self, ef: ET.Element, pid: str, at: float, r: Fraction, conv: Any) -> Any:
        p = next((x for x in ef.findall("parameter") if x.findtext("parameterid") == pid), None)
        if p is None:
            return None

        def get(e: ET.Element) -> Any:
            v = e.find("value")
            if v is None:
                return None
            return conv((float(v.findtext("horiz") or 0), float(v.findtext("vert") or 0)) if len(v) else (v.text or "0").strip())

        ks = p.findall("keyframe")
        if len(ks) > 1:
            return {"kf": [{"t": round((self.int(k, "when") - at) / float(r), 6), "v": get(k)} for k in ks]}
        return get(ks[0] if ks else p)

    def motion(self, e: ET.Element, d: dict[str, Any], s: Sequence, w: float, h: float, at: float, r: Fraction) -> None:
        tf = d.setdefault("transform", {})
        text = d["kind"] in ("text", "solid")
        z = self.value(e, "scale", at, r, lambda x: round(float(x) / 100, 5))
        if z is not None:
            tf["scale"] = z
        if rot := self.value(e, "rotation", at, r, lambda x: round(float(x), 4)):
            tf["rotation"] = rot
        if text:
            w, h = s.width, s.height
        c = self.value(e, "center", at, r, lambda v: (round(s.width / 2 + v[0] * w, 3), round(s.height / 2 + v[1] * h, 3)))
        if d["kind"] == "sequence" and self.value(e, "center", at, r, lambda v: v) == (-0.5, -0.5):
            c = None  # Premiere's way of saying "centred" for nests
        for side in ("left", "top", "right", "bottom"):
            v = self.value(e, f"{side}crop", at, r, lambda x: round(float(x) / 100, 5))
            if v:
                d.setdefault("crop", {})[side] = v
        if c is not None:
            pick = lambda i: {"kf": [{"t": k["t"], "v": k["v"][i]} for k in c["kf"]]} if isinstance(c, dict) else c[i]
            if isinstance(c, dict) or (abs(c[0] - s.width / 2) > 0.01 or abs(c[1] - s.height / 2) > 0.01):
                tf["x"], tf["y"] = pick(0), pick(1)
        off = self.value(e, "centerOffset", at, r, lambda v: v)
        if isinstance(off, tuple) and any(abs(x) > 1e-6 for x in off):
            tf["anchor"] = [round(0.5 + off[0], 5), round(0.5 + off[1], 5)]

    def speed(self, ef: ET.Element, at: float, dur: float, r: Fraction, fps: float) -> dict[str, Any]:
        ps = {p.findtext("parameterid"): p for p in ef.findall("parameter")}
        text = lambda pid, default: ((ps[pid].findtext("value") if pid in ps else None) or default).strip()
        speed = float(text("speed", "100")) / 100
        back = text("reverse", "FALSE").upper() == "TRUE"
        graph = ps.get("graphdict")
        ks = graph.findall("keyframe") if graph is not None else []
        pts = [(self.int(k, "when"), float(k.findtext("value") or 0)) for k in ks]
        constant = text("variablespeed", "0") in ("0", "FALSE")
        if constant and speed > 0 and len(pts) >= 2 and pts[-1][0] > pts[0][0]:
            # Speed is exact in its own field; the graph says where the clip starts.
            sign = -1.0 if back else 1.0
            flag = next(((w, v) for (w, v), k in zip(pts, ks) if k.find("speedkfin") is not None), pts[0])
            a = flag[1] + sign * (at - flag[0]) * speed
            line = [(0.0, a / float(r)), (dur, a / float(r) + sign * speed * dur)]
            out = dx.retime_from(line, dur, fps)
        elif len(pts) >= 2:
            out = dx.retime_from([((w - at) / float(r), v / float(r)) for w, v in pts], dur, fps)
        elif speed <= 0:
            out = {"src_in": round(at / float(r), 6), "retime": {"freeze": round(at / float(r), 6)}}
        else:
            out = {"src_in": round(at * speed / float(r), 6), "retime": {"speed": round(speed, 6), "reverse": back}}
        if out.get("retime") and text("frameblending", "FALSE").upper() == "TRUE":
            out["retime"]["sampling"] = "blend"
        return out


def read(d: Draft, path: Path, options: dict[str, Any]) -> Sequence:
    root = dx.parse_xml(path)
    if root.tag != "xmeml":
        raise UserError(f"{path.name} is not a Final Cut Pro 7 / Premiere XML (its root is <{root.tag}>)", "Rename it to .fcpxml" if root.tag == "fcpxml" else None)
    r = Reader(d, root)
    inside = {id(x) for e in root.iter("clipitem") for x in e.iter("sequence")}
    tops = [e for e in root.iter("sequence") if id(e) not in inside and e.find("media") is not None]
    if not tops:
        raise UserError(f"{path.name} has no sequence to import")
    seqs = [r.sequence(e) for e in tops]
    return seqs[0]
