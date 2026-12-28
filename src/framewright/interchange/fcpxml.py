"""FCPXML 1.11 for Final Cut Pro and DaVinci Resolve, checked against Apple's DTD and documents exported by both."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.links import reader
from ..core.model import Clip, Marker, Project, Sequence, Shadow, Stroke, TextSpec, Track, Transition
from ..core.retime import is_plain, source_time
from . import dispatch as dx
from .dispatch import Can, Curve, Cut, Draft, Grid, Item, Lost, Mix

BLENDS = {
    "subtract": 2, "darken": 3, "multiply": 4, "color_burn": 5, "linear_burn": 6, "add": 8, "lighten": 9, "screen": 10, "color_dodge": 11, "linear_dodge": 12,
    "overlay": 14, "soft_light": 15, "hard_light": 16, "vivid_light": 17, "linear_light": 18, "pin_light": 19, "hard_mix": 20, "difference": 22, "exclusion": 23,
    "stencil_in": 25, "stencil_out": 27, "behind": 29,
}  # fmt: skip
BLEND_NAMES = {"stencil_in": "Stencil Alpha", "stencil_out": "Silhouette Alpha"}
CAN = Can(
    "FCPXML", frozenset({"video", "image", "audio", "text", "captions", "solid", "sequence", "null"}),
    frozenset({"crop", "scale_xy", "sampling", "pan", "keep_pitch"}), frozenset({"normal", *BLENDS}),
)  # fmt: skip

TITLE = ("Basic Title", ".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti")
DISSOLVE = ("Cross Dissolve", "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265")
CROSSFADE = ("Audio Crossfade", "FFAudioTransition")
TEXT_KEY = "9999/999166631/999166633"
ROLES = {"sfx": "effects", "fx": "effects", "effects": "effects", "dialogue": "dialogue", "voice": "dialogue", "music": "music"}
RATES = {"23.98": Fraction(24000, 1001), "24": Fraction(24), "25": Fraction(25), "29.97": Fraction(30000, 1001), "30": Fraction(30), "47.95": Fraction(48000, 1001), "48": Fraction(48), "50": Fraction(50), "59.94": Fraction(60000, 1001), "60": Fraction(60)}
SAMPLING = {"nearest": "floor", "blend": "frame-blending", "flow": "optical-flow"}
FADES = {"linear": "linear", "s": "easeInOut", "exp": "easeIn", "log": "easeOut", "equal_power": "easeOut"}
FACES = {100: "Thin", 200: "ExtraLight", 300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}
UNITS = 720000  # Final Cut's own clock for times that are not on a frame
# Files Final Cut Pro cannot open
FOREIGN = {".webm", ".mkv", ".ogg", ".opus", ".flv", ".wmv", ".avif", ".jxl", ".svg", ".gif"}


def tstr(x: Fraction) -> str:
    return f"{x.numerator}s" if x.denominator == 1 else f"{x.numerator}/{x.denominator}s"


def tnum(s: str | None, default: Fraction = Fraction(0)) -> Fraction:
    if not s:
        return default
    try:
        return Fraction(s.strip().rstrip("s"))
    except (ValueError, ZeroDivisionError):
        raise UserError(f"Not an FCPXML time: {s!r}") from None


def fine(x: float | Fraction) -> Fraction:
    return Fraction(round(Fraction(x) * UNITS), UNITS)


def num(x: float) -> str:
    return f"{x:.6g}" if abs(x) > 1e-9 else "0"


def rate_name(r: Fraction) -> str | None:
    return next((k for k, v in RATES.items() if v == r), None)


# --------------------------------------------------------------------------- writing


@dataclass
class Host:
    """An element of the main storyline that other clips and markers hang on."""

    el: ET.Element
    f0: int
    f1: int
    start: Fraction
    anchors: list[ET.Element] = field(default_factory=list)
    markers: list[ET.Element] = field(default_factory=list)


class Writer:
    def __init__(self, doc: Project, lost: Lost, warnings: list[str], folder: Path):
        self.doc, self.lost, self.warnings, self.folder = doc, lost, warnings, folder
        self.res = ET.Element("resources")
        self.ids: dict[Any, str] = {}
        self.styles = 0
        self.busy: list[str] = []
        self.spec: dict[str, TextSpec] = {}

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def _id(self, key: Any) -> tuple[str, bool]:
        if key in self.ids:
            return self.ids[key], False
        self.ids[key] = f"r{len(self.ids) + 1}"
        return self.ids[key], True

    # ---- resources

    def format(self, w: int, h: int, rate: Fraction | None) -> str:
        rid, new = self._id(("format", w, h, rate))
        if new:
            el = ET.SubElement(self.res, "format", id=rid)
            if rate is None:
                el.set("name", "FFVideoFormatRateUndefined")
            else:
                size = {(1920, 1080): "1080", (1280, 720): "720", (3840, 2160): "3840x2160", (4096, 2160): "4096x2160"}.get((w, h))
                r = rate_name(rate)
                if size and r and r not in ("47.95", "48"):
                    el.set("name", f"FFVideoFormat{size}p{r.replace('.', '')}")
                el.set("frameDuration", f"1001/{rate.numerator}s" if rate.denominator == 1001 else f"{100 * rate.denominator}/{100 * rate.numerator}s")
            if w and h:
                el.set("width", str(w))
                el.set("height", str(h))
                if rate is not None:
                    el.set("colorSpace", "1-1-1 (Rec. 709)")
        return rid

    def effect(self, name: str, uid: str) -> str:
        rid, new = self._id(("effect", uid))
        if new:
            ET.SubElement(self.res, "effect", id=rid, name=name, uid=uid)
        return rid

    def asset(self, aid: str) -> str:
        rid, new = self._id(("asset", aid))
        if not new:
            return rid
        a = self.doc.asset(aid)
        m = dx.media_of(a)
        p = Path(a.path)
        still = a.kind == "image"
        if p.suffix.lower() in FOREIGN:
            self.warn(f"{a.name}: Final Cut Pro cannot open {p.suffix} files; convert it (quick convert) and relink")
        if not p.exists():
            self.warn(f"{a.name}: file not found at {a.path}; it will show as missing media")
        fmt = self.format(a.width, a.height, None if still else m.rate) if a.kind != "audio" else None
        el = ET.SubElement(self.res, "asset", id=rid, name=dx.clean(Path(a.name).stem), start=tstr(m.start), duration="0s" if still else tstr(m.duration))
        if fmt:
            el.set("hasVideo", "1")
            el.set("format", fmt)
            el.set("videoSources", "1")
        if a.has_audio:
            for k, v in (("hasAudio", 1), ("audioSources", 1), ("audioChannels", m.channels), ("audioRate", m.sample_rate)):
                el.set(k, str(v))
        ET.SubElement(el, "media-rep", kind="original-media", src=p.as_uri() if p.is_absolute() else a.path)
        return rid

    def compound(self, sid: str) -> str:
        rid, new = self._id(("media", sid))
        if new:
            if sid in self.busy:
                raise UserError("Sequences are nested in a loop")
            s = self.doc.seq(sid)
            seq = self.sequence(s)
            el = ET.SubElement(self.res, "media", id=rid, name=dx.clean(s.name))
            el.append(seq)
        return rid

    # ---- one clip

    def element(self, seq: Sequence, tr: Track, q: Cut, g: Grid) -> Host:
        """The clip as a story element, without its place in the parent."""
        c = q.clip
        name = dx.clip_name(self.doc, c)
        loud, seen = dx.sounding(self.doc, seq, tr, c), dx.showing(seq, tr)
        for what in dx.leftovers(CAN, tr, c).values():
            self.lost.add(what, c.id)
        hour = g.s(g.f(3600.0))
        pre: list[ET.Element] = []
        if c.note:
            n = ET.Element("note")
            n.text = dx.clean(c.note)
            pre.append(n)
        on = c.enabled
        if c.kind == "text":
            el, start = self.title(seq, tr, q, g, pre), hour
            el.set("name", name)
            self._common(el, q, g, start, on and seen)
            return Host(el, q.f0, q.f1, start)
        if c.kind == "solid" or c.kind == "image" or (c.asset and self.doc.asset(c.asset).kind == "image"):
            aid = self.solid(seq, c) if c.kind == "solid" else (c.asset or "")
            a = self.doc.asset(aid)
            el = ET.Element("video", ref=self.asset(aid), name=name)
            pre += self.picture(seq, tr, c, a.width or seq.width, a.height or seq.height, hour)
            el.extend(pre)
            self._common(el, q, g, hour, on and seen)
            return Host(el, q.f0, q.f1, hour)
        if c.kind == "sequence":
            sub = self.doc.seq(c.sequence)
            sg = Grid(sub.fps)
            el = ET.Element("ref-clip", ref=self.compound(sub.id), name=name)
            size, tc, total, rate = (sub.width, sub.height), Fraction(0), sg.s(sg.f(sub.end())), sg.rate
            has_sound = True
        else:
            a = self.doc.asset(c.asset or "")
            m = dx.media_of(a)
            el = ET.Element("asset-clip", ref=self.asset(a.id), name=name)
            size, tc, total, rate = (a.width, a.height), m.start, m.duration, m.rate
            has_sound = a.has_audio
            if a.kind != "audio":
                el.set("format", self.format(a.width, a.height, m.rate))
                el.set("tcFormat", "NDF")
            if has_sound:
                role = re.sub(r"[.?]", " ", tr.bus or "dialogue").strip()  # a dot starts a subrole
                el.set("audioRole", ROLES.get(role.lower(), role))
        start = self.timing(pre, c, g, tc, total, rate)
        picture = tr.type == "video"
        if picture and size[0]:
            pre += self.picture(seq, tr, c, size[0], size[1], start)
        if has_sound:
            pre += self.sound(seq, tr, c, start)
        if picture and has_sound and not loud:
            el.set("srcEnable", "video")
        elif (not picture and size[0]) or (picture and not seen and loud):
            el.set("srcEnable", "audio")
        el.extend(pre)
        self._common(el, q, g, start, on and (seen or loud if picture else loud))
        if loud and picture and (c.audio.lead or c.audio.tail):
            lead, tail = g.s(g.f(c.audio.lead)), g.s(g.f(c.audio.tail))
            el.set("audioStart", tstr(start - lead))
            el.set("audioDuration", tstr(g.s(q.n) + lead + tail))
        return Host(el, q.f0, q.f1, start)

    @staticmethod
    def _common(el: ET.Element, q: Cut, g: Grid, start: Fraction, on: bool) -> None:
        if start:
            el.set("start", tstr(start))
        el.set("duration", tstr(g.s(q.n)))
        if not on:
            el.set("enabled", "0")

    def timing(self, pre: list[ET.Element], c: Clip, g: Grid, tc: Fraction, total: Fraction, rate: Fraction | None) -> Fraction:
        """Speed as a time map; returns the clip's local start time."""
        if rate and rate != g.rate:
            cr = ET.Element("conform-rate", scaleEnabled="0")
            if r := rate_name(rate):
                cr.set("srcFrameRate", r)
            pre.append(cr)
        r = c.retime
        if is_plain(r):
            grid = rate or g.rate
            return tc + Fraction(dx.first_frame(c.src_in, float(grid))) / grid
        pts = [(Fraction(a), Fraction(b)) for a, b in dx.time_map(c, g.fps)]
        end = max(total, max(v for _, v in pts))
        if r.freeze is not None:
            grid = rate or g.rate
            v = tc + Fraction(dx.first_frame(r.freeze, float(grid))) / grid
            start = Fraction(0)
            maps = [(Fraction(0), v), (fine(c.duration), v)]
        elif len(pts) == 2:  # constant speed: map the whole media, as Final Cut does, so the clip keeps its handles
            v = abs(pts[1][1] - pts[0][1]) / pts[1][0]
            t0, t1 = tc / v, (tc + end) / v
            back = pts[1][1] < pts[0][1]
            start = fine(t0 + (end - pts[0][1] if back else pts[0][1]) / v)
            maps = [(fine(t0), tc + (end if back else 0)), (fine(t1), tc + (0 if back else end))]
        else:
            v0 = max(Fraction(1, 100), fine(abs(source_time(c, 1 / 240, None, 0.0) - source_time(c, 0.0, None, 0.0)) * 240))
            start = fine((tc + pts[0][1]) / v0) if pts[1][1] >= pts[0][1] else Fraction(0)
            maps = [(start + fine(t), tc + fine(max(Fraction(0), v))) for t, v in pts]
            if start and pts[0][1] > 0:
                maps.insert(0, (fine(tc / v0), tc))
            v1 = (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
            if v1 > Fraction(1, 100) and end > pts[-1][1]:
                maps.append((maps[-1][0] + fine((end - pts[-1][1]) / v1), tc + end))
        tm = ET.Element("timeMap")
        if r.sampling != "nearest":
            tm.set("frameSampling", SAMPLING[r.sampling])
        if not c.audio.keep_pitch:
            tm.set("preservesPitch", "0")
        for t, v in maps:
            ET.SubElement(tm, "timept", time=tstr(t), value=tstr(v), interp="linear")
        pre.append(tm)
        return start

    # ---- picture and sound settings

    @staticmethod
    def _param(name: str, pts: Curve, fmt: Any, start: Fraction) -> ET.Element:
        p = ET.Element("param", name=name)
        k = ET.SubElement(p, "keyframeAnimation")
        for t, v in pts:
            ET.SubElement(k, "keyframe", time=tstr(start + fine(t)), value=fmt(v), curve="linear")
        return p

    def picture(self, seq: Sequence, tr: Track, c: Clip, w: float, h: float, start: Fraction, origin: tuple[float, float] | None = None) -> list[ET.Element]:
        """Crop, conform, transform and opacity. ``origin`` marks a title: the point it is anchored at."""
        text = origin is not None
        m = dx.motion(seq, tr, c, w, h, origin or (0.5, 0.5))
        out: list[ET.Element] = []
        H = seq.height
        if any(any(v) for _, v in m.crop):
            el = ET.Element("adjust-crop", mode="trim")
            rect = ET.SubElement(el, "trim-rect")
            for i, (side, ref) in enumerate((("left", w), ("top", h), ("right", w), ("bottom", h))):  # percent of the clip's own height
                if len(m.crop) == 1:
                    if m.crop[0][1][i]:
                        rect.set(side, num(m.crop[0][1][i] * ref / h * 100))
                elif any(v[i] for _, v in m.crop):
                    rect.append(self._param(side, m.crop, lambda v, i=i, ref=ref: num(v[i] * ref / h * 100), start))
            out.append(el)
        fit = "fit"
        if not text:
            fit = {"cover": "fill", "none": "none"}.get(c.fit, "fit") if c.size is None else "none"
            if fit != "fit":
                out.append(ET.Element("adjust-conform", type=fit))
        base = 1.0 if fit == "none" or text else (min if fit == "fit" else max)(seq.width / w, H / h)
        pos = lambda v: f"{num((v[0] - seq.width / 2) / H * 100)} {num((H / 2 - v[1]) / H * 100)}"
        scl = lambda v: f"{num(v[0] / base)} {num(v[1] / base)}"
        rot = lambda v: num(-v[0])
        t = ET.Element("adjust-transform")
        for name, pts, fmt, neutral in (("position", m.pos, pos, "0 0"), ("rotation", m.rot, rot, "0"), ("scale", m.scale, scl, "1 1")):
            if len(pts) > 1:
                t.append(self._param(name, pts, fmt, start))
            elif fmt(pts[0][1]) != neutral:
                t.set(name, fmt(pts[0][1]))
        if len(t) or t.attrib:
            out.append(t)
        blend = c.blend if c.blend != "normal" else tr.blend
        b = ET.Element("adjust-blend")
        if blend in BLENDS:
            b.set("mode", f"{BLENDS[blend]} ({BLEND_NAMES.get(blend, blend.replace('_', ' ').title())})")
        if len(m.opacity) > 1:
            b.append(self._param("amount", m.opacity, lambda v: num(v[0]), start))
        elif m.opacity[0][1][0] < 0.999:
            b.set("amount", num(m.opacity[0][1][0]))
        if len(b) or b.attrib:
            out.append(b)
        return out

    def sound(self, seq: Sequence, tr: Track, c: Clip, start: Fraction) -> list[ET.Element]:
        out = []
        pts = dx.level(seq, tr, c)
        if any(v[0] > 12.01 for _, v in pts):
            self.lost.add("gain above +12 dB (Final Cut Pro's limit)", c.id)
        db = lambda v: f"{num(round(min(12.0, max(dx.SILENCE, v[0])), 3))}dB"
        a = c.audio
        el = ET.Element("adjust-volume")
        if len(pts) == 1 and pts[0][1][0]:
            el.set("amount", db(pts[0][1]))
        if a.fade_in or a.fade_out or len(pts) > 1:
            p = ET.SubElement(el, "param", name="amount")
            if a.fade_in:
                ET.SubElement(p, "fadeIn", type=FADES[a.fade_curve], duration=tstr(fine(a.fade_in)))
            if a.fade_out:
                ET.SubElement(p, "fadeOut", type=FADES[a.fade_curve], duration=tstr(fine(a.fade_out)))
            if len(pts) > 1:
                k = ET.SubElement(p, "keyframeAnimation")
                for t, v in pts:
                    ET.SubElement(k, "keyframe", time=tstr(start + fine(t)), value=db(v))
        if len(el) or el.attrib:
            out.append(el)
        if pan := dx.pan_of(tr, c):
            out.append(ET.Element("adjust-panner", mode="1 (Stereo Left/Right)", amount=num(round(pan * 100, 2))))
        if anim.is_animated(a.pan) or anim.is_animated(tr.pan):
            self.lost.add("moving pan (its starting value is kept)", c.id)
        return out

    # ---- generated clips

    def solid(self, seq: Sequence, c: Clip) -> str:
        """Solid colours travel as a small picture: every editor shows those the same way."""
        from PIL import Image

        rgba = parse_color(anim.evaluate(c.color, EvalCtx(dur=c.duration)))
        if anim.is_animated(c.color):
            self.lost.add("animated solid colour (its first colour is kept)", c.id)
        # DaVinci Resolve takes digits in a still's name for an image sequence, so the name spells them as letters
        name = f"solid {to_hex(rgba)[1:].lower()} {seq.width}x{seq.height}".translate(str.maketrans("0123456789 ", "ghijklmnop-")) + ".png"
        f = self.folder / name
        aid = f"solid:{name}"
        if aid not in self.doc.assets:
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA" if rgba[3] < 1 else "RGB", (seq.width, seq.height), tuple(round(x * 255) for x in rgba[: 4 if rgba[3] < 1 else 3])).save(f)
            from ..media.probe import probe

            a = probe(f)
            a.id = aid
            self.doc.assets[aid] = a
        return aid

    def title(self, seq: Sequence, tr: Track, q: Cut, g: Grid, pre: list[ET.Element]) -> ET.Element:
        c = q.clip
        t = c.text
        assert t
        ctx = EvalCtx(t=c.duration / 2, dur=c.duration, T=c.start + c.duration / 2, fps=seq.fps, w=seq.width, h=seq.height, clip=reader(seq))
        lay, text = dx.set_text(t, ctx)
        edge = {"left": 0.0, "right": 1.0}.get(t.align, 0.5)  # a title sits at its aligned edge
        pic = self.picture(seq, tr, c, max(1.0, lay.w), max(1.0, lay.h), g.s(g.f(3600.0)), (edge, 0.5))
        return self.basic_title(seq, t, text, lay.size, ctx, [*pre, *pic])

    def basic_title(self, seq: Sequence, t: TextSpec, text: str, size: float, ctx: EvalCtx, picture: list[ET.Element]) -> ET.Element:
        """Titles are laid out in a 1080-line frame, whatever the project's size."""
        k = 1080 / min(seq.width, seq.height)
        el = ET.Element("title", ref=self.effect(*TITLE))
        horiz = {"left": "0 (Left)", "right": "2 (Right)"}.get(t.align, "1 (Center)")
        for name, key, value in (("Flatten", f"{TEXT_KEY}/2/351", "1"), ("Alignment", f"{TEXT_KEY}/2/354/999169573/401", horiz), ("Alignment", f"{TEXT_KEY}/2/373", "0 (Left) 1 (Middle)")):
            ET.SubElement(el, "param", name=name, key=key, value=value)
        body = ET.SubElement(el, "text")
        defs: list[ET.Element] = []
        for a, b, over in _runs(t, text):
            self.styles += 1
            sid = f"ts{self.styles}"
            ET.SubElement(body, "text-style", ref=sid).text = dx.clean(text[a:b])
            d = ET.Element("text-style-def", id=sid)
            ET.SubElement(d, "text-style", self.style(t, over, size, k, ctx))
            defs.append(d)
        el.extend(defs)
        el.extend(picture)
        return el

    def style(self, t: TextSpec, over: dict[str, Any], size: float, k: float, ctx: EvalCtx) -> dict[str, str]:
        rgba = lambda v: " ".join(num(round(x, 4)) for x in anim.color(v, ctx))
        weight, italic = over.get("weight") or t.weight, over.get("italic") if over.get("italic") is not None else t.italic
        face = FACES[min(FACES, key=lambda w: abs(w - weight))]
        face = ("" if italic and face == "Regular" else face) + (" Italic" if italic else "")
        out = {"font": over.get("font") or t.font, "fontSize": num(round(size * k * (over.get("size") or 1.0), 2)), "fontFace": face.strip(), "fontColor": rgba(over.get("color") or t.color)}
        if weight >= 600:
            out["bold"] = "1"
        if italic:
            out["italic"] = "1"
        if t.strokes and (w := anim.num(t.strokes[0].width, ctx)):
            out |= {"strokeColor": rgba(t.strokes[0].color), "strokeWidth": num(round(-w * k if t.strokes[0].position == "outside" else w * k, 2))}
        if t.shadows:
            s = t.shadows[0]
            dx_, dy = anim.num(s.dx, ctx) * k, anim.num(s.dy, ctx) * k
            out |= {"shadowColor": rgba(s.color), "shadowOffset": f"{num(round(math.hypot(dx_, dy), 2))} {num(round(math.degrees(math.atan2(-dy, dx_)) % 360, 1))}", "shadowBlurRadius": num(round(anim.num(s.blur, ctx) * k, 2))}
        if sp := anim.num(t.letter_spacing, ctx):
            out["kerning"] = num(round(sp * size * k, 2))
        out["alignment"] = {"justify": "justified"}.get(t.align, t.align)
        return out

    def captions(self, seq: Sequence, tr: Track, q: Cut, g: Grid) -> list[Host]:
        """One title per caption, in the caption style's font, size, colour and place."""
        from ..library.captions import _case, cues_for_export, resolve_style, style_y

        c = q.clip
        assert c.captions
        for what in dx.leftovers(CAN, tr, c).values():
            self.lost.add(what, c.id)
        s = resolve_style(c.captions, self.doc)
        W, H = seq.width, seq.height
        ref = min(W, H) / 1080 * (s["size_wide"] if W > H else 1.0)
        ctx = EvalCtx(dur=c.duration, fps=seq.fps, w=W, h=H)
        look = TextSpec(
            font=s["font"], weight=s["weight"], italic=s["italic"], size=s["size"] * ref, color=s["color"], align=s["align"], letter_spacing=s["letter_spacing"], max_width=W * s["width"],
            strokes=[Stroke(**{**x, "width": x["width"] * ref}) for x in s["strokes"][:1]], shadows=[Shadow(**{**x, "blur": x["blur"] * ref, "dx": x["dx"] * ref, "dy": x["dy"] * ref}) for x in s["shadows"][:1]],
            fit=True, max_height=s["size"] * ref * s["line_height"] * (s["max_lines"] + 0.2),
        )  # fmt: skip
        y = style_y(c, seq) if c.transform.y == "50%" else anim.num(c.transform.y, ctx, H) / H
        out = []
        last = q.f0
        for a, b, text, _ in cues_for_export(self.doc, seq, c):
            f0, f1 = max(last, g.f(a)), min(q.f1, g.f(b))
            if f1 <= f0 or not text.strip():
                continue
            last = f1
            lay, text = dx.set_text(look, ctx, _case(text, s["case"]))
            x = {"left": -lay.w / 2, "right": lay.w / 2}.get(look.align, 0.0) / H * 100
            pic = [ET.Element("adjust-transform", position=f"{num(x)} {num((0.5 - y) * 100)}")]
            el = self.basic_title(seq, look, text, lay.size, ctx, pic)
            el.set("name", dx.clean(" ".join(text.split())[:60]))
            start = g.s(g.f(3600.0))
            self._common(el, Cut(c, tr, f0, f1), g, start, c.enabled and dx.showing(seq, tr))
            out.append(Host(el, f0, f1, start))
        return out

    # ---- timeline

    def transition(self, m: Mix, offset: Fraction, g: Grid, loud: bool) -> ET.Element:
        ids = [q.clip.id for q in (m.a, m.b) if q]
        if m.spec.type not in dx.DISSOLVES:
            self.lost.add(f"transition {m.spec.type} (written as a cross dissolve)", ids[-1])
        el = ET.Element("transition", name=DISSOLVE[0], offset=tstr(offset), duration=tstr(g.s(m.f1 - m.f0)))
        f = ET.SubElement(el, "filter-video", ref=self.effect(*DISSOLVE), name=DISSOLVE[0])
        for name, key, value in (("Look", "1", "11 (Video)"), ("Amount", "2", "50"), ("Ease", "50", "2 (In & Out)"), ("Ease Amount", "51", "0")):
            ET.SubElement(f, "param", name=name, key=key, value=value)
        if m.spec.audio and loud:
            ET.SubElement(el, "filter-audio", ref=self.effect(*CROSSFADE), name=CROSSFADE[0])
        return el

    def track(self, seq: Sequence, tr: Track, g: Grid) -> list[tuple[Host, Cut | None]]:
        kinds = CAN.kinds - {"null"}
        for c in tr.clips:
            if c.kind not in CAN.kinds:
                self.lost.add(f"{c.kind} clips (left out)", c.id)
        out: list[tuple[Host, Cut | None]] = []
        for q in dx.lay_out(seq, tr, kinds):
            if q.clip.kind == "captions":
                out += [(h, None) for h in self.captions(seq, tr, q, g)]
            else:
                out.append((self.element(seq, tr, q, g), q))
                if not dx.spare(self.doc, q, g):
                    self.warn(f"Clip {q.clip.id} has less spare media than its transition needs; the editor may shorten the transition")
        return out

    def spine(self, seq: Sequence, rows: list[tuple[Host, Cut | None]], g: Grid, origin: int, end: int | None, out: ET.Element) -> list[Host]:
        """Elements in order with gaps and transitions between them. ``origin`` is the frame where the spine starts."""
        hosts: list[Host] = []
        at = origin
        hour = g.s(g.f(3600.0))

        def gap(to: int) -> None:
            nonlocal at
            el = ET.SubElement(out, "gap", name="Gap", offset=tstr(g.s(at - origin)), start=tstr(hour), duration=tstr(g.s(to - at)))
            hosts.append(Host(el, at, to, hour))
            at = to

        for h, q in rows:
            if h.f0 > at:
                gap(h.f0)
            if q and q.head:
                loud = any(dx.sounding(self.doc, seq, x.track, x.clip) for x in (q.head.a, q.head.b) if x)
                out.append(self.transition(q.head, g.s(q.head.f0 - origin), g, loud))
            h.el.set("offset", tstr(g.s(h.f0 - origin)))
            out.append(h.el)
            hosts.append(h)
            at = h.f1
            if q and q.tail and q.tail.b is None:
                if any(x.f0 == h.f1 for x, _ in rows):
                    self.lost.add("fade-out right before a hard cut (reads as a dissolve into the next clip)", q.clip.id)
                out.append(self.transition(q.tail, g.s(q.tail.f0 - origin), g, dx.sounding(self.doc, seq, q.track, q.clip)))
        if end is not None and at < end:
            gap(end)
        return hosts

    def sequence(self, seq: Sequence) -> ET.Element:
        self.busy.append(seq.id)
        seq = dx.unloop(self.doc, seq)
        g = Grid(seq.fps)
        if rate_name(g.rate) is None:
            self.warn(f"Final Cut Pro has no {seq.fps:g} fps projects; use 23.976, 24, 25, 29.97, 30, 50, 59.94 or 60")
        dx.report_sequence(self.lost, seq)
        end = max(g.f(seq.end()), *(g.f(c.end) for t in seq.tracks for c in t.clips), 1)
        el = ET.Element("sequence", format=self.format(seq.width, seq.height, g.rate), duration=tstr(g.s(end)), tcStart="0s", tcFormat="NDF", audioLayout="stereo", audioRate="48k")
        main = ET.SubElement(el, "spine")
        video = [(t, r) for t in seq.tracks if t.type == "video" for r in [self.track(seq, t, g)] if r]
        audio = [(t, r) for t in seq.tracks if t.type == "audio" for r in [self.track(seq, t, g)] if r]
        hosts = self.spine(seq, video[0][1] if video else [], g, 0, end, main)
        layers = [*((i + 1, r) for i, (_, r) in enumerate(video[1:])), *((-i - 1, r) for i, (_, r) in enumerate(audio))]
        for lane, rows in layers:
            i = 0
            while i < len(rows):
                run = [rows[i]]  # clips joined by transitions share one secondary storyline
                while i + 1 < len(rows) and (q := rows[i][1]) and q.tail and q.tail.b is rows[i + 1][1]:
                    i += 1
                    run.append(rows[i])
                i += 1
                f0 = run[0][0].f0
                host = next((h for h in hosts if h.f0 <= f0 < h.f1), hosts[-1])
                at = tstr(host.start + g.s(f0 - host.f0))
                if len(run) > 1 or (run[0][1] and (run[0][1].head or run[0][1].tail)):
                    box = ET.Element("spine", lane=str(lane), offset=at)
                    self.spine(seq, run, g, f0, None, box)
                    host.anchors.append(box)
                else:
                    e = run[0][0].el
                    e.set("lane", str(lane))
                    e.set("offset", at)
                    host.anchors.append(e)
        for m in sorted(seq.markers, key=lambda m: m.t):
            f = min(max(0, g.f(m.t)), end - 1)
            host = next((h for h in hosts if h.f0 <= f < h.f1), hosts[-1])
            host.markers.append(self.marker(m, host.start + g.s(f - host.f0), g))
        for h in hosts:
            h.el.extend(h.anchors)
            h.el.extend(h.markers)
        self.busy.pop()
        return el

    def marker(self, m: Marker, start: Fraction, g: Grid) -> ET.Element:
        el = ET.Element("chapter-marker" if m.kind == "chapter" else "marker", start=tstr(start), duration=tstr(g.s(max(1, g.f(m.duration)))), value=dx.clean(m.name) or m.kind.title())
        if m.kind == "todo":
            el.set("completed", "0")
        elif m.kind == "chapter":
            el.set("posterOffset", "0s")
        if m.note:
            el.set("note", dx.clean(m.note))
        return el


def _runs(t: TextSpec, text: str) -> list[tuple[int, int, dict[str, Any]]]:
    """Text split where a span changes its colour, font, weight, slant or size."""
    marks: list[dict[str, Any]] = [{} for _ in text]
    flat = text.replace("\n", " ")
    for sp in t.spans:
        d = {k: v for k in ("color", "font", "weight", "italic", "size") if (v := getattr(sp, k)) is not None}
        spots = []
        if sp.match:
            i = flat.lower().find(sp.match.lower())
            while i >= 0:
                spots.append((i, i + len(sp.match)))
                i = flat.lower().find(sp.match.lower(), i + len(sp.match))
        elif sp.start is not None or sp.end is not None:
            spots = [(sp.start or 0, sp.end if sp.end is not None else len(text))]
        for a, b in spots:
            for i in range(a, min(b, len(text))):
                marks[i] = {**marks[i], **d}
    out: list[tuple[int, int, dict[str, Any]]] = []
    for i, m in enumerate(marks):
        if out and out[-1][2] == m:
            out[-1] = (out[-1][0], i + 1, m)
        else:
            out.append((i, i + 1, m))
    return out or [(0, 0, {})]


def write(doc: Project, seq: Sequence, path: Path, lost: Lost, warnings: list[str], options: dict[str, Any]) -> dict[str, Any]:
    w = Writer(doc, lost, warnings, path.parent / f"{path.stem} media")
    body = w.sequence(seq)
    root = ET.Element("fcpxml", version="1.11")
    root.append(w.res)
    ev = ET.SubElement(ET.SubElement(root, "library"), "event", name=dx.clean(doc.name))
    ET.SubElement(ev, "project", name=dx.clean(doc.name if seq.id == "main" else f"{doc.name} - {seq.name}")).append(body)
    ET.indent(root, "  ")
    for t in root.iter("text"):  # indentation inside text would become part of the title
        t.text = None
        for s in t:
            s.tail = None
    if path.suffix.lower() == ".fcpxmld":
        path.mkdir(parents=True, exist_ok=True)
        path = path / "Info.fcpxml"
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    return {"format": "FCPXML 1.11"}


# --------------------------------------------------------------------------- reading

ITEMS = {"asset-clip", "clip", "video", "audio", "title", "ref-clip", "sync-clip", "mc-clip", "gap", "audition", "spine", "caption", "live-drawing"}


@dataclass
class Scope:
    """Where a container's local time sits on the sequence being read."""

    zero: Fraction  # sequence time of the container's local time 0
    lo: Fraction
    hi: Fraction


class Reader:
    def __init__(self, d: Draft, root: ET.Element):
        self.d = d
        self.res = {e.get("id", ""): e for e in root.iter() if e.tag in ("asset", "format", "effect", "media")}
        self.nested: dict[str, Sequence] = {}

    # ---- resources

    def fmt(self, rid: str | None) -> tuple[int, int, Fraction | None]:
        e = self.res.get(rid or "")
        if e is None:
            return 0, 0, None
        name = e.get("name", "")
        w, h, rate = int(e.get("width") or 0), int(e.get("height") or 0), None
        if e.get("frameDuration"):
            fd = tnum(e.get("frameDuration"))
            rate = dx.rate_of(float(1 / fd)) if fd else None
        m = re.fullmatch(r"FFVideoFormat(?:DV)?(?:(\d+)x)?(\d+)[pi](\d+)(?:_16x9)?", name)
        if m:
            h = h or int(m[2])
            w = w or int(m[1] or round(h * 16 / 9))
            r = m[3]
            rate = rate or RATES.get(r if len(r) == 2 else f"{r[:2]}.{r[2:]}")
        return w, h, rate

    def asset(self, rid: str) -> tuple[Any, Fraction]:
        e = self.res.get(rid)
        if e is None or e.tag != "asset":
            raise UserError(f"The document refers to asset {rid!r} but does not define it")
        rep = next((r for r in e.findall("media-rep") if r.get("kind", "original-media") == "original-media"), None)
        src = (rep.get("src") if rep is not None else None) or e.get("src") or ""
        w, h, rate = self.fmt(e.get("format"))
        dur = tnum(e.get("duration"))
        video = e.get("hasVideo") == "1"
        still = video and dur == 0
        a = self.d.media(src, e.get("name", ""), float(dur), width=w if video else 0, height=h if video else 0, fps=dx.fps_of(rate) if rate and video and not still else 0.0, has_audio=e.get("hasAudio") == "1", still=still)
        return a, tnum(e.get("start"))

    def compound(self, rid: str) -> Sequence:
        if rid in self.nested:
            return self.nested[rid]
        e = self.res.get(rid)
        seq = e.find("sequence") if e is not None else None
        if e is None or seq is None:
            raise UserError(f"Compound clip {rid!r} has no sequence")
        s = self.sequence(seq, e.get("name") or "Compound")
        self.nested[rid] = s
        return s

    # ---- timelines

    def sequence(self, el: ET.Element, name: str) -> Sequence:
        w, h, rate = self.fmt(el.get("format"))
        s = self.d.sequence(name, w or 1920, h or 1080, rate or Fraction(30))
        spine = el.find("spine")
        items: list[Item] = []
        tc = tnum(el.get("tcStart"))
        if spine is not None:
            items = list(self.walk(s, spine, Scope(-tc, Fraction(0), Fraction(10**9)), (0,)))
        dx.fill_tracks(s, items)
        s.markers.sort(key=lambda m: m.t)
        total = tnum(el.get("duration"))
        g = Grid(s.fps)
        if total and g.f(float(total)) > g.f(s.end()):
            s.duration = g.t(g.f(float(total)))
        return s

    def walk(self, s: Sequence, box: ET.Element, sc: Scope, layer: tuple[int, ...]) -> Iterator[Item]:
        """A storyline: items one after the other, with transitions between them."""
        at = sc.lo
        run: list[tuple[Fraction, Fraction, list[Item], ET.Element]] = []
        mixes: list[tuple[Fraction, Fraction, ET.Element]] = []
        for e in box:
            if e.tag == "transition":
                off = sc.zero + tnum(e.get("offset")) if e.get("offset") else at - tnum(e.get("duration")) / 2
                mixes.append((off, off + tnum(e.get("duration")), e))
                continue
            if e.tag not in ITEMS:
                continue
            t0 = sc.zero + tnum(e.get("offset")) if e.get("offset") else at
            dur = self.length(e)
            got = list(self.item(s, e, t0, dur, layer))
            run.append((t0, t0 + dur, got, e))
            at = t0 + dur
        g = Grid(s.fps)
        for a, b, e in mixes:
            vf = e.find("filter-video")
            name = (vf.get("name") if vf is not None else None) or e.get("name") or "Cross Dissolve"
            kind = "crossfade" if vf is None or any(x in name.lower() for x in ("cross dissolve", "cross fade", "crossfade")) else "dip" if "fade to colo" in name.lower() else None
            if kind is None:
                self.d.skipped.add(f"transition {name} (read as a cross dissolve)")
                kind = "crossfade"
            n = max(1, round((b - a) * g.rate))
            own = [(r[0], r[1], i) for r in run for i in r[2] if i.meta.get("el") is r[3]]
            B = next((x for x in own if a <= x[0] <= b), None)
            A = next((x for x in own if (x[1] == B[0] if B else a < x[1] <= b)), None)
            tn = {"type": kind, "duration": g.t(n), "audio": e.find("filter-audio") is not None}
            if B:
                B[2].clip.transition_in = Transition(**tn, align=float((B[0] - a) / (b - a)) if A else 0.5)
            elif A:
                A[2].clip.transition_out = Transition(**tn)
        for r in run:
            yield from r[2]

    def length(self, e: ET.Element) -> Fraction:
        if e.get("duration"):
            return tnum(e.get("duration"))
        if e.tag == "spine":
            return max((tnum(x.get("offset")) + self.length(x) for x in e if x.tag in ITEMS), default=Fraction(0))
        if e.tag == "audition":
            return self.length(next(iter(e))) if len(e) else Fraction(0)
        r = self.res.get(e.get("ref", ""))
        return tnum(r.get("duration")) if r is not None else Fraction(0)

    def item(self, s: Sequence, e: ET.Element, t0: Fraction, dur: Fraction, layer: tuple[int, ...]) -> Iterator[Item]:
        if e.tag == "audition":
            first = next((x for x in e if x.tag in ITEMS), None)
            if first is not None:
                yield from self.item(s, first, t0, self.length(first), layer)
            return
        if e.tag == "spine":
            yield from self.walk(s, e, Scope(t0, t0, t0 + dur), layer)
            return
        start = self.start(e)
        g = Grid(s.fps)
        f0, f1 = round(t0 * g.rate), round((t0 + dur) * g.rate)
        c, sound = None, False
        if e.tag != "gap" and f1 > f0:
            try:
                got = self.clip(s, e, start, g.t(f1) - g.t(f0))
            except UserError as x:
                self.d.skipped.add(f"{e.tag} {e.get('name') or ''}: {x.message}")
                got = None
            if got:
                c, sound = got
                c.start, c.duration = g.t(f0), round(g.t(f1) - g.t(f0), 6)
                c.enabled = e.get("enabled", "1") == "1"
                c.name = e.get("name")
                note = e.find("note")
                c.note = note.text if note is not None else None
                role = (e.get("audioRole") or e.get("role") or "").split("?")[0].split(".")[0].strip()
                src = next((x for x in e.iter("audio-channel-source") if x.get("role")), None)
                if src is not None and sound:
                    role = src.get("role", "").split(".")[0]
                meta: dict[str, Any] = {"el": e, **({"bus": {"effects": "sfx"}.get(role.lower(), role.lower())} if role and sound else {})}
                yield Item(tuple(layer), float(t0), c, sound, meta)
        zero = t0 - start
        for m in e:
            if m.tag in ("marker", "chapter-marker"):
                at = zero + tnum(m.get("start"))
                if t0 <= at < t0 + dur:
                    f = round(at * g.rate)
                    n = round(tnum(m.get("duration")) * g.rate)
                    kind = "chapter" if m.tag == "chapter-marker" else "todo" if m.get("completed") is not None else "marker"
                    s.markers.append(Marker(t=g.t(f), duration=g.t(n) if n > 1 else 0.0, name=m.get("value", ""), kind=kind, note=m.get("note", "")))  # type: ignore[arg-type]
            elif m.tag in ITEMS and m.get("lane") not in (None, "0"):
                lane = int(m.get("lane", "0"))
                off = zero + tnum(m.get("offset"))
                yield from self.item(s, m, off, self.length(m), (*layer, lane) if len(layer) > 1 or layer != (0,) else (lane,))

    def start(self, e: ET.Element) -> Fraction:
        if e.get("start"):
            return tnum(e.get("start"))
        r = self.res.get(e.get("ref", ""))
        return tnum(r.get("start")) if e.tag == "asset-clip" and r is not None else Fraction(0)

    # ---- one clip

    def clip(self, s: Sequence, e: ET.Element, start: Fraction, dur: float) -> tuple[Clip, bool] | None:
        d: dict[str, Any] = {"duration": dur}
        sound = False
        size: tuple[float, float] = (0, 0)
        tc = Fraction(0)  # local time at which the media's first frame sits
        if e.tag == "title":
            d |= self.title(s, e)
            size = (0, 0)
        elif e.tag == "caption":
            text = "".join("".join(x.itertext()) for x in e.findall("text")).strip()
            if not text:
                return None
            d |= {"kind": "text", "text": {"text": text, "size": round(s.height * 0.05), "weight": 600, "strokes": [{"width": round(s.height * 0.004, 1)}]}, "transform": {"y": "88%"}}
        elif e.tag == "ref-clip":
            sub = self.compound(e.get("ref", ""))
            d |= {"kind": "sequence", "sequence": sub.id}
            size = (sub.width, sub.height)
        elif e.tag in ("sync-clip", "mc-clip") or (e.tag == "clip" and self._leaf(e) is None):
            sub2 = self.gathered(s, e)
            if sub2 is None:
                self.d.skipped.add(f"{e.tag} {e.get('name') or ''}")
                return None
            d |= {"kind": "sequence", "sequence": sub2.id}
            size = (sub2.width, sub2.height)
        elif e.tag == "live-drawing":
            self.d.skipped.add("live drawing")
            return None
        else:
            leaf = e if e.tag != "clip" else self._leaf(e)
            assert leaf is not None
            r = self.res.get(leaf.get("ref", ""))
            if r is not None and r.tag == "effect":
                d |= {"kind": "solid", "color": self.colour(leaf)}
                self.d.skipped.add(f"generator {r.get('name') or ''} (read as a solid colour)")
                return self.finish(s, e, d, start, dur, (s.width, s.height), Fraction(0), False)
            a, tc = self.asset(leaf.get("ref", ""))
            if leaf is not e:
                tc += tnum(leaf.get("offset")) - tnum(leaf.get("start"), tc)
            size = (a.width, a.height)
            only = e.get("srcEnable", "all")
            sound = leaf.tag == "audio" or a.kind == "audio" or only == "audio" or (r is not None and r.get("hasVideo") != "1")
            d |= {"kind": "audio" if sound else "image" if a.kind == "image" else "video", "asset": a.id}
            if a.kind == "image":
                return self.finish(s, e, d, start, dur, size, Fraction(0), False)
            if not sound and (only == "video" or (leaf is not e and not any(True for x in e.iter("audio") if self._own(e, x)))) and a.has_audio:
                d["audio"] = {"mute": True}
        return self.finish(s, e, d, start, dur, size, tc, sound)

    @staticmethod
    def _own(e: ET.Element, x: ET.Element) -> bool:
        """Audio that belongs to the clip itself and not to something connected to it."""
        return not any(x in list(k.iter("audio")) for k in e if k.tag in ITEMS and k.tag not in ("audio", "gap") and k.get("lane") not in (None, "0"))

    @classmethod
    def _leaf(cls, e: ET.Element) -> ET.Element | None:
        """The media inside a plain <clip>: a video, else an audio possibly wrapped in a gap."""
        inner = [x for x in e if x.tag in ITEMS and x.get("lane") in (None, "0")]
        if len(inner) == 1 and inner[0].tag in ("video", "asset-clip"):
            return inner[0]
        if len(inner) == 1 and inner[0].tag == "gap":
            return next(iter(inner[0].iter("audio")), None)
        if not inner:
            return next((x for x in e if x.tag == "audio"), None)
        return inner[0] if len(inner) == 1 and inner[0].tag == "audio" else None

    def gathered(self, s: Sequence, e: ET.Element) -> Sequence | None:
        """Synchronised, multicam and multi-part clips become a nested sequence."""
        body, zero = e, Fraction(0)
        w, h, rate = self.fmt(e.get("format"))
        if e.tag == "mc-clip":
            media = self.res.get(e.get("ref", ""))
            mc = media.find("multicam") if media is not None else None
            if mc is None:
                return None
            w, h, rate = self.fmt(mc.get("format"))
            zero = tnum(mc.get("tcStart"))
            pick = next((x.get("angleID") for x in e.findall("mc-source") if x.get("srcEnable", "all") in ("all", "video")), None)
            angle = next((a for a in mc.findall("mc-angle") if a.get("angleID") == pick), mc.find("mc-angle"))
            if angle is None:
                return None
            body = angle
            self.d.skipped.add("multicam angles other than the one shown")
        g_rate = rate or dx.rate_of(s.fps)
        sub = self.d.sequence(e.get("name") or "Clip", w or s.width, h or s.height, g_rate)
        items: list[Item] = []
        if e.tag == "mc-clip":
            items += self.walk(sub, body, Scope(-zero, Fraction(0), Fraction(10**9)), (0,))
        else:
            for x in body:
                if x.tag in ITEMS and x.tag != "caption" and x.get("lane") in (None, "0"):
                    items += self.item(sub, x, tnum(x.get("offset")), self.length(x), (0,))
        dx.fill_tracks(sub, items)
        return sub if items else None

    def finish(self, s: Sequence, e: ET.Element, d: dict[str, Any], start: Fraction, dur: float, size: tuple[float, float], tc: Fraction, sound: bool) -> tuple[Clip, bool]:
        """Timing and adjustments shared by every kind of clip."""
        if d["kind"] in ("video", "audio", "sequence"):
            d |= self.timing(s, e, start, dur, tc)
        if not sound:
            self.picture(s, e, d, start, size)
        if d["kind"] in ("video", "audio", "sequence"):
            au = d.setdefault("audio", {})
            self.sound(e, au, start, dur)
            if d.pop("_pitch", None):
                au["keep_pitch"] = False
        for x in e:
            if x.tag in ("filter-video", "filter-video-mask", "filter-audio"):
                self.d.skipped.add(f"effect {x.get('name') or x.tag} on {e.get('name') or e.tag}")
        c = Clip.model_validate(d)
        return c, sound

    def timing(self, s: Sequence, e: ET.Element, start: Fraction, dur: float, tc: Fraction) -> dict[str, Any]:
        out: dict[str, Any] = {}
        k = 1.0
        cr = e.find("conform-rate")
        if cr is not None and cr.get("scaleEnabled", "1") == "1" and cr.get("srcFrameRate") in RATES:
            k = conform(RATES[cr.get("srcFrameRate", "")], dx.rate_of(s.fps))
        tm = e.find("timeMap")
        pts = [(tnum(p.get("time")), Fraction(p.get("value", "0s").rstrip("s")), p) for p in tm.findall("timept")] if tm is not None else []
        if len(pts) < 2:
            src = float(start - tc)
            if abs(k - 1) < 1e-6:
                return {"src_in": round(max(0.0, src), 6)}
            return {"src_in": round(max(0.0, src), 6), "retime": {"speed": round(k, 6)}}
        line = _rounded([(float(t - start), float(v - tc), float(tnum(p.get("inTime"))), float(tnum(p.get("outTime")))) for t, v, p in pts])
        out = dx.retime_from(line, dur, s.fps)
        smp = next((n for n, x in SAMPLING.items() if tm is not None and x == tm.get("frameSampling", "floor").replace("-classic", "")), "nearest")
        if out.get("retime") and smp != "nearest":
            out["retime"]["sampling"] = smp
        if tm is not None and tm.get("preservesPitch") == "0" and out.get("retime"):
            out["_pitch"] = True
        return out

    @staticmethod
    def keys(el: ET.Element, name: str, conv: Any, start: Fraction) -> Any:
        """Value of an adjustment: attribute, overriding param, or keyframes."""
        raw = el.get(name)
        p = next((x for x in el.findall("param") if x.get("name") == name), None)
        if p is not None:
            ks = p.findall("keyframeAnimation/keyframe")
            if ks:
                out = [{"t": round(float(tnum(k.get("time")) - start), 6), "v": conv(k.get("value", "0"))} for k in ks]
                for k, o in zip(ks, out):
                    ease = {"ease": "smooth", "easeIn": "in_quad", "easeOut": "out_quad"}.get(k.get("interp", "linear"))
                    if ease:
                        o["ease"] = ease
                if len(out) == 1:
                    return out[0]["v"]
                smooth = len(out) > 2 and any(k.get("curve", "smooth") == "smooth" for k in ks) and not isinstance(out[0]["v"], str)
                return {"kf": out, **({"interp": "spline"} if smooth else {})}
            raw = p.get("value", raw)
        return conv(raw) if raw is not None else None

    def picture(self, s: Sequence, e: ET.Element, d: dict[str, Any], start: Fraction, size: tuple[float, float]) -> None:
        W, H = s.width, s.height
        tf = d.setdefault("transform", {})
        fit = e.find("adjust-conform")
        if fit is not None and d["kind"] != "text":
            d["fit"] = {"fill": "cover", "none": "none"}.get(fit.get("type", "fit"), "contain")
        t = e.find("adjust-transform")
        if t is not None and t.get("enabled", "1") == "1":
            pair = lambda v: [float(x) for x in v.split()[:2]]
            base = d.pop("_offset", (0.0, 0.0))
            nest = next((x for x in t.findall("param") if x.get("name") == "position" and x.find("param") is not None), None)
            if nest is not None:
                x = self.keys(nest, "X", lambda v: round(W / 2 + base[0] + float(v) / 100 * H, 3), start)
                y = self.keys(nest, "Y", lambda v: round(H / 2 + base[1] - float(v) / 100 * H, 3), start)
                tf |= {k: v for k, v in (("x", x), ("y", y)) if v is not None}
            elif (pos := self.keys(t, "position", pair, start)) is not None:
                tf["x"] = _pick(pos, lambda v: round(W / 2 + base[0] + v[0] / 100 * H, 3))
                tf["y"] = _pick(pos, lambda v: round(H / 2 + base[1] - v[1] / 100 * H, 3))
            sc = self.keys(t, "scale", pair, start)
            if sc is not None:
                tf["scale"] = _pick(sc, lambda v: v[0] if v[0] == v[-1] else v)
            rot = self.keys(t, "rotation", lambda v: round(-float(v), 4), start)
            if rot is not None:
                tf["rotation"] = rot
            an = self.keys(t, "anchor", pair, start)
            if an and size[0] and not isinstance(an, dict) and any(an):
                tf["anchor"] = [round(0.5 + an[0] / 100 * size[1] / size[0], 5), round(0.5 - an[1] / 100, 5)]
        else:
            d.pop("_offset", None)
        b = e.find("adjust-blend")
        if b is not None:
            op = self.keys(b, "amount", float, start)
            if op is not None:
                d["opacity"] = op
            mode = int((b.get("mode") or "0").split()[0] or 0)
            name = next((k for k, v in BLENDS.items() if v == mode), None)
            if name:
                d["blend"] = name
            elif mode:
                self.d.skipped.add(f"blend mode {b.get('mode')} on {e.get('name') or e.tag}")
        cr = e.find("adjust-crop")
        if cr is not None and cr.get("enabled", "1") == "1" and size[0]:
            mode = cr.get("mode")
            rect = cr.find("trim-rect" if mode == "trim" else "crop-rect")
            if mode == "pan" or rect is None:
                self.d.skipped.add(f"Ken Burns crop on {e.get('name') or e.tag}")
            else:
                d["crop"] = {}
                for side, ref in (("left", size[0]), ("top", size[1]), ("right", size[0]), ("bottom", size[1])):
                    v = self.keys(rect, side, lambda x, ref=ref: round(float(x) / 100 * size[1] / ref, 6), start)
                    if v:
                        d["crop"][side] = v
                if mode == "crop":  # Final Cut's Crop also fills the frame with what is left
                    c = [d["crop"].get(k, 0.0) for k in ("left", "top", "right", "bottom")]
                    if all(isinstance(x, float) for x in c) and any(c) and not isinstance(tf.get("scale", 1.0), (dict, list)):
                        iw, ih = 1 - c[0] - c[2], 1 - c[1] - c[3]
                        f = min(W / size[0], H / size[1])
                        z = max(W / max(1e-6, size[0] * f * iw), H / max(1e-6, size[1] * f * ih))
                        tf["scale"] = round(tf.get("scale", 1.0) * z, 5)
                        tf["anchor"] = [round(c[0] + iw / 2, 5), round(c[1] + ih / 2, 5)]
        if e.find("adjust-corners") is not None:
            self.d.skipped.add(f"distort corners on {e.get('name') or e.tag}")

    def sound(self, e: ET.Element, au: dict[str, Any], start: Fraction, dur: float) -> None:
        vol = e.find("adjust-volume")
        for x in e.findall("audio-channel-source"):
            vol = x.find("adjust-volume") if vol is None else vol
        if vol is not None:
            db = self.keys(vol, "amount", lambda v: round(max(dx.SILENCE, float(v.lower().replace("db", "").replace("-inf", "-96"))), 3), start)
            if db:
                au["gain_db"] = db
            for tag, key in (("fadeIn", "fade_in"), ("fadeOut", "fade_out")):
                f = next(iter(vol.iter(tag)), None)
                if f is not None:
                    au[key] = round(min(dur, float(tnum(f.get("duration")))), 6)
                    au["fade_curve"] = {"linear": "linear", "easeInOut": "s", "easeIn": "exp", "easeOut": "equal_power"}.get(f.get("type", "easeOut"), "equal_power")
        pan = e.find("adjust-panner")
        if pan is not None and (v := self.keys(pan, "amount", lambda x: round(float(x) / 100, 4), start)):
            au["pan"] = v
        if e.get("audioStart") and e.get("audioDuration"):
            a0 = tnum(e.get("audioStart"))
            a1 = a0 + tnum(e.get("audioDuration"))
            au["lead"] = round(max(0.0, float(start - a0)), 6)
            au["tail"] = round(max(0.0, float(a1 - start) - dur), 6)

    @staticmethod
    def colour(e: ET.Element) -> str:
        for p in e.iter("param"):
            if (p.get("name") or "").lower() == "color" and p.get("value"):
                try:
                    v = [float(x) for x in p.get("value", "").split()[:3]]
                except ValueError:
                    continue
                if len(v) == 3:
                    return to_hex((v[0], v[1], v[2], 1.0))
        return "#808080"

    def title(self, s: Sequence, e: ET.Element) -> dict[str, Any]:
        eff = self.res.get(e.get("ref", ""))
        name = eff.get("name", "") if eff is not None else ""
        if eff is not None and eff.tag == "effect" and name not in ("Basic Title", "Text", "Custom"):
            self.d.skipped.add(f"title template {name} (its text is kept as a plain title)")
        defs = {x.get("id"): x.find("text-style") for x in e.findall("text-style-def")}
        parts: list[tuple[str, dict[str, str]]] = []
        blocks = e.findall("text")
        for i, b in enumerate(blocks):
            if i:
                parts.append(("\n", {}))
            if b.text and b.text.strip():
                parts.append((b.text, {}))
            for t in b.findall("text-style"):
                base = defs.get(t.get("ref"))
                parts.append((t.text or "", {**(dict(base.attrib) if base is not None else {}), **{k: v for k, v in t.attrib.items() if k != "ref"}}))
        text = "".join(p[0] for p in parts)
        k = min(s.width, s.height) / 1080
        main = max((p for p in parts if p[1]), key=lambda p: len(p[0]), default=("", {}))[1]
        spec = {"text": text.strip("\n"), "max_width": None, **_style(main, k)}
        spans, i = [], 0
        for t, st in parts:
            if st and st is not main and t.strip():
                d = {a: b for a, b in _style(st, k).items() if a in ("color", "font", "weight", "italic") and b != spec.get(a)}
                if st.get("fontSize") and main.get("fontSize") and st["fontSize"] != main["fontSize"]:
                    d["size"] = round(float(st["fontSize"]) / float(main["fontSize"]), 3)
                if d:
                    spans.append({"start": i, "end": i + len(t), **d})
            i += len(t)
        if spans:
            spec["spans"] = spans
        out: dict[str, Any] = {"kind": "text", "text": spec, "transform": {}}
        shift = [0.0, 0.0]
        for p in e.findall("param"):
            if p.get("name") == "Position" and p.get("value"):
                x, y = (float(v) for v in p.get("value", "0 0").split()[:2])
                shift = [x * k, -y * k]
        if spec.get("align") in ("left", "right"):
            out["transform"]["anchor"] = [0.0 if spec["align"] == "left" else 1.0, 0.5]
        if any(shift):
            out["transform"] |= {"x": round(s.width / 2 + shift[0], 2), "y": round(s.height / 2 + shift[1], 2)}
            out["_offset"] = tuple(shift)
        return out


def _pick(v: Any, fn: Any) -> Any:
    if isinstance(v, dict):
        return {**v, "kf": [{**k, "v": fn(k["v"])} for k in v["kf"]]}
    return fn(v)


def _style(a: dict[str, str], k: float) -> dict[str, Any]:
    """text-style attributes -> TextSpec fields."""

    def rgba(s: str) -> str:
        r, g, b, alpha = [*(float(x) for x in s.split()), 1.0, 1.0, 1.0, 1.0][:4]
        return to_hex((r, g, b, alpha))

    out: dict[str, Any] = {}
    if a.get("font"):
        out["font"] = a["font"]
    if a.get("fontSize"):
        out["size"] = round(float(a["fontSize"]) * k, 2)
    if a.get("fontColor"):
        out["color"] = rgba(a["fontColor"])
    face = a.get("fontFace", "").lower().replace(" ", "")
    hit = max((w for w, n in FACES.items() if n.lower() in face), key=lambda w: len(FACES[w]), default=None)
    out["weight"] = hit or (700 if a.get("bold") == "1" else 400)
    out["italic"] = a.get("italic") == "1" or "italic" in face
    if a.get("alignment"):
        out["align"] = {"justified": "justify"}.get(a["alignment"], a["alignment"])
    if a.get("strokeColor") and float(a.get("strokeWidth") or 0):
        w = float(a["strokeWidth"])
        out["strokes"] = [{"color": rgba(a["strokeColor"]), "width": round(abs(w) * k, 2), "position": "outside" if w < 0 else "center"}]
    if a.get("shadowColor"):
        dist, ang = (float(x) for x in (a.get("shadowOffset") or "5 315").split()[:2])
        out["shadows"] = [{"color": rgba(a["shadowColor"]), "dx": round(dist * k * math.cos(math.radians(ang)), 2), "dy": round(-dist * k * math.sin(math.radians(ang)), 2), "blur": round(float(a.get("shadowBlurRadius") or 0) * k, 2)}]
    if a.get("kerning") and out.get("size"):
        out["letter_spacing"] = round(float(a["kerning"]) * k / out["size"], 4)
    return out


def conform(src: Fraction, seq: Fraction) -> float:
    """Playback speed Final Cut uses when it conforms one frame rate to another (Apple's rate conforming chart)."""
    for f in (Fraction(1), Fraction(2), Fraction(1, 2)):
        k = seq * f / src
        if abs(float(k) - 1) < 0.045:
            return float(k)
    return 1.0


def _rounded(pts: list[tuple[float, float, float, float]]) -> list[tuple[float, float]]:
    """Straight segments, with eased speed changes around points that carry transition times."""
    out: list[tuple[float, float]] = []
    for i, (t, v, a, b) in enumerate(pts):
        if not (a or b) or i in (0, len(pts) - 1):
            out.append((t, v))
            continue
        (t0, v0, *_), (t1, v1, *_) = pts[i - 1], pts[i + 1]
        p0 = (t - a, v - (v - v0) * a / max(1e-9, t - t0))
        p1 = (t + b, v + (v1 - v) * b / max(1e-9, t1 - t))
        for x in np.linspace(0, 1, 9):  # quadratic curve tangent to both speeds
            out.append((float((1 - x) ** 2 * p0[0] + 2 * x * (1 - x) * t + x * x * p1[0]), float((1 - x) ** 2 * p0[1] + 2 * x * (1 - x) * v + x * x * p1[1])))
    return out


def read(d: Draft, path: Path, options: dict[str, Any]) -> Sequence:
    if path.is_dir():
        path = path / "Info.fcpxml"
        d.source = path.parent if not path.exists() else path
        if not path.exists():
            raise UserError(f"{path.parent.name} has no Info.fcpxml inside")
    root = dx.parse_xml(path)
    if root.tag != "fcpxml":
        raise UserError(f"{path.name} is not an FCPXML document (its root is <{root.tag}>)", "Final Cut Pro 7 / Premiere XML files end in .xml" if root.tag == "xmeml" else None)
    r = Reader(d, root)
    projects = list(root.iter("project"))
    if projects:
        main = None
        for p in projects:
            el = p.find("sequence")
            if el is not None:
                s = r.sequence(el, p.get("name") or path.stem)
                main = main or s
        if main:
            return main
    clips = [e for e in root.iter() if e.tag in ("asset-clip", "clip", "ref-clip", "sync-clip", "mc-clip")]
    media = [e for e in root.iter("media") if e.find("sequence") is not None]
    if media:
        return r.compound(media[0].get("id", ""))
    if clips:
        w, h, rate = r.fmt(clips[0].get("format") or (r.res[clips[0].get("ref", "")].get("format") if clips[0].get("ref") in r.res else None))
        s = d.sequence(clips[0].get("name") or path.stem, w or 1920, h or 1080, rate or Fraction(30))
        dx.fill_tracks(s, list(r.item(s, clips[0], Fraction(0), r.length(clips[0]), (0,))))
        return s
    raise UserError(f"{path.name} has no project or clip to import")
