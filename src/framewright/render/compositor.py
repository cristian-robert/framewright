"""Turns the project document into frames."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core import anim, hosts
from ..core.anim import EvalCtx
from ..core.color import parse_color
from ..core.errors import UserError
from ..core.links import named
from ..core.model import Asset, Camera, Clip, Effect, HtmlSpec, Mask, Project, Sequence, Track, Transition
from ..core.retime import source_time, speed_at
from ..core.timecode import to_frame
from ..library.animations import clip_mod, effective_unit
from ..media.decode import Planes, ReaderPool
from ..media.shown import Film, Shown, picture, shown, upright
from . import covers
from .gl import GPU, Target, core_blocks, read_shader
from .registry import Spec, registry, resolve_params
from .text import NEUTRAL, Mod

BLEND = {
    "normal": 0, "dissolve": 1, "multiply": 2, "screen": 3, "overlay": 4, "darken": 5, "lighten": 6, "color_dodge": 7, "color_burn": 8,
    "hard_light": 9, "soft_light": 10, "difference": 11, "exclusion": 12, "add": 13, "linear_dodge": 13, "subtract": 14, "divide": 15,
    "linear_burn": 16, "linear_light": 17, "vivid_light": 18, "pin_light": 19, "hard_mix": 20, "hue": 21, "saturation": 22, "color": 23,
    "luminosity": 24, "darker_color": 25, "lighter_color": 26, "stencil_out": 27, "erase": 27, "stencil_in": 28, "atop": 29, "behind": 30,
}  # fmt: skip
SPACES = {
    "auto": 0, "rec709": 0, "srgb": 1, "pq": 2, "hlg": 3, "slog3": 4, "vlog": 5, "logc3": 6, "logc4": 7, "clog3": 8, "applelog": 9,
    "flog2": 10, "dlog": 11, "p3": 12, "linear": 13, "rec2020": 14,
}  # fmt: skip

# Gathers a disc of light around every pixel. Samples sit on a sunflower pattern and read a mip level as coarse as their spacing.
LENS_BLUR = """uniform vec3 near;uniform float ap,d,sharp,most;
vec4 effect(vec2 uv){float q=dot(near,vec3(uv*res,1.)),r=q>0.?min(ap*abs(d-sharp*q),most):0.;vec4 s=vec4(0);
  if(r<.35)s=textureLod(tex,uv,0.);else{const int N=110;float lod=max(0.,log2(r*2.2/sqrt(float(N))));for(int i=0;i<N;i++){float f=(float(i)+.5)/float(N),a=float(i)*2.39996323;s+=textureLod(tex,uv+vec2(cos(a),sin(a))*sqrt(f)*r/res,lod);}s/=float(N);}
  vec4 c=unpre(s);return vec4(toSrgb(c.rgb)*c.a,c.a);}"""


@dataclass
class Layer:
    """A clip's picture in its own space. ``w``/``h`` are canvas px at scale 1; ``pad`` surrounds it on every side."""

    tex: Target
    w: float
    h: float
    k: float  # texture px per canvas px
    pad: float = 0.0
    opaque: bool = False


@dataclass
class FxCall:
    """What a Python-backed effect receives."""

    r: Renderer
    gpu: GPU
    tex: Target
    p: dict[str, Any]
    ctx: EvalCtx
    k: float
    past: Callable[[float], Target | None] | None = None

    def new(self) -> Target:
        return self.gpu.target(self.tex.w, self.tex.h)

    def at(self, dt: float) -> Target | None:
        return self.past(dt) if self.past else None


def moving(tn: Transition | None) -> bool:
    """Whether a transition moves the whole picture, so that what is written on it should move too."""
    return tn is not None and registry().get("transition", tn.type).category in ("slide", "3d", "spin", "zoom")


def scene(clips: list[Clip], k: int, fps: float) -> tuple[int, int]:
    """First and last frame of the scene a shot belongs to: clips joined by plain cuts are one scene, and a title over all of them belongs to it."""
    joined = lambda i: not moving(clips[i].transition_in) and abs(to_frame(clips[i - 1].end, fps) - to_frame(clips[i].start, fps)) <= 1  # noqa: E731
    a = b = k
    while a > 0 and joined(a):
        a -= 1
    while b + 1 < len(clips) and joined(b + 1):
        b += 1
    return to_frame(clips[a].start, fps), to_frame(clips[b].end, fps)


def blend_id(name: str) -> int:
    k = name.lower().replace(" ", "_").replace("-", "_")
    if k not in BLEND:
        raise UserError(f"Unknown blend mode {name!r}", f"Modes: {', '.join(BLEND)}")
    return BLEND[k]


def is_static(o: Any) -> bool:
    """No keyframes or expressions anywhere inside."""
    if isinstance(o, dict):
        return "kf" not in o and "expr" not in o and all(is_static(v) for v in o.values())
    if isinstance(o, list):
        return all(is_static(v) for v in o)
    return True


# Beyond its border a picture goes on as in a flat mirror: the first third of what would be reflected, stretched, and softer the further away. No deeper than ``reach`` (a share of the height), so that a head below the border does not come back above it
EDGE = """uniform mat3 inv;uniform vec2 layer;uniform float reach;
float in_(float v){return reach*(1.-exp(-v*.34/reach));}
float back(float v){return v<0.?in_(-v):v>1.?1.-in_(v-1.):v;}
vec4 effect(vec2 uv){vec3 h=inv*vec3(uv*res,1.);vec2 p=h.xy/h.z/layer;vec2 far=max(max(-p,p-1.),vec2(0.));float d=max(far.x*layer.x,far.y*layer.y);
  vec2 q=vec2(back(p.x),back(p.y));float lod=clamp(log2(1.+d*.22),0.,5.5);vec4 s=vec4(0);float w=0.;float r=exp2(lod)/float(textureSize(tex,0).x)*.9;
  for(int i=0;i<12;i++){float a=float(i)*2.39996,k=sqrt((float(i)+.5)/12.);s+=textureLod(tex,clamp(q+vec2(cos(a),sin(a)*layer.x/layer.y)*k*r*2.,0.,1.),lod);w+=1.;}
  vec4 c=s/w;c.rgb+=(hash21(uv*res+float(frame%64))-.5)*.012*min(1.,d*.05);return vec4(c.rgb,1.);}"""


class Renderer:
    def __init__(self, gpu: GPU, doc: Project, audio: Callable[[str, float], float] | None = None, hdr: bool = False, readers: int = 12):
        self.gpu = gpu
        self.doc = doc
        self._audio = audio
        self._nest: list[tuple[Sequence, float]] = []  # sequences being drawn, and how far each one's clock is from what is heard
        self.hdr = hdr
        self.readers = ReaderPool(readers)
        self.films: dict[tuple[str, str], Film] = {}  # what fills letters
        self.reg = registry()
        self.blend_source = read_shader("core/common.glsl") + "\n" + read_shader("core/blend.glsl")
        self.place_source = read_shader("core/common.glsl") + "\n" + read_shader("core/place.glsl")
        self.yuv_source = read_shader("core/common.glsl") + "\n" + read_shader("core/yuv.glsl")
        self._static: dict[str, bool] = {}
        self._captions: dict[Any, Any] = {}
        self._depth = 0
        self._reading: list[tuple[str, str]] = []  # clip fields being read by expressions, to find loops
        self._shift = 0.0  # what the next sequence's clock is behind the sound
        self.warnings: set[str] = set()

    def set_doc(self, doc: Project) -> None:
        self.doc = doc
        self._static.clear()
        self._captions.clear()

    def close(self) -> None:
        self.readers.close()
        for f in self.films.values():
            f.close()
        self.films.clear()

    @property
    def audio(self) -> Callable[[str, float], float] | None:
        """audio(band, T) for expressions. Inside a nested sequence T runs on its own clock, and the sound heard is still the outer one's."""
        hear = self._audio
        off = self._nest[-1][1] if self._nest else 0.0
        return hear if hear is None or not off else lambda band, T: hear(band, T + off)

    @audio.setter
    def audio(self, fn: Callable[[str, float], float] | None) -> None:
        self._audio = fn

    # ------------------------------------------------------------------ frames

    def frame(self, t: float, scale: float = 1.0, seq_id: str | None = None, only: set[str] | None = None, transparent: bool = False) -> Target:
        """The finished picture at sequence time ``t``. Premultiplied, working space."""
        self.gpu.end_frame()
        seq = self.doc.seq(seq_id)
        return self.sequence(seq, t, scale, only=only, transparent=transparent)

    def rgba(self, t: float, scale: float = 1.0, seq_id: str | None = None, only: set[str] | None = None, transparent: bool = False) -> np.ndarray:
        tgt = self.frame(t, scale, seq_id, only, transparent)
        out = self.gpu.core("final", self.gpu.target(tgt.w, tgt.h, 4, "f1"), {"straight": 1, "dither": 1.0, "bg": (0.0, 0.0, 0.0, 0.0), "hdr": 0, "frame": to_frame(t, 30)}, {"tex": tgt})
        a = self.gpu.read(out, "f1").copy()
        self.gpu.end_frame()
        return a

    def sequence(self, seq: Sequence, t: float, scale: float, only: set[str] | None = None, transparent: bool = False) -> Target:
        if self._depth > 8:
            raise UserError("Sequences are nested in a loop")
        self._depth += 1
        self._nest.append((seq, self._shift))
        try:
            W, H = max(2, round(seq.width * scale)), max(2, round(seq.height * scale))
            bg = parse_color(seq.background)
            canvas = self.gpu.solid((0, 0, 0, 0) if transparent else bg, W, H)
            solo = any(tr.solo for tr in seq.tracks if tr.type == "video")
            mattes = {c.matte.clip for tr in seq.tracks for c in tr.clips if c.matte and c.matte.clip}
            fr = to_frame(t, seq.fps)
            live = [tr for tr in seq.tracks if tr.type == "video" and not tr.hidden and (tr.solo or not solo)]
            carried, away = self.carried(live, fr, seq.fps, lambda c: c.enabled and c.id not in mattes and (only is None or c.id in only))
            for tr in live:
                use = lambda c: c.enabled and c.id not in mattes and c.id not in away and (only is None or c.id in only)  # noqa: E731
                canvas = self.with_look(seq, tr, t, canvas, scale, lambda dst, tr=tr, use=use: self.track(seq, tr, t, fr, dst, scale, use, carried))
            if seq.effects:
                ctx = EvalCtx(t=t, dur=seq.end(), T=t, fps=seq.fps, w=seq.width, h=seq.height, audio=self.audio, clip=self.links(seq))
                canvas = self.effects(canvas, seq.effects, ctx, scale)
            return canvas
        finally:
            self._depth -= 1
            self._nest.pop()

    def with_look(self, seq: Sequence, tr: Track, t: float, canvas: Target, scale: float, draw: Callable[[Target], Target]) -> Target:
        """What ``draw`` puts on a canvas, with the effects, blend mode and opacity of its track."""
        fxs = [e for e in tr.effects if e.enabled]
        if not fxs and tr.blend == "normal" and tr.opacity == 1.0:
            return draw(canvas)
        ctx = EvalCtx(t=t, dur=seq.end(), T=t, fps=seq.fps, w=seq.width, h=seq.height, audio=self.audio, clip=self.links(seq))
        layer = self.effects(draw(self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h)), fxs, ctx, scale)
        return self.blend(canvas, layer, tr.blend, anim.num(tr.opacity, ctx))

    def carried(self, tracks: list[Track], fr: int, fps: float, use: Callable[[Clip], bool]) -> tuple[dict[str, list[tuple[Track, Clip]]], set[str]]:
        """Overlays drawn as part of a shot that is moving in or out at this frame, by the id of that shot; and all their ids."""
        out: dict[str, list[tuple[Track, Clip]]] = {}
        taken: set[str] = set()
        for i, tr in enumerate(tracks):
            clips = sorted((c for c in tr.clips if use(c) and c.id not in taken), key=lambda c: c.start)
            for n, c in enumerate(clips):
                a, b = to_frame(c.start, fps), to_frame(c.end, fps)
                prev = clips[n - 1] if n and abs(to_frame(clips[n - 1].end, fps) - a) <= 1 else None
                pairs: list[tuple[Transition, int, int, list[int | None]]] = []
                if tn := c.transition_in:
                    d = to_frame(tn.duration, fps)
                    t0 = a - (round(d * tn.align) if prev else 0)
                    pairs.append((tn, t0, t0 + d, [n - 1 if prev else None, n]))
                nxt = clips[n + 1] if n + 1 < len(clips) else None
                if (tn := c.transition_out) and not (nxt and nxt.transition_in and abs(to_frame(nxt.start, fps) - b) <= 1):
                    pairs.append((tn, b - to_frame(tn.duration, fps), b, [n]))
                for tn, t0, t1, shots in pairs:
                    if not t0 <= fr < t1:
                        continue
                    moves = moving(tn)
                    for k in shots:
                        if k is None:
                            continue
                        shot, around = clips[k], scene(clips, k, fps)
                        own = to_frame(shot.start, fps), to_frame(shot.end, fps)
                        for up in tracks[i + 1 :]:
                            for q in up.clips:
                                if not use(q) or q.id in taken or q.kind in ("captions", "adjustment", "null") or q.shot not in (None, shot.id):
                                    continue
                                q0, q1 = to_frame(q.start, fps), to_frame(q.end, fps)
                                s0, s1 = around if q.shot is None else own
                                if q.shot is None and (not moves or up.pinned or q0 < s0 - 1 or q1 > s1 + 1):
                                    continue
                                # one that starts or ends with the shot is there as long as the shot shows, also in the part beyond the cut
                                if (t0 if q0 <= s0 + 1 else q0) <= fr < (t1 if q1 >= s1 - 1 else q1):
                                    out.setdefault(shot.id, []).append((up, q))
                                    taken.add(q.id)
        return out, taken

    def track(self, seq: Sequence, tr: Track, t: float, fr: int, canvas: Target, scale: float, use: Callable[[Clip], bool], carried: dict[str, list[tuple[Track, Clip]]]) -> Target:
        clips = [c for c in tr.clips if use(c)]
        clips.sort(key=lambda c: c.start)
        fps = seq.fps
        done: set[str] = set()
        for i, c in enumerate(clips):
            if c.id in done:
                continue
            a, b = to_frame(c.start, fps), to_frame(c.end, fps)
            # Transition into this clip
            if c.transition_in:
                tn = c.transition_in
                prev = clips[i - 1] if i and abs(to_frame(clips[i - 1].end, fps) - a) <= 1 else None
                d = to_frame(tn.duration, fps)
                t0 = a - (round(d * tn.align) if prev else 0)
                if t0 <= fr < t0 + d and d > 0:
                    p = (fr - t0 + 0.5) / d
                    canvas = self.transition(seq, tr, prev, c, tn, p, t, canvas, scale, carried)
                    done.add(c.id)
                    continue
            nxt = clips[i + 1] if i + 1 < len(clips) else None
            if nxt and nxt.transition_in and abs(to_frame(nxt.start, fps) - b) <= 1:
                d = to_frame(nxt.transition_in.duration, fps)
                if fr >= to_frame(nxt.start, fps) - round(d * nxt.transition_in.align) and fr < b:
                    continue  # the next clip's transition draws this frame
            if c.transition_out and not (nxt and nxt.transition_in and abs(to_frame(nxt.start, fps) - b) <= 1):
                d = to_frame(c.transition_out.duration, fps)
                if b - d <= fr < b and d > 0:
                    canvas = self.transition(seq, tr, c, None, c.transition_out, (fr - (b - d) + 0.5) / d, t, canvas, scale, carried)
                    continue
            if a <= fr < b:
                canvas = self.clip(seq, tr, c, t, canvas, scale)
        return canvas

    # ------------------------------------------------------------------ transitions

    def transition(self, seq: Sequence, tr: Track, a: Clip | None, b: Clip | None, tn: Transition, p: float, t: float, canvas: Target, scale: float, carried: dict[str, list[tuple[Track, Clip]]]) -> Target:
        spec = self.reg.get("transition", tn.type)

        def whole(c: Clip | None) -> Target:
            """A shot with the overlays that belong to it."""
            out = self.clip_canvas(seq, tr, c, t, canvas, scale) if c else self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h)
            for up, q in carried.get(c.id, []) if c else []:
                out = self.with_look(seq, up, t, out, scale, lambda dst, up=up, q=q: self.clip(seq, up, q, t, dst, scale))
            return out

        A, B = whole(a), whole(b)
        k = anim.ease_fn(tn.ease)(max(0.0, min(1.0, p)))
        ctx = EvalCtx(t=p * tn.duration, dur=tn.duration, T=t, fps=seq.fps, w=seq.width, h=seq.height, audio=self.audio, clip=self.links(seq), seed=_seed(b.id if b else a.id if a else ""))
        out = self.run_transition(spec, tn.params, A, B, k, ctx, scale)
        self.gpu.release(A, B)
        ref = b or a
        assert ref is not None
        res = self.blend(canvas, out, ref.blend if ref.blend != "normal" else "normal", 1.0)
        self.gpu.release(out)
        return res

    def run_transition(self, spec: Spec, params: dict[str, Any], A: Target, B: Target, k: float, ctx: EvalCtx, scale: float) -> Target:
        vals = resolve_params(spec, params)
        out = self.gpu.target(A.w, A.h)
        if spec.fn:
            return spec.fn(self, A, B, k, {n: anim.evaluate(v, ctx) for n, v in vals.items()}, ctx, scale)
        un, tx = self.uniforms(spec, vals, ctx, scale)
        un["progress"] = k
        tx |= {"from_": A, "to_": B, "tex": A, "tex0": A}
        tmp = self.inputs(spec, vals, ctx, scale, {"from": A, "to": B, "tex": A}, un, tx)
        un |= {"progress": k, "ratio": A.w / A.h}
        self.gpu.draw(out, self.gpu.full_source(spec.source, spec.entry), un, tx)
        self.gpu.release(*tmp)
        return out

    # ------------------------------------------------------------------ clips

    def clip_ctx(self, seq: Sequence, c: Clip, t: float) -> EvalCtx:
        ctx = EvalCtx(t=t - c.start, dur=c.duration, T=t, fps=seq.fps, w=seq.width, h=seq.height, seed=_seed(c.drawn.of if c.drawn else c.id), audio=self.audio, clip=self.links(seq))
        if c.drawn:
            ctx.gone, ctx.whole = c.drawn.gone, c.drawn.whole
        return ctx

    def links(self, seq: Sequence) -> Callable[[str, str, float], float]:
        """clip("title").x for expressions in this sequence."""
        return lambda ref, what, T: self.read_clip(seq, ref, what, T)

    def read_clip(self, seq: Sequence, ref: str, what: str, T: float) -> float:
        """Where a clip is right now, as seen: with its in and out animation, what it follows and its parent, before the camera."""
        tr, c = named(seq, ref, T)
        me = (c.id, what)
        if me in self._reading:
            way = [*self._reading[self._reading.index(me) :], me]
            who = {q.id: q.name or q.id for t2 in seq.tracks for q in t2.clips}
            raise UserError(f"Expressions go round in a circle: {' reads '.join(f'{who.get(a, a)}.{f}' for a, f in way)}", "Give one of them a value or keyframes of its own")
        self._reading.append(me)
        try:
            ctx = self.clip_ctx(seq, c, min(max(T, c.start), c.end))
            mod = clip_mod((c.anim_in, c.anim_out, c.anim_loop), ctx) if c.kind != "text" or self._unit(c) == "all" else NEUTRAL
            tf = c.transform
            if what == "z":
                return anim.num(tf.z, ctx)
            if what == "opacity":
                return max(0.0, min(1.0, anim.num(c.opacity, ctx))) * mod.opacity
            fx, fy, fs, fr = self.follow(seq, tr, c, ctx) if c.follow else (0.0, 0.0, 1.0, 0.0)
            up = self.parent_matrix(seq, c, ctx.T, {c.id}) if c.parent else None
            if what == "scale":
                return anim.vec2(tf.scale, ctx)[0] * mod.sx * fs * (math.hypot(up[0, 0], up[1, 0]) if up is not None else 1.0)
            if what == "rotation":
                return anim.num(tf.rotation, ctx) + mod.rot + fr + (math.degrees(math.atan2(up[1, 0], up[0, 0])) if up is not None else 0.0)
            W, H = seq.width, seq.height

            def x() -> float:
                return anim.num(tf.x, ctx, W) + mod.x * (W if c.kind != "text" else H * 0.06) + (fx - W / 2 if c.follow else 0.0)

            def y() -> float:
                if c.kind == "captions" and tf.y == "50%":
                    from ..library.captions import style_y

                    return style_y(c, seq) * H
                return anim.num(tf.y, ctx, H) + mod.y * (H if c.kind != "text" else H * 0.06) + (fy - H / 2 if c.follow else 0.0)

            if up is None:
                return x() if what == "x" else y()
            return float((up @ np.array([x(), y(), 1.0]))[0 if what == "x" else 1])
        finally:
            self._reading.pop()

    def clip_canvas(self, seq: Sequence, tr: Track, c: Clip, t: float, below: Target, scale: float) -> Target:
        """One clip alone on a transparent canvas."""
        empty = self.gpu.solid((0, 0, 0, 0), below.w, below.h)
        if c.kind == "adjustment":
            return self.clip(seq, tr, c, t, self.gpu.copy(below), scale)
        return self.clip(seq, tr, c, t, empty, scale, isolated=True)

    def clip(self, seq: Sequence, tr: Track, c: Clip, t: float, canvas: Target, scale: float, isolated: bool = False) -> Target:
        """Draw a clip over ``canvas`` and return the result (often the same target)."""
        ctx = self.clip_ctx(seq, c, t)
        mod = clip_mod((c.anim_in, c.anim_out, c.anim_loop), ctx) if c.kind not in ("text",) or self._unit(c) == "all" else NEUTRAL
        opacity = max(0.0, min(1.0, anim.num(c.opacity, ctx))) * mod.opacity
        if c.follow and (c.follow.get("inside") or c.follow.get("clip")):
            opacity *= self.anchor(seq, c, ctx)[4]
        if opacity <= 0.0005 and c.kind != "adjustment":
            return canvas
        if c.background and not isolated or c.background:
            canvas = self.background(seq, tr, c, ctx, canvas, scale)
        if c.kind == "null":
            return canvas
        layer = self.layer(seq, c, ctx, canvas, scale, mod)
        if layer is None:
            return canvas
        post = [e for e in c.effects if e.post and e.enabled]
        mats = self.matrices(seq, tr, c, ctx, layer, mod)
        if c.device and len(mats) == 1 and abs(layer.k - scale) < 1e-6 and mod.x == mod.y == 0 and is_static([c.transform.x, c.transform.y]):
            mats = [_on_grid(mats[0], layer.pad, scale)]
        soft = self.defocus(seq, tr, c, ctx, mats, scale)
        simple = blend_id(c.blend) == 0 and not post and not c.matte and c.kind != "adjustment" and soft is None
        if simple:
            self.place(canvas, layer, mats, scale, opacity, over=True)
            self.gpu.release(layer.tex)
            return canvas
        placed = self.place(self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h), layer, mats, scale, 1.0)
        self.gpu.release(layer.tex)
        if soft:
            placed = self.lens_blur(placed, soft)
        if post:
            placed = self.effects(placed, post, ctx, scale, clip=c)
        matte = None
        if c.matte:
            matte = self.matte(seq, tr, c, t, canvas, scale)
        if c.kind == "adjustment":
            # Replace what is below with the processed copy, weighted by the layer's own coverage.
            res = self.blend(canvas, placed, c.blend, opacity, matte, self._luma(c), c.matte.invert if c.matte else False)
        else:
            res = self.blend(canvas, placed, c.blend, opacity, matte, self._luma(c), c.matte.invert if c.matte else False, seed=ctx.seed)
        self.gpu.release(placed, canvas, matte)
        return res

    def _unit(self, c: Clip) -> str:
        for a, slot in ((c.anim_in, "in"), (c.anim_out, "out"), (c.anim_loop, "loop")):
            if a:
                u = effective_unit(a, slot)
                if u != "all":
                    return u
        return "all"

    def _luma(self, c: Clip) -> bool:
        if not c.matte or c.matte.mode != "auto":
            return bool(c.matte and c.matte.mode == "luma")
        a = self.doc.assets.get(c.matte.asset) if c.matte.asset and not c.matte.clip else None
        return a is not None and (a.kind == "matte" or not a.has_alpha)

    def matte(self, seq: Sequence, tr: Track, c: Clip, t: float, canvas: Target, scale: float) -> Target:
        assert c.matte
        if c.matte.clip:
            hit = seq.find(c.matte.clip)
            if not hit:
                raise UserError(f"Clip {c.id} uses matte clip {c.matte.clip!r}, which does not exist")
            mtr, mc = hit
            if not (mc.start - 1e-6 <= t < mc.end + 1e-6):
                return self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h)
            return self.clip(seq, mtr, mc, t, self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h), scale)
        if c.matte.asset:
            tmp = Clip(kind="video", asset=c.matte.asset, start=c.start, duration=c.duration, src_in=c.src_in, retime=c.retime, transform=c.transform, fit=c.fit, size=c.size)
            tmp.id = c.id + ":matte"
            if self.doc.asset(c.matte.asset).kind == "image":
                tmp.kind = "image"
            return self.clip(seq, tr, tmp, t, self.gpu.solid((0, 0, 0, 0), canvas.w, canvas.h), scale)
        raise UserError(f"Clip {c.id}: matte needs a clip or an asset")

    def background(self, seq: Sequence, tr: Track, c: Clip, ctx: EvalCtx, canvas: Target, scale: float) -> Target:
        b = c.background
        assert b is not None
        if b.type == "color":
            lay = self.gpu.solid(parse_color(b.color), canvas.w, canvas.h)
        elif b.type == "gradient":
            lay = self.gradient(canvas.w, canvas.h, b.colors or ["#1F1C2C", "#928DAB"], "linear", b.angle)
        elif b.type == "edge":
            got = self.source(seq, c, ctx, canvas, 0.5 * scale, 1.0)
            if got is None:
                return canvas
            if fxs := [e for e in c.effects if e.enabled and not e.post]:  # the same colours on both sides of the border
                got.tex = self.effects(got.tex, fxs, ctx, got.k, clip=c, seq=seq)
            self.gpu.mipmaps(got.tex)
            inv = np.linalg.inv(self.matrix(seq, tr, c, ctx, got.w, got.h, NEUTRAL)) @ np.diag([1 / scale, 1 / scale, 1.0])
            _, y0, _, y1 = self._on_canvas(seq, tr, c, (0.0, 0.0, 1.0, 1.0), ctx.T)
            tall = y1 - y0
            lay = self.gpu.draw(self.gpu.target(canvas.w, canvas.h), self.gpu.full_source(EDGE), {"inv": np.ascontiguousarray(inv.T, np.float32), "layer": (got.w, got.h), "reach": max(0.002, b.amount / max(1.0, tall))}, {"tex": got.tex})
            self.gpu.release(got.tex)
        else:
            src = c
            if b.type == "asset" and b.asset:
                src = Clip(kind="image" if self.doc.asset(b.asset).kind == "image" else "video", asset=b.asset, duration=c.duration)
                src.id = c.id + ":bg"
            got = self.source(seq, src, ctx, canvas, 0.25 * scale if b.type != "asset" else scale, 1.0)
            if got is None:
                return canvas
            tex = got.tex
            k = max(canvas.w / tex.w, canvas.h / tex.h) * 1.08
            small = self.gpu.target(max(8, canvas.w // 4), max(8, canvas.h // 4)) if b.type != "asset" else self.gpu.target(canvas.w, canvas.h)
            f = small.w / canvas.w
            m = np.linalg.inv(np.array([[k * f, 0, small.w / 2 - tex.w * k * f / 2], [0, k * f, small.h / 2 - tex.h * k * f / 2], [0, 0, 1]]))
            self.gpu.mipmaps(tex)
            self.draw_place(small, tex, [m], (tex.w, tex.h), 1.0, False)
            amount = b.amount * scale * f
            blurred = self.gpu.blur(small, amount / 2) if amount > 0.5 and b.type != "asset" else small
            dim = max(0.0, 1.0 - b.dim)
            lay = self.gpu.draw(
                self.gpu.target(canvas.w, canvas.h), self.gpu.full_source(core_blocks("core/misc.glsl")["upcubic"].replace("vec4 effect", "vec4 up") + "\nuniform float dim;vec4 effect(vec2 uv){vec4 c=up(uv);return vec4(c.rgb*dim,c.a);}"),
                {"dim": dim}, {"tex": blurred},
            )  # fmt: skip
            self.gpu.release(tex, small, blurred)
        out = self.blend(canvas, lay, "normal", 1.0)
        self.gpu.release(lay)
        return out

    # ------------------------------------------------------------------ layer pipeline

    def layer(self, seq: Sequence, c: Clip, ctx: EvalCtx, canvas: Target, scale: float, mod: Mod) -> Layer | None:
        fxs = [e for e in c.effects if e.enabled and not e.post]
        if any(e.type in ("posterize_time", "stutter", "time_jitter", "boomerang") for e in fxs):
            from .builtin import warp_time

            ctx = EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": warp_time(fxs, ctx.t, lambda e: self.params(self.reg.get("effect", e.type), e.params, ctx))})
        zoom = self.max_scale(c)
        near = zoom * max(1.0, min(8.0, anim.max_abs(c.view.zoom, 1.0))) if c.view else zoom
        lay = self.source(seq, c, ctx, canvas, scale, near)
        if lay is None:
            return None
        pinned = lay if c.view and (c.view.top or c.view.bottom) and self.view(c, ctx) else None  # a recorded status bar does not zoom
        lay = self.look_in(c, ctx, lay, scale * zoom, keep=pinned is not None)
        crop = tuple(max(0.0, min(1.0, anim.num(v, ctx))) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom))
        radius = anim.num(c.radius, ctx) if c.device is None else 0.0  # a device has its own corners and edge
        bw = anim.num(c.border.width, ctx) if c.border and c.device is None else 0.0
        stage = any(crop) or radius > 0 or bw > 0 or bool(c.masks) or any(mod.wipe)
        extra: list[Effect] = []
        if mod.blur > 0.001:
            extra.append(Effect(type="gaussian_blur", params={"radius": mod.blur * 90 if c.kind not in ("text",) else mod.blur * 60}))
        fxs = [*fxs, *extra]
        if not (stage or fxs or mod.bright or c.device or pinned):
            return lay
        pad = lay.pad
        need = 0.0
        if c.device:
            from .devices import put_on, shell

            seen = (crop[0] * lay.w, crop[1] * lay.h, max(1.0, (1 - crop[0] - crop[2]) * lay.w), max(1.0, (1 - crop[1] - crop[3]) * lay.h))
            g = shell(c.device, seen[2], seen[3])
            need = max(0.0, 2 + max(g.left - seen[0], g.top - seen[1], g.right - (lay.w - seen[0] - seen[2]), g.bottom - (lay.h - seen[1] - seen[3])) - pad)
            lay = replace(lay, k=min(scale * zoom, 8192 / (max(lay.w, lay.h) + 2 * (pad + need))))  # as sharp as the canvas, also around a small recording
        for e in fxs:
            sp = self.reg.get("effect", e.type)
            if sp.expand and (not lay.opaque or sp.raw.get("always_expand") or radius > 0 or c.masks or c.device or any(crop)):
                need += self.expand(sp, e, ctx)
        need = min(need, max(seq.width, seq.height) * (0.6 if c.device is None else 1.2))
        tex = lay.tex
        off = abs(tex.w - (lay.w + 2 * pad) * lay.k) > 1.5 or abs(tex.h - (lay.h + 2 * pad) * lay.k) > 1.5
        if need > 0 or off or tex.fbo is None or tex.cached or pinned:
            grow = math.ceil(max(0.0, need))
            W, H = max(1, round((lay.w + 2 * (pad + grow)) * lay.k)), max(1, round((lay.h + 2 * (pad + grow)) * lay.k))

            def spread(src: Target, own: float) -> Target:
                buf = self.gpu.solid((0, 0, 0, 0), W, H)
                sx, sy = src.w / (lay.w + 2 * own), src.h / (lay.h + 2 * own)
                more = pad + grow - own
                # buffer px -> source texture px
                m = np.array([[sx / lay.k, 0, -more * sx], [0, sy / lay.k, -more * sy], [0, 0, 1]])
                if sx / lay.k > 1.2:
                    self.gpu.mipmaps(src)
                self.draw_place(buf, src, [m], (src.w, src.h), 1.0, False, cubic=c.device is not None and sx / lay.k < 0.95)
                self.gpu.release(src)
                return buf

            tex = spread(tex, pad)
            if pinned and c.view:
                still = spread(pinned.tex, pinned.pad)
                bars = ((pad + grow + c.view.top * lay.h) * lay.k / H, (pad + grow + (1 - c.view.bottom) * lay.h) * lay.k / H)
                both = self.gpu.draw(self.gpu.target(W, H), self.gpu.full_source("uniform vec2 bars;vec4 effect(vec2 uv){return uv.y<bars.x||uv.y>bars.y?texture(tex0,uv):texture(tex,uv);}"), {"bars": bars}, {"tex": tex, "tex0": still})
                self.gpu.release(tex, still)
                tex = both
            pad += grow
        if stage:
            iw, ih = lay.w + 2 * pad, lay.h + 2 * pad
            inner = (pad / iw, pad / ih, 1 - pad / iw, 1 - pad / ih)
            mk = self.masks(c.masks, tex, ctx, lay.k, seq, c, inner) if c.masks else None
            out = self.gpu.core(
                "shape_stage", self.gpu.target(tex.w, tex.h),
                {"crop": crop, "radius": radius * lay.k, "bw": bw * lay.k, "bcolor": anim.color(c.border.color, ctx) if c.border else (0.0, 0.0, 0.0, 0.0), "inner": inner, "hasMask": int(mk is not None), "wipe": mod.wipe, "wipeSoft": 0.0},
                {"tex": tex, "maskTex": mk or self.gpu.blank},
            )  # fmt: skip
            self.gpu.release(tex, mk)
            tex = out
        if c.device:
            tex = put_on(self.gpu, tex, c.device, ((pad + seen[0]) * lay.k, (pad + seen[1]) * lay.k, seen[2] * lay.k, seen[3] * lay.k), lay.k, (anim.color(c.device.top_color, ctx), anim.color(c.device.bottom_color, ctx)))
        if fxs:
            frac = pad

            def past(dt: float) -> Target | None:
                if ctx.t + dt < -0.5 / ctx.fps:
                    return None
                c2 = EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": ctx.t + dt, "T": ctx.T + dt})
                l2 = self.source(seq, c, c2, canvas, scale, near, lookback=True)
                if l2 is None:
                    return None
                l2 = self.look_in(c, c2, l2, scale * zoom)
                buf = self.gpu.solid((0, 0, 0, 0), tex.w, tex.h)
                sx, sy = l2.tex.w / (l2.w + 2 * l2.pad), l2.tex.h / (l2.h + 2 * l2.pad)
                g = frac - l2.pad
                self.draw_place(buf, l2.tex, [np.array([[sx / lay.k, 0, -g * sx], [0, sy / lay.k, -g * sy], [0, 0, 1]])], (l2.tex.w, l2.tex.h), 1.0, False)
                self.gpu.release(l2.tex)
                return buf

            iw, ih = lay.w + 2 * pad, lay.h + 2 * pad
            tex = self.effects(tex, fxs, ctx, lay.k, clip=c, seq=seq, past=past, inner=(pad / iw, pad / ih, 1 - pad / iw, 1 - pad / ih))
        if mod.bright:
            out = self.gpu.draw(self.gpu.target(tex.w, tex.h), self.gpu.full_source("uniform float b;vec4 effect(vec2 uv){vec4 c=texture(tex,uv);return vec4(mix(c.rgb,vec3(c.a),sat(b)),c.a);}"), {"b": mod.bright}, {"tex": tex})
            self.gpu.release(tex)
            tex = out
        if c.device:  # exactly as many canvas px as the buffer has, so that it can be laid on the pixel grid
            return Layer(tex, tex.w / lay.k - 2 * pad, tex.h / lay.k - 2 * pad, lay.k, pad)
        return Layer(tex, lay.w, lay.h, lay.k, pad, lay.opaque and pad == 0 and not stage)

    def view(self, c: Clip, ctx: EvalCtx) -> tuple[float, float, float] | None:
        """Zoom and centre of the picture inside the clip's box, or None when all of it shows."""
        if c.view is None:
            return None
        z, x, y = (anim.num(v, ctx) for v in (c.view.zoom, c.view.x, c.view.y))
        z = max(0.01, z)
        return None if abs(z - 1) < 1e-5 and abs(x - 0.5) < 1e-5 and abs(y - 0.5) < 1e-5 else (z, x, y)

    def look_in(self, c: Clip, ctx: EvalCtx, lay: Layer, want: float, keep: bool = False) -> Layer:
        """The part of the picture that ``view`` shows, filling the same box. keep: the whole picture is needed again."""
        v = self.view(c, ctx)
        if v is None:
            return lay
        z, x, y = v
        k = min(lay.k, max(want, 0.05), 8192 / max(lay.w, lay.h))
        out = self.gpu.solid((0, 0, 0, 0), max(1, round(lay.w * k)), max(1, round(lay.h * k)))
        size = (lay.w + 2 * lay.pad, lay.h + 2 * lay.pad)
        # buffer px -> box px -> px of the picture at scale 1
        gx, gy = lay.w / (out.w * z), lay.h / (out.h * z)
        inv = np.array([[gx, 0, (x - 0.5 / z) * lay.w + lay.pad], [0, gy, (y - 0.5 / z) * lay.h + lay.pad], [0, 0, 1.0]])
        shrink = lay.tex.w / size[0] * gx
        if shrink > 1.05 and (lay.tex.fbo is not None or lay.tex.cached):
            self.gpu.mipmaps(lay.tex)
        self.draw_place(out, lay.tex, [inv], size, 1.0, False, cubic=shrink < 0.95)
        if not keep:
            self.gpu.release(lay.tex)
        full = z >= 1 and 0.5 / z - 1e-6 <= x <= 1 - 0.5 / z + 1e-6 and 0.5 / z - 1e-6 <= y <= 1 - 0.5 / z + 1e-6
        return Layer(out, lay.w, lay.h, k, 0.0, lay.opaque and full)

    def max_scale(self, c: Clip) -> float:
        z = anim.max_abs(c.transform.scale, 1.0) if c.transform.scale != 1.0 else 1.0
        if c.anim_loop and "zoom" in c.anim_loop.type:
            z *= 1.2
        return max(0.05, min(6.0, z))

    def expand(self, sp: Spec, e: Effect, ctx: EvalCtx) -> float:
        if isinstance(sp.expand, (int, float)):
            return float(sp.expand)
        vals = self.params(sp, e.params, ctx, raw=True)
        nums = {k: float(v) for k, v in vals.items() if isinstance(v, (int, float))}
        return max(0.0, float(anim.eval_expr(sp.expand, EvalCtx(vars=nums), 0)))

    # ------------------------------------------------------------------ sources

    def source(self, seq: Sequence, c: Clip, ctx: EvalCtx, canvas: Target, scale: float, zoom: float, lookback: bool = False) -> Layer | None:
        """The clip's raw picture before crop, masks and effects."""
        k = c.kind
        if k in ("video", "image", "svg", "html") or (k == "null"):
            return self.media(seq, c, ctx, scale, zoom, lookback)
        if k == "adjustment":
            return Layer(self.gpu.copy(canvas), seq.width, seq.height, scale, 0.0, True)
        if k in ("text", "captions", "shape", "chart", "slide"):
            return self.vector(seq, c, ctx, scale * max(1.0 if zoom > 1 else 0.5, zoom))
        if k == "compare":
            from .compare import layer as both

            return both(self, seq, c, ctx, scale, zoom)
        w, h = self.box(c, ctx, seq, seq.width, seq.height)
        if k == "solid":
            col = anim.color(c.color, ctx)
            return Layer(self.gpu.solid(col, 8, 8), w, h, min(scale, 1.0), 0.0, col[3] >= 0.999)
        W, H = max(1, round(w * scale * min(zoom, 2))), max(1, round(h * scale * min(zoom, 2)))
        if k == "gradient":
            g = c.gradient
            if g is None:
                raise UserError(f"Clip {c.id}: kind 'gradient' needs a gradient")
            return Layer(self.gradient(W, H, g.colors, g.type, anim.num(g.angle, ctx), g.stops, g.center, g.radius), w, h, W / w, 0.0, all(parse_color(x)[3] >= 0.999 for x in g.colors))
        if k == "generator":
            assert c.generator
            px, vals = W / w, c.generator.params
            if c.drawn:  # its clock goes on after a cut; keyframes count from the clip's start
                vals = {n: anim.shift(v, ctx.gone) for n, v in vals.items()}
                ctx = EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": ctx.own, "dur": ctx.span})
            pad = math.ceil(self.generator_pad(c.generator.type, vals, ctx) * px) / px
            return Layer(self.generate(c.generator.type, vals, c.generator.code, W, H, ctx, px, pad), w, h, px, pad)
        if k == "sequence":
            sub = self.doc.seq(c.sequence)
            if sub.id == seq.id:
                raise UserError("A sequence cannot contain itself")
            st = source_time(c, ctx.t, sub.end() or None)
            was, self._shift = self._shift, self._shift + ctx.T - st
            try:
                tex = self.sequence(sub, st, min(2.0, scale * min(zoom, 2) * self.fit_scale(c, ctx, seq, sub.width, sub.height)), transparent=parse_color(sub.background)[3] < 1 or sub.background.lower() == "#000000")
            finally:
                self._shift = was
            w, h = self.box(c, ctx, seq, sub.width, sub.height)
            return Layer(tex, w, h, tex.w / w)
        return None

    def fit_scale(self, c: Clip, ctx: EvalCtx, seq: Sequence, mw: float, mh: float) -> float:
        w, _ = self.box(c, ctx, seq, mw, mh)
        return w / mw

    def box(self, c: Clip, ctx: EvalCtx, seq: Sequence, mw: float, mh: float) -> tuple[float, float]:
        """Size on the canvas at scale 1."""
        if c.size is not None:
            v = anim.evaluate(c.size, ctx)
            v = v if isinstance(v, (list, tuple)) else [v, None]
            w = None if v[0] is None else anim.num(v[0], ctx, seq.width)
            h = None if len(v) < 2 or v[1] is None else anim.num(v[1], ctx, seq.height)
            if w is None and h is None:
                return mw, mh
            if w is None:
                w = (h or 1) * mw / mh
            if h is None:
                h = w * mh / mw
            return max(1.0, w), max(1.0, h)
        if c.fit == "none":
            return mw, mh
        if c.fit == "fill":
            return seq.width, seq.height
        f = (min if c.fit == "contain" else max)(seq.width / mw, seq.height / mh)
        return mw * f, mh * f

    def media(self, seq: Sequence, c: Clip, ctx: EvalCtx, scale: float, zoom: float, lookback: bool) -> Layer | None:
        if c.kind == "html":
            from .html import ensure_html

            if c.drawn:  # the same page as before the cut, from where it was
                c = c.model_copy(update={"src_in": c.src_in + ctx.gone, "duration": max(ctx.whole, ctx.gone + c.duration)})
            asset = ensure_html(c, seq, doc=self.doc)
        else:
            if not c.asset:
                raise UserError(f"Clip {c.id} ({c.kind}) has no asset")
            asset = self.doc.asset(c.asset)
            if asset.kind == "lottie":
                from .html import ensure_html

                asset = ensure_html(c.model_copy(update={"kind": "html", "html": HtmlSpec(lottie={"path": asset.path})}), seq)
        w, h = self.box(c, ctx, seq, asset.width or seq.width, asset.height or seq.height)
        want = scale * zoom
        if asset.kind == "svg":
            W, H = min(8192, max(1, round(w * want))), min(8192, max(1, round(h * want)))
            return Layer(self.drawing(asset, W, H), w, h, W / w)
        if asset.kind == "image":
            tex = self.image(asset, w * want, h * want)
            return Layer(tex, w, h, min(max(tex.w / w, scale), want), 0.0, not asset.has_alpha)
        tex = self.video(asset, c, ctx, lookback)
        if tex is None:
            return None
        return Layer(tex, w, h, min(max(tex.w / w, scale), want), 0.0, not asset.has_alpha)

    def image(self, asset: Asset, w: float, h: float) -> Target:
        """A picture with its private places covered."""
        a = shown(self.doc, asset)
        return self.under_covers(a, self.still(a, w, h))

    def drawing(self, asset: Asset, w: int, h: int) -> Target:
        """A vector drawing in this size, with its private places covered."""
        a = shown(self.doc, asset)
        key = ("svg", a.path, a.mtime, w, h)
        if key not in self.gpu.uploads:
            from .shapes import render_svg

            self.gpu.upload(render_svg(a.path, w, h), key)
        return self.under_covers(a, self.gpu.uploads[key])

    def under_covers(self, a: Shown, tex: Target) -> Target:
        """A picture that does not move, with its covers; kept as long as neither changes."""
        if not a.covers:
            return tex
        key = ("covered", a.path, a.mtime, tex.w, tex.h, covers.stamp(a.covers))
        if key not in self.gpu.uploads:
            out = covers.cover(self.gpu, tex, a.covers, 0.0)
            if out is tex:
                return tex
            self.gpu.mipmaps(out)
            self.gpu.keep(out, key)
        self.gpu.uploads.move_to_end(key)
        return self.gpu.uploads[key]

    def still(self, asset: Shown, w: float, h: float) -> Target:
        """The picture in a size that is large enough. What is private is gone before it is made smaller; under_covers then gives the covers their soft rim."""
        side = min(self.gpu.max_size, max(asset.width, asset.height, 1))
        need = max(w * 1.5, h * 1.5, 256)
        level = side
        while level / 2 >= need:
            level //= 2
        space = asset.color.get("space", "auto") if asset.color else "auto"
        alpha = asset.interpret.get("alpha", "straight")
        key = ("img", asset.path, asset.mtime, level, space, alpha, covers.stamp(asset.covers))
        if key not in self.gpu.uploads:
            a = picture(asset, level if level < max(asset.width, asset.height) else None).copy()
            if alpha == "ignore":
                a[..., 3] = 1.0
            if space not in ("auto", "srgb", "rec709"):
                t0 = self.gpu.upload(a)
                out = self.gpu.draw(self.gpu.target(t0.w, t0.h), self.yuv_source, {"kind": 2, "hasA": 1, "premul": int(alpha == "premultiplied"), "rotation": 0, "space": SPACES.get(space, 0), "depthMul": 1.0, "hdrOut": int(self.hdr)}, {"P0": t0})
                self.gpu.release(t0)
                self.gpu.mipmaps(out)
                return self.gpu.keep(out, key)
            if alpha != "premultiplied":
                a[..., :3] *= a[..., 3:]
            deep = asset.info.get("raw") or asset.info.get("hdr") or asset.info.get("mode", "").startswith("I")
            t = self.gpu.upload(a if deep else (a * 255 + 0.5).astype(np.uint8), key)
            self.gpu.mipmaps(t)
        self.gpu.uploads.move_to_end(key)
        return self.gpu.uploads[key]

    def video(self, asset: Asset, c: Clip, ctx: EvalCtx, lookback: bool = False) -> Target | None:
        asset = shown(self.doc, asset)
        fps = asset.fps or 30.0
        st = source_time(c, ctx.t, asset.duration or None, 1 / fps)
        rev = c.retime.reverse
        reader = self.readers.get(asset.path, c.id, cache=48 if rev or lookback else 12)
        f = reader.frame(st)
        mode = c.retime.sampling
        if mode != "nearest" and c.retime.freeze is None:
            base = (f.pts - reader.start_pts) * reader.tb if f.pts is not None else st
            frac = (st - base) * fps
            sp = abs(speed_at(c, ctx.t))
            if 0.02 < frac < 0.98 and (sp * fps < ctx.fps * 0.999 or mode == "blend"):
                g = reader.frame(base + 1.0 / fps)
                if g is not f and g.pts != f.pts:
                    a, b = self.frame_of(f, asset, reader), self.frame_of(g, asset, reader)
                    if mode == "blend":
                        out = self.gpu.draw(self.gpu.target(a.w, a.h), self.gpu.full_source("uniform sampler2D B;uniform float k;vec4 effect(vec2 uv){return mix(texture(tex,uv),texture(B,uv),k);}"), {"k": frac}, {"tex": a, "B": b})
                    else:
                        out = self.flow(asset, f, g, a, b, frac, reader)
                    self.gpu.release(a, b)
                    return out
        return self.frame_of(f, asset, reader)

    def frame_of(self, f: Any, asset: Shown, reader: Any) -> Target:
        """A frame of a file with its private places covered, before anything else is done with it."""
        tex = self.planes(f, asset)
        if not asset.covers:
            return tex
        out = covers.cover(self.gpu, tex, asset.covers, float((f.pts or 0) - reader.start_pts) * float(reader.tb))
        if out is not tex:
            self.gpu.release(tex)
        return out

    def flow(self, asset: Shown, f: Any, g: Any, a: Target, b: Target, frac: float, reader: Any) -> Target:
        """Motion-compensated in-between frame from dense optical flow."""
        import cv2

        key = ("flow", asset.path, f.pts, g.pts, covers.stamp(asset.covers))
        if key not in self.gpu.uploads:
            # what moves below a cover must not move the cover, so then the covered frames are compared
            seen = [cv2.cvtColor(upright(x, asset, reader), cv2.COLOR_RGBA2GRAY) if asset.covers else x.to_ndarray(format="gray") for x in (f, g)]
            fh, fw = seen[0].shape
            size = (min(640, fw), max(2, round(min(640, fw) * fh / fw)))
            ga, gb = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in seen)
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            sc = np.array([1 / size[0], 1 / size[1]], np.float32)
            f01, f10 = dis.calc(ga, gb, None) * sc, dis.calc(gb, ga, None) * sc
            rot = 0 if asset.covers else asset.rotation
            if rot:
                f01, f10 = (_rot_flow(x, rot) for x in (f01, f10))
            self.gpu.upload(np.dstack([f01, f10]).astype(np.float32), key)
        fl = self.gpu.uploads[key]
        src = core_blocks("core/misc.glsl")["flowwarp"].replace("uniform sampler2D F01; uniform sampler2D F10;", "uniform sampler2D FL;").replace("texture(F01,", "FA(").replace("texture(F10,", "FB(")
        src = src.replace("vec4 effect", "vec4 FA(vec2 p){return vec4(texture(FL,p).rg,0,0);}vec4 FB(vec2 p){return vec4(texture(FL,p).ba,0,0);}\nvec4 effect")
        return self.gpu.draw(self.gpu.target(a.w, a.h), self.gpu.full_source(src), {"k": frac}, {"tex": a, "B": b, "FL": fl})

    def planes(self, f: Any, asset: Asset) -> Target:
        p = Planes(f)
        rot = p.rotation or asset.rotation % 360  # anticlockwise, as FFmpeg says it and the shader takes it
        w, h = p.size
        if asset.info.get("sar"):
            w = round(w * float(asset.info["sar"]))
        if rot in (90, 270):
            w, h = h, w
        lim = self.gpu.max_size
        out = self.gpu.target(min(w, lim), min(h, lim))
        tx = {f"P{i}": self.gpu.upload(a) for i, a in enumerate(p.planes)}
        mul = 1.0
        if p.bits > 8 and p.kind != "rgb":
            mul = 65535.0 / 65472.0 if p.msb else 65535.0 / ((1 << p.bits) - 1)
        space = (asset.color or {}).get("space", "auto")
        if space == "auto":
            space = {16: "pq", 18: "hlg"}.get(p.trc, "rec709")
            if space == "rec709" and p.prim == 9:
                space = "rec2020"
            elif space == "rec709" and p.prim in (11, 12):
                space = "p3"
        self.gpu.draw(
            out, self.yuv_source,
            {"kind": {"yuv": 0, "nv": 1, "rgb": 2}[p.kind], "depthMul": mul, "full": int(p.full), "matrix_": {"601": 0, "709": 1, "2020": 2}[p.matrix], "hasA": int(p.alpha and asset.interpret.get("alpha") != "ignore"), "premul": int(asset.interpret.get("alpha") == "premultiplied"), "rotation": rot, "space": SPACES.get(space, 0), "hdrOut": int(self.hdr)},
            tx,
        )  # fmt: skip
        self.gpu.release(*tx.values())
        return out

    def vector(self, seq: Sequence, c: Clip, ctx: EvalCtx, k: float) -> Layer | None:
        from . import shapes, text

        if c.kind == "captions":
            from ..library.captions import render_captions

            got = render_captions(self.doc, seq, c, ctx, k, self._captions, self.caption_spot(seq, c, ctx.T))
            if got is None:
                return None
            arr, w, h, pad = got
            return Layer(self.gpu.upload(arr), w, h, arr.shape[1] / (w + 2 * pad), pad)
        if c.kind == "chart" and c.chart:
            from . import charts

            still = charts.settled(c.chart, ctx)
            key = ("chart", json.dumps(c.chart.model_dump(mode="json"), sort_keys=True), json.dumps(c.size), round(k, 4), seq.width, seq.height)
            if not still or key not in self.gpu.uploads:
                arr, w, h, pad = charts.render_chart(c.chart, ctx, k, *charts.place_of(c.size, seq.width, seq.height, ctx), min(seq.width, seq.height) / 1080)
                t = self.gpu.upload(arr, key if still else None)
                self._dims[key] = (w, h, pad)
            else:
                t = self.gpu.uploads[key]
            w, h, pad = self._dims[key]
            return Layer(t, w, h, t.w / (w + 2 * pad), pad)
        if c.kind == "slide" and c.slide:
            from . import slides

            still = slides.settled(c.slide, ctx)
            key = ("slide", json.dumps(c.slide.model_dump(mode="json"), sort_keys=True), json.dumps(c.size), round(k, 4), seq.width, seq.height)
            if not still or key not in self.gpu.uploads:
                w, h = (seq.width, seq.height) if c.size is None else self.box(c, ctx, seq, seq.width, seq.height)
                t = self.gpu.upload(slides.render_slide(c.slide, ctx, k, w, h, min(seq.width, seq.height) / 1080), key if still else None)
                self._dims[key] = (w, h, 0.0)
            else:
                t = self.gpu.uploads[key]
            w, h, pad = self._dims[key]
            return Layer(t, w, h, t.w / w, pad)
        unit = self._unit(c) if c.kind == "text" else "all"
        spec = c.text if c.kind == "text" else c.shape
        assert spec is not None
        key: Any = None
        st = self._static.get(c.id)
        if st is None:
            st = is_static(spec.model_dump(mode="json", exclude_none=True))
            if c.kind == "text" and c.text and (c.text.counter or c.text.typewriter or c.text.texture or c.text.live is not None):
                st = False
            if c.kind == "shape" and c.shape and (c.shape.wiggle or c.shape.sketch):
                st = False
            self._static[c.id] = st
        animating = unit != "all"
        if animating and c.anim_loop is None:
            in_live = c.anim_in is not None and ctx.t < c.anim_in.delay + c.anim_in.duration
            out_live = c.anim_out is not None and ctx.t > ctx.dur - c.anim_out.delay - c.anim_out.duration
            animating = in_live or out_live
        if st and not animating:
            key = (c.kind, json.dumps(spec.model_dump(mode="json", exclude_defaults=True), sort_keys=True), round(k, 4), seq.width, seq.height, unit != "all")
        if key is not None and key in self.gpu.uploads:
            t = self.gpu.uploads[key]
            w, h, pad = self._dims[key]
            return Layer(t, w, h, t.w / (w + 2 * pad), pad)
        if c.kind == "shape":
            assert c.shape
            arr, w, h, pad = shapes.render_shape(c.shape, ctx, k)
        else:
            assert c.text
            mods = None
            words = None
            if c.text.live is not None:
                from .burnin import words as fill

                words = fill(self.doc, seq, c, ctx.T)
            if unit != "all":
                lay = text.layout_text(c.text, ctx, text.current_text(c.text, ctx) if words is None else words)
                n = lay.counts.get(unit, 1)
                rows = lay

                def mods(i: int) -> Mod:
                    m = clip_mod((c.anim_in, c.anim_out, c.anim_loop), ctx, i, n)
                    return Mod(m.x, m.y, m.sx, m.sy, m.rot, m.opacity, m.blur * rows.size, m.skew, m.rx, m.ry, m.color, m.bright, m.wipe, m.box) if m.blur else m

            texture = self._text_texture(c, ctx, k) if c.text.texture else None
            arr, w, h, pad = text.render_text(c.text, ctx, k, mods, unit, texture, words)
        t = self.gpu.upload(arr, key)
        if key is not None:
            self._dims[key] = (w, h, pad)
        return Layer(t, w, h, arr.shape[1] / (w + 2 * pad), pad)

    @property
    def _dims(self) -> dict[Any, tuple[float, float, float]]:
        """Sizes of cached vector layers; kept on the GPU object because its textures outlive a renderer."""
        d = getattr(self.gpu, "vector_dims", None)
        if d is None:
            d = self.gpu.vector_dims = {}  # type: ignore[attr-defined]
        return d

    def _text_texture(self, c: Clip, ctx: EvalCtx, k: float) -> Any:
        import skia

        from . import text

        assert c.text and c.text.texture
        asset = shown(self.doc, self.doc.asset(c.text.texture))
        if asset.kind in ("image", "svg"):
            a = (picture(asset, 2048) * 255).astype(np.uint8)
        else:
            key = (asset.path, c.id)
            if key not in self.films:
                while len(self.films) > 3:
                    self.films.pop(next(iter(self.films))).close()
                self.films[key] = Film(asset)
            self.films[key].a = asset  # its covers may have changed
            a = self.films[key].frame(ctx.t % max(0.1, asset.duration))
        lay = text.layout_text(c.text, ctx)
        im = skia.Image.fromarray(np.ascontiguousarray(a), skia.kRGBA_8888_ColorType)
        z = max(lay.w / a.shape[1], lay.h / a.shape[0])
        m = skia.Matrix()
        m.setScale(z, z)
        m.postTranslate((lay.w - a.shape[1] * z) / 2, (lay.h - a.shape[0] * z) / 2)
        return im.makeShader(skia.TileMode.kClamp, skia.TileMode.kClamp, skia.SamplingOptions(skia.FilterMode.kLinear), m)

    def caption_spot(self, seq: Sequence, c: Clip, T: float) -> Any:
        """Where captions that keep to a face stand now, or None. The place is chosen once for a page, from the face as it is on average while the page
        is on screen; then it rides with the camera, not with every nod."""
        from ..library import captions as cap

        assert c.captions
        pg, s = cap.page_at(self.doc, seq, c, T, self._captions)
        if pg is None or s.get("beside") != "face":
            return None
        spots = self._captions.setdefault((seq.id, c.id, "spots"), {})
        ref = min(seq.width, seq.height) / 1080 * (s["size_wide"] if seq.width > seq.height else 1.0)
        if pg.start not in spots:
            spots[pg.start] = None
            at = min(max(pg.start + 0.05, 0.0), max(0.0, seq.end() - 0.01))
            if seen := self._speaker(seq, at):
                tr, host, tid = seen
                box = self._face(host, tid, at, pg.end)
                if (side := spots.get((host.id, "side"))) is None:  # one side for a whole shot: captions that jump from side to side are no help
                    every = [q for q in self._captions[seq.id, c.id][0] if q.end > host.start and q.start < host.end]
                    wide = [self._on_canvas(seq, tr, host, self._face(host, tid, q.start, q.end), min(max(q.start, host.start), host.end - 1e-3)) for q in every]
                    side = spots[host.id, "side"] = cap.side_of((min(q[0] for q in wide), min(q[1] for q in wide), max(q[2] for q in wide), max(q[3] for q in wide)), seq, max(cap.widest(q.words, s, ref) for q in every)) if every else "below"
                spots[pg.start] = (tr, host, box, side)
        if spots[pg.start] is None:
            return None
        tr, host, box, side = spots[pg.start]
        t = min(max(T, host.start), host.end - 1e-3)
        spot = cap.spot_for(side, self._on_canvas(seq, tr, host, box, t), seq, s["size"] * ref)
        cx = self.clip_ctx(seq, host, t)
        left, top, right, bottom = (anim.num(v, cx) for v in (host.crop.left, host.crop.top, host.crop.right, host.crop.bottom))
        if bottom > 0.001:  # a speaker in a window keeps the words inside it
            spot.y = min(spot.y, self._on_canvas(seq, tr, host, (left, top, 1 - right, 1 - bottom), t)[3] - s["size"] * ref * 1.1)
        if (pg.start, "width") not in spots:  # lines break once, not again with every step of the camera, and the same whichever frame is drawn first
            spots[pg.start, "width"] = cap.spot_for(side, self._on_canvas(seq, tr, host, box, min(max(pg.start, host.start), host.end - 1e-3)), seq, s["size"] * ref).width
        spot.width = spots[pg.start, "width"]
        return spot

    def _face(self, host: Clip, tid: str, a: float, b: float) -> tuple[float, float, float, float]:
        """The face in the clip's picture (0..1) as it mostly is between two sequence times."""
        rows = [q for q in (self.track_sample(tid, source_time(host, min(max(a + (b - a) * i / 6, host.start), host.end - 1e-3) - host.start)) for i in range(7)) if q]
        x, y, w, h = (float(np.median([q[f] for q in rows])) for f in ("x", "y", "w", "h"))
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2

    def _speaker(self, seq: Sequence, T: float) -> tuple[Track, Clip, str] | None:
        """The clip on screen that shows a tracked face, and the track of the largest one."""
        for tr in seq.tracks:
            for q in tr.clips if tr.type == "video" and not tr.hidden else []:
                if not (q.enabled and q.asset and q.start - 1e-6 <= T < q.end):
                    continue
                best, size = None, 0.0
                for tid, d in self.doc.tracks_data.items():
                    if d.get("kind") == "face" and q.asset in (d.get("asset"), *d.get("copies", ())) and d.get("t") and d["t"][0] - 0.2 <= source_time(q, T - q.start) <= d["t"][-1] + 0.2:
                        s = self.track_sample(tid, source_time(q, T - q.start))
                        if s and s["w"] > size:
                            best, size = tid, s["w"]
                if best:
                    return tr, q, best
        return None

    def _on_canvas(self, seq: Sequence, tr: Track, c: Clip, box: tuple[float, float, float, float], T: float) -> tuple[float, float, float, float]:
        """A box in a clip's picture (0..1) as it stands on the canvas at a moment."""
        ctx = self.clip_ctx(seq, c, T)
        asset = self.doc.asset(c.asset) if c.asset else None
        w, h = self.box(c, ctx, seq, (asset.width if asset else 0) or seq.width, (asset.height if asset else 0) or seq.height)
        m = self.matrix(seq, tr, c, ctx, w, h, NEUTRAL)
        z, vx, vy = self.view(c, ctx) or (1.0, 0.5, 0.5)
        pts = [m @ np.array([((x - vx) * z + 0.5) * w, ((y - vy) * z + 0.5) * h, 1.0]) for x in (box[0], box[2]) for y in (box[1], box[3])]
        xs, ys = [float(p[0] / p[2]) for p in pts], [float(p[1] / p[2]) for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    def gradient(self, W: int, H: int, colors: list[str], kind: str, angle: float, stops: list[float] | None = None, center: list[float] | None = None, radius: float = 0.7) -> Target:
        cols = [parse_color(x) for x in colors][:8]
        n = len(cols)
        st = stops if stops and len(stops) == n else [i / max(1, n - 1) for i in range(n)]
        ca = np.zeros((8, 4), np.float32)
        ca[:n] = cols
        sa = np.ones(8, np.float32)
        sa[:n] = st
        return self.gpu.core("gradient", self.gpu.target(W, H), {"colors": ca, "stops": sa, "n": n, "gtype": {"linear": 0, "radial": 1, "sweep": 2}[kind], "angle": float(angle), "center": tuple(center or (0.5, 0.5)), "radius": radius}, {})

    def generator_pad(self, gid: str, params: dict[str, Any], ctx: EvalCtx) -> float:
        """Canvas px a generator draws outside its box, for glows and the like."""
        spec = self.reg.generators.get(gid)
        if spec is None or not spec.expand:
            return 0.0
        return min(400.0, self.expand(spec, Effect(type=gid, params=params), ctx))

    def generate(self, gid: str, params: dict[str, Any], code: str | None, W: int, H: int, ctx: EvalCtx, k: float, pad: float = 0.0) -> Target:
        """W and H are the box in px; the result is larger by ``pad`` canvas px on every side."""
        if gid == "glsl":
            from .registry import build
            from .sound import inline

            spec = build("generator", {"id": "glsl", "params": {}, **inline(code or "")}, code or "vec4 generate(vec2 uv){return vec4(uv,0.,1.);}")
        else:
            spec = self.reg.get("generator", gid)
        vals = resolve_params(spec, params)
        if spec.fn:
            return spec.fn(self, W, H, vals if spec.raw.get("moving") else {n: anim.evaluate(v, ctx) for n, v in vals.items()}, ctx, k)
        un, tx = self.uniforms(spec, vals, ctx, k)
        q = round(pad * k)
        fw, fh = W + 2 * q, H + 2 * q
        un["content"] = (q / fw, q / fh, 1 - q / fw, 1 - q / fh)
        heard = self.listen(spec, vals, ctx, un) if spec.raw.get("sound") else {}
        raw = self.gpu.draw(self.gpu.target(fw, fh), self.gpu.full_source(spec.source, "generate"), un, {**tx, **heard})
        self.gpu.release(*heard.values())
        glow = spec.raw.get("glow")
        return self.halo(raw, anim.num(vals[glow[0]], ctx), anim.num(vals[glow[1]], ctx) * k) if glow else raw

    def halo(self, t: Target, amount: float, size: float) -> Target:
        """A soft light around what is drawn. Consumes ``t``."""
        if amount <= 0.001 or size < 0.5:
            return t
        near, far = self.gpu.blur(t, size / 5), self.gpu.blur(t, size / 2)
        src = "uniform sampler2D A,B;uniform float k;vec4 effect(vec2 uv){vec4 c=S(uv),h=(texture(A,uv)*.55+texture(B,uv)*.9)*k;return c+sat(h)*(1.-c.a);}"
        out = self.gpu.draw(self.gpu.target(t.w, t.h), self.gpu.full_source(src), {"k": amount}, {"tex": t, "A": near, "B": far})
        self.gpu.release(t, near, far)
        return out

    def listen(self, spec: Spec, vals: dict[str, Any], ctx: EvalCtx, un: dict[str, Any]) -> dict[str, Target]:
        """This moment's spectrum and wave as small textures, for generators that show the sound."""
        from . import sound

        T = ctx.T
        if isinstance(self._audio, sound.Hearing) and self._nest:
            (seq, off), root = self._nest[-1], self._nest[0][0]
            name, own, _ = sound.pick(seq, root, vals["source"])
            snd = self._audio.sounds[name]
            if own is not seq:
                T += off
        elif self._audio is None:
            snd = sound.Sound(np.zeros(1, np.int16))
        else:
            snd, T = sound.example(), 2 + T % 4  # catalogue pictures
        p = {n: anim.evaluate(v, ctx) for n, v in vals.items()}
        want = spec.raw["sound"]
        count = lambda q: max(2, min(1024, int(p[q] if isinstance(q, str) else q)))  # noqa: E731
        win = float(p[want["window"]]) if want.get("window") else 0.0
        out: dict[str, Target] = {}
        if "bands" in want:
            a = snd.bands(T, count(want["bands"]), p)
            un["nbands"] = len(a)
            out["bandTex"] = self.gpu.upload(a.astype(np.float32)[None])
        if "envelope" in want:
            n = count(want["envelope"])
            whole = win <= 0  # the clip's whole length, standing still
            a, move = snd.envelope(T - ctx.t if whole else T - win / 2, max(0.05, ctx.dur if whole else win), n, float(p["boost"]))
            un |= {"nwave": len(a), "waveShift": move, "head": min(1.0, max(0.0, ctx.t / max(0.05, ctx.dur))) if whole else 0.5}
            out["waveTex"] = self.gpu.upload(a.astype(np.float32)[None])
        elif "samples" in want:
            a = snd.samples(T, max(0.002, win or 0.04), count(want["samples"]), float(p["boost"]))
            un |= {"nwave": len(a), "waveShift": 0.0}
            out["waveTex"] = self.gpu.upload(a[None])
        return out

    # ------------------------------------------------------------------ effects

    def params(self, spec: Spec, given: dict[str, Any], ctx: EvalCtx, raw: bool = False) -> dict[str, Any]:
        out = {}
        for n, v in resolve_params(spec, given).items():
            p = spec.params[n]
            x = anim.evaluate(v, ctx)
            if p["type"] == "enum" and isinstance(x, str):
                if x not in p["options"]:
                    raise UserError(f"{spec.id}.{n}: {x!r} is not an option", f"Options: {', '.join(p['options'])}")
                x = p["options"].index(x)
            elif p["type"] == "color" and x is not None and not raw:
                x = parse_color(x)
            elif p["type"] == "bool":
                x = int(bool(x))
            out[n] = x
        return out

    def uniforms(self, spec: Spec, vals: dict[str, Any], ctx: EvalCtx, k: float) -> tuple[dict[str, Any], dict[str, Any]]:
        ev = self.params(spec, vals, ctx)
        un: dict[str, Any] = {
            "uscale": float(k), "time": float(ctx.t), "dur": float(ctx.dur), "progress": float(max(0.0, min(1.0, ctx.t / ctx.dur))) if ctx.dur else 0.0,
            "T": float(ctx.T), "seed": float(ctx.seed), "frame": int(round(ctx.T * ctx.fps)), "passes": 1, "pass_": 0,
        }  # fmt: skip
        tx: dict[str, Any] = {}
        for n, x in ev.items():
            p = spec.params[n]
            t = p["type"]
            if t == "curve":
                tx[f"p_{n}"] = self.curve(x, ctx) if x else self.gpu.blank
                un[f"has_{n}"] = int(bool(x))
                continue
            if t == "asset":
                if x and not p.get("raw"):
                    tx[f"p_{n}"] = self.param_asset(str(x), ctx, f"{spec.id}.{n}")
                    un[f"has_{n}"] = 1
                else:
                    tx[f"p_{n}"] = self.gpu.blank
                    un[f"has_{n}"] = 0
                continue
            try:
                if t in ("float", "angle"):
                    x = float(x) * (k if p.get("unit") == "px" else 1.0)
                elif t in ("int", "bool", "enum"):
                    x = int(round(float(x)))
                elif t == "vec2":
                    x = tuple(float(q) * (k if p.get("unit") == "px" else 1.0) for q in (x if isinstance(x, (list, tuple)) else (x, x)))
                elif t == "color":
                    x = tuple(float(q) for q in x)
            except (TypeError, ValueError):
                raise UserError(f"{spec.id}.{n}: cannot use {x!r} as {t}") from None
            un[f"p_{n}"] = x
        return un, tx

    def curve(self, pts: Any, ctx: EvalCtx) -> Target:
        """Monotone curve through [[x, y], ...] as a 1024-px lookup texture."""
        from scipy.interpolate import PchipInterpolator

        try:
            q = sorted((float(anim.evaluate(a, ctx)), float(anim.evaluate(b, ctx))) for a, b in pts)
        except (TypeError, ValueError):
            raise UserError(f"A curve is a list of [x, y] points in 0..1, got {pts!r}") from None
        xs, ys = [a for a, _ in q], [b for _, b in q]
        key = ("curve", tuple(q))
        if key not in self.gpu.uploads:
            if len(set(xs)) != len(xs):
                raise UserError("Curve points must have different x values")
            grid = np.linspace(0, 1, 1024)
            y = np.full(1024, ys[0]) if len(q) == 1 else PchipInterpolator(xs, ys, extrapolate=False)(np.clip(grid, xs[0], xs[-1]))
            self.gpu.upload(y.astype(np.float32).reshape(1, 1024, 1), key)
        return self.gpu.uploads[key]

    def param_asset(self, ref: str, ctx: EvalCtx, user: str) -> Target:
        a = self.doc.assets.get(ref) or next((q for q in self.doc.assets.values() if q.name == ref), None)
        if a is None:
            from ..media.probe import probe

            a = probe(ref)
        if a.kind == "image":
            return self.image(a, 4096, 4096)
        if a.kind == "svg":
            k = 2048 / max(a.width, a.height, 1)
            return self.drawing(a, max(1, round(a.width * k)), max(1, round(a.height * k)))
        c = Clip(kind="video", asset=a.id, duration=max(0.1, ctx.dur))
        c.id = f"{user}:{a.path}"
        c.retime.loop = True
        t = self.video(a, c, ctx)
        return t or self.gpu.blank

    def inputs(self, spec: Spec, vals: dict[str, Any], ctx: EvalCtx, k: float, srcs: dict[str, Target], un: dict[str, Any], tx: dict[str, Any]) -> list[Target]:
        tmp: list[Target] = []
        if not spec.inputs:
            return tmp
        ev = self.params(spec, vals, ctx, raw=True)
        nums = {n: float(v) for n, v in ev.items() if isinstance(v, (int, float))}
        nums["progress_"] = float(un.get("progress", 0.0))
        for name, d in spec.inputs.items():
            src = srcs[d.get("from", "tex")]
            if d.get("pre"):
                q = self.gpu.target(src.w, src.h)
                body = spec.source.replace("vec4 effect(", "vec4 effect_(") if spec.entry == "effect" else spec.source
                fn = d["pre"] if isinstance(d["pre"], str) else "prefilter"
                self.gpu.draw(q, self.gpu.full_source(_strip_inputs(body, spec), fn), un, {**tx, "tex": src, "tex0": src})
                tmp.append(q)
                src = q
            r = float(anim.eval_expr(str(d.get("radius", 10)), EvalCtx(t=ctx.t, dur=ctx.dur, vars=nums), 0)) * k / 2
            ry = float(anim.eval_expr(str(d["radius_y"]), EvalCtx(vars=nums), 0)) * k / 2 if "radius_y" in d else None
            b = self.gpu.blur(src, max(0.0, r), ry)
            if d.get("mips"):
                self.gpu.mipmaps(b)
            tmp.append(b)
            tx[name] = b
        return tmp

    def effects(self, tex: Target, fxs: list[Effect], ctx: EvalCtx, k: float, clip: Clip | None = None, seq: Sequence | None = None, past: Any = None, inner: tuple[float, ...] = (0.0, 0.0, 1.0, 1.0)) -> Target:
        """Run a stack. Consumes ``tex``."""
        for e in fxs:
            if not e.enabled or (e.start is not None and ctx.t < e.start) or (e.end is not None and ctx.t > e.end):
                continue
            if e.type == "glsl":
                from .registry import build

                code = str(e.params.get("code", ""))
                spec = build("effect", {"id": "glsl", "params": e.params.get("uniforms", {})}, code)
                given = {n: v for n, v in e.params.items() if n not in ("code", "uniforms")}
            else:
                spec = self.reg.get("effect", e.type)
                given = e.params
            if spec.raw.get("time"):
                continue
            amount = max(0.0, min(1.0, anim.num(e.mix, ctx)))
            if amount <= 0:
                continue
            lctx = ctx
            if e.start:
                lctx = EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": ctx.t - e.start, "dur": (e.end or ctx.dur) - e.start})
            out = self.effect(spec, given, tex, lctx, k, past, inner)
            if amount < 1 or e.masks:
                mk = self.masks(e.masks, tex, ctx, k, seq, clip, inner) if e.masks else None
                mixed = self.gpu.core("mixmask", self.gpu.target(tex.w, tex.h), {"amount": amount, "hasMask": int(mk is not None)}, {"tex": out, "tex0": tex, "maskTex": mk or self.gpu.blank})
                self.gpu.release(out, mk)
                out = mixed
            self.gpu.release(tex)
            tex = out
        return tex

    def effect(self, spec: Spec, given: dict[str, Any], tex: Target, ctx: EvalCtx, k: float, past: Any = None, inner: tuple[float, ...] = (0.0, 0.0, 1.0, 1.0)) -> Target:
        vals = resolve_params(spec, given)
        if spec.fn:
            ev = self.params(spec, vals, ctx)
            for n, p in spec.params.items():
                if p.get("unit") == "px" and isinstance(ev[n], (int, float)):
                    ev[n] = ev[n] * k
            return spec.fn(FxCall(self, self.gpu, tex, ev, ctx, k, past))
        un, tx = self.uniforms(spec, vals, ctx, k)
        un["content"] = tuple(float(q) for q in inner)
        tmp = self.inputs(spec, vals, ctx, k, {"tex": tex}, un, tx)
        n = spec.passes
        if isinstance(n, str):
            nums = {q: float(v) for q, v in self.params(spec, vals, ctx, raw=True).items() if isinstance(v, (int, float))}
            n = max(1, min(32, int(anim.eval_expr(n, EvalCtx(vars=nums), 0))))
        un["passes"] = n
        cur = tex
        src = self.gpu.full_source(spec.source, spec.entry)
        if spec.raw.get("mips"):
            if tex.cached or tex.fbo is None:
                cur = self.gpu.copy(tex)
            self.gpu.mipmaps(cur)
        for i in range(n):
            un["pass_"] = i
            out = self.gpu.target(tex.w, tex.h)
            self.gpu.draw(out, src, un, {**tx, "tex": cur, "tex0": tex})
            if cur is not tex:
                self.gpu.release(cur)
            cur = out
        self.gpu.release(*tmp)
        return cur

    # ------------------------------------------------------------------ masks

    def masks(self, masks: list[Mask], tex: Target, ctx: EvalCtx, k: float, seq: Sequence | None, clip: Clip | None, inner: tuple[float, ...]) -> Target:
        """Combine masks into one R channel texture covering the padded layer."""
        from .shapes import mask_shape

        iw, ih = (inner[2] - inner[0]) * tex.w, (inner[3] - inner[1]) * tex.h
        acc: Target | None = None
        for m in masks:
            off = self.track_offset(m.track, clip, ctx) if m.track else None
            if m.type in ("luma", "color", "asset"):
                un: dict[str, Any] = {"mtype": {"luma": 0, "color": 1, "asset": 2}[m.type], "low_high": (anim.num(m.low, ctx), anim.num(m.high, ctx)), "softness": anim.num(m.softness, ctx), "tol": anim.num(m.tolerance, ctx), "key": anim.color(m.color, ctx) if m.color is not None else (0.0, 1.0, 0.0, 1.0), "channel": {"auto": 0, "luma": 1, "alpha": 2}[m.channel]}
                src = tex
                if m.type == "asset":
                    if not m.asset:
                        raise UserError("An asset mask needs 'asset' (a matte video or image)")
                    asset = self.doc.asset(m.asset)
                    if asset.kind == "image":
                        src = self.image(asset, iw, ih)
                    else:
                        c2 = Clip(kind="video", asset=asset.id, duration=ctx.dur)
                        c2.id = (clip.id if clip else "seq") + ":mk:" + asset.id
                        if clip:
                            c2.src_in, c2.retime = clip.src_in, clip.retime
                        c2.start = 0
                        src = self.video(asset, c2, ctx) or self.gpu.blank
                gen = self.gpu.core("maskgen", self.gpu.target(tex.w if m.type != "asset" else src.w, tex.h if m.type != "asset" else src.h, 1), un, {"tex": src})
                f = anim.num(m.feather, ctx) * k
                ex = anim.num(m.expand, ctx) * k
                if m.type == "asset":
                    buf = self.gpu.target(tex.w, tex.h, 1)
                    sx, sy = gen.w / iw, gen.h / ih
                    if sx > 1.5:
                        self.gpu.mipmaps(gen)
                    self.draw_place(buf, gen, [np.array([[sx, 0, -inner[0] * tex.w * sx], [0, sy, -inner[1] * tex.h * sy], [0, 0, 1]])], (gen.w, gen.h), 1.0, False)
                    self.gpu.release(gen)
                    gen = buf
                if ex:
                    b = self.gpu.blur(gen, abs(ex) * 0.75)
                    thr = 0.12 if ex > 0 else 0.88
                    out = self.gpu.draw(self.gpu.target(tex.w, tex.h, 1), self.gpu.full_source("uniform float q;vec4 effect(vec2 uv){return vec4(smoothstep(q-.08,q+.08,texture(tex,uv).r));}"), {"q": thr}, {"tex": b})
                    self.gpu.release(gen, b)
                    gen = out
                if f > 0.5:
                    b = self.gpu.blur(gen, f / 2)
                    self.gpu.release(gen)
                    gen = b
            else:
                a = mask_shape(m, ctx, max(1, round(iw)), max(1, round(ih)), k, off)
                up = self.gpu.upload(a)
                if inner == (0.0, 0.0, 1.0, 1.0):
                    gen = up
                else:
                    gen = self.gpu.target(tex.w, tex.h, 1)
                    self.draw_place(gen, up, [np.array([[1, 0, -inner[0] * tex.w], [0, 1, -inner[1] * tex.h], [0, 0, 1.0]])], (up.w, up.h), 1.0, False)
                    self.gpu.release(up)
            if (m.track or m.type == "asset") and clip and (v := self.view(clip, ctx)):  # these belong to the picture and move with it
                z, vx, vy = v
                bx, by = inner[0] * tex.w, inner[1] * tex.h
                moved = self.gpu.target(tex.w, tex.h, 1)
                self.draw_place(moved, gen, [np.array([[1 / z, 0, bx + vx * iw - (bx + iw / 2) / z], [0, 1 / z, by + vy * ih - (by + ih / 2) / z], [0, 0, 1.0]])], (gen.w, gen.h), 1.0, False)
                self.gpu.release(gen)
                gen = moved
            out = self.gpu.core(
                "maskcomb", self.gpu.target(tex.w, tex.h, 1),
                {"op": {"add": 0, "subtract": 1, "intersect": 2, "difference": 3}[m.mode], "opacity": anim.num(m.opacity, ctx), "inv": int(m.invert), "first": int(acc is None)},
                {"tex": acc or self.gpu.blank, "b": gen},
            )  # fmt: skip
            self.gpu.release(acc, gen)
            acc = out
        assert acc is not None
        return acc

    # ------------------------------------------------------------------ motion tracking

    def track_sample(self, tid: str, src_t: float) -> dict[str, float] | None:
        """x, y (0..1 of the source frame), scale and rotation of a track at a source time."""
        d = self.doc.tracks_data.get(tid)
        if d is None:
            raise UserError(f"No motion track {tid!r}", f"Tracks: {', '.join(self.doc.tracks_data) or 'none; run ai(action=\"track\")'}")
        ts = d["t"]
        if not ts:
            return None
        i = int(np.searchsorted(ts, src_t))
        if i <= 0:
            j, k = 0, 0.0
        elif i >= len(ts):
            j, k = len(ts) - 1, 0.0
        else:
            j = i - 1
            k = (src_t - ts[j]) / max(1e-9, ts[i] - ts[j])
        out = {}
        for q, dv in (("x", 0.5), ("y", 0.5), ("scale", 1.0), ("rotation", 0.0), ("w", 0.0), ("h", 0.0)):
            v = d.get(q)
            out[q] = dv if not v else float(v[j] + ((v[min(j + 1, len(v) - 1)] - v[j]) * k if k else 0.0))
        return out

    def track_offset(self, tid: str, clip: Clip | None, ctx: EvalCtx) -> tuple[float, float, float, float]:
        d = self.doc.tracks_data.get(tid) or {}
        st = source_time(clip, ctx.t) if clip else ctx.t
        s = self.track_sample(tid, st)
        ref = self.track_sample(tid, float(d.get("ref_t", d["t"][0] if d.get("t") else 0)))
        if s is None or ref is None:
            return (0.0, 0.0, 1.0, 0.0)
        return (s["x"] - ref["x"], s["y"] - ref["y"], s["scale"] / (ref["scale"] or 1), s["rotation"] - ref["rotation"])

    # ------------------------------------------------------------------ placement

    def matrices(self, seq: Sequence, tr: Track, c: Clip, ctx: EvalCtx, lay: Layer, mod: Mod) -> list[np.ndarray]:
        """Layer px (unpadded origin) -> canvas px, one per motion-blur sample."""
        mb = c.motion_blur or (seq.camera.motion_blur if seq.camera and not tr.pinned else None)
        if mb is None:
            return [self.matrix(seq, tr, c, ctx, lay.w, lay.h, mod)]
        n = mb.samples
        span = mb.shutter / 360 / seq.fps
        out = []
        for i in range(n):
            dt = ((i + 0.5) / n - 0.5) * span
            c2 = EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": ctx.t + dt, "T": ctx.T + dt})
            m2 = clip_mod((c.anim_in, c.anim_out, c.anim_loop), c2) if mod is not NEUTRAL else mod
            out.append(self.matrix(seq, tr, c, c2, lay.w, lay.h, m2))
        if all(np.allclose(out[0], m, atol=1e-4) for m in out[1:]):
            return out[:1]
        return out

    def matrix(self, seq: Sequence, tr: Track, c: Clip, ctx: EvalCtx, w: float, h: float, mod: Mod, camera: bool = True) -> np.ndarray:
        tf = c.transform
        W, H = seq.width, seq.height
        shot = seq.camera if camera and seq.camera and not tr.pinned else None
        deep = shot is not None and shot.deep()  # then the layer keeps its depth and the camera projects it
        if tf.corners is not None:
            pts = anim.evaluate(tf.corners, ctx)
            m = _homography([(0, 0), (w, 0), (w, h), (0, h)], [(anim._num(p[0], W), anim._num(p[1], H)) for p in pts])
            if deep:
                m = np.stack([m[0], m[1], m[2] * anim.num(tf.z, ctx), m[2]])
        else:
            x, y = anim.num(tf.x, ctx, W), anim.num(tf.y, ctx, H)
            ax, ay = anim.vec2(tf.anchor, ctx)
            if c.kind == "captions" and tf.y == "50%":
                from ..library.captions import style_y

                y = style_y(c, seq) * H
                if spot := self.caption_spot(seq, c, ctx.T):
                    x, y, ax = spot.x, spot.y, {"left": 0.0, "right": 1.0}.get(spot.align, 0.5)
            sx, sy = anim.vec2(tf.scale, ctx)
            rot = anim.num(tf.rotation, ctx) + mod.rot
            ux = W if c.kind != "text" else H * 0.06
            uy = H if c.kind != "text" else H * 0.06
            x += mod.x * ux
            y += mod.y * uy
            sx *= mod.sx * (-1 if tf.flip_h else 1)
            sy *= mod.sy * (-1 if tf.flip_v else 1)
            if c.follow:
                fx, fy, fs, fr = self.follow(seq, tr, c, ctx)
                x, y = fx + (x - W / 2), fy + (y - H / 2)
                sx, sy, rot = sx * fs, sy * fs, rot + fr
            rx, ry = anim.num(tf.rotate_x, ctx) + mod.rx, anim.num(tf.rotate_y, ctx) + mod.ry
            z = anim.num(tf.z, ctx)
            kx, ky = anim.num(tf.skew_x, ctx) + mod.skew, anim.num(tf.skew_y, ctx)
            # 3D: rotate the plane around its anchor, push it by z, project
            a = np.eye(3)
            a[0, 2], a[1, 2] = -ax * w, -ay * h
            lin = np.diag([sx, sy, 1.0]) @ a
            if kx or ky:
                lin = np.array([[1, math.tan(math.radians(kx)), 0], [math.tan(math.radians(ky)), 1, 0], [0, 0, 1.0]]) @ lin
            R = _rot3(math.radians(rx), math.radians(ry), math.radians(rot))
            d = max(1.0, anim.num(tf.perspective, ctx))
            P = np.array([[R[0, 0], R[0, 1], 0], [R[1, 0], R[1, 1], 0], [-R[2, 0] / d, -R[2, 1] / d, 1 - z / d]])
            if P[2, 2] < 0.02:
                P[2, 2] = 0.02
            m = np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]]) @ P @ lin
            if deep:
                m = np.array([[R[0, 0], R[0, 1], x], [R[1, 0], R[1, 1], y], [R[2, 0], R[2, 1], z], [0, 0, 1.0]]) @ lin
        if c.parent:
            up = self.parent_matrix(seq, c, ctx.T, {c.id})
            m = np.stack([*(up[:2] @ m[[0, 1, 3]]), m[2], m[3]]) if deep else up @ m
        if deep:
            m = self.projection(seq, ctx) @ m
            return m if (m @ np.array([w / 2, h / 2, 1.0]))[2] > 0.02 else np.zeros((3, 3))  # behind the camera
        if shot:
            m = self.camera(seq, ctx) @ m
        return m

    def parent_matrix(self, seq: Sequence, c: Clip, T: float, seen: set[str]) -> np.ndarray:
        """Where the parent of ``c`` puts it."""
        pid = c.parent or ""
        if pid in seen:
            raise UserError(f"Clip {pid} is its own ancestor")
        hit = hosts.shown(seq, pid, c, T)
        if not hit:
            raise UserError(f"Parent clip {pid!r} does not exist")
        tr, p = hit
        ctx = self.clip_ctx(seq, p, min(max(T, p.start), p.end))
        tf = p.transform
        x, y = anim.num(tf.x, ctx, seq.width), anim.num(tf.y, ctx, seq.height)
        mod = clip_mod((p.anim_in, p.anim_out, p.anim_loop), ctx)
        sx, sy = anim.vec2(tf.scale, ctx)
        r = math.radians(anim.num(tf.rotation, ctx) + mod.rot)
        if p.follow:
            fx, fy, fs, fr = self.follow(seq, tr, p, ctx)
            x, y, sx, sy, r = fx + (x - seq.width / 2), fy + (y - seq.height / 2), sx * fs, sy * fs, r + math.radians(fr)
        x, y = x + mod.x * seq.width, y + mod.y * seq.height
        cs, sn = math.cos(r), math.sin(r)
        m = np.array([[cs * sx * mod.sx, -sn * sy * mod.sy, x], [sn * sx * mod.sx, cs * sy * mod.sy, y], [0, 0, 1.0]]) @ np.array([[1, 0, -seq.width / 2], [0, 1, -seq.height / 2], [0, 0, 1.0]])
        return self.parent_matrix(seq, p, T, seen | {pid}) @ m if p.parent else m

    def follow(self, seq: Sequence, tr: Track, c: Clip, ctx: EvalCtx) -> tuple[float, float, float, float]:
        """Where a followed point is on the canvas, and the size and turn a follower takes from it."""
        return self.anchor(seq, c, ctx)[:4]

    def anchor(self, seq: Sequence, c: Clip, ctx: EvalCtx) -> tuple[float, float, float, float, float]:
        """x, y, scale, rotation, and how far (0..1) the point is to be seen: 0 when its clip is not on screen."""
        f = c.follow or {}
        d = self.doc.tracks_data.get(f.get("track", ""), {})
        fixed = f.get("point")
        host = None
        if f.get("clip"):
            host = hosts.shown(seq, f["clip"], c, ctx.T)
            if host is None or c.start <= ctx.T < c.end and not hosts.on_screen(host[1], ctx.T):
                return seq.width / 2, seq.height / 2, 1.0, 0.0, 0.0
        else:
            for t2 in seq.tracks:
                for q in t2.clips:
                    if q.asset and q.asset in (d.get("asset"), *d.get("copies", ())) and q.start - 1e-6 <= ctx.T < q.end + 1e-6:
                        host = (t2, q)
        nowhere = seq.width / 2, seq.height / 2, 1.0, 0.0, 1.0
        if host is None:
            return nowhere
        htr, hc = host
        hctx = self.clip_ctx(seq, hc, ctx.T)
        asset = self.doc.asset(hc.asset) if hc.asset else None
        if fixed is not None:
            x, y = anim.vec2(fixed, ctx)
            s = ref = {"x": x, "y": y, "scale": 1.0, "rotation": 0.0}
        else:
            got = self.track_sample(f["track"], source_time(hc, hctx.t, asset.duration if asset else None))
            was = self.track_sample(f["track"], float(d.get("ref_t", 0)))
            if got is None or was is None:
                return nowhere
            s, ref = got, was
        sub = self.doc.seq(hc.sequence) if hc.kind == "sequence" else None
        mw, mh = (asset.width, asset.height) if asset else (sub.width, sub.height) if sub else (seq.width, seq.height)
        w, h = self.box(hc, hctx, seq, mw or seq.width, mh or seq.height)
        m = self.matrix(seq, htr, hc, hctx, w, h, NEUTRAL, camera=False)
        off = f.get("offset", [0, 0])
        z, vx, vy = self.view(hc, hctx) or (1.0, 0.5, 0.5)
        top, low = (hc.view.top, hc.view.bottom) if hc.view else (0.0, 0.0)
        if s["y"] < top or s["y"] > 1 - low:  # on a bar that does not zoom
            z, vx, vy, top, low = 1.0, 0.5, 0.5, 0.0, 0.0
        bx, by = (s["x"] - vx) * z + 0.5, (s["y"] - vy) * z + 0.5
        p = m @ np.array([bx * w, by * h, 1.0])
        sc = (s["scale"] / (ref["scale"] or 1)) if f.get("scale") else 1.0
        rt = (s["rotation"] - ref["rotation"]) if f.get("rotation") else 0.0
        grown = abs(anim.vec2(hc.transform.scale, hctx)[0])
        if f.get("zoom"):
            sc *= grown * z / float(f["zoom"])
        seen = 1.0
        if f.get("inside"):
            cl, ct, cr, cb = (anim.num(v, hctx) for v in (hc.crop.left, hc.crop.top, hc.crop.right, hc.crop.bottom))
            deep = min((bx - cl) * w, (1 - cr - bx) * w, (by - max(ct, top)) * h, (1 - max(cb, low) - by) * h) * grown
            seen = max(0.0, min(1.0, deep / (min(seq.width, seq.height) * 0.008)))
        return float(p[0] / p[2] + off[0] * sc), float(p[1] / p[2] + off[1] * sc), sc, rt, seen

    def projection(self, seq: Sequence, ctx: EvalCtx) -> np.ndarray:
        return self.camera(seq, ctx, deep=True)

    def camera(self, seq: Sequence, ctx: EvalCtx, deep: bool = False) -> np.ndarray:
        cam = seq.camera
        assert cam is not None
        c = EvalCtx(t=ctx.T, dur=seq.end(), T=ctx.T, fps=ctx.fps, w=ctx.w, h=ctx.h, audio=self.audio, clip=ctx.clip)
        x, y = anim.num(cam.x, c, seq.width), anim.num(cam.y, c, seq.height)
        z, r = anim.num(cam.zoom, c), math.radians(-anim.num(cam.rotation, c))
        sh = anim.num(cam.shake, c)
        if sh:
            x += anim.value_noise(ctx.T * 2.1, 1) * sh
            y += anim.value_noise(ctx.T * 1.9, 2) * sh
            r += math.radians(anim.value_noise(ctx.T * 1.3, 3) * sh * 0.03)
        cs, sn = math.cos(r) * z, math.sin(r) * z
        view = np.array([[cs, -sn, seq.width / 2], [sn, cs, seq.height / 2], [0, 0, 1.0]])
        return view @ (np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.0]]) if not deep else self.lens(cam, c, x, y))

    def lens(self, cam: Camera, ctx: EvalCtx, x: float, y: float) -> np.ndarray:
        """(x, y, z, 1) on the canvas -> what a camera sees that looks at (x, y, 0) from ``perspective`` px away. The third value is 1 at that distance."""
        turn = np.eye(4)
        turn[:3, :3] = _rot3(math.radians(anim.num(cam.rotate_x, ctx)), math.radians(anim.num(cam.rotate_y, ctx)), 0.0)
        move = np.eye(4)
        move[:2, 3] = -x, -y
        d = max(1.0, anim.num(cam.perspective, ctx))
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1 / d, 1.0]]) @ turn @ move

    def defocus(self, seq: Sequence, tr: Track, c: Clip, ctx: EvalCtx, mats: list[np.ndarray], scale: float) -> dict[str, Any] | None:
        """How far out of focus a placed layer is, as a function of the pixel: a tilted layer is sharp only where it crosses the focus."""
        cam = seq.camera
        if cam is None or tr.pinned or c.kind == "adjustment" or cam.aperture == 0 or not mats:
            return None
        k = EvalCtx(t=ctx.T, dur=seq.end(), T=ctx.T, fps=ctx.fps, w=ctx.w, h=ctx.h, audio=self.audio, clip=ctx.clip)
        ap = max(0.0, anim.num(cam.aperture, k)) * scale * anim.num(cam.zoom, k) / 1000
        m = mats[len(mats) // 2]
        if ap <= 0 or abs(np.linalg.det(m)) < 1e-12:
            return None
        d = max(1.0, anim.num(cam.perspective if cam.deep() else c.transform.perspective, k if cam.deep() else ctx))
        near = np.linalg.inv(np.diag([scale, scale, 1.0]) @ m)[2]  # canvas px -> 1 / distance, 1 at the distance d
        sharp = d - anim.num(cam.focus, k)
        W, H = seq.width * scale, seq.height * scale
        size = lambda q: ap * abs(d - sharp * q)  # noqa: E731 - |distance - focus| / distance * d, with q = d / distance
        worst = max(size(float(near @ np.array([x, y, 1.0]))) for x in (0, W) for y in (0, H))
        if worst < 0.4:
            return None
        return {"near": tuple(float(q) for q in near), "ap": ap, "d": d, "sharp": sharp, "most": min(worst, 0.2 * max(W, H))}

    def lens_blur(self, t: Target, u: dict[str, Any]) -> Target:
        """Round, light-preserving blur of a size that may change across the picture. Consumes ``t``."""
        lin = self.gpu.draw(self.gpu.target(t.w, t.h), self.gpu.full_source("vec4 effect(vec2 uv){vec4 c=unpre(texture(tex,uv));return vec4(toLin(max(c.rgb,0.))*c.a,c.a);}"), {}, {"tex": t})
        self.gpu.release(t)
        self.gpu.mipmaps(lin)
        out = self.gpu.draw(self.gpu.target(lin.w, lin.h), self.gpu.full_source(LENS_BLUR), u, {"tex": lin})
        self.gpu.release(lin)
        return out

    def place(self, dst: Target, lay: Layer, mats: list[np.ndarray], scale: float, opacity: float, over: bool = False) -> Target:
        S = np.diag([scale, scale, 1.0])
        shift = np.array([[1, 0, -lay.pad], [0, 1, -lay.pad], [0, 0, 1.0]])
        invs = []
        for m in mats:
            full = S @ m @ shift
            det = np.linalg.det(full)
            if abs(det) < 1e-12:
                continue
            i = np.linalg.inv(full)
            # keep the homogeneous sign positive at the layer's centre
            ctr = full @ np.array([lay.w / 2 + lay.pad, lay.h / 2 + lay.pad, 1.0])
            if ctr[2] < 0 or (i @ (ctr / ctr[2]))[2] < 0:
                i = -i
            invs.append(i)
        if not invs:
            return dst
        size = (lay.w + 2 * lay.pad, lay.h + 2 * lay.pad)
        shrink = lay.tex.w / size[0] * abs(invs[0][0, 0]) + abs(invs[0][1, 0]) * lay.tex.h / size[1]
        if shrink > 1.05:
            if lay.tex.fbo is not None or lay.tex.cached:
                self.gpu.mipmaps(lay.tex)
        self.draw_place(dst, lay.tex, invs, size, opacity, over, cubic=shrink < 0.95)
        return dst

    def draw_place(self, dst: Target, tex: Target, invs: list[np.ndarray], size: tuple[float, float], opacity: float, over: bool, cubic: bool = False) -> None:
        arr = np.zeros((32, 3, 3), np.float32)
        for i, m in enumerate(invs[:32]):
            arr[i] = m.T
        self.gpu.draw(dst, self.place_source, {"inv": arr, "count": min(32, len(invs)), "layer": size, "opacity": float(opacity), "cubic": int(cubic)}, {"tex": tex}, blend=over)

    def blend(self, canvas: Target, layer: Target, mode: str, opacity: float, matte: Target | None = None, luma: bool = False, invert: bool = False, seed: float = 0.0) -> Target:
        out = self.gpu.target(canvas.w, canvas.h)
        self.gpu.draw(
            out, self.blend_source,
            {"mode": blend_id(mode), "opacity": float(opacity), "hasMatte": int(matte is not None), "matteLuma": int(luma), "matteInv": int(invert), "seed": float(seed)},
            {"tex": layer, "dst": canvas, "matte": matte or self.gpu.blank},
        )  # fmt: skip
        return out


def _on_grid(m: np.ndarray, pad: float, scale: float) -> np.ndarray:
    """Whole pixels for a layer that is only moved: small text on a screen stays as sharp as it was drawn."""
    if np.abs(m[:2, :2] - np.eye(2)).max() > 1e-6 or abs(m[2, 0]) + abs(m[2, 1]) > 1e-9:
        return m
    out = m.copy()
    out[:2, 2] = np.floor((m[:2, 2] - pad) * scale + 0.5 + 1e-6) / scale + pad  # always the same way at a half, so shots do not jump
    return out


def _strip_inputs(src: str, spec: Spec) -> str:
    return src


def _seed(s: str) -> float:
    h = 2166136261
    for ch in s:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return (h % 100000) / 100.0


def _rot3(x: float, y: float, z: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _homography(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> np.ndarray:
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    try:
        h = np.linalg.solve(np.array(A, float), np.array(b, float))
    except np.linalg.LinAlgError:
        raise UserError("Corner pin points are degenerate (three on a line)") from None
    return np.append(h, 1).reshape(3, 3)


def _rot_flow(f: np.ndarray, rot: int) -> np.ndarray:
    k = {90: 1, 180: 2, 270: 3}[rot]
    g = np.rot90(f, k).copy()
    x, y = g[..., 0].copy(), g[..., 1].copy()
    if k == 1:
        g[..., 0], g[..., 1] = y, -x
    elif k == 2:
        g[..., 0], g[..., 1] = -x, -y
    else:
        g[..., 0], g[..., 1] = -y, x
    return g


