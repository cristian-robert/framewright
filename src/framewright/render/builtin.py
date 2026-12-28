"""Effects that need more than one shader: big blurs, LUTs, time effects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.errors import UserError
from .gl import Target
from .registry import Spec

if TYPE_CHECKING:
    from .compositor import FxCall


def f(default: float, lo: float, hi: float, desc: str = "", unit: str | None = None, t: str = "float") -> dict[str, Any]:
    return {"type": t, "default": default, "min": lo, "max": hi, **({"unit": unit} if unit else {}), **({"desc": desc} if desc else {})}


def gaussian_blur(c: FxCall) -> Target:
    r = c.p["radius"] / 2
    d = c.p["direction"]
    if d == 1:
        return c.gpu.blur(c.tex, r, 0.0)
    if d == 2:
        return c.gpu.blur(c.tex, 0.0, r)
    return c.gpu.blur(c.tex, r)


def lut(c: FxCall) -> Target:
    from ..library.luts import lut_table

    name = c.p["lut"]
    if not name:
        raise UserError("lut needs 'lut': a built-in look id, an imported .cube asset id or a path")
    table, key = lut_table(name, c.r.doc)
    tex = c.gpu.lut3d(table, key)
    src = c.gpu.full_source(
        "uniform sampler3D lutTex;uniform float amount;uniform float n;"
        "vec4 effect(vec2 uv){vec4 c=unpre(texture(tex,uv));vec3 h=c.rgb;vec3 k=sat(h)*(n-1.)/n+.5/n;vec3 g=texture(lutTex,k).rgb+max(h-1.,0.);return pre(vec4(mix(h,g,amount),c.a));}"
    )
    return c.gpu.draw(c.new(), src, {"amount": c.p["amount"], "n": float(table.shape[0])}, {"tex": c.tex, "lutTex": tex})


def echo(c: FxCall) -> Target:
    n = int(c.p["count"])
    out = c.gpu.copy(c.tex)
    decay = c.p["decay"]
    mode = {"behind": 30, "screen": 3, "add": 13, "lighten": 6, "max": 6}[["behind", "screen", "add", "lighten", "max"][int(c.p["mode"])]]
    for i in range(1, n + 1):
        past = c.at(-c.p["delay"] * i)
        if past is None:
            break
        nxt = c.new()
        c.gpu.draw(nxt, c.r.blend_source, {"mode": mode, "opacity": decay**i, "hasMatte": 0, "matteLuma": 0, "matteInv": 0, "seed": 0.0}, {"tex": past, "dst": out, "matte": c.gpu.blank})
        c.gpu.release(out, past)
        out = nxt
    return out


def color_match(c: FxCall) -> Target:
    """Move OKLab statistics from source to reference; the numbers come from the match_colour operation."""
    st = c.p["stats"]
    if not isinstance(st, dict):
        return c.gpu.copy(c.tex)
    src = c.gpu.full_source(
        "uniform vec4 sm,ss,rm,rs;uniform float amount,tone;"
        "vec3 grade(vec3 c,vec2 uv){vec3 l=lin2oklab(toLin(max(c,0.)));vec3 k=clamp(rs.xyz/max(ss.xyz,vec3(1e-3)),vec3(.6),vec3(1.6));k.x=mix(1.,k.x,tone);"
        "vec3 m=(l-sm.xyz)*k+mix(vec3(sm.x,rm.yz),rm.xyz,vec3(tone,1.,1.));m.x=max(m.x,0.);return mix(c,toSrgb(max(oklab2lin(m),0.)),amount);}"
        "vec4 effect(vec2 uv){vec4 c=unpre(texture(tex,uv));c.rgb=grade(c.rgb,uv);return pre(c);}"
    )
    v = {k: (*[float(x) for x in st[k][:3]], 0.0) for k in ("sm", "ss", "rm", "rs")}
    return c.gpu.draw(c.new(), src, {**v, "amount": c.p["amount"], "tone": c.p["tone"]}, {"tex": c.tex})


def puppet(c: FxCall) -> Target:
    """Pins drag the picture around them; the rest follows smoothly (moving least squares style weights)."""
    pins = c.p["pins"] or []
    if not pins:
        return c.gpu.copy(c.tex)
    a = np.zeros((24, 4), np.float32)
    for i, q in enumerate(pins[:24]):
        a[i] = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
    src = c.gpu.full_source(
        "uniform vec4 pins[24];uniform int n;uniform float stiff;"
        "vec4 effect(vec2 uv){vec2 asp=vec2(res.x/res.y,1.);vec2 p=uv;"
        "for(int it=0;it<4;it++){vec2 d=vec2(0);float w=0.;for(int i=0;i<n;i++){vec2 e=(p-pins[i].xy)*asp;float k=1./(pow(dot(e,e),stiff)+1e-5);d+=(pins[i].zw-pins[i].xy)*k;w+=k;}p=uv-d/max(w,1e-6);}"
        "return Sz(p);}"
    )
    return c.gpu.draw(c.new(), src, {"pins": a, "n": min(24, len(pins)), "stiff": c.p["stiffness"]}, {"tex": c.tex})


def morph_cut(r: Any, A: Target, B: Target, k: float, p: dict[str, Any], ctx: Any, scale: float) -> Target:
    """Warp both shots toward each other along optical flow, for invisible jump cuts."""
    import cv2

    g = r.gpu
    w = 512
    h = max(2, round(w * A.h / A.w))
    small = []
    for t in (A, B):
        s = g.core("copy", g.target(w, h, 4, "f1"), {}, {"tex": t})
        small.append(cv2.cvtColor(g.read(s, "f1")[..., :3], cv2.COLOR_RGB2GRAY))
        g.release(s)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    sc = np.array([1 / w, 1 / h], np.float32)
    f01 = cv2.GaussianBlur(dis.calc(small[0], small[1], None), (0, 0), 3) * sc
    f10 = cv2.GaussianBlur(dis.calc(small[1], small[0], None), (0, 0), 3) * sc
    fl = g.upload(np.dstack([f01, f10]).astype(np.float32))
    src = g.full_source(
        "uniform sampler2D B,FL;uniform float k;"
        "vec4 effect(vec2 uv){vec2 a=uv-texture(FL,uv).rg*k,b=uv-texture(FL,uv).ba*(1.-k);a=uv-texture(FL,a).rg*k;b=uv-texture(FL,b).ba*(1.-k);return mix(texture(tex,a),texture(B,b),smoothstep(0.,1.,k));}"
    )
    out = g.draw(g.target(A.w, A.h), src, {"k": float(k)}, {"tex": A, "B": B, "FL": fl})
    g.release(fl)
    return out


def noop(c: FxCall) -> Target:
    return c.gpu.copy(c.tex)


SPECS: list[Spec] = [
    Spec("gaussian_blur", "effect", "Gaussian Blur", "blur", "Smooth blur of any size", "soft defocus", {
        "radius": f(24, 0, 1000, "Blur radius", "px"), "direction": {"type": "enum", "options": ["both", "horizontal", "vertical"], "default": "both"},
    }, expand="radius*1.6", fn=gaussian_blur, presets={"soft": {"radius": 12}, "background": {"radius": 90}, "privacy": {"radius": 60}}),
    Spec("lut", "effect", "LUT", "color", "Apply a built-in look or an imported .cube file", "look film grade cube", {
        "lut": {"type": "asset", "default": None, "raw": True, "desc": "Look id from catalog(kind='luts'), asset id or .cube path"}, "amount": f(1, 0, 1),
    }, fn=lut),
    Spec("echo", "effect", "Echo", "time", "Fading trail of earlier frames", "trail ghost motion", {
        "count": f(5, 1, 16, "Number of echoes", t="int"), "delay": f(0.06, 0.01, 1, "Seconds between echoes"), "decay": f(0.6, 0, 1),
        "mode": {"type": "enum", "options": ["behind", "screen", "add", "lighten", "max"], "default": "lighten"},
    }, fn=echo, presets={"light_trails": {"count": 10, "delay": 0.04, "decay": 0.8, "mode": "screen"}, "ghost": {"count": 3, "delay": 0.12, "decay": 0.45, "mode": "behind"}}),
    Spec("color_match", "effect", "Colour Match", "color", "Match this shot to a reference; set by the match_colour operation", "shot match grade", {
        "stats": {"type": "asset", "default": None, "raw": True, "desc": "Measured by op match_colour"}, "amount": f(1, 0, 1), "tone": f(0.8, 0, 1, "How much brightness and contrast follow the reference"),
    }, fn=color_match, raw={"neutral": True}),
    Spec("puppet", "effect", "Puppet Warp", "distort", "Bend a picture with pins: [[x, y, to_x, to_y], ...] in 0..1; pins that do not move hold their place", "warp mesh liquify pins", {
        "pins": {"type": "asset", "default": None, "raw": True, "desc": "Animatable list of pins"}, "stiffness": f(1.0, 0.5, 3),
    }, fn=puppet, raw={"neutral": True}, expand=60),
    Spec("morph_cut", "transition", "Morph Cut", "dissolve", "Blends a jump cut in the same shot along the motion, so it disappears", "smooth cut interview flow", {}, fn=morph_cut, dur=0.3),
    # Time effects change which moment is sampled; the compositor applies them before drawing the source.
    Spec("posterize_time", "effect", "Posterize Time", "time", "Hold frames for a stop-motion or low frame rate look", "stop motion choppy", {"fps": f(12, 1, 60)}, fn=noop, raw={"time": True}, presets={"stop_motion": {"fps": 8}, "anime": {"fps": 12}, "film": {"fps": 24}}),
    Spec("stutter", "effect", "Stutter", "time", "Repeats short slices of time", "glitch repeat", {"slice": f(0.12, 0.02, 1, "Slice length (s)"), "repeats": f(3, 2, 12, t="int")}, fn=noop, raw={"time": True}),
    Spec("time_jitter", "effect", "Time Jitter", "time", "Jumps randomly a few frames back and forth", "glitch", {"amount": f(0.15, 0, 1, "Seconds"), "speed": f(12, 1, 60)}, fn=noop, raw={"time": True}),
    Spec("boomerang", "effect", "Boomerang", "time", "Plays forward then backward in a loop", "loop reverse instagram", {"length": f(1.0, 0.1, 10, "Seconds per direction")}, fn=noop, raw={"time": True}),
]  # fmt: skip


def warp_time(effects: list[Any], t: float, evalp: Any) -> float:
    """Clip-local time after time effects."""
    import math

    from ..core.anim import value_noise

    for e in effects:
        if not e.enabled or e.type not in ("posterize_time", "stutter", "time_jitter", "boomerang"):
            continue
        p = evalp(e)
        if e.type == "posterize_time":
            t = math.floor(t * p["fps"] + 1e-6) / p["fps"]
        elif e.type == "stutter":
            s, n = p["slice"], int(p["repeats"])
            block = s * n
            t = math.floor(t / block) * block + (t % block) % s
        elif e.type == "time_jitter":
            t = max(0.0, t + value_noise(math.floor(t * p["speed"]) * 3.7) * p["amount"])
        else:
            ln = p["length"]
            c = t % (2 * ln)
            t = c if c < ln else 2 * ln - c
    return t
