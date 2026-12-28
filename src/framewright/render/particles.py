"""A particle emitter without a simulation: where a particle is follows from its number and the time alone.

Particle i is born at a fixed moment and then moves along the exact solution of constant pull and air resistance, so any frame can be drawn
first, twice or in another process and is always the same. What an emitter does at a moment (place, direction, speed, rate) is read at the
birth of each particle, which is why a moving emitter leaves a trail.
"""

from __future__ import annotations

import math
from typing import Any

import moderngl
import numpy as np

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import parse_color
from ..core.errors import UserError
from .builtin import f
from .gl import GPU, Target, read_shader
from .registry import Spec

SHAPES = ["circle", "soft", "square", "confetti", "triangle", "star", "diamond", "ring", "spark", "smoke", "bubble", "heart", "snowflake"]
STEP = 1 / 60
LIMIT = 20000


def _rand(i: np.ndarray, channel: int, seed: float) -> np.ndarray:
    """0..1, one number per particle and purpose (splitmix64)."""
    with np.errstate(over="ignore"):
        x = i.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64((channel * 0xD1342543DE82EF95 + int(seed * 100) * 0xA0761D6478BD642F) & 0xFFFFFFFFFFFFFFFF)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


def _drift(i: np.ndarray, t: np.ndarray, channel: int, seed: float) -> np.ndarray:
    """Smooth noise in -1..1 along time, a different one for every particle."""
    c = np.floor(t)
    u = t - c
    u = u * u * u * (u * (u * 6 - 15) + 10)
    k = i.astype(np.int64) * 4099 + c.astype(np.int64)
    a, b = _rand(k, channel, seed), _rand(k + 1, channel, seed)
    return (a + (b - a) * u) * 2 - 1


def _over_time(v: Any, times: np.ndarray, ctx: EvalCtx) -> np.ndarray:
    """An animated number at many moments of the clip, read on a fixed grid."""
    if not anim.is_animated(v):
        return np.full(len(times), float(anim.num(v, ctx)))
    if not len(times):
        return np.zeros(0)
    a, b = math.floor(times.min() / STEP), math.ceil(times.max() / STEP) + 1
    grid = np.arange(a, b + 1)
    return np.interp(times / STEP, grid, [anim.num(v, _then(ctx, g * STEP)) for g in grid])


def _then(ctx: EvalCtx, t: float) -> EvalCtx:
    t = max(0.0, t)  # before the clip the emitter behaves as at its start
    return EvalCtx(**{**{s: getattr(ctx, s) for s in ctx.__slots__}, "t": t, "T": ctx.T - ctx.t + t})


def _births(p: dict[str, Any], ctx: EvalCtx, oldest: float, now: float) -> tuple[np.ndarray, np.ndarray]:
    """Numbers and birth times of every particle that may still be alive."""
    ids, when = [], []
    count = int(anim.num(p["burst"], ctx))
    if count > 0:
        at = p["burst_at"] if isinstance(p["burst_at"], list) else [p["burst_at"]]
        every = anim.num(p["burst_every"], ctx)
        shots = [float(a) + every * j for a in at for j in range(max(1, math.floor((now - float(a)) / every) + 1) if every > 0.01 else 1)]
        for n, s in enumerate(sorted(set(shots))):
            if oldest <= s <= now + 1e-6:
                ids.append(np.arange(count) + n * 1000003 + 500_000_000)
                when.append(np.full(count, s) - 1e-6)
    pre = max(0.0, float(anim.num(p["prewarm"], ctx)))
    rate = p["rate"]
    if anim.is_animated(rate):
        grid = np.arange(0, math.ceil((now + pre) / STEP) + 2)
        r = np.maximum(0, [anim.num(rate, _then(ctx, g * STEP - pre)) for g in grid])
        cum = np.concatenate([[0.0], np.cumsum((r[1:] + r[:-1]) / 2 * STEP)])
        born = lambda i: np.interp(i, cum + np.arange(len(cum)) * 1e-9, grid * STEP - pre)  # noqa: E731
        lo, hi = np.interp([oldest, now], grid * STEP - pre, cum)
    else:
        v = max(0.0, float(anim.num(rate, ctx)))
        born = lambda i: i / max(v, 1e-9) - pre  # noqa: E731
        lo, hi = max(0.0, (oldest + pre) * v), (now + pre) * v
    if hi > 0:
        i = np.arange(max(0, math.floor(lo)), math.floor(hi) + 1)
        b = born(i.astype(float) + _rand(i, 1, 0.0) * 0.8)  # a little uneven, or a steady stream shows its beat
        ok = b <= now
        ids.append(i[ok])
        when.append(b[ok])
    if not ids:
        return np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(ids).astype(np.int64), np.concatenate(when)


def _list(v: Any, what: str) -> list[Any]:
    if isinstance(v, str):
        v = [q for q in v.split(",") if q.strip()]
    if not isinstance(v, (list, tuple)) or not v:
        raise UserError(f"emitter.{what} is a list", '["#FFFFFF", "#FF8800"]' if what == "colors" else "[[0, 0], [0.2, 1], [1, 0]]")
    return list(v)


def state(p: dict[str, Any], W: float, H: float, ctx: EvalCtx) -> dict[str, np.ndarray]:
    """Everything about the living particles at ctx.t, in canvas px of a W x H box."""
    now = lambda k: float(anim.num(p[k], ctx))  # noqa: E731
    seed = now("seed")
    life, vary = max(0.02, now("life")), min(1.0, max(0.0, now("life_random")))
    i, born = _births(p, ctx, ctx.t - life * (1 + vary), ctx.t)
    span = life * (1 + vary * (_rand(i, 2, seed) * 2 - 1))
    age = ctx.t - born
    ok = (age >= 0) & (age < span)
    if ok.sum() > int(now("max")):  # keep the newest
        ok &= born >= np.sort(born[ok])[-int(max(1, now("max")))]
    i, born, age, span = i[ok], born[ok], age[ok], span[ok]
    order = np.argsort(born, kind="stable")
    i, born, age, span = i[order], born[order], age[order], span[order]
    then = lambda k: _over_time(p[k], born, ctx)  # noqa: E731
    r = lambda c: _rand(i, c, seed)  # noqa: E731

    # where it starts
    kind = str(anim.evaluate(p["emitter"], ctx))
    hw, hh = then("width") / 2, then("height") / 2
    u, v = r(3) * 2 - 1, r(4) * 2 - 1
    if kind == "line":
        ox, oy = u * hw, np.zeros(len(i))
    elif kind == "box":
        ox, oy = u * hw, v * hh
    elif kind in ("disc", "ring"):
        a = r(3) * math.tau
        q = np.sqrt(r(4)) if kind == "disc" else 1.0
        ox, oy = np.cos(a) * hw * q, np.sin(a) * hh * q
    else:
        ox = oy = np.zeros(len(i))
    tilt = np.radians(then("emitter_angle"))
    x0 = then("x") * W + ox * np.cos(tilt) - oy * np.sin(tilt)
    y0 = then("y") * H + ox * np.sin(tilt) + oy * np.cos(tilt)

    # how it flies
    a = np.radians(then("direction") + (r(5) * 2 - 1) * then("spread") / 2)
    if int(bool(anim.evaluate(p["outward"], ctx))) and kind != "point":
        a = np.arctan2(oy * np.cos(tilt) + ox * np.sin(tilt), ox * np.cos(tilt) - oy * np.sin(tilt)) + np.radians((r(5) * 2 - 1) * then("spread") / 2)
    near = 1 - now("depth") * r(6)  # far particles are smaller, slower and fainter
    speed = then("speed") * (1 + (r(7) * 2 - 1) * then("speed_random")) * near
    vx, vy = np.cos(a) * speed, np.sin(a) * speed
    g, wind, k = now("gravity") * near, now("wind") * near, max(0.0, now("drag"))
    if k > 1e-3:
        e = (1 - np.exp(-k * age)) / k
        tx, ty = wind, g / k
        x, y = x0 + (vx - tx) * e + tx * age, y0 + (vy - ty) * e + ty * age
        dx, dy = tx + (vx - tx) * np.exp(-k * age), ty + (vy - ty) * np.exp(-k * age)
    else:
        x, y = x0 + (vx + wind) * age, y0 + vy * age + g * age * age / 2
        dx, dy = vx + wind, vy + g * age
    wob, pace = now("turbulence") * near, now("turbulence_speed")
    if now("turbulence") > 0:
        grow = np.minimum(1, age / 0.6)
        x = x + _drift(i, age * pace + r(8) * 50, 9, seed) * wob * grow
        y = y + _drift(i, age * pace + r(8) * 50, 10, seed) * wob * grow

    # how it looks
    q = age / span
    size = now("size") * (1 + (r(11) * 2 - 1) * now("size_random")) * near
    if p["size_curve"]:
        pts = sorted((float(c[0]), float(c[1])) for c in _list(anim.evaluate(p["size_curve"], ctx), "size_curve"))
        size = size * np.interp(q, [c[0] for c in pts], [c[1] for c in pts])
    else:
        size = size * (1 + (now("size_end") - 1) * q)
    cols = np.array([parse_color(c) for c in _list(anim.evaluate(p["colors"], ctx), "colors")][:16], float)
    if str(anim.evaluate(p["color_by"], ctx)) == "random" or len(cols) == 1:
        col = cols[np.minimum((r(12) * len(cols)).astype(int), len(cols) - 1)]
    else:
        at = np.linspace(0, 1, len(cols))
        col = np.stack([np.interp(q, at, cols[:, j]) for j in range(4)], 1)
    fi, fo = max(0.0, now("fade_in")), max(0.0, now("fade_out"))
    alpha = np.minimum(1, q / fi) if fi > 0 else np.ones(len(i))
    alpha = alpha * (np.clip((1 - q) / fo, 0, 1) if fo > 0 else 1) * now("opacity") * (0.35 + 0.65 * near)
    if now("flicker") > 0:
        alpha = alpha * (1 - now("flicker") * (0.5 + 0.5 * _drift(i, age * 9 + r(13) * 90, 14, seed)))
    way = np.arctan2(dy, dx)
    spin = (r(15) * 2 - 1) * math.pi * now("angle_random") + np.radians(now("angle") + now("spin") * age * np.where(r(16) < 0.5, 1, -1) * (0.4 + 0.6 * r(17)))
    if bool(anim.evaluate(p["align"], ctx)):
        spin = way + math.radians(now("angle"))
    return {
        "id": i, "x": x, "y": y, "vx": dx, "vy": dy, "size": np.maximum(0, size), "angle": spin, "way": way, "color": col, "alpha": np.clip(alpha, 0, 1),
        "roll": r(18) * math.tau + age * (3 + 5 * r(19)) * (1 if now("spin") else 0.0), "seed": r(20), "age": age,
    }  # fmt: skip


VERT = """#version 410
in vec2 corner;in vec4 place;in vec4 look;in vec4 color;
uniform vec2 res;out vec2 q;out vec4 col;flat out vec3 more;flat out vec2 half_;
void main(){vec2 h=place.zw+1.5;q=corner*h;half_=place.zw;col=color;more=look.yzw;float c=cos(look.x),s=sin(look.x);vec2 p=place.xy+vec2(q.x*c-q.y*s,q.x*s+q.y*c);gl_Position=vec4(p/res*2.-1.,0.,1.);}"""
FRAG = """
in vec2 q;in vec4 col;flat in vec3 more;flat in vec2 half_;
uniform int shape;uniform float softness,add;uniform sampler2D pic;uniform int has_pic;
float star(vec2 p,float n,float m){float an=PI/n,en=PI/m;vec2 acs=vec2(cos(an),sin(an)),ecs=vec2(cos(en),sin(en));float bn=mod(atan(p.x+1e-6,p.y),2.*an)-an;p=length(p)*vec2(cos(bn),abs(sin(bn)));p-=acs;p+=ecs*clamp(-dot(p,ecs),0.,acs.y/ecs.y);return length(p)*sign(p.x);}
float heart(vec2 p){p=vec2(abs(p.x),.62-p.y)*.62+vec2(0,.12);if(p.y+p.x>1.)return sqrt(dot(p-vec2(.25,.75),p-vec2(.25,.75)))-.35355;return sqrt(min(dot(p-vec2(0,1),p-vec2(0,1)),dot(p-.5*max(p.x+p.y,0.),p-.5*max(p.x+p.y,0.))))*sign(p.x-p.y);}
void main(){
  float R=min(half_.x,half_.y);vec2 p=q/max(half_,vec2(1e-3));vec2 s=vec2(max(half_.x-half_.y,0.),0.);float a=0.,shade=1.;vec4 own=vec4(0);
  float d=length(vec2(max(abs(q.x)-s.x,0.),q.y))-R;                      // round, or a capsule when stretched
  float edge=.7+softness*R*.9;
  if(has_pic==1){vec2 u=p*.5+.5;vec2 e=clamp((half_-abs(q))+.5,0.,1.);own=texture(pic,u)*e.x*e.y;a=own.a;}
  else if(shape==0)a=smoothstep(edge,-edge,d+softness*R*.45);
  else if(shape==1){float r=length(vec2(max(abs(q.x)-s.x,0.),q.y))/R;a=sat(1.-r*r);a=a*a*exp(-r*r*2.2);}
  else if(shape==2)a=smoothstep(edge,-edge,max(abs(q.x)-half_.x,abs(q.y)-half_.y)+softness*R*.4);
  else if(shape==3){float f=cos(more.x),w=max(abs(f),.06);a=smoothstep(.7,-.7,max(abs(q.x)-half_.x*.62,abs(q.y)-half_.y*w));shade=f>0.?.82+.3*f:.62+.2*abs(f);}
  else if(shape==4){vec2 u=vec2(abs(q.x),q.y);float e=max(dot(u,vec2(.866,.5)),-u.y)-R*.5;a=smoothstep(edge,-edge,e+softness*R*.2);}
  else if(shape==5)a=smoothstep(edge,-edge,star(vec2(q.x,-q.y)/R,5.,3.2)*R+softness*R*.2);
  else if(shape==6)a=smoothstep(edge,-edge,(abs(q.x)+abs(q.y)-R)*.707+softness*R*.2);
  else if(shape==7)a=smoothstep(edge,-edge,abs(length(q)-R*.86)-R*.13);
  else if(shape==8){float t=sat(p.x*.5+.5),e=sat((t-.8)/.2),r=abs(p.y)/max((.1+.9*t)*sqrt(1.-e*e),.02);a=exp(-r*r*3.)*smoothstep(1.,.7,r)*t*t*smoothstep(1.,.96,abs(p.x));shade=1.+1.2*a;}
  else if(shape==9){float r=length(p),n=fbm(p*1.7+more.y*37.+vec2(more.z*.18,more.z*.1)),m=fbm(p*3.4-more.y*21.+n*1.3);float k=sat((n-.28)*2.2)*sat(.25+(m-.2)*1.5);a=smoothstep(1.,.2,r+(.5-n)*.9)*smoothstep(1.,.7,r)*k*1.3;shade=.8+.45*sat(n*1.4-p.y*.35);}
  else if(shape==10){float r=length(q)/R;float rim=smoothstep(.62,.97,r)*smoothstep(edge,-edge,length(q)-R);vec2 h=p-vec2(-.38,-.42);float hi=smoothstep(.2,.05,length(h*vec2(1.,1.3)));a=rim*.75+hi*.9+.07*step(r,1.);}
  else if(shape==11)a=smoothstep(.02+.7/R,-.7/R,heart(p));
  else{float r=length(p),an=atan(p.y,p.x+1e-6),k=TAU/6.;an=mod(an+k*.5,k)-k*.5;vec2 u=r*vec2(cos(an),abs(sin(an)));float w=.055+.5/R,e=abs(u.y)-w;for(int i=0;i<3;i++){vec2 b=u-vec2(.32+.2*float(i),0);float l=.26-.05*float(i);float t=clamp(dot(b,vec2(.5,.866)),0.,l);e=min(e,length(b-vec2(.5,.866)*t)-w*.8);}a=smoothstep(.7/R,-.7/R,max(e,r-1.));}
  a*=col.a;vec4 c=has_pic==1?own*vec4(col.rgb,1.)*col.a:vec4(col.rgb*shade*a,a);
  c.a*=mix(1.,.25,add);fragColor=c;
}"""


def _program(g: GPU) -> tuple[moderngl.Program, moderngl.Buffer]:
    got = getattr(g, "particle_program", None)
    if got is None:
        frag = read_shader("core/common.glsl").replace("in vec2 uv;\n", "") + FRAG
        quad = g.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        got = g.particle_program = (g.ctx.program(vertex_shader=VERT, fragment_shader=frag), quad)  # type: ignore[attr-defined]
    return got


def emitter(r: Any, W: int, H: int, p: dict[str, Any], ctx: EvalCtx, k: float) -> Target:
    g: GPU = r.gpu
    out = g.solid((0.0, 0.0, 0.0, 0.0), W, H)
    s = state(p, W / k, H / k, ctx)
    if not len(s["id"]):
        return out
    shape = str(anim.evaluate(p["shape"], ctx))
    if shape not in SHAPES:
        raise UserError(f"emitter.shape: {shape!r} is not an option", f"Options: {', '.join(SHAPES)}")
    pic = r.param_asset(str(p["image"]), ctx, "emitter.image") if p["image"] else None
    half = s["size"] * k / 2 * (1.6 if shape in ("soft", "smoke") and pic is None else 1.0)
    tiny = np.minimum(1, half / 0.6)  # below a pixel a particle gets fainter, not smaller
    half = np.maximum(half, 0.6)
    wide = half * (pic.w / pic.h if pic and pic.w > pic.h else 1.0)
    tall = half * (pic.h / pic.w if pic and pic.h > pic.w else 1.0)
    angle = s["angle"]
    streak = float(anim.num(p["stretch"], ctx))
    if streak > 0 or shape == "spark":
        run = np.hypot(s["vx"], s["vy"]) * (streak if streak > 0 else 0.03) * k / 2
        wide, angle = wide + run, s["way"]
    inst = np.column_stack([s["x"] * k, s["y"] * k, wide, tall, angle, s["roll"], s["seed"], s["age"], s["color"][:, :3], s["color"][:, 3] * s["alpha"] * tiny**2]).astype("f4")
    keep = (inst[:, 11] > 0.002) & (s["size"] > 0) & (np.abs(inst[:, 0] - W / 2) < W / 2 + wide + tall + 4) & (np.abs(inst[:, 1] - H / 2) < H / 2 + wide + tall + 4)
    inst = inst[keep]
    if not len(inst):
        return out
    prog, quad = _program(g)
    buf = g.ctx.buffer(np.ascontiguousarray(inst).tobytes())
    vao = g.ctx.vertex_array(prog, [(quad, "2f", "corner"), (buf, "4f 4f 4f/i", "place", "look", "color")])
    if pic:
        g.mipmaps(pic)
    if "pic" in prog:
        (pic or g.blank).tex.use(0)
        prog["pic"] = 0
    glow = str(anim.evaluate(p["blend"], ctx)) == "add"
    for n, v in (("res", (float(W), float(H))), ("shape", SHAPES.index(shape)), ("softness", min(1.0, max(0.0, float(anim.num(p["softness"], ctx))))), ("add", 1.0 if glow else 0.0), ("has_pic", int(pic is not None))):
        if n in prog:
            prog[n] = v
    assert out.fbo is not None
    out.fbo.use()
    g.ctx.enable(moderngl.BLEND)
    g.ctx.blend_func = (moderngl.ONE, moderngl.ONE) if glow else (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
    vao.render(moderngl.TRIANGLE_STRIP, instances=len(inst))
    g.ctx.disable(moderngl.BLEND)
    vao.release()
    buf.release()
    if glow:  # light adds up without end, coverage does not
        fin = g.draw(g.target(W, H), g.full_source("vec4 effect(vec2 uv){vec4 c=S(uv);return vec4(c.rgb,min(c.a,1.));}"), {}, {"tex": out})
        g.release(out)
        return fin
    return out


def _raw(default: Any, desc: str) -> dict[str, Any]:
    return {"type": "asset", "default": default, "raw": True, "desc": desc}


SPEC = Spec("emitter", "generator", "Particle Emitter", "particles", "Particles you design: where they start, how they fly, what they look like over their life", "particular particle system sparks burst fountain explosion trail confetti dust custom", {
    "rate": f(80, 0, 5000, "Particles a second"),
    "burst": f(0, 0, 10000, "Particles thrown at once", t="int"), "burst_at": _raw(0, "Clip second of the burst, or a list of them"), "burst_every": f(0, 0, 60, "Repeat the burst after this many seconds; 0 = once"),
    "prewarm": f(0, 0, 30, "Seconds the emitter has already been running when the clip starts"), "life": f(2, 0.05, 60, "Seconds a particle lives"), "life_random": f(0.3, 0, 1),
    "x": f(0.5, -1, 2, "Emitter, 0..1 of the width. Keyframes leave a trail"), "y": f(0.5, -1, 2, "0..1 of the height"),
    "emitter": {"type": "enum", "options": ["point", "line", "box", "disc", "ring"], "default": "point"}, "width": f(400, 0, 8000, "Size of a line, box, disc or ring (canvas px)"), "height": f(400, 0, 8000, "Canvas px"), "emitter_angle": f(0, -360, 360, t="angle"),
    "direction": f(-90, -360, 360, "0 = right, 90 = down, -90 = up", t="angle"), "spread": f(40, 0, 360, "Degrees around the direction; 360 = every way"), "outward": {"type": "bool", "default": False, "desc": "Fly away from the middle of the emitter instead"},
    "speed": f(500, 0, 10000, "Canvas px a second"), "speed_random": f(0.4, 0, 1), "gravity": f(500, -5000, 5000, "Canvas px / s², below 0 rises"), "wind": f(0, -3000, 3000, "Canvas px a second to the right"),
    "drag": f(0.4, 0, 20, "Air resistance: 0 = none, 3 = stops soon"), "turbulence": f(0, 0, 1000, "Wandering, canvas px"), "turbulence_speed": f(0.8, 0, 10),
    "shape": {"type": "enum", "options": SHAPES, "default": "circle"}, "image": {"type": "asset", "default": None, "raw": True, "desc": "Asset used as the particle, tinted by colors (white = as it is)"},
    "size": f(16, 0, 2000, "Canvas px"), "size_random": f(0.5, 0, 1), "size_end": f(0.2, 0, 20, "Size at the end of life, times the start"), "size_curve": _raw(None, "[[life 0..1, factor], ...] instead of size_end"),
    "colors": _raw(["#FFFFFF"], "List of colours"), "color_by": {"type": "enum", "options": ["life", "random"], "default": "life", "desc": "Run through the colours while living, or each particle takes one"},
    "opacity": f(1, 0, 1), "fade_in": f(0.05, 0, 1, "Share of life"), "fade_out": f(0.4, 0, 1, "Share of life"), "flicker": f(0, 0, 1), "softness": f(0, 0, 1, "Soft edge"),
    "angle": f(0, -360, 360, t="angle"), "angle_random": f(1, 0, 1), "spin": f(0, 0, 3000, "Degrees a second, either way"), "align": {"type": "bool", "default": False, "desc": "Point where it flies"}, "stretch": f(0, 0, 1, "Streak along the flight, seconds of motion"),
    "depth": f(0, 0, 0.95, "Spread in distance: far particles are smaller, slower, fainter"), "blend": {"type": "enum", "options": ["normal", "add"], "default": "normal", "desc": "add = light"},
    "max": f(4000, 1, LIMIT, "Most particles at once", t="int"), "seed": f(1, 0, 9999, t="int"),
}, fn=emitter, raw={"moving": True}, presets={
    "confetti_cannon": {"rate": 0, "burst": 260, "y": 1.02, "direction": -90, "spread": 46, "speed": 2100, "speed_random": 0.55, "drag": 1.5, "gravity": 900, "life": 4.5, "shape": "confetti", "size": 26, "size_end": 1, "spin": 260, "colors": ["#FF4D6D", "#FFD166", "#06D6A0", "#4CC9F0", "#B388FF"], "color_by": "random", "turbulence": 60, "fade_out": 0.15, "fade_in": 0},
    "confetti_rain": {"rate": 70, "prewarm": 5, "emitter": "line", "width": 2100, "y": -0.04, "direction": 90, "spread": 20, "speed": 180, "gravity": 160, "drag": 0.6, "life": 7, "shape": "confetti", "size": 24, "size_end": 1, "spin": 200, "turbulence": 90, "colors": ["#FF4D6D", "#FFD166", "#06D6A0", "#4CC9F0", "#B388FF"], "color_by": "random", "depth": 0.5, "fade_out": 0.05},
    "sparks": {"rate": 260, "speed": 1100, "spread": 70, "gravity": 1500, "drag": 0.8, "life": 0.9, "life_random": 0.6, "shape": "spark", "size": 13, "stretch": 0.07, "size_end": 0.4, "colors": ["#FFF6D8", "#FFC34D", "#FF5A1F", "#7A1A0400"], "blend": "add"},
    "explosion": {"rate": 0, "burst": 420, "spread": 360, "speed": 1500, "speed_random": 0.9, "drag": 3.2, "gravity": 260, "life": 1.5, "life_random": 0.5, "shape": "spark", "size": 17, "stretch": 0.06, "colors": ["#FFFFFF", "#FFD27A", "#FF6A2B", "#5A120000"], "blend": "add"},
    "fountain": {"rate": 340, "y": 0.96, "speed": 1500, "spread": 16, "gravity": 1500, "drag": 0.1, "life": 2.2, "life_random": 0.1, "shape": "circle", "size": 13, "size_end": 0.6, "softness": 0.4, "stretch": 0.02, "colors": ["#FFFFFF", "#8FD8FF", "#3F9BFF"], "opacity": 0.85},
    "smoke": {"rate": 24, "prewarm": 4, "y": 0.94, "speed": 330, "spread": 34, "gravity": -90, "drag": 0.5, "life": 3.8, "shape": "smoke", "size": 150, "size_end": 3.6, "colors": ["#E6E9EF", "#9AA0AC"], "opacity": 0.3, "fade_in": 0.12, "fade_out": 0.8, "spin": 26, "turbulence": 110, "wind": 40},
    "embers": {"rate": 60, "prewarm": 5, "emitter": "line", "width": 2000, "y": 1.02, "speed": 200, "spread": 50, "gravity": -60, "drag": 0.3, "life": 5, "shape": "soft", "size": 30, "size_end": 0.35, "turbulence": 130, "turbulence_speed": 0.6, "flicker": 0.7, "colors": ["#FFE9B0", "#FF8A2B", "#E2300F"], "blend": "add", "depth": 0.6},
    "snow": {"rate": 110, "prewarm": 12, "emitter": "line", "width": 2400, "y": -0.03, "direction": 90, "spread": 20, "speed": 150, "gravity": 0, "drag": 0, "life": 11, "shape": "circle", "softness": 0.8, "size": 15, "size_end": 1, "turbulence": 90, "turbulence_speed": 0.35, "depth": 0.75, "fade_out": 0.05, "opacity": 0.95},
    "dust": {"rate": 22, "prewarm": 9, "emitter": "box", "width": 1920, "height": 1080, "speed": 26, "spread": 360, "gravity": 0, "drag": 0, "life": 9, "shape": "soft", "size": 30, "size_end": 1, "turbulence": 70, "turbulence_speed": 0.25, "fade_in": 0.3, "opacity": 0.6, "depth": 0.6, "blend": "add", "colors": ["#FFF4DC"]},
    "magic_trail": {"rate": 220, "speed": 60, "speed_random": 0.9, "spread": 360, "gravity": 90, "drag": 1, "life": 1.3, "shape": "star", "size": 20, "size_end": 0, "colors": ["#FFFFFF", "#FFE08A", "#FF9AE0"], "color_by": "random", "spin": 120, "flicker": 0.5, "blend": "add"},
    "bubbles": {"rate": 16, "prewarm": 6, "emitter": "line", "width": 1800, "y": 1.06, "speed": 230, "spread": 14, "gravity": -30, "drag": 0.4, "life": 6.5, "shape": "bubble", "size": 74, "size_random": 0.7, "size_end": 1.15, "turbulence": 60, "colors": ["#E8FBFF", "#C9E9FF"], "fade_out": 0.06, "angle_random": 0, "depth": 0.5},
    "hearts": {"rate": 14, "y": 0.95, "emitter": "line", "width": 500, "speed": 420, "spread": 24, "gravity": -40, "drag": 0.6, "life": 3.2, "shape": "heart", "size": 64, "size_curve": [[0, 0], [0.12, 1.1], [0.2, 1], [1, 0.8]], "colors": ["#FF3B6B", "#FF7AA2", "#FF1F4B"], "color_by": "random", "turbulence": 50, "angle_random": 0.1},
    "portal": {"rate": 420, "prewarm": 1.5, "emitter": "ring", "width": 520, "height": 520, "outward": True, "speed": 170, "spread": 160, "gravity": 0, "drag": 1.4, "life": 1.1, "shape": "soft", "size": 26, "size_end": 0.25, "colors": ["#FFFFFF", "#7DF9FF", "#6A5CFF"], "blend": "add", "turbulence": 26},
})  # fmt: skip
