"""Animation presets shared by clips and text.

A preset lists where a unit comes from ("in"), goes to ("out") or how it moves ("loop").
Text units measure x/y in ems; whole clips measure them as a fraction of the canvas.
Values: a number = start value easing to neutral; a list = [progress, value, ease] steps.
"""

from __future__ import annotations

from typing import Any
from zlib import crc32

from ..core.anim import EvalCtx, ease_fn, value_noise
from ..core.errors import UserError
from ..core.model import AnimPreset
from ..render.text import NEUTRAL, Mod

P = dict[str, Any]


def _p(name: str, props: P, ease: str = "out_cubic", dur: float = 0.5, unit: str = "all", tags: str = "", **kw: Any) -> P:
    return {"name": name, "props": props, "ease": ease, "dur": dur, "unit": unit, "tags": tags, **kw}


# In/out presets. Out plays the same move backwards.
MOVES: dict[str, P] = {
    "fade": _p("Fade", {"opacity": 0}, "smooth"),
    "slide_up": _p("Slide Up", {"y": 0.35, "opacity": 0}),
    "slide_down": _p("Slide Down", {"y": -0.35, "opacity": 0}),
    "slide_left": _p("Slide Left", {"x": 0.35, "opacity": 0}),
    "slide_right": _p("Slide Right", {"x": -0.35, "opacity": 0}),
    "fly_up": _p("Fly In From Bottom", {"y": 1.1}, "out_quint", 0.6),
    "fly_down": _p("Fly In From Top", {"y": -1.1}, "out_quint", 0.6),
    "fly_left": _p("Fly In From Right", {"x": 1.1}, "out_quint", 0.6),
    "fly_right": _p("Fly In From Left", {"x": -1.1}, "out_quint", 0.6),
    "rise": _p("Rise", {"y": 0.08, "opacity": 0}, "out_quint", 0.7, tags="subtle elegant"),
    "drop": _p("Drop", {"y": -1.0}, "out_bounce", 0.8),
    "zoom_in": _p("Zoom In", {"scale": 0.4, "opacity": 0}),
    "zoom_out": _p("Zoom Out", {"scale": 1.8, "opacity": 0}),
    "zoom_in_soft": _p("Soft Zoom", {"scale": 0.92, "opacity": 0}, "out_quint", 0.7, tags="subtle"),
    "zoom_blur": _p("Zoom Blur", {"scale": 2.2, "opacity": 0, "blur": 0.5}, "out_quart", 0.45),
    "pop": _p("Pop", {"scale": 0, "opacity": [[0, 0], [0.2, 1]]}, "out_back", 0.35, tags="caption bouncy"),
    "pop_soft": _p("Soft Pop", {"scale": 0.8, "opacity": [[0, 0], [0.3, 1]]}, "out_back", 0.28, tags="caption"),
    "elastic": _p("Elastic", {"scale": 0, "opacity": [[0, 0], [0.1, 1]]}, "out_elastic", 0.9),
    "spring_up": _p("Spring Up", {"y": 0.7, "opacity": [[0, 0], [0.25, 1]]}, "spring(180,12)", 0.8),
    "bounce_in": _p("Bounce In", {"scale": [[0, 0.3, "out_quad"], [0.5, 1.12, "in_out_sine"], [0.72, 0.94, "in_out_sine"], [1, 1]], "opacity": [[0, 0], [0.25, 1]]}, "linear", 0.6),
    "jelly": _p("Jelly", {"sx": [[0, 0, "out_quad"], [0.3, 1.25, "in_out_sine"], [0.5, 0.85, "in_out_sine"], [0.72, 1.08, "in_out_sine"], [1, 1]], "sy": [[0, 0, "out_quad"], [0.3, 0.75, "in_out_sine"], [0.5, 1.18, "in_out_sine"], [0.72, 0.95, "in_out_sine"], [1, 1]]}, "linear", 0.8),
    "stamp": _p("Stamp", {"scale": 2.6, "opacity": [[0, 0], [0.4, 1]], "rot": -8}, "in_expo", 0.3, tags="impact"),
    "slam": _p("Slam", {"scale": [[0, 3.2, "in_quart"], [0.55, 0.94, "out_quad"], [1, 1]], "opacity": [[0, 0], [0.3, 1]], "blur": [[0, 0.4], [0.5, 0]]}, "linear", 0.4, tags="impact"),
    "spin_in": _p("Spin In", {"rot": -180, "scale": 0.2, "opacity": 0}, "out_back", 0.7),
    "spin_360": _p("Spin 360", {"rot": -360, "scale": 0.3, "opacity": [[0, 0], [0.3, 1]]}, "out_quart", 0.9),
    "swing": _p("Swing", {"rot": [[0, -28, "in_out_sine"], [0.3, 16, "in_out_sine"], [0.58, -8, "in_out_sine"], [0.8, 3, "in_out_sine"], [1, 0]], "opacity": [[0, 0], [0.15, 1]]}, "linear", 1.0),
    "tilt_in": _p("Tilt In", {"rot": 12, "y": 0.4, "opacity": 0}, "out_back", 0.6),
    "roll_in": _p("Roll In", {"rot": -240, "x": -0.8, "opacity": [[0, 0], [0.2, 1]]}, "out_quart", 0.8),
    "flip_x": _p("Flip Up", {"rx": 90, "opacity": [[0, 0], [0.2, 1]]}, "out_back", 0.6),
    "flip_y": _p("Flip Side", {"ry": 90, "opacity": [[0, 0], [0.2, 1]]}, "out_back", 0.6),
    "door": _p("Door", {"ry": 110, "x": -0.12, "opacity": [[0, 0], [0.2, 1]]}, "out_cubic", 0.7),
    "tumble": _p("Tumble", {"rx": -100, "y": 0.6, "opacity": 0}, "out_quart", 0.8),
    "blur_in": _p("Blur In", {"blur": 0.6, "opacity": 0}, "out_cubic", 0.6, tags="elegant cinematic"),
    "blur_rise": _p("Blur Rise", {"blur": 0.45, "y": 0.25, "opacity": 0}, "out_quint", 0.8, tags="elegant apple"),
    "focus": _p("Focus Pull", {"blur": 1.0, "scale": 1.08}, "out_cubic", 0.8, tags="cinematic"),
    "wipe_right": _p("Wipe Right", {"wipe_r": 1}, "in_out_cubic", 0.6),
    "wipe_left": _p("Wipe Left", {"wipe_l": 1}, "in_out_cubic", 0.6),
    "wipe_up": _p("Wipe Up", {"wipe_t": 1}, "in_out_cubic", 0.6),
    "wipe_down": _p("Wipe Down", {"wipe_b": 1}, "in_out_cubic", 0.6),
    "open_h": _p("Open Horizontal", {"wipe_l": 0.5, "wipe_r": 0.5}, "in_out_quart", 0.6),
    "open_v": _p("Open Vertical", {"wipe_t": 0.5, "wipe_b": 0.5}, "in_out_quart", 0.6),
    "stretch_h": _p("Stretch Wide", {"sx": 3.0, "sy": 0.2, "opacity": 0, "blur": 0.2}, "out_expo", 0.5),
    "stretch_v": _p("Stretch Tall", {"sy": 3.0, "sx": 0.3, "opacity": 0, "blur": 0.2}, "out_expo", 0.5),
    "squeeze": _p("Squeeze", {"sx": 0}, "out_back", 0.5),
    "unfold": _p("Unfold", {"sy": 0}, "out_back", 0.5),
    "skew_in": _p("Skew In", {"skew": 40, "x": -0.6, "opacity": 0}, "out_quart", 0.6),
    "whip_left": _p("Whip Left", {"x": 1.4, "blur": 0.7}, "out_expo", 0.45),
    "whip_right": _p("Whip Right", {"x": -1.4, "blur": 0.7}, "out_expo", 0.45),
    "whip_up": _p("Whip Up", {"y": 1.4, "blur": 0.7}, "out_expo", 0.45),
    "flash_in": _p("Flash", {"bright": 1, "opacity": [[0, 0], [0.15, 1]]}, "out_cubic", 0.4),
    "flicker": _p("Flicker", {"opacity": [[0, 0, "hold"], [0.12, 1, "hold"], [0.2, 0.1, "hold"], [0.34, 1, "hold"], [0.42, 0.3, "hold"], [0.55, 1, "hold"], [0.62, 0.5, "hold"], [0.7, 1]]}, "linear", 0.7, tags="neon glitch"),
    "glitch_in": _p("Glitch In", {"x": [[0, 0.12, "hold"], [0.15, -0.1, "hold"], [0.3, 0.06, "hold"], [0.45, -0.04, "hold"], [0.6, 0]], "skew": [[0, 25, "hold"], [0.2, -18, "hold"], [0.4, 8, "hold"], [0.6, 0]], "opacity": [[0, 0, "hold"], [0.1, 1, "hold"], [0.25, 0.2, "hold"], [0.35, 1]]}, "linear", 0.5),
    "none": _p("Cut", {}, "linear", 0.0),
}  # fmt: skip

# Text presets: a move plus a default unit and stagger.
TEXT: dict[str, P] = {
    "type": _p("Typewriter", {"opacity": [[0, 0, "hold"], [0.01, 1]]}, "linear", 1.2, "char"),
    "char_fade": _p("Letters Fade", {"opacity": 0}, "smooth", 0.8, "char"),
    "char_rise": _p("Letters Rise", {"y": 0.6, "opacity": 0}, "out_back", 0.8, "char"),
    "char_drop": _p("Letters Drop", {"y": -1.0, "opacity": [[0, 0], [0.2, 1]]}, "out_bounce", 1.0, "char"),
    "char_pop": _p("Letters Pop", {"scale": 0}, "out_back", 0.7, "char"),
    "char_spin": _p("Letters Spin", {"rot": 180, "scale": 0, "opacity": 0}, "out_back", 0.9, "char"),
    "char_flip": _p("Letters Flip", {"ry": 90, "opacity": [[0, 0], [0.1, 1]]}, "out_cubic", 0.8, "char"),
    "char_blur": _p("Letters Unblur", {"blur": 0.35, "opacity": 0}, "out_cubic", 1.0, "char", tags="elegant cinematic"),
    "char_wave": _p("Letters Wave In", {"y": [[0, 1.0, "out_quad"], [0.5, -0.25, "in_out_sine"], [1, 0]], "opacity": [[0, 0], [0.2, 1]]}, "linear", 1.0, "char"),
    "char_scatter": _p("Letters Gather", {"x": "rand:3", "y": "rand:2", "rot": "rand:180", "opacity": 0}, "out_quint", 1.0, "char"),
    "char_random": _p("Random Letters", {"opacity": 0}, "smooth", 1.0, "char", order="random"),
    "char_slide": _p("Letters Slide", {"x": 0.8, "opacity": 0}, "out_quint", 0.9, "char"),
    "char_zoom": _p("Letters Zoom", {"scale": 3, "opacity": 0}, "out_quart", 0.9, "char"),
    "char_squash": _p("Letters Squash", {"sy": 0, "y": 0.35}, "out_elastic", 1.2, "char"),
    "tracking": _p("Tracking In", {"opacity": 0, "blur": 0.12, "x": "spread:0.35"}, "out_quint", 1.2, "char", stagger=0.0, tags="cinematic title"),
    "word_fade": _p("Words Fade", {"opacity": 0}, "smooth", 0.9, "word"),
    "word_rise": _p("Words Rise", {"y": 0.5, "opacity": 0}, "out_quint", 0.9, "word"),
    "word_pop": _p("Words Pop", {"scale": 0.3, "opacity": 0}, "out_back", 0.8, "word"),
    "word_blur": _p("Words Unblur", {"blur": 0.4, "opacity": 0, "y": 0.15}, "out_cubic", 1.0, "word", tags="apple elegant"),
    "word_slam": _p("Words Slam", {"scale": 2.4, "opacity": [[0, 0], [0.4, 1]]}, "in_quart", 0.9, "word"),
    "word_flip": _p("Words Flip", {"rx": 90, "opacity": [[0, 0], [0.1, 1]]}, "out_back", 0.9, "word"),
    "word_cut": _p("Words Appear", {"opacity": [[0, 0, "hold"], [0.01, 1]]}, "linear", 1.2, "word"),
    "word_swing": _p("Words Swing", {"rot": [[0, -20, "in_out_sine"], [0.4, 10, "in_out_sine"], [0.7, -4, "in_out_sine"], [1, 0]], "opacity": [[0, 0], [0.2, 1]]}, "linear", 1.0, "word"),
    "line_rise": _p("Lines Rise", {"y": 0.8, "opacity": 0}, "out_quint", 0.9, "line"),
    "line_slide": _p("Lines Slide", {"x": -1.5, "opacity": 0}, "out_quint", 0.9, "line"),
    "line_alternate": _p("Lines Alternate", {"x": "alt:2.5", "opacity": 0}, "out_quint", 0.9, "line"),
    "line_fade": _p("Lines Fade", {"opacity": 0}, "smooth", 0.9, "line"),
    "line_zoom": _p("Lines Zoom", {"scale": 0.6, "opacity": 0}, "out_back", 0.9, "line"),
}  # fmt: skip

LOOPS: dict[str, P] = {
    "pulse": _p("Pulse", {"scale": "1+0.05*sin(tau*t*1.2)"}),
    "heartbeat": _p("Heartbeat", {"scale": "1+0.12*exp(-8*fract(t*1.1))+0.08*exp(-8*fract(t*1.1+0.8))"}),
    "breathe": _p("Breathe", {"scale": "1+0.025*sin(tau*t*0.35)"}, tags="subtle"),
    "float": _p("Float", {"y": "0.012*sin(tau*t*0.4)", "rot": "0.8*sin(tau*t*0.27)"}, tags="subtle"),
    "bob": _p("Bob", {"y": "0.03*sin(tau*t*0.8)"}),
    "bounce": _p("Bounce", {"y": "-0.06*abs(sin(pi*t*1.6))"}),
    "sway": _p("Sway", {"rot": "4*sin(tau*t*0.5)"}),
    "swing_loop": _p("Swing", {"rot": "10*sin(tau*t*0.8)"}),
    "wiggle": _p("Wiggle", {"rot": "3*noise(t*6,1)", "x": "0.006*noise(t*6,2)", "y": "0.006*noise(t*6,3)"}),
    "shake": _p("Shake", {"x": "0.012*noise(t*18,1)", "y": "0.012*noise(t*18,2)", "rot": "1.2*noise(t*18,3)"}),
    "shake_hard": _p("Hard Shake", {"x": "0.035*noise(t*24,1)", "y": "0.035*noise(t*24,2)", "rot": "3*noise(t*24,3)"}),
    "handheld": _p("Handheld Camera", {"x": "0.006*noise(t*1.1,1)+0.002*noise(t*4,4)", "y": "0.006*noise(t*0.9,2)+0.002*noise(t*4,5)", "rot": "0.5*noise(t*0.7,3)", "scale": "1.025"}, tags="camera"),
    "spin": _p("Spin", {"rot": "360*t*0.25"}),
    "spin_fast": _p("Fast Spin", {"rot": "360*t*1.2"}),
    "flip_loop": _p("Flip", {"ry": "360*t*0.4"}),
    "coin": _p("Coin", {"ry": "360*t"}),
    "blink": _p("Blink", {"opacity": "1 if fract(t*1.5)<0.55 else 0"}),
    "glow_pulse": _p("Glow Pulse", {"bright": "0.12+0.12*sin(tau*t)"}),
    "neon_flicker": _p("Neon Flicker", {"opacity": "0.35 if noise(t*14,1)>0.55 else 1"}),
    "drift_left": _p("Drift Left", {"x": "-0.01*t"}),
    "drift_right": _p("Drift Right", {"x": "0.01*t"}),
    "drift_up": _p("Drift Up", {"y": "-0.01*t"}),
    "slow_zoom": _p("Slow Zoom In", {"scale": "1+0.03*t"}, tags="camera ken burns"),
    "slow_zoom_out": _p("Slow Zoom Out", {"scale": "1.2-0.03*min(t,6)"}, tags="camera ken burns"),
    "beat_pulse": _p("Beat Pulse", {"scale": "1+0.12*audio('bass')"}, tags="audio reactive"),
    "beat_shake": _p("Beat Shake", {"x": "0.03*audio('bass')*noise(t*30,1)", "y": "0.03*audio('bass')*noise(t*30,2)"}, tags="audio reactive"),
    "wave": _p("Wave", {"y": "0.18*sin(tau*(t*0.8-i*0.09))"}, unit="char"),
    "wave_rot": _p("Rocking Letters", {"rot": "8*sin(tau*(t*0.8-i*0.1))"}, unit="char"),
    "jitter": _p("Jitter", {"x": "0.03*noise(floor(t*12)*7.3+i,1)", "y": "0.03*noise(floor(t*12)*5.1+i,2)", "rot": "4*noise(floor(t*12)*3.7+i,3)"}, unit="char"),
    "letter_pulse": _p("Letter Pulse", {"scale": "1+0.18*max(0,sin(tau*(t*0.7-i*0.07)))"}, unit="char"),
    "rainbow": _p("Rainbow", {"hue": "t*0.3-i*0.05"}, unit="char"),
    "shine": _p("Shine Sweep", {"bright": "0.9*exp(-pow((fract(t*0.45)*(n+8)-4-i)*0.6,2))"}, unit="char"),
    "word_bounce": _p("Word Bounce", {"y": "-0.12*abs(sin(pi*(t*1.4-i*0.15)))"}, unit="word"),
}  # fmt: skip


def _step(steps: list[Any], p: float, ease: str) -> float:
    prev = steps[0]
    if p <= prev[0]:
        return float(prev[1])
    for s in steps[1:]:
        if p <= s[0]:
            k = (p - prev[0]) / max(1e-9, s[0] - prev[0])
            return float(prev[1]) + (float(s[1]) - float(prev[1])) * ease_fn(prev[2] if len(prev) > 2 else ease)(k)
        prev = s
    return float(steps[-1][1])


_NEUTRAL = {"opacity": 1.0, "scale": 1.0, "sx": 1.0, "sy": 1.0}


def _apply(vals: dict[str, float], strength: float = 1.0) -> Mod:
    g = {k: (_NEUTRAL.get(k, 0.0) + (v - _NEUTRAL.get(k, 0.0)) * strength) for k, v in vals.items()}
    s = g.get("scale", 1.0)
    m = Mod(
        x=g.get("x", 0.0), y=g.get("y", 0.0), sx=s * g.get("sx", 1.0), sy=s * g.get("sy", 1.0), rot=g.get("rot", 0.0),
        opacity=max(0.0, min(1.0, g.get("opacity", 1.0))), blur=max(0.0, g.get("blur", 0.0)), skew=g.get("skew", 0.0), rx=g.get("rx", 0.0),
        ry=g.get("ry", 0.0), bright=g.get("bright", 0.0), wipe=(g.get("wipe_l", 0.0), g.get("wipe_t", 0.0), g.get("wipe_r", 0.0), g.get("wipe_b", 0.0)),
    )  # fmt: skip
    if "hue" in g:
        import colorsys

        r, gg, b = colorsys.hls_to_rgb(g["hue"] % 1.0, 0.6, 1.0)
        m.color = (r, gg, b, 1.0)
    return m


def preset(name: str, slot: str) -> P:
    tables = (LOOPS,) if slot == "loop" else (MOVES, TEXT)
    for t in tables:
        if name in t:
            return t[name]
    known = [k for t in tables for k in t]
    near = [k for k in known if name.split("_")[0] in k]
    raise UserError(f"Unknown {slot} animation {name!r}", f"Try {', '.join(near[:12] or known[:24])}. catalog(kind='animations') lists all.")


def effective_unit(a: AnimPreset, slot: str) -> str:
    return a.unit if a.unit != "all" else preset(a.type, slot)["unit"]


def _resolve(v: Any, p: float, k: float, i: int, n: int, prop: str, ease: str, seed: float) -> float:
    base = _NEUTRAL.get(prop, 0.0)
    if isinstance(v, list):
        return _step(v, p, ease)
    if isinstance(v, str):
        kind, amt = v.split(":")
        a = float(amt)
        if kind == "rand":
            v = a * value_noise(i * 7.77 + 0.5, seed + crc32(prop.encode()) % 97)
        elif kind == "alt":
            v = a if i % 2 else -a
        else:  # spread away from the middle
            v = a * (i - (n - 1) / 2)
    return float(v) + (base - float(v)) * k


def edge_mod(a: AnimPreset, slot: str, t: float, clip_dur: float, i: int = 0, n: int = 1, seed: float = 0.0) -> Mod:
    """State of unit i of n for an in or out animation at clip time t."""
    pr = preset(a.type, slot)
    total = max(1e-3, a.duration)
    x = (t - a.delay) if slot == "in" else (clip_dur - a.delay - t)
    if x >= total:
        return NEUTRAL
    order = a.order if a.order != "forward" else pr.get("order", "forward")
    j = i
    if order == "backward":
        j = n - 1 - i
    elif order == "center":
        j = abs(i - (n - 1) / 2)
    elif order == "edges":
        j = (n - 1) / 2 - abs(i - (n - 1) / 2)
    elif order == "random":
        ranks = sorted(range(n), key=lambda q: value_noise(q * 3.3 + 0.5, 5))
        j = ranks.index(i)
    if n > 1:
        st = a.stagger if a.stagger is not None else pr.get("stagger")
        span = st * (n - 1) if st is not None else total * 0.6
        span = min(span, total * 0.9)
        own = total - span
        x -= span * (j / (n - 1))
    else:
        own = total
    p = max(0.0, min(1.0, x / max(1e-3, own)))
    ease = a.ease or pr["ease"]
    k = ease_fn(ease)(p)
    props = {**pr["props"], **{q: v for q, v in a.params.items() if q not in ("strength",)}}
    vals = {q: _resolve(v, p, k, i, n, q, ease, seed) for q, v in props.items()}
    return _apply(vals, float(a.params.get("strength", 1.0)))


def loop_mod(a: AnimPreset, ctx: EvalCtx, i: int = 0, n: int = 1) -> Mod:
    from ..core.anim import eval_expr

    pr = preset(a.type, "loop")
    speed = float(a.params.get("speed", 1.0))
    c = EvalCtx(t=max(0.0, ctx.own - a.delay) * speed, dur=ctx.dur, T=ctx.T, fps=ctx.fps, w=ctx.w, h=ctx.h, seed=ctx.seed, audio=ctx.audio, vars={"i": i, "n": n})
    vals = {q: float(eval_expr(v, c, 0)) for q, v in pr["props"].items()}
    return _apply(vals, float(a.params.get("strength", 1.0)))


def combine(a: Mod, b: Mod) -> Mod:
    if a is NEUTRAL:
        return b
    if b is NEUTRAL:
        return a
    return Mod(
        a.x + b.x, a.y + b.y, a.sx * b.sx, a.sy * b.sy, a.rot + b.rot, a.opacity * b.opacity, max(a.blur, b.blur), a.skew + b.skew, a.rx + b.rx, a.ry + b.ry,
        b.color or a.color, a.bright + b.bright, tuple(max(p, q) for p, q in zip(a.wipe, b.wipe)), b.box or a.box,  # type: ignore[arg-type]
    )  # fmt: skip


def clip_mod(anims: tuple[AnimPreset | None, AnimPreset | None, AnimPreset | None], ctx: EvalCtx, i: int = 0, n: int = 1) -> Mod:
    """Combined in, out and loop state."""
    ain, aout, aloop = anims
    m = NEUTRAL
    if ain and ctx.t < ain.delay + ain.duration:
        m = combine(m, edge_mod(ain, "in", ctx.t, ctx.dur, i, n, ctx.seed))
    if aout and ctx.t > ctx.dur - aout.delay - aout.duration:
        m = combine(m, edge_mod(aout, "out", ctx.t, ctx.dur, i, n, ctx.seed))
    if aloop:
        m = combine(m, loop_mod(aloop, ctx, i, n))
    return m


def listing() -> list[dict[str, Any]]:
    out = []
    for kind, table in (("in/out", MOVES), ("in/out text", TEXT), ("loop", LOOPS)):
        for k, v in table.items():
            out.append({"id": k, "name": v["name"], "slot": kind, "unit": v["unit"], "duration": v["dur"], "tags": v["tags"]})
    return out


