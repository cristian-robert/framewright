"""Animated values: keyframes, easing curves and expressions.

Any numeric, vector or colour parameter may be written as:
  - a constant                 12  |  [10, 20]  |  "#FF0000"  |  "50%"
  - keyframes                  {"kf": [{"t": 0, "v": 0, "ease": "out_cubic"}, {"t": 1, "v": 100}], "loop": "none"}
  - an expression              {"expr": "value + wiggle(3, 20)", "value": 10}

Keyframe times are seconds from the start of the clip. "ease" shapes the move from that keyframe to the next one.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .color import is_color, parse_color
from .errors import UserError

EaseFn = Callable[[float], float]

# --------------------------------------------------------------------------- easing


def _in_out(f: EaseFn) -> EaseFn:
    return lambda x: f(2 * x) / 2 if x < 0.5 else 1 - f(2 - 2 * x) / 2


def _out(f: EaseFn) -> EaseFn:
    return lambda x: 1 - f(1 - x)


def _bounce_out(x: float) -> float:
    n, d = 7.5625, 2.75
    if x < 1 / d:
        return n * x * x
    if x < 2 / d:
        x -= 1.5 / d
        return n * x * x + 0.75
    if x < 2.5 / d:
        x -= 2.25 / d
        return n * x * x + 0.9375
    x -= 2.625 / d
    return n * x * x + 0.984375


def _elastic_in(x: float) -> float:
    if x in (0.0, 1.0):
        return x
    return -(2 ** (10 * x - 10)) * math.sin((x * 10 - 10.75) * (2 * math.pi) / 3)


_BASE: dict[str, EaseFn] = {
    "sine": lambda x: 1 - math.cos(x * math.pi / 2),
    "quad": lambda x: x * x,
    "cubic": lambda x: x**3,
    "quart": lambda x: x**4,
    "quint": lambda x: x**5,
    "expo": lambda x: 0.0 if x <= 0 else 2 ** (10 * x - 10),
    "circ": lambda x: 1 - math.sqrt(max(0.0, 1 - x * x)),
    "back": lambda x: 2.70158 * x**3 - 1.70158 * x * x,
    "elastic": _elastic_in,
    "bounce": lambda x: 1 - _bounce_out(1 - x),
}

EASES: dict[str, EaseFn] = {
    "linear": lambda x: x,
    "hold": lambda x: 0.0 if x < 1 else 1.0,
    "smooth": lambda x: x * x * (3 - 2 * x),
    "smoother": lambda x: x**3 * (x * (x * 6 - 15) + 10),
}
for _n, _f in _BASE.items():
    EASES[f"in_{_n}"] = _f
    EASES[f"out_{_n}"] = _out(_f)
    EASES[f"in_out_{_n}"] = _in_out(_f)
EASES["ease"] = EASES["smooth"]
EASES["ease_in"] = EASES["in_cubic"]
EASES["ease_out"] = EASES["out_cubic"]
EASES["ease_in_out"] = EASES["in_out_cubic"]


def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> EaseFn:
    def comp(a: float, b: float, s: float) -> float:
        return 3 * a * s * (1 - s) ** 2 + 3 * b * s * s * (1 - s) + s**3

    def f(x: float) -> float:
        if x <= 0 or x >= 1:
            return x
        lo, hi, s = 0.0, 1.0, x
        for _ in range(24):
            v = comp(x1, x2, s)
            if abs(v - x) < 1e-6:
                break
            if v < x:
                lo = s
            else:
                hi = s
            s = (lo + hi) / 2
        return comp(y1, y2, s)

    return f


def spring(stiffness: float = 170, damping: float = 18, mass: float = 1) -> EaseFn:
    """Damped spring, time-normalised so it has settled at x=1."""
    w0 = math.sqrt(stiffness / mass)
    z = damping / (2 * math.sqrt(stiffness * mass))
    settle = max(0.05, 6.0 / max(1e-3, min(z, 1.0) * w0))

    def raw(t: float) -> float:
        if z < 1:
            wd = w0 * math.sqrt(1 - z * z)
            return 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + z * w0 / wd * math.sin(wd * t))
        return 1 - math.exp(-w0 * t) * (1 + w0 * t)

    end = raw(settle) or 1.0
    return lambda x: x if x in (0.0, 1.0) else raw(x * settle) / end


@lru_cache(512)
def ease_fn(name: str) -> EaseFn:
    key = name.strip()
    k = re.sub(r"[\s\-]+", "_", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", key)).lower()
    k = re.sub(r"^ease_(in|out)_(?!out$)", r"\1_", k) if k not in EASES else k
    k = re.sub(r"^ease_in_out_", "in_out_", k)
    if k in EASES:
        return EASES[k]
    m = re.fullmatch(r"(\w+)\.(in|out|inout|in_out)", key.lower())  # GSAP style: back.out
    if m:
        alias = {"power1": "quad", "power2": "cubic", "power3": "quart", "power4": "quint"}
        cand = f"{m.group(2).replace('inout', 'in_out')}_{alias.get(m.group(1), m.group(1))}"
        if cand in EASES:
            return EASES[cand]
    m = re.fullmatch(r"([\w\-]+)\(([^)]*)\)", key.lower())
    if m:
        try:
            args = [float(a) for a in m.group(2).split(",") if a.strip()]
        except ValueError:
            args = []
        fn = m.group(1).replace("-", "_")
        if fn in ("cubic_bezier", "bezier") and len(args) == 4:
            return cubic_bezier(*args)
        if fn == "spring":
            return spring(*args[:3])
        if fn == "steps" and args:
            n = max(1, int(args[0]))
            return lambda x: min(1.0, math.floor(x * n) / n) if x < 1 else 1.0
    raise UserError(
        f"Unknown easing {name!r}",
        "Use linear, hold, smooth, in_/out_/in_out_ + sine|quad|cubic|quart|quint|expo|circ|back|elastic|bounce, "
        "cubic-bezier(x1,y1,x2,y2), spring(stiffness,damping,mass) or steps(n).",
    )


# --------------------------------------------------------------------------- noise / expression helpers


def _hash(n: float) -> float:
    x = math.sin(n * 127.1 + 311.7) * 43758.5453
    return x - math.floor(x)


def value_noise(x: float, seed: float = 0) -> float:
    """Smooth noise in -1..1."""
    i = math.floor(x)
    f = x - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    a, b = _hash(i + seed * 57.31), _hash(i + 1 + seed * 57.31)
    return (a + (b - a) * f) * 2 - 1


@dataclass(slots=True)
class EvalCtx:
    """What an animated value can see when it is evaluated."""

    t: float = 0.0  # seconds since clip start
    dur: float = 1.0
    T: float = 0.0  # seconds since sequence start
    fps: float = 30.0
    w: float = 1920.0
    h: float = 1080.0
    seed: float = 0.0
    audio: Callable[[str, float], float] | None = None
    clip: Callable[[str, str, float], float] | None = None  # (name or id, field, sequence time) -> value of another clip
    vars: dict[str, float] = field(default_factory=dict)
    gone: float = 0.0  # seconds of what the clip draws by itself that lie before its start, because it was cut there
    whole: float = 0.0  # length of the clip before it was cut; 0 = it is whole

    @property
    def own(self) -> float:
        """Seconds since the drawing began: a chart, a sweep or typed letters go on after a cut."""
        return self.t + self.gone

    @property
    def span(self) -> float:
        return self.whole or self.dur


_ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.IfExp, ast.Compare, ast.BoolOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow, ast.FloorDiv, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq, ast.List, ast.Tuple, ast.Subscript,
)  # fmt: skip


def _remap(x: float, a: float, b: float, c: float, d: float) -> float:
    k = 0.0 if a == b else max(0.0, min(1.0, (x - a) / (b - a)))
    return c + (d - c) * k


def _eased(x: float, a: float, b: float, c: float, d: float, name: str = "smooth") -> float:
    k = 0.0 if a == b else max(0.0, min(1.0, (x - a) / (b - a)))
    return c + (d - c) * ease_fn(name)(k)


_CONST_FUNCS: dict[str, Any] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "abs": abs, "min": min, "max": max, "floor": math.floor,
    "ceil": math.ceil, "round": round, "sqrt": lambda x: math.sqrt(max(0.0, x)), "exp": math.exp, "pow": pow,
    "log": lambda x: math.log(max(1e-12, x)), "pi": math.pi, "tau": math.tau, "linear": _remap, "ease": _eased,
    "clamp": lambda x, a=0.0, b=1.0: max(a, min(b, x)), "noise": value_noise, "atan2": math.atan2,
    "step": lambda x, e: 1.0 if x >= e else 0.0, "fract": lambda x: x - math.floor(x),
    "lerp": lambda a, b, k: a + (b - a) * k,
}  # fmt: skip


LINKED = ("x", "y", "scale", "rotation", "z", "opacity")


def _asks(node: ast.AST) -> tuple[str, str] | None:
    """("title", "x") for clip("title").x, the only form of attribute access there is."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "clip":
        a = node.value.args
        if node.attr in LINKED and len(a) == 1 and not node.value.keywords and isinstance(a[0], ast.Constant) and isinstance(a[0].value, str):
            return a[0].value, node.attr
    return None


@lru_cache(2048)
def links(expr: str) -> list[tuple[str, str]]:
    """Clips and fields an expression reads."""
    try:
        return [q for n in ast.walk(ast.parse(expr.strip(), mode="eval")) for q in [_asks(n)] if q] if "clip" in expr else []
    except SyntaxError:
        return []


class _Clip:
    """What clip("title") stands for while an expression runs. The compiler lets only the fields in LINKED through."""

    __slots__ = ("ctx", "ref")

    def __init__(self, ctx: EvalCtx, ref: str):
        self.ctx, self.ref = ctx, ref

    def __getattr__(self, what: str) -> float:
        if self.ctx.clip is None:
            raise UserError(f'clip("{self.ref}").{what} works in fields that make the picture, not here')
        return self.ctx.clip(self.ref, what, self.ctx.T)


@lru_cache(2048)
def _compile(expr: str) -> Any:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise UserError(f"Expression does not parse: {expr!r} ({e.msg})") from None
    asked = [n for n in ast.walk(tree) if _asks(n)]
    calls = sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "clip" for n in ast.walk(tree))
    if calls != len(asked):
        raise UserError(f"clip() is used wrongly in {expr!r}", f'Write clip("name or id").field with one of: {", ".join(LINKED)}')
    for node in ast.walk(tree):
        if any(node is n for n in asked):
            continue
        if not isinstance(node, _ALLOWED):
            raise UserError(f"{type(node).__name__} is not allowed in expression {expr!r}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise UserError(f"Name {node.id!r} is not allowed in expressions")
    return compile(tree, "<expr>", "eval")


def eval_expr(expr: str, ctx: EvalCtx, value: Any) -> Any:
    seed = ctx.seed

    def wiggle(freq: float = 2, amp: float = 10, s: float = 0) -> Any:
        if isinstance(value, (list, tuple)):
            return [v + amp * value_noise(ctx.t * freq, seed + s + i * 13) for i, v in enumerate(value)]
        return (value or 0) + amp * value_noise(ctx.t * freq, seed + s)

    env: dict[str, Any] = {
        **_CONST_FUNCS, "clip": lambda ref: _Clip(ctx, ref), **ctx.vars,
        "t": ctx.t, "dur": ctx.dur, "p": ctx.t / ctx.dur if ctx.dur else 0.0, "T": ctx.T, "fps": ctx.fps,
        "frame": round(ctx.T * ctx.fps), "w": ctx.w, "h": ctx.h, "value": value,
        "wiggle": wiggle, "random": lambda s=0: _hash(seed + s),
        "shake": lambda freq=8, amp=10, s=0: amp * value_noise(ctx.t * freq, seed + s),
        "audio": lambda band="level", smooth=0.0: ctx.audio(band, ctx.T) if ctx.audio else 0.0,
        "loop": lambda period=1.0: (ctx.t % period) / period if period else 0.0,
        "pingpong": lambda period=1.0: 1 - abs(((ctx.t / period) % 2) - 1) if period else 0.0,
    }  # fmt: skip
    try:
        return eval(_compile(expr), {"__builtins__": {}}, env)  # noqa: S307 - AST whitelisted above
    except UserError:
        raise
    except Exception as e:
        raise UserError(f"Expression {expr!r} failed: {e}", f"Available names: {', '.join(sorted(env))}") from None


# --------------------------------------------------------------------------- evaluation


def is_animated(v: Any) -> bool:
    return isinstance(v, dict) and ("kf" in v or "expr" in v)


def _num(v: Any, ref: float | None) -> Any:
    if isinstance(v, str) and v.endswith("%") and ref is not None:
        return float(v[:-1]) / 100 * ref
    return v


def _lerp(a: Any, b: Any, k: float) -> Any:
    if isinstance(a, bool) or isinstance(b, bool):
        return a if k < 1 else b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * k
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        la = list(a) if isinstance(a, (list, tuple)) else [a] * len(b)
        lb = list(b) if isinstance(b, (list, tuple)) else [b] * len(la)
        return [_lerp(x, y, k) for x, y in zip(la, lb)]
    if isinstance(a, str) and isinstance(b, str):
        if a.endswith("%") and b.endswith("%"):
            return f"{_lerp(float(a[:-1]), float(b[:-1]), k)}%"
        if is_color(a) and is_color(b):
            return _lerp(parse_color(a), parse_color(b), k)
    return a if k < 1 else b


def _catmull(p0: Any, p1: Any, p2: Any, p3: Any, k: float) -> Any:
    if isinstance(p1, (list, tuple)):
        return [_catmull(a, b, c, d, k) for a, b, c, d in zip(p0, p1, p2, p3)]
    return 0.5 * (2 * p1 + (p2 - p0) * k + (2 * p0 - 5 * p1 + 4 * p2 - p3) * k * k + (3 * p1 - p0 - 3 * p2 + p3) * k**3)


def _numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) or (isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v))


def eval_keyframes(spec: dict[str, Any], t: float, ref: float | None = None) -> Any:
    kfs = spec["kf"]
    if not kfs:
        return 0.0
    first, last = kfs[0]["t"], kfs[-1]["t"]
    loop = spec.get("loop", "none")
    span = last - first
    if loop != "none" and span > 0 and t > first:
        cyc = (t - first) / span
        n = math.floor(cyc)
        frac = cyc - n
        if loop == "pingpong" and n % 2:
            frac = 1 - frac
        base = first + frac * span
        out = eval_keyframes({**spec, "loop": "none"}, base, ref)
        if loop == "offset" and _numeric(out):
            a, b = _num(kfs[0]["v"], ref), _num(kfs[-1]["v"], ref)
            delta = _lerp(a, b, 1.0)
            if isinstance(out, (int, float)):
                return out + n * (delta - a)
            return [o + n * (d - s) for o, d, s in zip(out, delta, a)]
        return out
    if t <= first:
        return _num(kfs[0]["v"], ref)
    if t >= last:
        return _num(kfs[-1]["v"], ref)
    lo, hi = 0, len(kfs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if kfs[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    a, b = kfs[lo], kfs[hi]
    x = (t - a["t"]) / max(1e-9, b["t"] - a["t"])
    k = ease_fn(a.get("ease") or spec.get("ease") or "linear")(x)
    va, vb = _num(a["v"], ref), _num(b["v"], ref)
    if spec.get("interp") == "spline" and _numeric(va) and _numeric(vb) and len(kfs) > 2:
        p0 = _num(kfs[max(0, lo - 1)]["v"], ref)
        p3 = _num(kfs[min(len(kfs) - 1, hi + 1)]["v"], ref)
        return _catmull(p0, va, vb, p3, k)
    return _lerp(va, vb, k)


def evaluate(v: Any, ctx: EvalCtx, ref: float | None = None) -> Any:
    """Resolve a possibly animated value. ``ref`` is what 100% means."""
    if isinstance(v, dict):
        if "expr" in v:
            base = v.get("value", 0)
            base = evaluate(base, ctx, ref) if isinstance(base, dict) else _num(base, ref)
            if "kf" in v:
                base = eval_keyframes(v, ctx.t, ref)
            return eval_expr(v["expr"], ctx, base)
        if "kf" in v:
            return eval_keyframes(v, ctx.t, ref)
        return v
    return _num(v, ref)


def num(v: Any, ctx: EvalCtx, ref: float | None = None, default: float = 0.0) -> float:
    r = evaluate(v, ctx, ref)
    if isinstance(r, (list, tuple)):
        r = r[0] if r else default
    if r is None:
        return default
    try:
        return float(r)
    except (TypeError, ValueError):
        raise UserError(f"Expected a number, got {r!r}") from None


def vec2(v: Any, ctx: EvalCtx, ref: tuple[float, float] | None = None) -> tuple[float, float]:
    r = evaluate(v, ctx)
    if isinstance(r, (list, tuple)):
        if not r:
            raise UserError("Expected one or two numbers, got an empty list")
        x, y = (r[0], r[1]) if len(r) > 1 else (r[0], r[0])
    else:
        x = y = r
    if ref:
        x, y = _num(x, ref[0]), _num(y, ref[1])
    return float(x), float(y)


def color(v: Any, ctx: EvalCtx) -> tuple[float, float, float, float]:
    return parse_color(evaluate(v, ctx))


def max_abs(v: Any, default: float = 0.0) -> float:
    """Largest magnitude a value can reach. Used to size buffers once per clip."""
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return abs(float(v))
    if isinstance(v, (list, tuple)):
        return max((max_abs(x, default) for x in v), default=default)
    if isinstance(v, dict):
        if "expr" in v:
            return max(default, max_abs(v.get("value", 0))) * 1.5 + (0 if v.get("value") else default)
        if "kf" in v:
            return max((max_abs(k["v"], default) for k in v["kf"]), default=default)
    return default


def normalise(v: Any, fps: float, dur: float) -> Any:
    """Turn the keyframe shorthands agents write into the canonical stored form.

    Accepts [[t, v], [t, v, ease]], [{"t","v","ease"}], {"kf": either}, {"from","to","ease","start","end"}.
    A time given as a spoken word ("@publish") stays a word here; spoken.settle_keys gives it its place once the clip has one.
    """
    from .spoken import is_word, nudge
    from .timecode import parse_time

    if isinstance(v, dict) and "from" in v and "to" in v:
        a, b, d = v.get("start", 0), v.get("end"), v.get("duration")
        if is_word(a) or is_word(b) or is_word(d):
            b = b if b is not None else d if is_word(d) else nudge(a, parse_time(d, fps, dur), fps) if d is not None and is_word(a) else dur if d is None else parse_time(a, fps, dur) + parse_time(d, fps, dur)
            return normalise({"kf": [[a, v["from"], v.get("ease", "smooth")], [b, v["to"]]]}, fps, dur)
        t0 = parse_time(v.get("start", 0), fps, dur)
        t1 = parse_time(v["end"], fps, dur) if "end" in v else (t0 + parse_time(v["duration"], fps, dur) if "duration" in v else dur)
        return {"kf": [{"t": round(t0, 6), "v": v["from"], "ease": v.get("ease", "smooth")}, {"t": round(t1, 6), "v": v["to"]}]}
    if isinstance(v, dict) and "expr" in v:
        _compile(v["expr"])
        return v
    if not (isinstance(v, dict) and "kf" in v):
        return v
    out = []
    for k in v["kf"]:
        if isinstance(k, (list, tuple)):
            if len(k) < 2:
                raise UserError(f"Keyframe {k!r} needs [time, value] or [time, value, ease]")
            k = {"t": k[0], "v": k[1], **({"ease": k[2]} if len(k) > 2 else {})}
        if "t" not in k or "v" not in k:
            raise UserError(f"Keyframe {k!r} needs 't' and 'v'")
        item = {"t": 0.0, "v": k["v"], "word": k["t"]} if is_word(k["t"]) else {"t": round(parse_time(k["t"], fps, dur), 6), "v": k["v"], **{q: k[q] for q in ("word", "near") if q in k}}
        if k.get("ease"):
            ease_fn(k["ease"])
            item["ease"] = k["ease"]
        out.append(item)
    out.sort(key=lambda k: k["t"])
    res: dict[str, Any] = {"kf": out}
    for key in ("loop", "interp", "ease"):
        if v.get(key):
            res[key] = v[key]
    if "base" in v:  # what the field was before a zoom moved it
        res["base"] = v["base"]
    return res


def shift(v: Any, dt: float) -> Any:
    """Move keyframes in time, for trims and splits that change a clip's start."""
    if isinstance(v, dict) and "kf" in v:
        return {**v, "kf": [{**k, "t": round(k["t"] + dt, 6)} for k in v["kf"]]}
    return v


def rescale(v: Any, k: float) -> Any:
    if isinstance(v, dict) and "kf" in v:
        return {**v, "kf": [{**f, "t": round(f["t"] * k, 6)} for f in v["kf"]]}
    return v
