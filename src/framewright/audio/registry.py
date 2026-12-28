"""Audio effects. Each one is a function on a stereo float32 block.

    @fx("telephone", "Telephone", "voice", "Narrow phone line", {"amount": P(1, 0, 1)}, presets={...})
    def telephone(x, sr, p, env): ...

x is [n, 2] float32; p holds plain numbers/strings; env(name) returns a per-sample array when that
parameter is keyframed, else None. Return an array of the same length unless the effect is marked tail=True.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.anim import EvalCtx, evaluate, is_animated
from ..core.errors import UserError
from ..core.model import AudioFx

FxFn = Callable[[np.ndarray, int, dict[str, Any], Callable[[str], np.ndarray | None]], np.ndarray]


def P(default: Any, lo: float | None = None, hi: float | None = None, desc: str = "", unit: str = "", options: list[str] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"default": default}
    if options:
        d |= {"type": "enum", "options": options}
    elif isinstance(default, bool):
        d["type"] = "bool"
    elif isinstance(default, str) or default is None:
        d["type"] = "string"
    else:
        d["type"] = "float"
        if lo is not None:
            d |= {"min": lo, "max": hi}
    return d | ({"desc": desc} if desc else {}) | ({"unit": unit} if unit else {})


@dataclass
class AudioSpec:
    id: str
    name: str
    category: str
    desc: str
    params: dict[str, dict[str, Any]]
    fn: FxFn
    presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    tags: str = ""

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "category": self.category, "desc": self.desc, **({"presets": list(self.presets)} if self.presets else {})}

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "params": self.params, "presets": self.presets, "tags": self.tags}


FX: dict[str, AudioSpec] = {}


def fx(id: str, name: str, category: str, desc: str, params: dict[str, dict[str, Any]] | None = None, presets: dict[str, dict[str, Any]] | None = None, tags: str = "") -> Callable[[FxFn], FxFn]:
    def deco(fn: FxFn) -> FxFn:
        FX[id] = AudioSpec(id, name, category, desc, params or {}, fn, presets or {}, tags)
        return fn

    return deco


def all_fx() -> dict[str, AudioSpec]:
    from . import fx as _fx  # noqa: F401 - registers

    return FX


def resolve(spec: AudioSpec, given: dict[str, Any]) -> dict[str, Any]:
    out = {k: v["default"] for k, v in spec.params.items()}
    g = dict(given)
    pre = g.pop("preset", None)
    if pre:
        if pre not in spec.presets:
            raise UserError(f"{spec.id} has no preset {pre!r}", f"Presets: {', '.join(spec.presets) or 'none'}")
        out.update(spec.presets[pre])
    bad = [k for k in g if k not in spec.params]
    if bad:
        raise UserError(f"Audio effect {spec.id} has no parameter {', '.join(map(repr, bad))}", f"Parameters: {', '.join(spec.params) or 'none'}")
    out.update(g)
    return out


def get(aid: str) -> AudioSpec:
    table = all_fx()
    if aid not in table:
        near = [k for k in table if any(w in k for w in aid.split("_") if len(w) > 2)]
        raise UserError(f"Unknown audio effect {aid!r}", f"Close: {', '.join(near[:10]) or 'none'}. catalog(kind='audio_effects') lists all.")
    return table[aid]


def apply_chain(x: np.ndarray, sr: int, chain: list[AudioFx], ctx: EvalCtx, t0: float = 0.0) -> np.ndarray:
    """Run effects in order. ``t0`` is the clip time of the first sample, for keyframed parameters."""
    for e in chain:
        if not e.enabled or e.mix <= 0:
            continue
        spec = get(e.type)
        vals = resolve(spec, e.params)
        moving = {k: v for k, v in vals.items() if is_animated(v)}
        plain = {k: (evaluate(v, EvalCtx(t=t0, dur=ctx.dur)) if k in moving else v) for k, v in vals.items()}
        for k, v in plain.items():
            p = spec.params[k]
            if p["type"] == "float":
                try:
                    plain[k] = float(v)
                except (TypeError, ValueError):
                    raise UserError(f"{e.type}.{k}: expected a number, got {v!r}") from None
            elif p["type"] == "enum" and v not in p["options"] and str(v) in p["options"]:
                plain[k] = str(v)  # slope: 24 means "24"
            elif p["type"] == "enum" and v not in p["options"]:
                raise UserError(f"{e.type}.{k}: {v!r} is not an option", f"Options: {', '.join(p['options'])}")

        def env(name: str, moving: dict[str, Any] = moving, n: int = len(x)) -> np.ndarray | None:
            return envelope(moving[name], n, sr, ctx, t0) if name in moving else None

        y = np.asarray(spec.fn(x, sr, plain, env), np.float32)
        if y.ndim == 1:
            y = np.repeat(y[:, None], 2, 1)
        if len(y) < len(x):
            y = np.pad(y, ((0, len(x) - len(y)), (0, 0)))
        y = np.nan_to_num(y[: len(x)])
        x = y if e.mix >= 1 else x * (1 - e.mix) + y * e.mix
    return x


def envelope(v: Any, n: int, sr: int, ctx: EvalCtx, t0: float = 0.0, rate: int = 240) -> np.ndarray:
    """Sample an animated value at control rate and interpolate to audio rate."""
    m = max(2, int(np.ceil(n / sr * rate)) + 1)
    c = EvalCtx(t=0, dur=ctx.dur, T=0, fps=ctx.fps, seed=ctx.seed, audio=ctx.audio)
    pts = np.empty(m)
    for i in range(m):
        c.t = t0 + i / rate
        c.T = ctx.T + c.t
        r = evaluate(v, c)
        pts[i] = float(r[0] if isinstance(r, (list, tuple)) else r)
    return np.interp(np.arange(n) / sr * rate, np.arange(m), pts).astype(np.float32)
