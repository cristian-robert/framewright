"""Clip time <-> source time, including speed ramps, reverse, freeze and loops."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np

from .anim import EvalCtx, ease_fn, evaluate
from .model import Clip, Retime

STEP = 1 / 240


@lru_cache(512)
def _ramp_table(key: str) -> tuple[np.ndarray, float, float, float]:
    """Cumulative source time every STEP seconds, plus start time, first and last speeds."""
    pts = json.loads(key)
    ts = [float(p[0]) for p in pts]
    vs = [max(0.01, float(p[1])) for p in pts]
    es = [p[2] if len(p) > 2 else "smooth" for p in pts]
    n = max(2, int(round((ts[-1] - ts[0]) / STEP)) + 1)
    grid = ts[0] + np.arange(n) * STEP
    out = np.empty(n)
    seg = 0
    for i, t in enumerate(grid):
        while seg < len(ts) - 2 and t >= ts[seg + 1]:
            seg += 1
        a, b = ts[seg], ts[min(seg + 1, len(ts) - 1)]
        x = 0.0 if b <= a else min(1.0, max(0.0, (t - a) / (b - a)))
        k = ease_fn(es[seg])(x)
        va, vb = vs[seg], vs[min(seg + 1, len(vs) - 1)]
        out[i] = va + (vb - va) * k
    cum = np.concatenate([[0.0], np.cumsum((out[1:] + out[:-1]) / 2 * STEP)])
    return cum, ts[0], vs[0], vs[-1]


def _ramp_int(r: Retime, t: float) -> float:
    """Integral of the speed curve from its first point to t; speeds hold beyond the ends."""
    cum, t0, v0, v1 = _ramp_table(json.dumps(r.ramp))
    if t <= t0:
        return (t - t0) * v0
    x = (t - t0) / STEP
    i = int(x)
    if i >= len(cum) - 1:
        return float(cum[-1]) + (t - t0 - (len(cum) - 1) * STEP) * v1
    return float(cum[i] + (cum[i + 1] - cum[i]) * (x - i))


def _forward(r: Retime, t: float) -> float:
    """Source seconds consumed after t seconds of clip time."""
    if r.ramp:
        return _ramp_int(r, t) - _ramp_int(r, 0.0)
    return t * r.speed


def source_span(clip: Clip) -> float:
    """Seconds of source the clip uses."""
    r = clip.retime
    if r.freeze is not None:
        return 0.0
    if r.remap is not None:
        ctx = EvalCtx(dur=clip.duration)
        vals = []
        for i in range(65):
            ctx.t = clip.duration * i / 64
            vals.append(float(evaluate(r.remap, ctx)))
        return max(vals) - min(vals)
    return _forward(r, clip.duration)


def source_time(clip: Clip, local: float, src_dur: float | None = None, frame: float = 1 / 60) -> float:
    r = clip.retime
    if r.freeze is not None:
        return r.freeze
    if r.remap is not None:
        s = clip.src_in + float(evaluate(r.remap, EvalCtx(t=local, dur=clip.duration)))
    elif r.reverse:
        s = clip.src_in + _forward(r, clip.duration) - _forward(r, local) - frame
    else:
        s = clip.src_in + _forward(r, local)
    if src_dur:
        if r.loop:
            lo = clip.src_in if clip.src_in < src_dur else 0.0
            span = src_dur - lo
            s = lo + (s - lo) % span if span > 0 else s
        s = min(max(0.0, s), max(0.0, src_dur - frame * 0.5))
    return s


def clip_time(clip: Clip, src: float) -> float | None:
    """Clip-local time at which source time ``src`` is shown (None if it never is)."""
    r = clip.retime
    if r.freeze is not None:
        return None
    if r.remap is None and not r.ramp:
        rel = (src - clip.src_in) / r.speed
        if r.reverse:
            rel = clip.duration - rel
        return rel if -1e-6 <= rel <= clip.duration + 1e-6 else None
    lo, hi = 0.0, clip.duration
    a, b = source_time(clip, lo), source_time(clip, hi)
    up = b >= a
    if not (min(a, b) - 1e-6 <= src <= max(a, b) + 1e-6):
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        if (source_time(clip, mid) < src) == up:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def speed_at(clip: Clip, local: float) -> float:
    h = 1 / 120
    return (source_time(clip, local + h) - source_time(clip, local - h)) / (2 * h)


def is_plain(r: Retime) -> bool:
    return r.speed == 1.0 and not r.ramp and r.remap is None and not r.reverse and r.freeze is None and not r.loop


def duration_for_ramp(ramp: list[Any], src_len: float) -> float:
    """How long a ramp must play to consume ``src_len`` seconds of source."""
    r = Retime(ramp=ramp)
    lo, hi = 0.0, 1.0
    while _forward(r, hi) < src_len and hi < 36000:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _forward(r, mid) < src_len else (lo, mid)
    return (lo + hi) / 2
