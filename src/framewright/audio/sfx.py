"""Sound effects synthesised from scratch: nothing sampled, nothing to license.

    from framewright.audio import sfx
    sfx.listing()                                   # what exists
    y = sfx.render("whoosh_fast", {"pitch": -3})    # [n, 2] float32 at 48 kHz, peak about -3 dBFS
    path = sfx.render_file("hit_cinematic", seed=2) # cached WAV

Every sound takes pitch (semitones), duration (seconds), intensity (0..1), space (0..1, room around it) and width.
``seed`` gives another take of the same sound.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache, reduce
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from ..core.errors import UserError
from ..core.paths import cache_dir
from . import fx as _fx  # noqa: F401 - registers the effects first, so the helper imports below cannot run in a circle
from .fx_creative import binaural, crush, dust
from .fx_dynamics import read_at, saturate, soft_ceiling
from .fx_eq import db2lin, pass_filter, rbj, sosf, tvf
from .fx_space import convolve, make_ir
from .fx_voice import bubbles
from .source import SR, write_wav

VERSION = 3  # raise when a sound changes, so cached files are rendered again

# --------------------------------------------------------------------------- building blocks


def tt(d: float) -> np.ndarray:
    return np.arange(max(1, int(d * SR))) / SR


def curve(pts: Sequence[tuple[float, float]], n: int, kind: str = "smooth") -> np.ndarray:
    """Breakpoints (0..1 of the length, value) to samples. 'exp' interpolates pitch-like, 'smooth' eases, 'lin' is straight."""
    x = np.linspace(0, 1, n)
    px, py = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    if kind == "exp":
        return np.exp(np.interp(x, px, np.log(np.maximum(py, 1e-5))))
    if kind == "lin":
        return np.interp(x, px, py)
    i = np.clip(np.searchsorted(px, x, "right") - 1, 0, len(px) - 2)
    u = np.clip((x - px[i]) / np.maximum(px[i + 1] - px[i], 1e-9), 0, 1)
    u = u * u * (3 - 2 * u)
    return py[i] + (py[i + 1] - py[i]) * u


def perc(t: np.ndarray, attack: float, decay: float) -> np.ndarray:
    """Struck envelope: quick rise, exponential fall that reaches -60 dB after ``decay`` seconds."""
    return np.minimum(1, t / max(attack, 1e-5)) * np.exp(-6.9 * np.maximum(t - attack, 0) / decay)


def noise(rng: np.random.Generator, n: int, tilt: float = 0.0, ch: int = 2) -> np.ndarray:
    """Noise with a spectral tilt in dB per octave (0 white, -3 pink, -6 brown), unit RMS."""
    x = rng.standard_normal((n, ch))
    if tilt:
        m = n + n % 2
        f = np.fft.rfftfreq(m, 1 / SR)
        g = np.power(np.maximum(f, 20) / 1000, tilt / 6.02)
        x = np.fft.irfft(np.fft.rfft(x, m, axis=0) * g[:, None], m, axis=0)[:n]
        x /= x.std() + 1e-12
    return x.astype(np.float32)


def lp(x: np.ndarray, f: Any, slope: float = 12) -> np.ndarray:
    return pass_filter(np.asarray(x, np.float32), SR, "lowpass", f, slope)


def hp(x: np.ndarray, f: Any, slope: float = 12) -> np.ndarray:
    return pass_filter(np.asarray(x, np.float32), SR, "highpass", f, slope)


def bp(x: np.ndarray, lo: Any, hi: Any, slope: float = 12) -> np.ndarray:
    return lp(hp(x, lo, slope), hi, slope)


def reso(x: np.ndarray, f: Any, q: Any = 4.0) -> np.ndarray:
    """Resonant band, level roughly independent of q."""
    x = np.asarray(x, np.float32)
    return tvf(x, SR, f, q, "bandpass") * np.float32(np.sqrt(np.mean(q)))


def bell(x: np.ndarray, f: float, q: float, g: float) -> np.ndarray:
    return sosf(np.asarray(x, np.float32), rbj("peak", f, SR, q, g))


def sat(x: np.ndarray, drive: float) -> np.ndarray:
    """Tube-like push, peak-normalised first so drive means the same everywhere."""
    x = np.asarray(x, np.float32)
    pk = float(np.abs(x).max(initial=0)) or 1.0
    y = saturate((x if x.ndim == 2 else x[:, None]) / pk, SR, lambda u: np.tanh(u * drive) / np.tanh(drive), 2)
    return y if x.ndim == 2 else y[:, 0]


def sine(f: Any, n: int, phase: float = 0.0) -> np.ndarray:
    f = np.broadcast_to(np.asarray(f, float), n)
    return np.sin(2 * np.pi * np.cumsum(f) / SR + phase)


def saw(f: Any, n: int, phase: float = 0.0) -> np.ndarray:
    """Band-limited saw (polynomial corner smoothing); frequency may glide."""
    dt = np.broadcast_to(np.asarray(f, float), n) / SR
    u = (np.cumsum(dt) + phase) % 1.0
    a, b = u / dt, (u - 1) / dt
    return 2 * u - 1 - np.where(u < dt, 2 * a - a * a - 1, np.where(u > 1 - dt, b * b + 2 * b + 1, 0))


def pulse(f: Any, n: int, width: Any = 0.5, phase: float = 0.0) -> np.ndarray:
    f = np.broadcast_to(np.asarray(f, float), n)
    ph = np.cumsum(f) / SR + phase
    w = np.broadcast_to(np.asarray(width, float), n)

    def ramp(p: np.ndarray) -> np.ndarray:
        u, dt = p % 1.0, f / SR
        a, b = u / dt, (u - 1) / dt
        return 2 * u - 1 - np.where(u < dt, 2 * a - a * a - 1, np.where(u > 1 - dt, b * b + 2 * b + 1, 0))

    return (ramp(ph) - ramp(ph + w)) * 0.5


def fm(f: Any, ratio: float, index: Any, n: int, fb: float = 0.0) -> np.ndarray:
    f = np.broadcast_to(np.asarray(f, float), n)
    ph = 2 * np.pi * np.cumsum(f) / SR
    m = np.sin(ph * ratio + fb * np.sin(ph * ratio))
    return np.sin(ph + np.asarray(index) * m)


def modal(freqs: Sequence[float], decays: Sequence[float], amps: Sequence[float], d: float, rng: np.random.Generator | None = None, attack: float = 0.0004) -> np.ndarray:
    """A struck object: its resonances ringing down, each at its own rate."""
    t = tt(d)
    y = np.zeros(len(t))
    for f, dec, a in zip(freqs, decays, amps):
        if f < SR * 0.45:
            y += a * np.exp(-6.9 * t / dec) * np.sin(2 * np.pi * f * t + (rng.uniform(0, 0.8) if rng else 0))
    return y * np.minimum(1, t / attack)


BAR = (1, 2.756, 5.404, 8.933, 13.34)
BELL = (0.5, 1, 1.183, 1.506, 2, 2.514, 2.662, 3.011, 4.166, 5.433, 6.796, 8.215)
GLASS = (1, 2.32, 4.25, 6.63, 9.38, 12.2)


def pan(x: np.ndarray, p: Any = 0.0) -> np.ndarray:
    """Mono to stereo at -1..1, position may move."""
    a = (np.clip(np.asarray(p, float), -1, 1) + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1).astype(np.float32) * np.float32(1.2)


def wide(x: np.ndarray, ms: float = 11.0, amount: float = 0.7) -> np.ndarray:
    """Spread a mono sound: two short, different delays mixed out of phase, mono-safe."""
    n = len(x)
    a = np.zeros(n)
    b = np.zeros(n)
    d1, d2 = int(ms / 1000 * SR), int(ms * 1.37 / 1000 * SR)
    if n > d2:
        a[d1:], b[d2:] = x[: n - d1], x[: n - d2]
    s = (a - b) * 0.5 * amount
    return np.stack([x + s, x - s], 1).astype(np.float32)


def total(parts: Iterable[np.ndarray]) -> np.ndarray:
    return reduce(np.add, parts)


def st(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(x, np.float32)[:, None], 2, 1) if x.ndim == 1 else np.asarray(x, np.float32)


def mix(*parts: tuple[np.ndarray, float] | tuple[np.ndarray, float, float], n: int = 0) -> np.ndarray:
    """Layer (sound, gain[, start seconds]) into one stereo buffer."""
    items = [(st(p[0]), p[1], int((p[2] if len(p) > 2 else 0) * SR)) for p in parts]
    m = n or max(len(x) + o for x, _, o in items)
    out = np.zeros((m, 2), np.float32)
    for x, g, o in items:
        if o < m:
            k = min(len(x), m - o)
            out[o : o + k] += x[:k] * np.float32(g)
    return out


def room(x: np.ndarray, space: str, wet: float, tail: float = 1.0, decay: float = 1.0, bright: float = 0.0) -> np.ndarray:
    """Put a sound in a space; ``tail`` seconds are added so the end can ring out."""
    x = np.pad(st(x), ((0, int(tail * SR)), (0, 0)))
    w = convolve(x, make_ir(space, SR, round(decay, 2), 1.0, round(bright, 2)))
    return x + sosf(w, rbj("highpass", 130, SR)) * np.float32(wet)  # lows stay dry, or every hit turns to mud


def norm(x: np.ndarray, peak: float = 1.0) -> np.ndarray:
    return x * np.float32(peak / max(float(np.abs(x).max(initial=0)), 1e-9))


def sprinkle(rng: np.random.Generator, n: int, rate: Any, kernels: list[np.ndarray], spread: float = 0.6, width: float = 0.9) -> np.ndarray:
    """Scatter many tiny events (drops, claps, crackles) at a rate per second that may change over time."""
    out = np.zeros((n, 2), np.float32)
    per = np.broadcast_to(np.asarray(rate, float), n) / SR / len(kernels)
    for k in kernels:
        hits = np.flatnonzero(rng.random(n) < per)
        if len(hits) == 0:
            continue
        imp = np.zeros((n, 2), np.float32)
        a = rng.lognormal(0, spread, len(hits)) * np.exp(-spread * spread / 2)
        p = 0.5 + 0.5 * width * rng.uniform(-1, 1, len(hits))
        imp[hits, 0], imp[hits, 1] = a * np.sqrt(1 - p), a * np.sqrt(p)
        ker = np.repeat(k.astype(np.float32)[:, None], 2, 1) if k.ndim == 1 else k.astype(np.float32)
        out += convolve(imp, ker)
    return out


def wander(rng: np.random.Generator, n: int, rate: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Smooth random movement, ``rate`` changes per second."""
    m = max(4, int(n / SR * rate) + 4)
    return np.interp(np.linspace(0, m - 1, n), np.arange(m), ndimage.gaussian_filter1d(rng.uniform(lo, hi, m), 0.6, mode="reflect"))


# --------------------------------------------------------------------------- registry


class C:
    """What a sound gets to work with."""

    def __init__(self, rng: np.random.Generator, dur: float, p: dict[str, Any]):
        self.rng, self.dur, self.p = rng, dur, p
        self.k = 2 ** (float(p["pitch"]) / 12)
        self.i = float(p["intensity"])
        self.n = max(256, int(dur * SR))

    def u(self, lo: float, hi: float) -> float:
        return float(self.rng.uniform(lo, hi))


Fn = Callable[[C], np.ndarray]


@dataclass
class Sound:
    id: str
    name: str
    category: str
    desc: str
    tags: str
    duration: float
    fn: Fn
    loop: bool = False  # seamless: the end runs into the start
    builds: bool = False  # starts quietly on purpose

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "category": self.category, "desc": self.desc, "tags": self.tags, "duration": self.duration, **({"loop": True} if self.loop else {})}

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "params": COMMON | {"duration": COMMON["duration"] | {"default": self.duration}}}


SFX: dict[str, Sound] = {}
COMMON: dict[str, dict[str, Any]] = {
    "pitch": {"default": 0.0, "min": -24, "max": 24, "unit": "st", "desc": "higher or lower"},
    "duration": {"default": None, "min": 0.05, "max": 120, "unit": "s", "desc": "length of the main part"},
    "intensity": {"default": 0.6, "min": 0, "max": 1, "desc": "soft to aggressive"},
    "space": {"default": 0.0, "min": 0, "max": 1, "desc": "extra room around the sound"},
    "width": {"default": 1.0, "min": 0, "max": 1, "desc": "0 is mono"},
}  # fmt: skip


def sfx(id: str, name: str, category: str, desc: str, duration: float, tags: str = "", *, loop: bool = False, builds: bool = False) -> Callable[[Fn], Fn]:
    def deco(fn: Fn) -> Fn:
        SFX[id] = Sound(id, name, category, desc, tags, duration, fn, loop, builds)
        return fn

    return deco


def variants(category: str, fn: Callable[..., np.ndarray], rows: Sequence[tuple[Any, ...]], *, loop: bool = False, builds: bool = False) -> None:
    """Many sounds from one generator: rows of (id, name, desc, duration, tags, settings)."""
    for id_, name, desc, dur, tags, kw in rows:
        kw = dict(kw)
        b = kw.pop("builds", builds)
        SFX[id_] = Sound(id_, name, category, desc, tags, dur, lambda c, kw=kw: fn(c, **kw), loop, b)


# --------------------------------------------------------------------------- whooshes


def whoosh(c: C, lo: float = 250, hi: float = 2600, end: float = 400, peak: float = 0.5, q: float = 1.1, path: str = "lr", sharp: float = 1.0, body: float = 0.35, air: float = 0.3, flutter: float = 0.0, tail: float = 0.25, wet: float = 0.1) -> np.ndarray:
    """Air rushing past: a moving band of noise, a darker body under it, hiss on top, travelling across the stage."""
    n, rng, k = c.n, c.rng, c.k
    g = curve([(0, 0), (peak * 0.55, 0.13), (peak, 1), (peak + (1 - peak) * 0.45, 0.2), (1, 0)], n) ** sharp
    fc = curve([(0, lo), (peak, hi * (0.8 + 0.4 * c.i)), (1, end)], n, "exp") * k * (1 + 0.12 * (wander(rng, n, 9) - 0.5))
    src = noise(rng, n, -1.5)
    main = reso(src, fc, q) + reso(src, fc * 2.1, q * 1.4) * 0.45
    low = reso(noise(rng, n, -3), np.maximum(fc * 0.32, 45), 1.0) * 1.6
    top = hp(noise(rng, n, 0), np.minimum(fc * 3 + 2500, 13000)) * 0.35
    y = main + low * body * 1.6 + top * air * (0.5 + c.i)
    if flutter:
        y = y * (1 - flutter * 0.55 * (1 + sine(curve([(0, 14), (1, 26)], n), n))[:, None]).astype(np.float32)
    y = y * g[:, None].astype(np.float32)
    pos = {"lr": [(0, -0.95), (peak, 0), (1, 0.95)], "rl": [(0, 0.95), (peak, 0), (1, -0.95)], "c": [(0, 0), (1, 0)]}.get(path)
    if path == "around":
        y = binaural(y.mean(1), SR, curve([(0, -np.pi * 0.9), (1, np.pi * 0.9)], n, "lin")) * 1.4
    elif pos:
        a = (curve(pos, n) + 1) * np.pi / 4
        y = y.mean(1, keepdims=True) * np.stack([np.cos(a), np.sin(a)], 1) * 1.1 + y * 0.35
    y = sat(y.astype(np.float32), 0.8 + 1.4 * c.i)
    return room(y, "street" if wet < 0.2 else "warehouse", wet + 0.05, tail)


variants("whoosh", whoosh, [
    ("whoosh_soft", "Soft whoosh", "Gentle pass, good under text", 0.7, "gentle light text move", {"lo": 200, "hi": 1300, "end": 300, "air": 0.12, "tail": 0.2}),
    ("whoosh_fast", "Fast whoosh", "Quick, bright pass for cuts", 0.38, "quick cut transition swipe", {"lo": 500, "hi": 4200, "end": 700, "peak": 0.45, "sharp": 1.3}),
    ("whoosh_slow", "Slow whoosh", "Long, heavy movement of air", 1.8, "long slow camera move", {"lo": 110, "hi": 1100, "end": 160, "body": 0.7, "tail": 0.5}),
    ("whoosh_deep", "Deep whoosh", "Low, weighty push", 0.95, "low bass heavy logo", {"lo": 70, "hi": 420, "end": 80, "q": 0.9, "body": 1.0, "air": 0.05, "tail": 0.4}),
    ("whoosh_airy", "Airy whoosh", "Mostly breath and hiss", 0.8, "air breath light clean", {"lo": 1800, "hi": 7000, "end": 2200, "q": 0.6, "body": 0.05, "air": 0.8}),
    ("whoosh_left_right", "Whoosh left to right", "Crosses the screen to the right", 0.6, "pan stereo direction right", {"path": "lr", "lo": 300, "hi": 3000, "end": 420}),
    ("whoosh_right_left", "Whoosh right to left", "Crosses the screen to the left", 0.6, "pan stereo direction left", {"path": "rl", "lo": 300, "hi": 3000, "end": 420}),
    ("whoosh_around", "Whoosh around the head", "Circles the listener", 1.1, "binaural orbit 3d", {"path": "around", "lo": 260, "hi": 2400, "end": 300}),
    ("whoosh_in", "Whoosh in", "Builds and stops dead: something arrives", 0.7, "arrive in enter suck zoom", {"peak": 0.93, "lo": 180, "hi": 3200, "end": 2600, "path": "c", "tail": 0.15, "builds": True}),
    ("whoosh_out", "Whoosh out", "Starts full and drifts off: something leaves", 0.8, "leave exit out zoom", {"peak": 0.06, "lo": 2800, "hi": 3200, "end": 180, "path": "c"}),
    ("whoosh_spin", "Spinning whoosh", "Rotating object, pulsing air", 1.2, "rotate spin helicopter loop", {"flutter": 0.8, "lo": 300, "hi": 1500, "end": 300}),
    ("whoosh_cloth", "Cloth whoosh", "Flag or cape snapping through air", 0.55, "cape flag fabric flap", {"flutter": 0.95, "lo": 260, "hi": 1100, "end": 500, "q": 0.6, "body": 0.6, "air": 0.1}),
    ("swish_quick", "Quick swish", "Tiny flick for small moves", 0.2, "flick ui small move", {"lo": 1500, "hi": 6500, "end": 2200, "q": 1.4, "body": 0.05, "tail": 0.1}),
    ("swish_light", "Light swish", "Thin stick through the air", 0.28, "stick air thin", {"lo": 900, "hi": 3800, "end": 1200, "q": 2.2, "body": 0.0, "tail": 0.12}),
], builds=False)  # fmt: skip
for _s in ("whoosh_soft", "whoosh_slow", "whoosh_deep", "whoosh_airy", "whoosh_left_right", "whoosh_right_left", "whoosh_around", "whoosh_spin", "whoosh_cloth"):
    SFX[_s].builds = True


@sfx("swish_double", "Double swish", "whoosh", "Two flicks, left then right", 0.45, "two flick pair")
def _swish_double(c):
    a = whoosh(C(c.rng, c.dur * 0.5, c.p), 1100, 5200, 1500, 0.4, 1.5, "rl", 1.2, 0.05, 0.3, tail=0.05)
    b = whoosh(C(c.rng, c.dur * 0.5, c.p), 1400, 6400, 1700, 0.4, 1.5, "lr", 1.2, 0.05, 0.3, tail=0.15)
    return mix((a, 0.75), (b, 1.0, c.dur * 0.46))


@sfx("swish_sword", "Sword swish", "whoosh", "Blade cutting the air with a thin ring", 0.5, "blade katana samurai slash")
def _swish_sword(c):
    a = whoosh(c, 900, 5200, 1300, 0.35, 2.4, "lr", 1.4, 0.05, 0.4, tail=0.5)
    t = tt(0.9)
    ring = modal([f * c.k for f in (2430, 3870, 5920, 7710, 10900)], (0.7, 0.5, 0.4, 0.25, 0.2), (0.3, 0.5, 0.4, 0.25, 0.15), 0.9, c.rng, 0.02) * np.minimum(1, t / 0.04)
    return mix((a, 1.0), (wide(ring), 0.13 + 0.1 * c.i, c.dur * 0.22))


@sfx("swish_whip", "Whip crack", "whoosh", "Rising lash and a supersonic snap", 0.45, "lash crack indiana snap", builds=True)
def _whip(c):
    a = whoosh(c, 300, 5200, 5000, 0.92, 2.0, "c", 1.7, 0.1, 0.2, tail=0.02)
    t = tt(0.12)
    crack = hp(noise(c.rng, len(t), 0), 900 * c.k) * perc(t, 0.0003, 0.11)[:, None] + st(sine(curve([(0, 2600), (1, 300)], len(t), "exp"), len(t)) * perc(t, 0.0003, 0.05))
    y = mix((norm(a), 0.32), (sat(crack, 5), 1.0, c.dur * 0.93))
    return room(y, "street", 0.35, 0.5)


@sfx("whoosh_by", "Pass-by", "whoosh", "Vehicle-sized object racing past, with Doppler", 1.6, "car race doppler vehicle flyby")
def _whoosh_by(c):
    n = c.n
    x = np.linspace(-1, 1, n)
    dist = np.sqrt((x * 26) ** 2 + 2.2**2)
    dop = 1 - np.gradient(dist) * SR / 343 * 0.55
    f = 92 * c.k * dop
    eng = sat(saw(f, n) + 0.7 * saw(f * 1.503, n, 0.3) + 0.5 * pulse(f * 0.5, n, 0.3), 2.5)
    eng = lp(eng, np.clip(9000 / (dist / 2.2) ** 0.7, 300, 9000))
    air = reso(noise(c.rng, n, -2, 1)[:, 0], 900 * dop**2 * c.k, 0.7) + hp(noise(c.rng, n, 0, 1)[:, 0], 4000) * 0.2
    g = (2.2 / dist) ** 1.25
    y = (eng * 0.35 + air * (0.8 + 0.6 * c.i)) * g
    return room(pan(y, np.clip(x * 5, -1, 1) * 0.9), "street", 0.25, 0.5)


@sfx("whoosh_jet", "Jet flyover", "whoosh", "Aircraft tearing across the sky", 4.0, "airplane fighter plane flyby", builds=True)
def _jet(c):
    n = c.n
    pos = np.linspace(-1, 1, n)
    d = np.sqrt((pos * 6) ** 2 + 1)
    roar = lp(noise(c.rng, n, -3), np.clip(7000 / d, 200, 9000) * c.k) * (1.0 + 0.35 * wander(c.rng, n, 40, -1, 1))[:, None]
    comb = tvf(noise(c.rng, n, -1), SR, 700 / d**0.5 * c.k + 250, 1.2, "bandpass")
    whine = sine(2600 * c.k * (1.12 - 0.25 / (1 + np.exp(-pos * 9))), n) * 0.05
    y = roar + comb * 0.8 + st(whine * (pos < 0.25))
    a = (np.clip(pos * 1.6, -1, 1) + 1) * np.pi / 4
    y = y * np.stack([np.cos(a), np.sin(a)], 1) * (d**-1.5)[:, None] * (0.45 + 0.55 / (1 + np.exp(-(pos + 0.05) * 22)))[:, None]
    return room(sat(y, 1.6 + c.i), "mountains", 0.3, 1.5)


@sfx("whoosh_fire", "Fire whoosh", "whoosh", "Fireball or torch swung past", 0.9, "flame torch fireball burn")
def _fire_whoosh(c):
    a = whoosh(c, 90, 700, 120, 0.35, 0.6, "lr", 0.8, 1.2, 0.1, flutter=0.35, tail=0.3)
    n = len(a)
    crack = sprinkle(c.rng, n, 90, [_tick(c, f, 0.004) for f in (1400, 2600, 4200)], 1.0)
    e = np.interp(np.arange(n), [0, c.n * 0.35, c.n, n], [0, 1, 0.12, 0])
    return mix((a, 1.0), (crack * e[:, None].astype(np.float32), 0.6))


@sfx("whoosh_metal", "Metallic whoosh", "whoosh", "Whoosh through a resonating steel tube", 0.8, "steel tube scifi logo", builds=True)
def _metal_whoosh(c):
    a = whoosh(c, 300, 3400, 500, 0.45, 1.2, "lr", tail=0.7)
    ir = np.zeros((int(0.7 * SR), 2), np.float32)
    for ch in (0, 1):
        ir[:, ch] = modal([c.k * (310 + 6 * ch) * r for r in (1, 1.47, 2.09, 2.76, 3.9, 5.4)], (0.7, 0.6, 0.5, 0.5, 0.3, 0.2), (1, 0.8, 0.7, 0.5, 0.4, 0.3), 0.7, c.rng)
    r = norm(convolve(a, ir))
    return mix((norm(a), 0.6), (r, 0.7))


@sfx("whoosh_ghost", "Ghostly whoosh", "whoosh", "Breathing voices in the wind", 1.8, "haunted spirit voices wind", builds=True)
def _ghost_whoosh(c):
    n = c.n
    y = np.zeros((n, 2), np.float32)
    src = noise(c.rng, n, -2)
    g = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.6
    for f, q, a in ((520, 9, 1.0), (1080, 11, 0.8), (2450, 12, 0.35)):
        glide = curve([(0, 0.8), (0.4, 1.15), (1, 0.7)], n) * (1 + 0.05 * sine(4.6, n))
        y += reso(src, f * c.k * glide, q) * np.float32(a)
    y = y * g[:, None].astype(np.float32)
    return room(y, "church", 0.7, 1.4)


@sfx("whoosh_electric", "Electric whoosh", "whoosh", "Energy blade or plasma swing", 0.75, "saber plasma energy scifi")
def _electric_whoosh(c):
    n = c.n
    g = curve([(0, 0.12), (0.42, 1), (1, 0)], n)
    f = 92 * c.k * curve([(0, 0.92), (0.42, 1.38), (1, 0.8)], n)
    hum = pulse(f, n, 0.24) + saw(f * 1.007, n) + 0.5 * saw(f * 2.01, n)
    hum = tvf(hum.astype(np.float32), SR, 380 + 2600 * g**1.4, 1.6, "lowpass") * (1 + 0.35 * sine(47, n) * g)
    crackle = sprinkle(c.rng, n, 160 * g, [_tick(c, 3200, 0.002), _tick(c, 5200, 0.0015)], 1.0)
    y = pan(sat(hum * g, 2.2), curve([(0, -0.8), (1, 0.8)], n)) + crackle * 0.5
    return room(y, "chamber", 0.18, 0.4)


@sfx("whoosh_cinematic", "Cinematic whoosh", "whoosh", "Layered trailer whoosh with a sub tail", 1.6, "trailer epic title big", builds=True)
def _cine_whoosh(c):
    a = whoosh(c, 90, 2300, 130, 0.58, 0.9, "lr", 1.1, 1.0, 0.35, tail=1.6)
    b = whoosh(c, 500, 6200, 700, 0.62, 1.4, "rl", 1.5, 0.0, 0.5, tail=1.0)
    t = tt(1.5)
    sub = sine(curve([(0, 66), (1, 31)], len(t), "exp") * c.k, len(t)) * perc(t, 0.02, 1.6)
    return room(mix((a, 1.0), (b, 0.5), (st(sub), 0.45, c.dur * 0.56)), "arena", 0.22, 0.8)


@sfx("arrow_shot", "Arrow", "whoosh", "Bow release, flight and a thunk into wood", 0.9, "bow archery thunk target")
def _arrow(c):
    t = tt(0.2)
    bow = modal([128 * c.k, 262 * c.k, 410 * c.k], (0.13, 0.09, 0.05), (1, 0.5, 0.25), 0.2, c.rng) + bp(noise(c.rng, len(t), 0, 1)[:, 0], 700, 3000) * perc(t, 0.001, 0.05) * 0.4
    fly = whoosh(C(c.rng, c.dur * 0.6, c.p), 2400, 4200, 2000, 0.3, 3.0, "lr", 1.0, 0.0, 0.3, flutter=0.5, tail=0.02)
    hit = _thud(c, 170, 0.12, 0.5) + 0.35 * modal([f * c.k for f in (420, 790, 1330)], (0.09, 0.06, 0.04), (1, 0.6, 0.4), 0.15, c.rng)[: int(0.15 * SR)]
    shaft = modal([88 * c.k, 176 * c.k], (0.3, 0.2), (1, 0.4), 0.35) * (1 + sine(31, int(0.35 * SR))) * 0.3
    return room(mix((bow, 0.8), (fly, 0.35, 0.02), (hit, 1.0, c.dur * 0.62), (shaft, 0.5, c.dur * 0.62)), "forest", 0.15, 0.3)


# --------------------------------------------------------------------------- small parts used in many sounds


def _tick(c: C, f: float, d: float) -> np.ndarray:
    """One crackle: a filtered click a few milliseconds long."""
    t = tt(d * 5)
    return np.sin(2 * np.pi * f * c.k * t) * np.exp(-t / d) + reso(noise(c.rng, len(t), 0, 1)[:, 0], f * c.k, 1.5) * np.exp(-t / d) * 0.7


def _thud(c: C, f: float = 90, d: float = 0.18, click: float = 0.3) -> np.ndarray:
    """Soft low knock: pitch drops while it decays."""
    t = tt(max(d, 0.15))
    y = sine(f * c.k * (1 + 1.4 * np.exp(-t / 0.012)), len(t)) * perc(t, 0.001, d)
    n = lp(noise(c.rng, len(t), 0, 1)[:, 0], 2500) * perc(t, 0.0005, 0.03)
    return y + n * click


def sub_hit(c: C, f0: float, f1: float, d: float, drive: float = 1.5) -> np.ndarray:
    t = tt(d)
    f = f1 + (f0 - f1) * np.exp(-t / (0.09 * d + 0.02))
    return sat(sine(f * c.k, len(t)) * perc(t, 0.003, d), drive)


def burst(c: C, d: float, lo: float, hi: float, tilt: float = -3, attack: float = 0.0008) -> np.ndarray:
    """Noise blast whose highs die first."""
    t = tt(d)
    x = noise(c.rng, len(t), tilt)
    fc = lo + (hi - lo) * np.exp(-t / (d * 0.13))
    return lp(x, fc * c.k) * perc(t, attack, d)[:, None].astype(np.float32)


def debris(c: C, d: float, rate: float = 60, kinds: Sequence[float] = (300, 520, 900, 1700, 3100)) -> np.ndarray:
    n = int(d * SR)
    r = rate * np.exp(-np.linspace(0, 4.5, n)) * (np.arange(n) > 0.04 * SR)
    ks = []
    for f in kinds:
        t = tt(0.07)
        ks.append((modal([f * c.u(0.8, 1.2) * c.k, f * 2.3 * c.k], (0.05, 0.03), (1, 0.5), 0.07) + bp(noise(c.rng, len(t), 0, 1)[:, 0], f, f * 5) * np.exp(-t / 0.008) * 0.8) * (400 / f) ** 0.25)
    return sprinkle(c.rng, n, r, ks, 0.9)


# --------------------------------------------------------------------------- impacts


@sfx("hit_cinematic", "Cinematic hit", "impact", "Big layered trailer impact", 2.6, "trailer boom epic title logo")
def _hit_cine(c):
    d = c.dur
    body = burst(c, d * 0.55, 90, 5200 + 6000 * c.i)
    drum = sub_hit(c, 160, 44, d * 0.55, 2.4)
    tomm = modal([f * c.k for f in (63, 94, 141, 187, 262)], (0.9, 0.7, 0.45, 0.3, 0.2), (1, 0.8, 0.5, 0.35, 0.25), min(d, 1.2), c.rng)
    metal = modal([c.k * f for f in (212, 331, 498, 743, 1160, 1730, 2440)], (1.4, 1.2, 0.9, 0.8, 0.6, 0.4, 0.3), (0.5, 0.45, 0.4, 0.3, 0.25, 0.2, 0.12), min(d, 1.5), c.rng)
    click = hp(noise(c.rng, 900, 0), 2500) * np.exp(-np.arange(900) / 90)[:, None]
    y = mix((norm(body), 1.0), (norm(drum), 0.7), (norm(tomm), 0.4), (wide(norm(metal)), 0.16 + 0.16 * c.i), (norm(click), 0.4))
    return room(sat(y, 1.8 + 1.4 * c.i), "arena", 0.5, d * 0.7, 1.1, 0.3)


@sfx("hit_deep", "Deep hit", "impact", "Round, dark impact without harshness", 1.8, "low dark logo soft boom")
def _hit_deep(c):
    y = mix((norm(sub_hit(c, 120, 38, c.dur, 1.7)), 1.0), (norm(burst(c, c.dur * 0.4, 60, 1100, -3)), 0.75), (norm(_thud(c, 82, 0.3, 0.2)), 0.5))
    return room(y, "concert_hall", 0.45, 0.9)


@sfx("hit_metal", "Metal hit", "impact", "Steel plate struck hard", 2.0, "steel clang industrial anvil")
def _hit_metal(c):
    r = c.rng
    base = 164 * c.k
    fr = base * np.sort(np.concatenate([[1, 1.52], r.uniform(1.9, 26, 26)]))
    amps = r.uniform(0.3, 1, len(fr)) / (1 + fr / 2600)
    y = np.stack([modal(fr * (1 + 0.0015 * s), c.dur * 1.1 / (1 + fr / 1700), amps, c.dur, r) for s in (-1, 1)], 1)
    hit = burst(c, 0.08, 800, 12000, 0)
    return room(sat(mix((norm(y), 0.85), (norm(hit), 0.5), (norm(_thud(c, 95, 0.2)), 0.55)), 1.4 + c.i), "warehouse", 0.3, 0.9)


@sfx("braam", "Braam", "impact", "Giant brass blast from the trailers", 3.0, "inception horn trailer epic brass")
def _braam(c):
    n = c.n
    t = np.arange(n) / SR
    y = np.zeros((n, 2))
    for j, (semi, a) in enumerate(((0, 1), (0.09, 0.9), (-0.08, 0.9), (12.05, 0.45), (7.02, 0.4), (-12, 0.8))):
        f = 55 * c.k * 2 ** (semi / 12) * (1 - 0.03 * np.exp(-t / 0.05)) * (1 + 0.002 * sine(4.1 + j * 0.3, n, j))
        v = saw(f, n, 0.17 * j)
        y += pan(v * a, (-1) ** j * 0.6 * (j > 0))
    e = np.minimum(1, t / 0.035) * np.interp(t / c.dur, [0, 0.12, 0.6, 1], [1, 0.8, 0.55, 0])
    fc = 160 + (1500 + 3200 * c.i) * e**2.2
    y = tvf(tvf(y.astype(np.float32), SR, fc, 0.8), SR, fc * 1.4, 0.9)
    y = sat(y * e[:, None], 3.2 + 2 * c.i)
    y = bell(y, 420 * c.k, 0.9, 4)
    return room(mix((y, 1.0), (norm(sub_hit(c, 75, 41, 1.6)), 0.5), (norm(burst(c, 0.5, 100, 3500)), 0.3)), "arena", 0.38, 1.6)


@sfx("boom_sub", "Sub boom", "impact", "Pure low-end drop you feel more than hear", 2.2, "bass sub drop low 808 rumble")
def _boom_sub(c):
    y = mix((norm(sub_hit(c, 95, 30, c.dur, 1.3 + c.i)), 1.0), (norm(lp(noise(c.rng, c.n, -4), 90) * perc(tt(c.dur), 0.01, c.dur * 0.8)[: c.n, None]), 0.22))
    return room(y, "auditorium", 0.12, 0.5)


@sfx("sub_drop", "Sub drop", "impact", "Long glide to the bottom, for the moment everything stops", 2.6, "bass fall drop glide silence")
def _sub_drop(c):
    n = c.n
    f = curve([(0, 118), (0.15, 92), (1, 24)], n, "exp") * c.k
    y = sat(sine(f, n) * np.interp(np.linspace(0, 1, n), [0, 0.01, 0.6, 1], [0, 1, 0.8, 0]), 1.8 + 1.5 * c.i)
    return room(mix((wide(y, 9, 0.25), 1.0), (norm(burst(c, 0.25, 80, 1600)), 0.25)), "auditorium", 0.1, 0.4)


@sfx("boom_distant", "Distant boom", "impact", "Artillery or thunder far behind the hills", 3.2, "far away war artillery cannon")
def _boom_distant(c):
    t = tt(c.dur)
    lumps = perc(t, 0.03, 1.1) + 0.5 * perc(np.maximum(t - 0.22, 0), 0.05, 1.4) * (t > 0.22) + 0.35 * perc(np.maximum(t - 0.6, 0), 0.1, 1.6) * (t > 0.6)
    y = lp(noise(c.rng, len(t), -5), 210 * c.k, 24) * lumps[:, None]
    return room(mix((norm(y), 1.0), (norm(sub_hit(c, 58, 32, 1.8)), 0.7)), "mountains", 0.55, 2.0)


@sfx("explosion", "Explosion", "impact", "Close blast: crack, fireball, rumble and debris", 3.4, "bomb blast fireball action grenade")
def _explosion(c):
    d = c.dur
    t = tt(d)
    crack = sat(hp(noise(c.rng, 2400, 1), 700) * np.exp(-np.arange(2400) / 260)[:, None], 4)
    fire = burst(c, d * 0.7, 130, 7500, -3, 0.004) * (1 + 0.35 * wander(c.rng, int(d * 0.7 * SR), 26, -1, 1))[:, None]
    rumble = lp(noise(c.rng, len(t), -5), 130 * c.k) * (np.minimum(1, t / 0.09) * np.exp(-t / (d * 0.3)) * (0.7 + 0.5 * wander(c.rng, len(t), 9)))[:, None]
    y = mix((norm(crack), 0.9), (norm(fire), 1.2, 0.006), (norm(rumble), 0.6, 0.01), (norm(sub_hit(c, 110, 27, 1.5, 2.5)), 0.65, 0.004), (norm(debris(c, d * 0.9, 150)), 0.42, 0.12))
    return room(sat(y, 2.4 + 2 * c.i), "street", 0.35, 1.4, 1.6)


@sfx("explosion_distant", "Distant explosion", "impact", "The same blast from a kilometre away", 4.0, "far bomb war rumble")
def _explosion_far(c):
    t = tt(c.dur)
    e = np.minimum(1, t / 0.02) * np.exp(-t / (c.dur * 0.24)) * (0.6 + 0.7 * wander(c.rng, len(t), 7))
    y = lp(noise(c.rng, len(t), -4), (150 + 620 * np.exp(-t / 0.18)) * c.k, 24) * e[:, None]
    return room(mix((norm(y), 1.0), (norm(sub_hit(c, 66, 28, 1.7)), 0.6)), "mountains", 0.6, 2.0)


@sfx("punch", "Punch", "impact", "Movie fist hit: smack, thud and a bit of cloth", 0.35, "fight fist hit smack")
def _punch(c):
    t = tt(0.22)
    smack = bp(noise(c.rng, len(t), 0), 700 * c.k, 5200) * perc(t, 0.0008, 0.075)[:, None]
    slap = reso(noise(c.rng, len(t), 0, 1)[:, 0], 1500 * c.k, 1.6) * perc(t, 0.0005, 0.035)
    y = mix((norm(_thud(c, 88, 0.2, 0.3)), 1.0), (norm(smack), 0.7 + 0.2 * c.i, 0.002), (norm(slap), 0.4, 0.001), (norm(burst(c, 0.1, 200, 2500)), 0.3, 0.012))
    return room(sat(y, 2.2 + 2 * c.i), "drum_room", 0.16, 0.2)


@sfx("punch_heavy", "Heavy punch", "impact", "Knock-out blow with bone and bass", 0.6, "knockout fight bone boxing")
def _punch_heavy(c):
    wind = whoosh(C(c.rng, 0.05, c.p), 500, 2600, 1800, 0.9, 1.2, "c", tail=0.01)
    crackle = mix(*[(_tick(c, f, 0.0035), 1.0, o) for f, o in ((900, 0.0), (1400, 0.007), (700, 0.016), (2100, 0.021))])
    hit = mix((norm(sub_hit(c, 140, 42, 0.4, 2.5)), 1.0), (norm(burst(c, 0.18, 200, 6000)), 0.75), (norm(crackle), 0.45), (norm(_thud(c, 120, 0.16)), 0.6))
    return room(sat(mix((norm(wind), 0.18), (hit, 1.0, 0.03)), 2.4 + 2 * c.i), "drum_room", 0.22, 0.35)


@sfx("slap", "Slap", "impact", "Open hand, bright and dry", 0.22, "smack hand face clap")
def _slap(c):
    t = tt(0.16)
    y = total(reso(noise(c.rng, len(t), 0), f * c.k, 1.3) * perc(t, 0.0004, d)[:, None] * a for f, d, a in ((1150, 0.09, 1.0), (2300, 0.05, 0.8), (4600, 0.03, 0.5)))
    return room(sat(mix((norm(y), 1.0), (norm(_thud(c, 210, 0.05, 0.1)), 0.25)), 2), "living_room", 0.22, 0.15)


@sfx("thud", "Thud", "impact", "Something heavy lands on the floor", 0.6, "fall drop floor body bag")
def _thud_sfx(c):
    y = mix((norm(_thud(c, 62, 0.35, 0.35)), 1.0), (norm(burst(c, 0.16, 90, 900)), 0.6), (norm(debris(c, 0.4, 18, (240, 420, 800))), 0.12, 0.03), (norm(_thud(c, 74, 0.16, 0.2)), 0.28, 0.085))
    return room(y, "living_room", 0.25, 0.3)


@sfx("slam", "Slam", "impact", "Heavy door or lid shut with force", 1.1, "door shut bang close")
def _slam(c):
    wood = modal([f * c.k for f in (86, 137, 214, 322, 468, 705, 1010)], (0.35, 0.3, 0.22, 0.16, 0.12, 0.08, 0.05), (1, 0.9, 0.7, 0.55, 0.45, 0.3, 0.2), 0.5, c.rng)
    latch = mix((modal([f * c.k for f in (2150, 3420, 5100)], (0.05, 0.04, 0.03), (1, 0.7, 0.4), 0.08, c.rng), 0.4, 0.0), (modal([f * c.k for f in (1850, 3100)], (0.06, 0.04), (1, 0.6), 0.08, c.rng), 0.25, 0.035))
    y = mix((norm(wood), 1.0), (norm(burst(c, 0.2, 100, 4200)), 0.7), (latch, 0.45, 0.004), (norm(debris(c, 0.35, 40, (500, 1100, 2100))), 0.12, 0.03))
    return room(sat(y, 1.8 + 1.5 * c.i), "stairwell", 0.3, 0.8, 0.6)


@sfx("crash_debris", "Crash", "impact", "Collision: metal, glass and falling pieces", 2.4, "car accident collision wreck smash")
def _crash(c):
    r = c.rng
    crunch = burst(c, 0.5, 250, 9000, -2) * (0.6 + 0.7 * wander(r, int(0.5 * SR), 60))[:, None]
    fr = np.sort(r.uniform(180, 5200, 30)) * c.k
    sheet_ = modal(fr, r.uniform(0.15, 0.9, 30), r.uniform(0.2, 1, 30) / (1 + fr / 2500), 1.1, r)
    glass = sprinkle(r, int(c.dur * SR), 130 * np.exp(-np.linspace(0, 5, int(c.dur * SR))), [modal([f * c.k, f * 2.31 * c.k], (0.12, 0.07), (1, 0.6), 0.14, r) for f in (2900, 3900, 5200, 6800)], 0.9)
    y = mix((norm(crunch), 1.0), (wide(norm(sheet_)), 0.5, 0.004), (norm(glass), 0.42, 0.05), (norm(debris(c, c.dur, 70)), 0.4, 0.08), (norm(sub_hit(c, 120, 44, 0.6)), 0.7))
    return room(sat(y, 2 + 2 * c.i), "street", 0.3, 0.6)


@sfx("taiko_hit", "Taiko", "impact", "Large Japanese drum", 1.6, "drum epic japan war")
def _taiko(c):
    t = tt(c.dur)
    f = 68 * c.k * (1 + 0.55 * np.exp(-t / 0.03))
    y = sine(f, len(t)) * perc(t, 0.002, 1.1) + 0.45 * sine(f * 1.59, len(t)) * perc(t, 0.002, 0.6) + 0.3 * sine(f * 2.14, len(t)) * perc(t, 0.002, 0.4) + 0.2 * sine(f * 2.65, len(t)) * perc(t, 0.001, 0.3)
    skin = bp(noise(c.rng, len(t), -1, 1)[:, 0], 250, 3200) * perc(t, 0.001, 0.07)
    stick = bp(noise(c.rng, len(t), 0, 1)[:, 0], 1800, 6000) * perc(t, 0.0004, 0.018)
    return room(sat(mix((y, 1.0), (skin, 0.35 + 0.3 * c.i), (stick, 0.25)), 1.8), "concert_hall", 0.42, 0.9)


@sfx("stomp", "Giant step", "impact", "One footstep of something enormous", 1.6, "giant monster footstep dinosaur")
def _stomp(c):
    y = mix((norm(sub_hit(c, 88, 29, 1.0, 2)), 1.0), (norm(burst(c, 0.45, 70, 1100, -4)), 0.7, 0.004), (norm(debris(c, 1.1, 45, (180, 320, 700, 1300))), 0.28, 0.05))
    return room(sat(y, 1.8 + c.i), "warehouse", 0.25, 0.8)


@sfx("gunshot", "Gunshot", "impact", "Pistol shot outdoors", 1.4, "pistol gun shoot weapon starter")
def _gunshot(c):
    t = tt(0.5)
    crack = hp(noise(c.rng, len(t), 1), 900) * perc(t, 0.0002, 0.045)[:, None]
    blast = lp(noise(c.rng, len(t), -2), (240 + 5200 * np.exp(-t / 0.018)) * c.k) * perc(t, 0.0006, 0.19)[:, None]
    slide = mix((modal([2100 * c.k, 3650 * c.k, 5400 * c.k], (0.03, 0.025, 0.02), (1, 0.8, 0.5), 0.05, c.rng), 0.6, 0.07), (modal([1700 * c.k, 3100 * c.k], (0.04, 0.03), (1, 0.6), 0.06, c.rng), 0.6, 0.115))
    y = sat(mix((norm(crack), 0.9), (norm(blast), 1.0), (norm(sub_hit(c, 210, 62, 0.16, 2)), 0.6)), 4 + 3 * c.i)
    return room(mix((y, 1.0), (slide, 0.07)), "street", 0.42, 0.9)


@sfx("shockwave", "Shockwave", "impact", "Air is sucked in, then a pressure wave rolls out", 2.8, "blast wave energy superhero")
def _shockwave(c):
    pre = whoosh(C(c.rng, 0.45, c.p), 200, 2400, 2200, 0.95, 1.0, "c", 1.6, 0.4, 0.2, tail=0.01)
    n = int(c.dur * SR)
    t = np.arange(n) / SR
    ring = tvf(noise(c.rng, n, -3), SR, (2600 * np.exp(-t / 0.35) + 90) * c.k, 1.6, "bandpass") * perc(t, 0.004, c.dur * 0.7)[:, None]
    y = mix((norm(pre), 0.45), (norm(ring), 0.9, 0.44), (norm(sub_hit(c, 130, 26, 1.9, 2.2)), 1.0, 0.44), (norm(burst(c, 0.3, 200, 9000)), 0.45, 0.44))
    return room(sat(y, 1.8 + c.i), "arena", 0.35, 1.0)


SFX["shockwave"].builds = True


@sfx("hit_wood", "Wood hit", "impact", "Plank or crate knocked hard", 0.5, "plank crate knock block")
def _hit_wood(c):
    y = modal([f * c.k for f in (238, 431, 667, 1105, 1740, 2610)], (0.16, 0.13, 0.09, 0.06, 0.04, 0.03), (1, 0.8, 0.65, 0.5, 0.35, 0.2), 0.35, c.rng)
    return room(sat(mix((norm(y), 1.0), (norm(burst(c, 0.05, 400, 6000, 0)), 0.45), (norm(_thud(c, 105, 0.1)), 0.35)), 1.6), "garage", 0.18, 0.3)


@sfx("hit_shimmer", "Shimmer hit", "impact", "Impact that blooms into glittering glass", 2.8, "logo sparkle glass bright reveal")
def _hit_shimmer(c):
    n = c.n
    t = np.arange(n) / SR
    bells = total(pan(modal([f * c.k], [c.u(0.8, 2.2)], [1], c.dur, c.rng, 0.004) * np.roll(np.minimum(1, t / 0.05), int(c.u(0, 0.25) * SR)), c.u(-0.9, 0.9)) for f in 880 * 2 ** (np.array([0, 7, 12, 14, 19, 24, 26, 31, 36]) / 12))
    y = mix((norm(sub_hit(c, 130, 49, 1.0)), 0.5), (norm(burst(c, 0.4, 150, 9000)), 0.5), (norm(bells), 1.3))
    return room(y, "ice_cave", 0.4, 1.4)


# --------------------------------------------------------------------------- risers and fallers


def grow(n: int, power: float = 2.2, stop: float = 0.996) -> np.ndarray:
    u = np.linspace(0, 1, n)
    return u**power * np.clip((1 - u) / (1 - stop), 0, 1)


@sfx("riser_noise", "Noise riser", "riser", "Filtered noise climbing into the cut", 4.0, "build up tension edm sweep", builds=True)
def _riser_noise(c):
    n = c.n
    fc = curve([(0, 180), (1, 9500)], n, "exp") * c.k
    src = noise(c.rng, n, -1)
    y = reso(src, fc, 1.6 + 2 * c.i) + reso(src, fc * 0.5, 1.2) * 0.6 + hp(src, np.minimum(fc * 1.5, 15000)) * 0.25
    trem = 1 - 0.35 * c.i * (0.5 + 0.5 * sine(curve([(0, 3), (1, 18)], n, "exp"), n)) * np.linspace(0, 1, n)
    return room(y * (grow(n, 1.8) * trem)[:, None].astype(np.float32), "concert_hall", 0.18, 0.5)


@sfx("riser_tonal", "Tonal riser", "riser", "Detuned synths sliding up two octaves", 4.0, "synth build up edm drop", builds=True)
def _riser_tonal(c):
    n = c.n
    f = 82.4 * c.k * curve([(0, 1), (0.7, 2.2), (1, 4)], n, "exp")
    y = total(pan(saw(f * 2 ** (d / 1200), n, 0.13 * j), p) for j, (d, p) in enumerate(((-14, -0.8), (-6, 0.5), (0, 0), (7, -0.5), (13, 0.8))))
    y = tvf(tvf(y.astype(np.float32), SR, curve([(0, 260), (1, 9000)], n, "exp"), 1.2), SR, curve([(0, 400), (1, 12000)], n, "exp"), 0.7)
    nz = reso(noise(c.rng, n, 0), curve([(0, 500), (1, 9000)], n, "exp"), 1.4)
    return room(mix((norm(y * grow(n, 1.4)[:, None]), 1.0), (norm(nz * grow(n, 2.6)[:, None]), 0.4)), "concert_hall", 0.25, 0.7)


@sfx("riser_shepard", "Endless riser", "riser", "Shepard tone: seems to rise forever", 8.0, "shepard illusion infinite tension dunkirk", builds=True)
def _riser_shepard(c):
    n = c.n
    u = np.linspace(0, 1, n)
    y = np.zeros((n, 2))
    for j in range(9):
        o = (j + u * c.dur / 8 * 1.5) % 9
        f = 27.5 * c.k * 2**o
        a = np.exp(-(((o - 4.3) / 1.9) ** 2)) * np.clip(np.minimum(o, 9 - o) * 6, 0, 1)
        y += pan((sine(f, n) + 0.3 * sine(f * 2.003, n) + 0.12 * saw(f, n)) * a, 0.5 * np.sin(j * 2.1))
    return room(y * np.interp(u, [0, 0.12, 0.97, 1], [0.15, 0.7, 1, 0])[:, None], "church", 0.3, 0.8)


@sfx("riser_orchestral", "String cluster riser", "riser", "Violins crawling upwards, horror-film style", 5.0, "strings violin tension horror orchestra", builds=True)
def _riser_orch(c):
    n = c.n
    u = np.linspace(0, 1, n)
    y = np.zeros((n, 2), np.float32)
    for j in range(14):
        f = 196 * c.k * 2 ** (c.u(0, 14) / 12) * 2 ** (u**1.4 * c.u(0.8, 1.5))
        v = saw(f * (1 + 0.006 * sine(c.u(5, 6.5), n, j) * np.minimum(1, u * 6)), n, c.u(0, 1)) * (1 + 0.35 * wander(c.rng, n, 14, -1, 1))
        y += pan(v, c.u(-0.9, 0.9))
    y = lp(hp(y, 190), 1800 + 5200 * u**1.5) + reso(y, 1250.0, 1.0) * 0.4
    return room(y * grow(n, 1.6)[:, None].astype(np.float32), "concert_hall", 0.45, 0.8)


@sfx("riser_short", "Short riser", "riser", "One-second lift into a cut", 1.0, "quick build lift", builds=True)
def _riser_short(c):
    n = c.n
    a = _riser_noise(C(c.rng, c.dur, c.p))[:n]
    f = 220 * c.k * curve([(0, 1), (1, 4)], n, "exp")
    b = pan(saw(f, n) + saw(f * 1.009, n), 0) * grow(n, 1.8)[:, None]
    return room(mix((norm(a), 1.0), (norm(lp(b, 5000)), 0.35)), "chamber", 0.2, 0.4)


@sfx("riser_pulse", "Pulsing riser", "riser", "Notes repeating faster and higher", 4.0, "accelerate build snare roll synth", builds=True)
def _riser_pulse(c):
    n = c.n
    y = np.zeros((n + SR, 2), np.float32)
    pos, j = 0.0, 0
    while pos < c.dur - 0.02:
        u = pos / c.dur
        step = 0.25 * (1 - u) ** 0.8 + 0.035
        d = min(0.16, step * 1.6)
        t = tt(d)
        f = 164.8 * c.k * 2 ** (u * 2)
        v = lp(saw(f, len(t)) + pulse(f * 1.005, len(t), 0.3), 600 + 7000 * u**1.5) * perc(t, 0.002, d) * (0.25 + 0.75 * u**1.3)
        i = int(pos * SR)
        y[i : i + len(t)] += pan(v, 0.6 * (-1) ** j)
        pos += step
        j += 1
    nz = _riser_noise(C(c.rng, c.dur, c.p))[:n]
    return room(mix((norm(y[:n]), 0.9), (norm(nz), 0.45)), "concert_hall", 0.22, 0.6)


@sfx("downer_noise", "Noise downer", "riser", "Energy draining away after a drop", 3.0, "fall sweep down release")
def _downer_noise(c):
    n = c.n
    u = np.linspace(0, 1, n)
    fc = curve([(0, 9000), (1, 120)], n, "exp") * c.k
    y = reso(noise(c.rng, n, -1), fc, 1.6) * ((1 - u) ** 1.7 * np.minimum(1, u * 300))[:, None].astype(np.float32)
    return room(y, "concert_hall", 0.3, 0.9)


@sfx("downer_tonal", "Tonal downer", "riser", "Synth falling two octaves", 2.4, "synth fall down fail drop")
def _downer_tonal(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = 330 * c.k * curve([(0, 1), (1, 0.2)], n, "exp")
    y = total(pan(saw(f * 2 ** (d / 1200), n), p) for d, p in ((-9, -0.7), (0, 0), (9, 0.7)))
    y = lp(y, curve([(0, 7000), (1, 250)], n, "exp"), 24) * ((1 - u) ** 1.1 * np.minimum(1, u * 400))[:, None]
    return room(y, "concert_hall", 0.28, 0.8)


@sfx("downer_impact", "Impact and fall", "riser", "Hit whose tail slides into the ground", 3.0, "drop hit fall sub")
def _downer_impact(c):
    a = _hit_cine(C(c.rng, min(c.dur, 2.0), c.p))
    b = _downer_tonal(C(c.rng, c.dur, {**c.p, "pitch": c.p["pitch"] - 7}))
    return mix((norm(a), 1.0), (norm(b), 0.4))


@sfx("reverse_cymbal", "Reverse cymbal", "riser", "Classic swell into a downbeat", 2.2, "swell cymbal backwards lead in", builds=True)
def _rev_cymbal(c):
    return room(_cymbal(c, c.dur * 1.1)[::-1][-c.n :] * np.interp(np.arange(c.n), [0, c.n * 0.3, c.n - 200, c.n], [0, 1, 1, 0])[:, None].astype(np.float32), "chamber", 0.12, 0.35)


@sfx("reverse_piano", "Reverse piano", "riser", "Piano chord played backwards", 2.6, "backwards chord dreamy memory", builds=True)
def _rev_piano(c):
    y = total(pan(piano(f * c.k, c.dur * 1.1, 0.75, c.rng), p) for f, p in ((220, -0.4), (261.6, 0.1), (329.6, 0.4), (440, -0.1)))
    y = room(y, "concert_hall", 0.5, 0.4)[: c.n][::-1]
    return y * np.interp(np.arange(len(y)), [0, len(y) - 300, len(y)], [1, 1, 0])[:, None].astype(np.float32)


@sfx("reverse_swell", "Reverse swell", "riser", "Soft pad sucked backwards", 2.0, "backwards ambience swell suck", builds=True)
def _rev_swell(c):
    n = c.n
    y = total(pan(saw(f * c.k, n, j * 0.2), 0.6 * (-1) ** j) for j, f in enumerate((110, 164.8, 220.9, 277.2, 330)))
    y = room(lp(y, 2400) * perc(np.arange(n) / SR, 0.004, c.dur * 0.6)[:, None], "church", 0.8, 0.0)[::-1]
    return y * np.interp(np.arange(n), [0, n - 400, n], [1, 1, 0])[:, None].astype(np.float32)


@sfx("reverse_hit", "Reverse hit", "riser", "Impact played backwards, ends in a snap", 1.4, "backwards boom suck in", builds=True)
def _rev_hit(c):
    y = _hit_cine(C(c.rng, c.dur * 1.2, c.p))[: c.n][::-1]
    return y * np.interp(np.arange(len(y)), [0, len(y) - 60, len(y)], [1, 1, 0])[:, None].astype(np.float32)


@sfx("tension_tick", "Ticking tension", "riser", "Clock ticks speeding up over a rising drone", 6.0, "clock countdown suspense thriller", builds=True)
def _tension_tick(c):
    n = c.n
    u = np.linspace(0, 1, n)
    y = np.zeros((n + SR, 2), np.float32)
    pos, j = 0.0, 0
    while pos < c.dur - 0.05:
        k = modal([f * c.k * (1.0 if j % 2 else 0.86) for f in (1900, 3150, 4800)], (0.035, 0.03, 0.02), (1, 0.7, 0.4), 0.06, c.rng)
        i = int(pos * SR)
        y[i : i + len(k)] += pan(k, 0.25 * (-1) ** j) * np.float32(0.5 + 0.5 * pos / c.dur)
        pos += 0.5 * (1 - 0.72 * (pos / c.dur) ** 1.5)
        j += 1
    drone = lp(saw(55 * c.k * 2 ** (u * 0.5), n) + saw(55.4 * c.k * 2 ** (u * 0.5), n) + saw(82.6 * c.k * 2 ** (u * 0.5), n), 150 + 1500 * u**2) * (0.1 + 0.9 * u**1.8)
    return room(mix((norm(y[:n]), 0.6), (wide(norm(drone)), 0.65)), "concert_hall", 0.22, 0.8)


@sfx("siren_rise", "Siren riser", "riser", "Hand-cranked siren winding up", 4.0, "air raid alarm war wind up", builds=True)
def _siren_rise(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = c.k * (70 + 560 * (1 - np.exp(-u * 3.4)) / (1 - np.exp(-3.4)))
    y = saw(f, n) + 0.7 * pulse(f * 1.5, n, 0.4)
    y = bell(lp(y, 3400), 1100, 1.0, 8) * np.interp(u, [0, 0.25, 0.97, 1], [0.1, 0.8, 1, 0])
    return room(sat(y, 2), "street", 0.55, 1.0)


# --------------------------------------------------------------------------- transitions


@sfx("transition_glitch", "Glitch transition", "transition", "Digital tearing: repeats, crushed bits and gaps", 0.7, "digital error datamosh cut")
def _tr_glitch(c):
    y = np.zeros((c.n, 2), np.float32)
    i = 0
    while i < c.n:
        m = min(int(c.u(0.012, 0.075) * SR), c.n - i)
        if m < 32:
            break
        kind = c.rng.integers(0, 6)
        t = np.arange(m) / SR
        f = c.rng.choice([110, 220, 440, 880, 1760, 3520]) * c.u(0.9, 1.1) * c.k
        if kind == 0:
            s = np.resize(noise(c.rng, max(24, int(SR / f)), 0, 1)[:, 0], m) * 0.7
        elif kind == 1:
            s = np.sign(np.sin(2 * np.pi * f * t)) * 0.5
        elif kind == 2:
            s = crush(noise(c.rng, m, -2), SR, 3, c.u(900, 5000))[:, 0] * 0.4
        elif kind == 3:
            s = np.sin(2 * np.pi * f * t * (1 + 6 * t / max(t[-1], 1e-3)))
        elif kind == 4:
            s = pulse(f * 0.5, m, 0.12) * np.sign(np.sin(2 * np.pi * 61 * t))
        else:
            s = t * 0
        e = np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / 24)
        y[i : i + m] = pan(s * e, c.u(-0.9, 0.9))
        i += m
    y = y * curve([(0, 0.8), (0.4, 1), (1, 0.4)], c.n)[:, None].astype(np.float32)
    return room(mix((sat(y, 1.5 + 2 * c.i), 0.9), (norm(sub_hit(c, 130, 52, 0.3)), 0.4)), "short_plate", 0.12, 0.2)


@sfx("transition_tape_stop", "Tape stop", "transition", "Music grinding to a halt", 1.2, "vinyl stop power down brake")
def _tr_tape_stop(c):
    n = c.n
    m = n + SR // 2
    y = total(pan(saw(f * c.k, m) + 0.6 * pulse(f * 2.003 * c.k, m, 0.35), p) for f, p in ((110, 0), (164.8, -0.5), (220, 0.5), (277.2, -0.2)))
    beat = 0.5 + 0.5 * np.exp(-((np.arange(m) / SR) % 0.25) * 9)
    y = lp(y * beat[:, None], 4200)
    sp = np.maximum(1 - np.linspace(0, 1, n), 0) ** 0.9
    y = read_at(y, np.cumsum(sp))
    return room(lp(y, 300 + 7000 * sp) * np.minimum(1, sp * 7)[:, None].astype(np.float32), "living_room", 0.1, 0.1)


@sfx("transition_rewind", "Tape rewind", "transition", "Chattering tape spooling backwards", 1.4, "vhs cassette backwards fast")
def _tr_rewind(c):
    n = c.n
    sp = curve([(0, 0.4), (0.15, 1), (0.85, 1.15), (1, 0.3)], n)
    v = np.zeros(n)
    pos = 0
    while pos < n:  # sped-up speech-like chirps
        m = min(int(c.u(0.02, 0.055) * SR), n - pos)
        f = c.u(900, 3400) * c.k * sp[pos]
        t = np.arange(m) / SR
        v[pos : pos + m] = saw(f * (1 + c.u(-6, 6) * t), m) * np.hanning(m) * c.u(0.3, 1)
        pos += int(m * c.u(0.7, 1.1)) + 1
    v = bp(v, 700, 6200)
    motor = lp(saw(150 * sp * c.k, n), 900) * 0.3 + reso(noise(c.rng, n, 0, 1)[:, 0], 5200 * sp, 2) * 0.25
    y = (v + motor) * np.interp(np.linspace(0, 1, n), [0, 0.03, 0.95, 1], [0, 1, 1, 0])
    clunk = norm(_thud(c, 140, 0.06, 0.8))
    return room(mix((wide(sat(y, 1.6)), 0.8), (clunk, 0.7), (clunk, 0.8, c.dur * 0.97)), "living_room", 0.1, 0.15)


@sfx("transition_fast_forward", "Tape fast forward", "transition", "Tape chatter speeding ahead", 1.2, "vhs cassette skip")
def _tr_ff(c):
    y = _tr_rewind(C(c.rng, c.dur, {**c.p, "pitch": c.p["pitch"] + 4}))
    n = len(y)
    return read_at(y, np.cumsum(np.linspace(0.75, 1.25, n)))


def _shutter(c: C, gap: float) -> np.ndarray:
    def snap(lo: float, d: float) -> np.ndarray:
        t = tt(0.05)
        return bp(noise(c.rng, len(t), 0, 1)[:, 0], lo * c.k, 9500) * perc(t, 0.0003, d) + modal([f * c.k for f in (1250, 2900, 4700)], (0.02, 0.015, 0.01), (0.5, 0.5, 0.3), 0.05, c.rng)

    return mix((norm(_thud(c, 190, 0.03, 0.6)), 0.4), (norm(snap(1100, 0.018)), 0.9, 0.004), (norm(snap(1700, 0.022)), 1.0, gap), (norm(_thud(c, 230, 0.03, 0.5)), 0.3, gap + 0.012))


@sfx("camera_shutter", "Camera shutter", "transition", "SLR mirror and curtain", 0.25, "photo click snapshot dslr")
def _camera(c):
    return room(_shutter(c, max(0.05, c.dur * 0.28)), "living_room", 0.12, 0.12)


@sfx("camera_burst", "Camera burst", "transition", "Fast series of shots", 0.9, "photo paparazzi sequence")
def _camera_burst(c):
    s = _shutter(c, 0.045)
    k = max(2, int(c.dur / 0.115))
    return room(mix(*[(s, c.u(0.8, 1), 0.115 * j) for j in range(k)]), "living_room", 0.12, 0.15)


@sfx("camera_flash", "Camera flash", "transition", "Shutter, pop and the capacitor whine", 1.4, "photo old flash bulb charge")
def _camera_flash(c):
    t = tt(c.dur)
    whine = sine(curve([(0, 2600), (1, 9800)], len(t), "exp") * c.k, len(t)) * curve([(0, 0), (0.1, 0.5), (0.8, 0.35), (1, 0)], len(t))
    pop = burst(c, 0.12, 400, 9000, 0)
    return room(mix((_shutter(c, 0.06), 0.8), (norm(pop), 0.7, 0.03), (whine, 0.05, 0.08)), "living_room", 0.15, 0.2)


@sfx("swoosh_hit", "Swoosh and hit", "transition", "Whoosh that lands on an impact", 1.4, "logo title land impact reveal", builds=True)
def _swoosh_hit(c):
    a = whoosh(C(c.rng, 0.62, c.p), 160, 3300, 2600, 0.93, 1.0, "lr", 1.3, 0.6, 0.3, tail=0.02)
    b = _hit_cine(C(c.rng, max(0.6, c.dur), c.p))
    return mix((norm(a), 0.55), (norm(b), 1.0, 0.57))


@sfx("transition_page", "Page turn", "transition", "Paper page sweeping over", 0.55, "book paper flip magazine")
def _tr_page(c):
    n = c.n
    g = curve([(0, 0.0), (0.12, 0.5), (0.5, 0.32), (0.72, 1), (1, 0)], n)
    x = noise(c.rng, n, 0)
    y = bp(x, curve([(0, 900), (0.7, 2600), (1, 1200)], n) * c.k, 9500) * (g * (0.55 + 0.75 * wander(c.rng, n, 90)))[:, None].astype(np.float32)
    snap = sprinkle(c.rng, n, 130 * g, [_tick(c, 2300, 0.0012), _tick(c, 4100, 0.0009)], 1.0)
    return room(mix((norm(y), 1.0), (norm(snap), 0.35), (norm(_thud(c, 170, 0.05, 0.6)), 0.12, c.dur * 0.72)), "living_room", 0.12, 0.12)


@sfx("transition_zoom", "Zoom", "transition", "Punchy zoom-in for vlogs", 0.45, "punch in vlog meme zoom", builds=True)
def _tr_zoom(c):
    a = whoosh(c, 300, 5000, 4200, 0.85, 1.6, "c", 1.2, 0.3, 0.3, tail=0.02)
    n = c.n
    f = curve([(0, 130), (1, 820)], n, "exp") * c.k
    tone = (sine(f, n) + 0.4 * saw(f, n)) * grow(n, 1.3, 0.96)
    return mix((norm(a), 0.8), (wide(lp(tone, 3500)), 0.35), (norm(_thud(c, 110, 0.12)), 0.6, c.dur * 0.86))


@sfx("transition_flash", "White flash", "transition", "Bright burst that decays like a flash of light", 0.9, "flash light bright memory")
def _tr_flash(c):
    n = c.n
    t = np.arange(n) / SR
    y = hp(noise(c.rng, n, 1), 2600 * c.k) * perc(t, 0.004, 0.5)[:, None] + st(modal([f * c.k for f in (3150, 4720, 6300, 9440)], (0.7, 0.5, 0.4, 0.3), (0.5, 0.4, 0.3, 0.2), c.dur, c.rng, 0.003)) * 0.25
    return room(mix((norm(y), 1.0), (norm(sub_hit(c, 150, 60, 0.35)), 0.3)), "bright_chamber", 0.4, 0.6)


@sfx("transition_vhs", "VHS glitch", "transition", "Tracking error on an old tape", 1.0, "vhs retro tracking static 90s")
def _tr_vhs(c):
    n = c.n
    g = np.clip(wander(c.rng, n, 11, -0.4, 1.3), 0.12, 1)
    nz = bp(noise(c.rng, n, 0), 900 * c.k, 8500) * g[:, None].astype(np.float32)
    buzz = lp(pulse(59.94 * c.k * (1 + 0.06 * wander(c.rng, n, 8, -1, 1)), n, 0.08), 5200) * (0.4 + 0.6 * (1 - g))
    e = np.interp(np.linspace(0, 1, n), [0, 0.01, 0.9, 1], [0, 1, 0.8, 0])
    return room((nz * 0.7 + st(buzz) * 0.5) * e[:, None].astype(np.float32), "living_room", 0.06, 0.1)


@sfx("film_projector", "Film projector", "transition", "Sprockets clattering, lamp fan underneath", 3.0, "cinema reel old movie 8mm", loop=True)
def _projector(c):
    n = c.n
    y = np.zeros((n, 2), np.float32)
    step = SR / 18
    a = norm(modal([f * c.k for f in (780, 1630, 2900, 4300)], (0.022, 0.018, 0.012, 0.01), (1, 0.8, 0.6, 0.4), 0.04, c.rng))
    for j in range(int(n / step) + 1):
        i = int(j * step + c.u(-30, 30)) % n
        k = min(len(a), n - i)
        y[i : i + k] += pan(a[:k], 0.15 * (-1) ** j) * np.float32(c.u(0.7, 1) * (1.0 if j % 2 else 0.6))
    return y * 0.7 + loopable(c, lambda m: lp(noise(c.rng, m, -3), 900)) * 0.04


@sfx("transition_slide", "Slide", "transition", "Panel sliding into place with a click", 0.5, "panel drawer smooth move")
def _tr_slide(c):
    n = c.n
    g = curve([(0, 0.05), (0.3, 1), (0.8, 0.5), (1, 0)], n)
    y = reso(noise(c.rng, n, -1), curve([(0, 700), (0.6, 1500), (1, 1100)], n) * c.k, 1.4) * g[:, None].astype(np.float32)
    return room(mix((norm(y), 0.7), (norm(_click_core(c, 1900, 0.012)), 0.75, c.dur * 0.86), (norm(_thud(c, 160, 0.06)), 0.35, c.dur * 0.86)), "office", 0.08, 0.1)


@sfx("transition_warp", "Warp jump", "transition", "Light-speed launch", 2.2, "hyperspace scifi jump portal", builds=True)
def _tr_warp(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = 55 * c.k * 2 ** (np.clip(u / 0.62, 0, 1) ** 3 * 5)
    y = total(pan(saw(f * r, n, j * 0.1), p) for j, (r, p) in enumerate(((1, 0), (1.006, -0.8), (0.994, 0.8), (1.5, 0.3))))
    y = lp(y, 300 + 9000 * np.clip(u / 0.62, 0, 1) ** 2, 24) * np.where(u < 0.62, 0.12 + 0.88 * (u / 0.62) ** 2, np.exp(-(u - 0.62) * 22))[:, None]
    i = int(0.62 * n)
    boom = mix((norm(burst(c, 0.9, 100, 9000)), 0.7), (norm(sub_hit(c, 170, 30, 1.0, 2)), 1.0), (norm(_downer_noise(C(c.rng, 0.9, c.p))), 0.5))
    return room(mix((norm(y), 0.7), (boom, 0.9, i / SR)), "arena", 0.3, 0.9)


@sfx("transition_sparkle", "Sparkle sweep", "transition", "Glitter flying across the screen", 1.2, "magic glitter fairy shine")
def _tr_sparkle(c):
    n = c.n + int(0.6 * SR)
    y = np.zeros((n + SR, 2), np.float32)
    scale = np.array([0, 2, 4, 7, 9])
    k = 34
    for j in range(k):
        u = j / k
        semi = scale[c.rng.integers(0, 5)] + 12 * (2 + int(2.6 * u + c.u(0, 0.8)))
        d = c.u(0.2, 0.7)
        v = modal([523.25 * c.k * 2 ** ((semi - 12) / 12) * r for r in (1, 2.76)], (d, d * 0.4), (1, 0.3), d, c.rng, 0.001)
        i = int((u * c.dur * 0.85 + c.u(0, 0.03)) * SR)
        y[i : i + len(v)] += pan(v, 2 * u - 1 + c.u(-0.25, 0.25)) * np.float32(c.u(0.3, 1))
    a = whoosh(c, 2500, 8000, 5000, 0.6, 0.8, "lr", 1, 0, 0.6, tail=0.1)
    return room(mix((norm(y[:n]), 0.9), (norm(a), 0.16)), "plate", 0.4, 0.8)


@sfx("tv_off", "TV off", "transition", "Tube television collapsing to a dot", 0.7, "crt switch off retro power")
def _tv_off(c):
    n = c.n
    t = np.arange(n) / SR
    whine = sine(curve([(0, 9200), (0.3, 5200), (1, 400)], n, "exp") * c.k, n) * perc(t, 0.002, c.dur * 0.9) * 0.4
    zap = bp(noise(c.rng, n, 0), 500, curve([(0, 9000), (1, 500)], n, "exp")) * perc(t, 0.001, 0.22)[:, None]
    return room(mix((norm(_thud(c, 120, 0.12, 0.7)), 0.9), (norm(zap), 0.6), (whine, 0.4)), "living_room", 0.1, 0.12)


@sfx("tv_on", "TV on", "transition", "Relay click, thump of the tube, hiss coming up", 1.2, "crt switch on retro power")
def _tv_on(c):
    n = c.n
    t = np.arange(n) / SR
    hiss = bp(noise(c.rng, n, 0), 600, 9000) * (np.clip(t / 0.35, 0, 1) ** 2 * np.clip((c.dur - t) / 0.25, 0, 1))[:, None].astype(np.float32)
    degauss = lp(pulse(50 * c.k, n, 0.3), 400) * perc(t, 0.01, 0.8)
    return room(mix((norm(_click_core(c, 1700, 0.01)), 0.8), (norm(_thud(c, 75, 0.3)), 0.8, 0.02), (norm(degauss), 0.45, 0.02), (norm(hiss), 0.35)), "living_room", 0.1, 0.1)


@sfx("channel_change", "Channel change", "transition", "Blip of static between stations", 0.35, "tv zap static remote")
def _channel(c):
    n = c.n
    y = bp(noise(c.rng, n, 0), 500 * c.k, 9000) * np.interp(np.linspace(0, 1, n), [0, 0.02, 0.9, 1], [0, 1, 0.9, 0])[:, None].astype(np.float32)
    return mix((norm(_click_core(c, 1500, 0.01)), 0.8), (norm(y), 0.65, 0.006), (norm(_click_core(c, 1900, 0.01)), 0.5, c.dur * 0.95))


@sfx("dj_spinback", "DJ spinback", "transition", "Record pulled back hard", 1.1, "vinyl rewind turntable club")
def _spinback(c):
    n = c.n
    src = sat(total(saw(f * c.k, 3 * SR) for f in (98, 196.5, 294, 392)) * (0.4 + 0.6 * np.exp(-((np.arange(3 * SR) / SR) % 0.24) * 12)) + noise(c.rng, 3 * SR, -1, 1)[:, 0] * 0.8, 1.5)
    sp = curve([(0, 0.5), (0.08, 5.2), (0.55, 2.2), (1, 0.05)], n)
    y = read_at(src, 2.9 * SR - np.cumsum(sp) % (2.6 * SR))
    y = bp(y, 120, 9000) * np.clip(sp * 1.6, 0, 1)
    return room(wide(y) * np.interp(np.arange(n), [0, 200, n - 2000, n], [0, 1, 1, 0])[:, None].astype(np.float32), "small_hall", 0.12, 0.2)


# --------------------------------------------------------------------------- interface


def _click_core(c: C, f: float = 2200, d: float = 0.01) -> np.ndarray:
    t = tt(max(0.03, d * 4))
    return modal([f * c.k, f * 1.83 * c.k, f * 3.1 * c.k], (d * 2, d * 1.4, d), (1, 0.6, 0.35), t[-1] + 1 / SR, c.rng, 0.0001) + hp(noise(c.rng, len(t), 0, 1)[:, 0], 1500) * np.exp(-t / (d * 0.18)) * 0.6


def tones(c: C, seq: Sequence[tuple[float, float, float, float]], voice: str = "soft", wet: float = 0.14, gap: float = 0.0) -> np.ndarray:
    """Small melody: (start s, note Hz, length s, level)."""
    parts = []
    for j, (o, f, d, a) in enumerate(seq):
        t = tt(d * 1.3)
        n = len(t)
        f = f * c.k
        if voice == "soft":
            y = (sine(f, n) + 0.22 * sine(2 * f, n) * np.exp(-t * 9) + 0.08 * sine(3 * f, n) * np.exp(-t * 16)) * perc(t, 0.004, d)
        elif voice == "glass":
            y = modal([f * r for r in (1, 2.0, 2.76, 5.4)], (d, d * 0.7, d * 0.35, d * 0.15), (1, 0.25, 0.22, 0.12), d * 1.3, c.rng, 0.001)
        elif voice == "fm":
            y = fm(f, 3.5, 1.6 * np.exp(-t * 14 / max(d, 0.1)) * (0.5 + c.i), n) * perc(t, 0.002, d)
        elif voice == "marimba":
            y = modal([f, f * 3.93, f * 9.2], (d, d * 0.22, d * 0.08), (1, 0.35, 0.12), d * 1.3, c.rng, 0.001) + bp(noise(c.rng, n, 0, 1)[:, 0], 800, 4000) * np.exp(-t * 400) * 0.15
        elif voice == "square":
            y = pulse(f, n, 0.25) * np.interp(t / d, [0, 0.02, 0.8, 1], [0, 1, 0.75, 0]) * 0.6
        else:  # buzz
            y = lp(saw(f, n) + saw(f * 1.01, n), 1900) * np.interp(t / d, [0, 0.03, 0.85, 1], [0, 1, 0.9, 0])
        parts.append((wide(y, 7 + j, 0.35), a, o))
    return room(mix(*parts), "plate", wet, 0.45, 0.6)


NOTE = {"C5": 523.25, "D5": 587.33, "E5": 659.26, "F5": 698.46, "G5": 783.99, "A5": 880.0, "B5": 987.77, "C6": 1046.5, "D6": 1174.7, "E6": 1318.5, "G6": 1568.0, "A6": 1760.0, "C7": 2093.0, "G4": 392.0, "A4": 440.0, "E4": 329.63, "C4": 261.63, "Eb4": 311.13, "Bb4": 466.16, "D4": 293.66}  # fmt: skip


@sfx("click", "Click", "ui", "Crisp interface click", 0.08, "button press ui tap")
def _click(c):
    return mix((_click_core(c, 2400, 0.007), 1.0), (norm(_thud(c, 320, 0.02, 0)), 0.3))


@sfx("click_soft", "Soft click", "ui", "Rounded, unobtrusive click", 0.08, "button gentle ui")
def _click_soft(c):
    t = tt(0.07)
    return mix((sine(780 * c.k * (1 + 0.5 * np.exp(-t / 0.004)), len(t)) * perc(t, 0.0015, 0.04), 1.0), (lp(_click_core(c, 1700, 0.005), 3500), 0.25))


@sfx("tap", "Tap", "ui", "Finger on glass", 0.12, "touch phone finger screen")
def _tap(c):
    return room(mix((norm(_thud(c, 210, 0.05, 0.25)), 1.0), (_click_core(c, 1300, 0.006), 0.3)), "living_room", 0.1, 0.06)


@sfx("pop", "Pop", "ui", "Small bubble pop for things that appear", 0.12, "appear bubble text caption")
def _pop(c):
    t = tt(0.1)
    y = sine(c.k * (420 + 620 * (1 - np.exp(-t / 0.014))), len(t)) * perc(t, 0.0015, 0.055)
    return room(mix((y, 1.0), (_click_core(c, 1900, 0.003), 0.12)), "living_room", 0.07, 0.06)


@sfx("pop_deep", "Deep pop", "ui", "Bigger, rounder pop", 0.18, "appear big bubble")
def _pop_deep(c):
    t = tt(0.16)
    return room(mix((sine(c.k * (190 + 330 * (1 - np.exp(-t / 0.02))), len(t)) * perc(t, 0.002, 0.11), 1.0), (norm(_thud(c, 120, 0.06)), 0.35)), "living_room", 0.1, 0.08)


@sfx("pop_multi", "Pops", "ui", "Several items popping in", 0.6, "list appear bubbles many")
def _pop_multi(c):
    k = max(3, int(c.dur * 9))
    return mix(*[(_pop(C(c.rng, 0.12, {**c.p, "pitch": c.p["pitch"] + [0, 2, 4, 7, 9, 12, 14, 16][j % 8]})), c.u(0.7, 1), j * c.dur / k + c.u(0, 0.012)) for j in range(k)])


@sfx("toggle_on", "Toggle on", "ui", "Switch going up", 0.18, "switch enable")
def _toggle_on(c):
    return mix((_click_core(c, 1700, 0.006), 0.7), (tones(c, [(0, NOTE["E5"], 0.05, 0.5), (0.05, NOTE["A5"], 0.09, 0.7)], wet=0.05), 0.8, 0.004))


@sfx("toggle_off", "Toggle off", "ui", "Switch going down", 0.18, "switch disable")
def _toggle_off(c):
    return mix((_click_core(c, 1400, 0.006), 0.7), (tones(c, [(0, NOTE["A5"], 0.05, 0.5), (0.05, NOTE["E5"], 0.09, 0.7)], wet=0.05), 0.8, 0.004))


def _melody(c: C, seq: list[tuple[float, str | float, float, float]], voice: str = "soft", wet: float = 0.14) -> np.ndarray:
    return tones(c, [(o, NOTE[f] if isinstance(f, str) else f, d, a) for o, f, d, a in seq], voice, wet)


variants("ui", _melody, [
    ("notification", "Notification", "Friendly two-note alert", 0.6, "alert message phone", {"seq": [(0, "E6", 0.35, 0.8), (0.11, "A6", 0.55, 1.0)], "voice": "glass"}),
    ("notification_soft", "Soft notification", "Mellow marimba alert", 0.7, "gentle alert", {"seq": [(0, "G5", 0.3, 0.9), (0.13, "C6", 0.5, 1.0)], "voice": "marimba", "wet": 0.2}),
    ("notification_triple", "Three-note alert", "Rising chime", 0.8, "alert reminder", {"seq": [(0, "C6", 0.3, 0.8), (0.1, "E6", 0.3, 0.8), (0.2, "G6", 0.6, 1.0)], "voice": "glass", "wet": 0.2}),
    ("success", "Success", "Bright rising chord: done", 0.9, "complete correct done win check", {"seq": [(0, "C5", 0.4, 0.7), (0.08, "E5", 0.4, 0.7), (0.16, "G5", 0.4, 0.8), (0.26, "C6", 0.8, 1.0)], "voice": "fm", "wet": 0.2}),
    ("success_soft", "Soft success", "Quiet confirmation", 0.6, "complete check saved", {"seq": [(0, "G5", 0.25, 0.8), (0.1, "D6", 0.5, 1.0)], "voice": "soft", "wet": 0.2}),
    ("confirm", "Confirm", "Short double blip upwards", 0.25, "ok accept yes", {"seq": [(0, "C6", 0.07, 0.8), (0.075, "G6", 0.13, 1.0)], "voice": "soft", "wet": 0.06}),
    ("cancel", "Cancel", "Short double blip downwards", 0.25, "no back dismiss", {"seq": [(0, "G5", 0.07, 0.9), (0.075, "C5", 0.14, 1.0)], "voice": "soft", "wet": 0.06}),
    ("error", "Error", "Low double buzz: something is wrong", 0.45, "wrong fail denied invalid", {"seq": [(0, 155.6, 0.14, 1.0), (0.18, 146.8, 0.24, 1.0)], "voice": "buzz", "wet": 0.05}),
    ("error_soft", "Soft error", "Gentle falling third", 0.5, "wrong fail oops", {"seq": [(0, "Eb4", 0.18, 0.9), (0.14, "C4", 0.4, 1.0)], "voice": "marimba", "wet": 0.12}),
    ("warning", "Warning", "Insistent repeating tone", 0.7, "attention alert caution", {"seq": [(0, "A5", 0.12, 1.0), (0.2, "A5", 0.12, 1.0), (0.4, "A5", 0.2, 1.0)], "voice": "square", "wet": 0.06}),
    ("coin", "Coin", "Classic game pickup", 0.5, "game collect mario money", {"seq": [(0, "B5", 0.09, 0.9), (0.075, "E6", 0.45, 1.0)], "voice": "square", "wet": 0.05}),
    ("level_up", "Level up", "Fast game arpeggio", 0.9, "game win arpeggio achievement", {"seq": [(0, "C5", 0.09, 0.8), (0.07, "E5", 0.09, 0.8), (0.14, "G5", 0.09, 0.8), (0.21, "C6", 0.09, 0.9), (0.28, "E6", 0.09, 0.9), (0.35, "G6", 0.5, 1.0)], "voice": "square", "wet": 0.12}),
    ("power_up_game", "Power-up", "Bubbly game bonus", 0.7, "game bonus star", {"seq": [(j * 0.045, f, 0.07, 0.9) for j, f in enumerate((392, 494, 587, 784, 440, 554, 659, 880, 494, 622, 740, 988))], "voice": "square", "wet": 0.08}),
    ("game_over", "Game over", "Sad little descending tune", 1.5, "game lose fail end", {"seq": [(0, "C5", 0.2, 0.9), (0.22, "G4", 0.2, 0.9), (0.44, "E4", 0.2, 0.9), (0.66, "A4", 0.14, 0.8), (0.8, "Bb4", 0.14, 0.8), (0.94, "A4", 0.14, 0.8), (1.1, "C4", 0.6, 1.0)], "voice": "square", "wet": 0.1}),
    ("countdown_beep", "Countdown beep", "One tick of 3-2-1", 0.2, "timer start race 321", {"seq": [(0, "A5", 0.14, 1.0)], "voice": "soft", "wet": 0.04}),
    ("countdown_go", "Countdown go", "The final long beep", 0.7, "timer start race go", {"seq": [(0, "A6", 0.6, 1.0)], "voice": "soft", "wet": 0.08}),
    ("subscribe_bell", "Subscribe bell", "Click and a small bell ringing twice", 0.9, "youtube bell notify channel", {"seq": [(0, 2093, 0.35, 0.9), (0.14, 2093, 0.7, 1.0)], "voice": "glass", "wet": 0.12}),
])  # fmt: skip


@sfx("message_sent", "Message sent", "ui", "Little upward swoosh with a blip", 0.4, "chat send text bubble swoosh")
def _msg_sent(c):
    a = whoosh(C(c.rng, 0.24, c.p), 700, 3600, 3000, 0.7, 1.8, "lr", 1.0, 0.1, 0.2, tail=0.02)
    n = int(0.2 * SR)
    tone = sine(curve([(0, 520), (1, 1250)], n, "exp") * c.k, n) * np.sin(np.pi * np.linspace(0, 1, n)) ** 0.7
    return room(mix((tone, 0.8), (norm(a), 0.4)), "plate", 0.08, 0.15)


@sfx("message_received", "Message received", "ui", "Round double pop", 0.4, "chat receive text bubble ding")
def _msg_recv(c):
    return room(mix((_pop_deep(C(c.rng, 0.18, {**c.p, "pitch": c.p["pitch"] + 5})), 0.8), (tones(c, [(0, NOTE["G5"], 0.08, 0.8), (0.09, NOTE["C6"], 0.2, 1.0)], "soft", 0.1), 0.6, 0.01)), "plate", 0.06, 0.1)


@sfx("typing_key", "Key press", "ui", "One laptop key", 0.12, "keyboard type key laptop")
def _key(c):
    v = c.u(0.85, 1.15)
    down = mix((norm(_click_core(c, 1500 * v, 0.006)), 0.7), (norm(_thud(c, 240 * v, 0.03, 0.5)), 0.8))
    return room(mix((down, 1.0), (norm(_click_core(c, 2300 * v, 0.004)), 0.28, 0.052)), "office", 0.08, 0.04)


@sfx("typing_burst", "Typing", "ui", "Fast natural typing on a laptop", 2.4, "keyboard writing text computer code")
def _typing(c):
    parts, pos = [], 0.0
    while pos < c.dur - 0.1:
        parts.append((_key(C(c.rng, 0.12, {**c.p, "pitch": c.p["pitch"] + c.u(-2.5, 2.5)})), c.u(0.55, 1), pos))
        pos += c.rng.choice([0.075, 0.095, 0.12, 0.15, 0.24], p=[0.25, 0.3, 0.25, 0.14, 0.06]) * c.u(0.85, 1.2)
    return mix(*parts)


@sfx("typewriter", "Typewriter", "ui", "Mechanical keys, bell and carriage return", 2.6, "vintage type writer letter")
def _typewriter(c):
    parts, pos = [], 0.0
    while pos < c.dur - 0.95:
        k = mix((norm(modal([f * c.k * c.u(0.94, 1.06) for f in (420, 1120, 2350, 3900)], (0.05, 0.04, 0.03, 0.02), (1, 0.9, 0.7, 0.5), 0.09, c.rng)), 0.8), (norm(burst(c, 0.04, 400, 9000, 0)), 0.6))
        parts.append((k, c.u(0.7, 1), pos))
        pos += c.u(0.09, 0.19)
    parts.append((modal([f * c.k for f in (2637, 5290, 7100)], (0.9, 0.5, 0.3), (1, 0.4, 0.2), 0.9, c.rng), 0.35, pos + 0.02))
    n = int(0.42 * SR)
    ratchet = sprinkle(c.rng, n, 95, [_tick(c, 1800, 0.002), _tick(c, 2900, 0.0015)], 0.3) * np.linspace(0.5, 1, n)[:, None].astype(np.float32)
    parts += [(norm(ratchet), 0.4, pos + 0.3), (norm(_thud(c, 150, 0.08, 1.0)), 0.8, pos + 0.73)]
    return room(mix(*parts), "office", 0.14, 0.2)


@sfx("mouse_click", "Mouse click", "ui", "Press and release", 0.15, "computer button")
def _mouse(c):
    return mix((norm(_click_core(c, 2900, 0.0035)), 1.0), (norm(_thud(c, 400, 0.015, 0.4)), 0.25), (norm(_click_core(c, 3600, 0.003)), 0.6, 0.085))


@sfx("mouse_double_click", "Double click", "ui", "Two quick mouse clicks", 0.32, "computer button open")
def _mouse2(c):
    return mix((_mouse(c), 1.0), (_mouse(c), 0.95, 0.16))


@sfx("swipe", "Swipe", "ui", "Card swiped away", 0.25, "phone card tinder gesture")
def _swipe(c):
    return whoosh(c, 900, 3000, 1700, 0.3, 1.0, "lr", 1.0, 0.1, 0.35, tail=0.06)


@sfx("hover", "Hover", "ui", "Barely-there tick", 0.06, "rollover tiny")
def _hover(c):
    t = tt(0.05)
    return mix((sine(1850 * c.k, len(t)) * perc(t, 0.001, 0.025), 1.0), (_click_core(c, 3400, 0.002), 0.1))


@sfx("menu_open", "Menu open", "ui", "Soft upward bloom", 0.35, "panel open expand")
def _menu_open(c):
    n = c.n
    y = total(sine(f * c.k * curve([(0, 0.8), (1, 1)], n), n) * curve([(0, 0), (0.25, 1), (1, 0)], n) * a for f, a in ((440, 1), (660, 0.6), (880, 0.4)))
    return room(mix((wide(y), 0.7), (norm(whoosh(c, 500, 2400, 1800, 0.4, 1, "c", tail=0.02)), 0.3)), "plate", 0.15, 0.2)


@sfx("menu_close", "Menu close", "ui", "Soft downward fold", 0.3, "panel close collapse")
def _menu_close(c):
    n = c.n
    y = total(sine(f * c.k * curve([(0, 1), (1, 0.75)], n), n) * curve([(0, 0.1), (0.12, 1), (1, 0)], n) * a for f, a in ((440, 1), (660, 0.6), (880, 0.4)))
    return room(mix((wide(y), 0.7), (norm(whoosh(c, 1900, 2200, 400, 0.2, 1, "c", tail=0.02)), 0.3)), "plate", 0.12, 0.15)


@sfx("unlock", "Unlock", "ui", "Bolt sliding open and a bright blip", 0.45, "open lock security")
def _unlock(c):
    m = modal([f * c.k for f in (1350, 2480, 4100)], (0.05, 0.04, 0.03), (1, 0.7, 0.4), 0.08, c.rng)
    return mix((norm(m), 0.7), (norm(_thud(c, 260, 0.04, 0.6)), 0.5, 0.07), (tones(c, [(0, NOTE["A5"], 0.08, 0.7), (0.07, NOTE["E6"], 0.2, 0.9)], "soft", 0.1), 0.6, 0.1))


@sfx("lock", "Lock", "ui", "Bolt closing", 0.35, "close lock security")
def _lock(c):
    m = modal([f * c.k for f in (980, 1910, 3300)], (0.06, 0.05, 0.03), (1, 0.7, 0.4), 0.09, c.rng)
    return room(mix((norm(_click_core(c, 1800, 0.006)), 0.5), (norm(m), 0.8, 0.09), (norm(_thud(c, 150, 0.08, 0.6)), 0.9, 0.095)), "office", 0.1, 0.1)


@sfx("like", "Like", "ui", "Heart popping up with a sparkle", 0.5, "heart love instagram favourite")
def _like(c):
    s = tones(c, [(0, NOTE["E6"], 0.12, 0.6), (0.05, NOTE["A6"], 0.14, 0.6), (0.1, NOTE["C7"], 0.3, 0.7)], "glass", 0.2)
    return mix((norm(_pop(c)), 0.9), (s, 0.5, 0.04))


# --------------------------------------------------------------------------- cartoon


@sfx("boing", "Boing", "cartoon", "Jaw-harp spring", 0.9, "spring bounce funny jump")
def _boing(c):
    n = c.n
    t = np.arange(n) / SR
    w = np.exp(-t * 2.2)
    f = 145 * c.k * (1 + 0.32 * w * np.sin(2 * np.pi * (7.5 * t + 5 * t * t)) + 0.25 * t)
    y = pulse(f, n, 0.12) + 0.5 * saw(f * 2, n)
    y = tvf(y.astype(np.float32), SR, 900 + 1500 * (0.5 + 0.5 * np.sin(2 * np.pi * (7.5 * t + 5 * t * t) + 1)) * w + 200, 5, "bandpass") * 2.2 + lp(y, 700) * 0.25
    return room(wide(y * perc(t, 0.003, c.dur * 1.3), 8, 0.3), "living_room", 0.1, 0.15)


def slide_whistle(c: C, pts: list[tuple[float, float]]) -> np.ndarray:
    n = c.n
    t = np.arange(n) / SR
    f = curve(pts, n) * c.k * (1 + 0.012 * sine(6.2, n) * np.minimum(1, t * 6))
    e = np.interp(t / c.dur, [0, 0.05, 0.9, 1], [0, 1, 0.9, 0])
    y = (sine(f, n) + 0.12 * sine(2 * f, n) + 0.05 * sine(3 * f, n)) * e
    air = reso(noise(c.rng, n, 0, 1)[:, 0], f, 9) * e * 0.12 + hp(noise(c.rng, n, 0, 1)[:, 0], 4000) * e * 0.015
    return room(wide(y + air, 9, 0.3), "living_room", 0.14, 0.2)


variants("cartoon", slide_whistle, [
    ("slide_whistle_up", "Slide whistle up", "Cartoon rise", 0.8, "funny up climb", {"pts": [(0, 480), (1, 1950)]}),
    ("slide_whistle_down", "Slide whistle down", "Cartoon fall", 1.0, "funny fall drop cliff", {"pts": [(0, 1900), (0.1, 2000), (1, 420)]}),
    ("slide_whistle_updown", "Slide whistle up and down", "Rises, wobbles and falls back", 1.4, "funny loop bounce", {"pts": [(0, 520), (0.45, 1800), (0.55, 1800), (1, 480)]}),
])  # fmt: skip


@sfx("cartoon_pop", "Cartoon pop", "cartoon", "Cork out of a bottle, exaggerated", 0.25, "cork bottle mouth")
def _cartoon_pop(c):
    t = tt(0.16)
    y = sine(c.k * (260 + 900 * np.minimum(1, t / 0.05) ** 1.5), len(t)) * perc(t, 0.002, 0.09)
    return room(mix((sat(y, 1.5), 1.0), (norm(burst(c, 0.03, 500, 6000, 0)), 0.45, 0.001)), "bathroom", 0.1, 0.12)


@sfx("squeak", "Squeak", "cartoon", "Rubber toy squeeze", 0.4, "rubber duck toy mouse")
def _squeak(c):
    n = c.n
    f = c.k * curve([(0, 820), (0.2, 1650), (0.6, 1500), (1, 900)], n) * (1 + 0.02 * wander(c.rng, n, 45, -1, 1))
    y = pulse(f, n, 0.3) + 0.4 * saw(f, n)
    y = (reso(y, 2100.0 * c.k, 2) + reso(y, 3600.0 * c.k, 3) * 0.7) * curve([(0, 0.1), (0.12, 1), (0.7, 0.8), (1, 0)], n)
    air = hp(noise(c.rng, n, 0, 1)[:, 0], 3000) * curve([(0, 0.3), (0.6, 0.3), (1, 0)], n) * 0.12
    return room(wide(y + air, 6, 0.3), "living_room", 0.1, 0.1)


@sfx("splat", "Splat", "cartoon", "Wet pie in the face", 0.6, "wet slime pie tomato mud")
def _splat(c):
    n = c.n
    t = np.arange(n) / SR
    wet = np.zeros((n, 2), np.float32)
    for f, a in ((420, 1.0), (900, 0.7), (1700, 0.45)):
        wet += reso(noise(c.rng, n, -1), f * c.k * (1 + 0.9 * np.exp(-t / 0.05)) * (0.7 + 0.6 * wander(c.rng, n, 35)), 2.6) * np.float32(a)
    wet *= (perc(t, 0.002, 0.28) + 0.25 * perc(np.maximum(t - 0.12, 0), 0.03, 0.3) * (t > 0.12))[:, None].astype(np.float32)
    drops = bubbles(n, SR, c.rng, 22) * np.exp(-t * 5)[:, None].astype(np.float32)
    return room(mix((norm(_thud(c, 120, 0.12, 0.6)), 0.8), (norm(wet), 1.0), (norm(drops), 0.35, 0.05)), "living_room", 0.12, 0.15)


@sfx("twinkle", "Twinkle", "cartoon", "Fairy-dust arpeggio", 1.4, "star magic sparkle fairy shine eyes")
def _twinkle(c):
    seq = [(j * 0.055 + c.u(0, 0.012), 1046.5 * 2 ** (s / 12), c.u(0.35, 0.8), c.u(0.5, 1)) for j, s in enumerate((0, 4, 7, 12, 16, 19, 24, 19, 28, 24, 31))]
    return tones(c, seq, "glass", 0.45)


@sfx("magic_wand", "Magic wand", "cartoon", "Swish, glitter and a final ping", 1.8, "spell wizard fairy magic")
def _wand(c):
    a = _tr_sparkle(C(c.rng, c.dur * 0.6, c.p))
    b = tones(c, [(0, 2093.0, 1.2, 1.0), (0.01, 3136.0, 0.9, 0.5), (0.02, 4186.0, 0.7, 0.35)], "glass", 0.4)
    return mix((norm(a), 0.8), (norm(b), 0.7, c.dur * 0.52))


@sfx("plop", "Plop", "cartoon", "Stone dropped in water", 0.4, "water drop fall in")
def _plop(c):
    t = tt(0.25)
    y = sine(c.k * (300 + 700 * (t / 0.12) ** 1.6 * (t < 0.12) + 700 * (t >= 0.12)), len(t)) * perc(t, 0.004, 0.13)
    drops = bubbles(int(0.35 * SR), SR, c.rng, 14) * np.linspace(1, 0, int(0.35 * SR))[:, None].astype(np.float32)
    return room(mix((y, 1.0), (norm(_thud(c, 170, 0.06, 0.2)), 0.35), (norm(drops), 0.22, 0.06)), "bathroom", 0.22, 0.25)


@sfx("bonk", "Bonk", "cartoon", "Coconut-on-head knock", 0.35, "head hit hammer funny")
def _bonk(c):
    y = modal([f * c.k for f in (510, 1180, 1900)], (0.16, 0.08, 0.05), (1, 0.55, 0.3), 0.25, c.rng)
    t = tt(0.25)
    return room(mix((y * (1 + 0.1 * sine(40, len(y))), 1.0), (sine(255 * c.k * (1 + 0.6 * np.exp(-t / 0.01)), len(t)) * perc(t, 0.001, 0.12), 0.6), (norm(burst(c, 0.02, 800, 7000, 0)), 0.3)), "living_room", 0.12, 0.15)


@sfx("zip_away", "Zip away", "cartoon", "Character dashes off screen", 0.6, "run fast exit dash")
def _zip_away(c):
    n = c.n
    f = curve([(0, 260), (0.35, 900), (1, 2600)], n, "exp") * c.k
    y = (sine(f, n) + 0.3 * saw(f, n)) * curve([(0, 0), (0.12, 1), (1, 0)], n)
    a = whoosh(c, 600, 3600, 900, 0.35, 1.2, "lr", tail=0.15)
    return mix((pan(lp(y, 5000), curve([(0, -0.6), (1, 1)], n)), 0.5), (norm(a), 0.8))


@sfx("run_feet", "Cartoon run", "cartoon", "Feet spinning on the spot, bongo style", 1.0, "bongo feet scramble legs")
def _run_feet(c):
    parts = []
    k = int(c.dur * 17)
    for j in range(k):
        f = (330 if j % 2 else 440) * (1 + 0.25 * j / k)
        t = tt(0.09)
        y = sine(f * c.k * (1 + 0.5 * np.exp(-t / 0.006)), len(t)) * perc(t, 0.001, 0.07) + bp(noise(c.rng, len(t), 0, 1)[:, 0], 900, 5000) * np.exp(-t * 300) * 0.3
        parts.append((pan(y, 0.35 * (-1) ** j), c.u(0.75, 1), j / 17))
    return room(mix(*parts), "drum_room", 0.14, 0.15)


@sfx("wobble", "Wobble", "cartoon", "Saw blade wobbling to rest", 1.4, "flexatone saw plate bend")
def _wobble_sfx(c):
    n = c.n
    t = np.arange(n) / SR
    rate = 5.5 + 9 * (t / c.dur) ** 1.5
    f = c.k * (620 + 190 * np.exp(-t * 1.6) * np.sin(2 * np.pi * np.cumsum(rate) / SR))
    y = (sine(f, n) + 0.4 * sine(2.76 * f, n) * np.exp(-t * 3)) * perc(t, 0.003, c.dur * 1.4)
    return room(wide(y, 9, 0.4), "drum_room", 0.2, 0.3)


def brass(c: C, f: np.ndarray, n: int, e: np.ndarray, mute: float = 0.0) -> np.ndarray:
    y = saw(f, n) + 0.6 * saw(f * 1.003, n, 0.4)
    y = tvf(y.astype(np.float32), SR, 300 + (1600 + 1800 * c.i) * e**1.5, 0.9)
    if mute:
        y = reso(y, 1500 * (0.6 + 0.8 * e), 2.5) * 1.4 * mute + y * (1 - mute)
    return y * e


@sfx("sad_trombone", "Sad trombone", "cartoon", "Wah wah wah waaah", 2.6, "fail lose wah funny disappointment")
def _sad_trombone(c):
    parts = []
    beat = c.dur / 6
    for j, (semi, d) in enumerate(((0, 0.85), (-1, 0.85), (-2, 0.85), (-3, 2.6))):
        m = int(d * beat * SR)
        t = np.arange(m) / SR
        vib = (0.035 if j == 3 else 0.012) * np.sin(2 * np.pi * 5.6 * t) * np.minimum(1, t * 3)
        f = 233.1 * c.k * 2 ** (semi / 12) * (1 + vib) * (1 - (0.05 * (t / t[-1]) ** 2 if j == 3 else 0))
        e = np.interp(t / t[-1], [0, 0.08, 0.75, 1], [0, 1, 0.85, 0]) * (0.75 + 0.25 * np.sin(2 * np.pi * 5.6 * t) * (j == 3))
        parts.append((brass(c, f, m, e, 0.55), 1.0, j * beat))
    return room(mix(*parts), "drum_room", 0.22, 0.5)


@sfx("honk", "Clown horn", "cartoon", "Squeeze-bulb horn", 0.6, "clown horn bike funny nose")
def _honk(c):
    out = []
    for o, f0, d in ((0, 330, 0.16), (0.2, 262, 0.3)):
        m = int(d * SR)
        y = pulse(f0 * c.k * curve([(0, 0.93), (0.2, 1.02), (1, 0.96)], m), m, 0.2)
        y = (reso(y, 950.0, 2) + reso(y, 1900.0, 3) * 0.7 + lp(y, 600) * 0.2) * np.interp(np.linspace(0, 1, m), [0, 0.06, 0.85, 1], [0, 1, 0.9, 0])
        out.append((sat(y, 1.8), 1.0, o))
    return room(mix(*out), "living_room", 0.14, 0.2)


@sfx("blink", "Blink", "cartoon", "Eyelids: tiny double wood tick", 0.25, "eyes xylophone awkward")
def _blink(c):
    y = [modal([f * c.k, f * 3.0 * c.k], (0.06, 0.025), (1, 0.4), 0.1, c.rng) for f in (1318, 1047)]
    return room(mix((y[0], 0.9), (y[1], 1.0, 0.09)), "living_room", 0.1, 0.08)


@sfx("gulp", "Gulp", "cartoon", "Nervous swallow", 0.45, "swallow drink throat")
def _gulp(c):
    n = c.n
    f = curve([(0, 180), (0.35, 420), (0.5, 210), (0.75, 520), (1, 240)], n) * c.k
    e = curve([(0, 0), (0.2, 1), (0.45, 0.15), (0.65, 0.9), (1, 0)], n)
    return room(mix((sine(f, n) * e + reso(noise(c.rng, n, -2, 1)[:, 0], f * 2.2, 4) * e * 0.25, 1.0), (norm(_thud(c, 140, 0.06, 0.2)), 0.3, 0.1)), "living_room", 0.08, 0.08)


@sfx("quack", "Quack", "cartoon", "Rubber-throated duck", 0.4, "duck bird funny animal")
def _quack(c):
    n = c.n
    f = c.k * curve([(0, 300), (0.2, 390), (1, 250)], n) * (1 + 0.04 * wander(c.rng, n, 60, -1, 1))
    y = sat(pulse(f, n, 0.18), 3)
    y = (reso(y, 1250.0 * c.k, 3.5) + reso(y, 2300.0 * c.k, 4) * 0.8 + reso(y, 720.0 * c.k, 2) * 0.4) * curve([(0, 0.1), (0.15, 1), (0.6, 0.7), (1, 0)], n)
    return room(y, "field", 0.2, 0.15)


@sfx("raspberry", "Raspberry", "cartoon", "Tongue-out rude noise", 0.8, "fart rude funny blow")
def _raspberry(c):
    n = c.n
    f = c.k * (68 + 30 * wander(c.rng, n, 9)) * curve([(0, 1.25), (0.3, 1), (1, 0.7)], n)
    ph = np.cumsum(f) / SR % 1
    y = np.exp(-ph * 5) * noise(c.rng, n, -2, 1)[:, 0] * 1.2 + (pulse(f, n, 0.16)) * 0.7
    y = (reso(y, 420.0 * c.k, 1.6) + reso(y, 1050.0 * c.k, 2) * 0.5) * np.interp(np.linspace(0, 1, n), [0, 0.03, 0.8, 1], [0, 1, 0.8, 0])
    return room(sat(y, 2), "living_room", 0.1, 0.1)


@sfx("spring_jump", "Spring jump", "cartoon", "Quick bounce upwards", 0.45, "jump hop bounce game")
def _spring_jump(c):
    n = c.n
    t = np.arange(n) / SR
    f = c.k * curve([(0, 190), (1, 900)], n, "exp") * (1 + 0.12 * np.sin(2 * np.pi * 26 * t) * np.exp(-t * 5))
    return room(mix((lp(pulse(f, n, 0.3) + sine(f, n), 3800) * perc(t, 0.003, c.dur), 1.0), (norm(_thud(c, 170, 0.05)), 0.3)), "living_room", 0.1, 0.1)


# --------------------------------------------------------------------------- technology


@sfx("beep", "Beep", "tech", "Plain, clean device beep", 0.2, "censor device tone electronic")
def _beep(c):
    n = c.n
    e = np.interp(np.arange(n) / SR, [0, 0.004, c.dur - 0.01, c.dur], [0, 1, 1, 0])
    return wide((sine(1000 * c.k, n) + 0.12 * sine(2000 * c.k, n) + 0.06 * sine(3000 * c.k, n)) * e, 5, 0.1)


@sfx("beep_double", "Double beep", "tech", "Two short device beeps", 0.3, "scanner checkout device")
def _beep2(c):
    b = _beep(C(c.rng, 0.075, {**c.p, "pitch": c.p["pitch"] + 11}))
    return mix((b, 1.0), (b, 1.0, 0.13))


@sfx("scan", "Scan", "tech", "Beam sweeping over an object", 1.6, "scanner laser analyse biometrics", builds=False)
def _scan(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = c.k * curve([(0, 420), (0.5, 1500), (1, 420)], n)
    hum = lp(pulse(f * 0.25, n, 0.4 + 0.2 * np.sin(2 * np.pi * 3 * u)), 700 + f) * 0.5
    tone = sine(f, n) * 0.4 + sine(f * 1.5, n) * 0.18 * (0.5 + 0.5 * np.sign(sine(24, n)))
    nz = reso(noise(c.rng, n, 0), f * 3, 6) * 0.5
    e = np.interp(u, [0, 0.03, 0.92, 1], [0, 1, 1, 0])
    return room((pan(hum + tone, np.sin(2 * np.pi * u) * 0.8) + nz) * e[:, None].astype(np.float32), "chamber", 0.18, 0.3)


@sfx("data", "Data stream", "tech", "Chattering computer readout", 1.2, "computer text numbers readout hacker")
def _data(c):
    parts, pos = [], 0.0
    fs = [1200, 1500, 1800, 2100, 2400, 3000, 3600]
    while pos < c.dur - 0.03:
        d = c.rng.choice([0.018, 0.026, 0.04])
        m = int(d * SR)
        y = (pulse(c.rng.choice(fs) * c.k, m, 0.5) * 0.5 + sine(c.rng.choice(fs) * c.k, m)) * np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / 60)
        parts.append((pan(y, c.u(-0.6, 0.6)), c.u(0.4, 1), pos))
        pos += d + c.rng.choice([0.006, 0.014, 0.045], p=[0.5, 0.35, 0.15])
    return room(lp(mix(*parts), 7500), "short_plate", 0.1, 0.15)


@sfx("computer_thinking", "Computer thinking", "tech", "Slow musical blips of an old mainframe", 2.4, "retro computer processing scifi blips")
def _thinking(c):
    seq, pos = [], 0.0
    while pos < c.dur - 0.12:
        seq.append((pos, 440 * 2 ** (c.rng.choice([0, 3, 5, 7, 10, 12, 15, 17, 19, 24]) / 12), 0.09, c.u(0.5, 1)))
        pos += c.rng.choice([0.11, 0.11, 0.22])
    return tones(c, seq, "fm", 0.25)


def laser_core(c: C, f0: float, f1: float, d: float, drive: float = 2.0) -> np.ndarray:
    t = tt(d)
    f = c.k * (f1 + (f0 - f1) * np.exp(-t / (d * 0.22)))
    y = saw(f, len(t)) * 0.6 + sine(f, len(t)) + 0.5 * fm(f, 1.41, 3 * np.exp(-t / (d * 0.2)), len(t))
    return sat(y * perc(t, 0.001, d), drive)


@sfx("laser", "Laser", "tech", "Classic ray-gun zap", 0.45, "blaster gun pew scifi shoot")
def _laser(c):
    y = laser_core(c, 4200, 260, c.dur, 1.6 + 1.5 * c.i)
    return room(mix((pan(y, 0), 1.0), (norm(burst(c, 0.05, 700, 9000, 0)), 0.25)), "small_hall", 0.2, 0.35)


@sfx("laser_heavy", "Heavy laser", "tech", "Ship cannon with weight", 0.9, "cannon spaceship plasma scifi")
def _laser_heavy(c):
    y = laser_core(c, 1700, 70, c.dur, 3 + 2 * c.i)
    return room(mix((wide(y), 1.0), (norm(sub_hit(c, 160, 45, 0.6)), 0.7), (norm(burst(c, 0.3, 150, 6000)), 0.4)), "arena", 0.25, 0.7)


@sfx("power_up", "Power up", "tech", "Machine coming to life", 1.8, "start engine charge energy boot", builds=True)
def _power_up(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = c.k * curve([(0, 45), (0.75, 310), (1, 330)], n)
    y = lp(saw(f, n) + saw(f * 1.007, n) + 0.5 * pulse(f * 2, n, 0.3), 200 + 4200 * u**1.6, 24) + 0.35 * sine(f * 4, n) * u
    y = y * np.interp(u, [0, 0.08, 0.85, 1], [0.05, 0.5, 1, 0])
    return room(mix((wide(sat(y, 1.8), 10, 0.5), 1.0), (norm(_click_core(c, 900, 0.02)), 0.3), (tones(c, [(0, 880, 0.3, 0.6), (0.0, 1318.5, 0.3, 0.4)], "soft", 0.2), 0.35, c.dur * 0.82)), "warehouse", 0.16, 0.5)


@sfx("power_down", "Power down", "tech", "Machine losing power", 1.8, "stop engine shutdown fail off")
def _power_down(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = c.k * curve([(0, 330), (0.1, 320), (1, 28)], n, "exp")
    y = lp(saw(f, n) + saw(f * 1.007, n) + 0.5 * pulse(f * 2, n, 0.3), 150 + 4200 * (1 - u) ** 2, 24) + 0.3 * sine(f * 4, n) * (1 - u)
    y = y * np.interp(u, [0, 0.01, 0.6, 1], [0, 1, 0.8, 0])
    return room(mix((wide(sat(y, 1.8), 10, 0.5), 1.0), (norm(_thud(c, 90, 0.12, 0.6)), 0.4)), "warehouse", 0.16, 0.5)


@sfx("static", "Static", "tech", "Radio static with crackle", 1.5, "noise radio interference tv", loop=True)
def _static(c):
    y = loopable(c, lambda m: bp(noise(c.rng, m, 0), 500 * c.k, 8500) * (0.6 + 0.5 * wander(c.rng, m, 25))[:, None].astype(np.float32) + dust(m, SR, c.rng, 6, 9.0))
    return y


@sfx("radar", "Radar ping", "tech", "Sweep with a soft blip", 1.6, "sweep military screen blip")
def _radar(c):
    a = tones(c, [(0, 1244.5, 0.7, 1.0)], "soft", 0.5)
    return mix((a, 1.0), (norm(whoosh(C(c.rng, c.dur * 0.7, c.p), 300, 900, 300, 0.2, 2, "around", tail=0.05)), 0.12))


@sfx("sonar", "Sonar", "tech", "Submarine ping with long ocean echo", 3.5, "submarine ocean ping depth")
def _sonar(c):
    t = tt(0.9)
    y = sine(1480 * c.k * (1 - 0.006 * t), len(t)) * perc(t, 0.006, 0.9)
    x = room(st(y), "tunnel", 0.8, max(0.5, c.dur - 0.9), 1.1, -0.4)
    return lp(x, 3000)


@sfx("hologram", "Hologram", "tech", "Shimmering projection switching on", 1.2, "projection scifi interface flicker", builds=True)
def _hologram(c):
    n = c.n
    u = np.linspace(0, 1, n)
    gate = 0.4 + 0.6 * (wander(c.rng, n, 40) > 0.35)
    gate = ndimage.uniform_filter1d(gate, 200)
    y = total(pan(sine(f * c.k * (1 + 0.003 * sine(7 + j, n)), n) * (0.6 + 0.4 * sine(11 + 3 * j, n)), 0.7 * (-1) ** j) for j, f in enumerate((880, 1320, 1767, 2640, 3520)))
    y = y * (gate * np.interp(u, [0, 0.35, 0.8, 1], [0.1, 1, 0.8, 0]))[:, None] + reso(noise(c.rng, n, 0), 3000 + 4000 * u, 4) * (0.5 * np.sin(np.pi * u))[:, None].astype(np.float32)
    return room(y, "plate", 0.3, 0.5)


@sfx("servo", "Servo", "tech", "Robot joint moving", 0.8, "robot motor mechanical arm")
def _servo(c):
    n = c.n
    sp = curve([(0, 0.15), (0.2, 1), (0.75, 1.08), (1, 0.1)], n)
    f = 320 * c.k * sp
    y = pulse(f, n, 0.35) * 0.5 + saw(f * 3.01, n) * 0.35 + sine(f * 7.1, n) * 0.25
    y = bp(y, 300, 5200) * np.interp(np.linspace(0, 1, n), [0, 0.04, 0.93, 1], [0, 1, 1, 0]) + reso(noise(c.rng, n, 0, 1)[:, 0], 2600 * sp + 200, 3) * 0.15 * sp
    k = norm(_click_core(c, 1300, 0.008))
    return room(mix((wide(y, 6, 0.3), 0.9), (k, 0.35), (k, 0.45, c.dur * 0.96)), "garage", 0.12, 0.15)


@sfx("modem", "Dial-up modem", "tech", "Handshake of the nineties", 4.0, "internet dial up fax 90s retro")
def _modem(c):
    parts, pos = [], 0.0
    dt = {"1": (697, 1209), "5": (770, 1336), "8": (852, 1336), "3": (697, 1477), "0": (941, 1336)}
    for ch in "5830158":
        a, b = dt[ch]
        m = int(0.07 * SR)
        parts.append(((sine(a, m) + sine(b, m)) * np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / 80), 0.5, pos))
        pos += 0.11
    rest = max(1.0, c.dur - pos)
    for f, d in ((2100, 0.2), (1300, 0.08), (2250, 0.13)):
        m = int(d * rest * SR)
        parts.append((sine(f * c.k, m) * np.minimum(1, np.minimum(np.arange(m), m - np.arange(m)) / 100), 0.55, pos))
        pos += d * rest
    m = int(max(0.3, c.dur - pos) * SR)
    sym = c.rng.choice([1200, 1650, 1850, 2400], m // 90 + 1).repeat(90)[:m] * c.k
    hiss = bp(noise(c.rng, m, 0, 1)[:, 0], 600, 3300)
    parts.append((sine(sym, m) * 0.5 + hiss * 0.45 * np.linspace(0.2, 1, m) + sine(1800, m) * 0.3 * (np.arange(m) < m // 2), 0.8, pos))
    return bp(mix(*parts), 300, 3400, 24)


@sfx("electric_zap", "Electric zap", "tech", "High-voltage arc", 0.6, "shock spark electricity taser arc")
def _zap(c):
    n = c.n
    g = (wander(c.rng, n, 90, -0.3, 1) > 0.2) * np.interp(np.linspace(0, 1, n), [0, 0.01, 0.7, 1], [0, 1, 0.8, 0])
    g = ndimage.uniform_filter1d(g, 60)
    ph = np.cumsum(118 * c.k * (1 + 0.2 * wander(c.rng, n, 30, -1, 1))) / SR % 1
    arc = np.exp(-ph * 9) * noise(c.rng, n, 1, 1)[:, 0]
    y = hp(arc, 700) * g * 1.3 + bp(pulse(118 * c.k, n, 0.06), 300, 6000) * g * 0.5
    sp = sprinkle(c.rng, n, 220 * g, [_tick(c, 4200, 0.001), _tick(c, 6500, 0.0008)], 1.1)
    return room(mix((wide(sat(y, 3 + 2 * c.i), 5, 0.6), 1.0), (norm(sp), 0.4), (norm(burst(c, 0.05, 500, 9000, 0)), 0.5)), "garage", 0.15, 0.25)


@sfx("forcefield", "Force field", "tech", "Energy barrier humming", 3.0, "shield energy barrier hum scifi", loop=True)
def _forcefield(c):
    d = c.dur
    q = lambda f: round(f * c.k * d) / d
    n = c.n
    t = np.arange(n) / SR
    y = np.zeros((n, 2))
    for j, f in enumerate((55, 110.4, 165, 221, 331, 440.6)):
        am = 0.6 + 0.4 * np.sin(2 * np.pi * (round((3 + j) * d) / d) * t + j)
        y += pan(np.tanh(2 * np.sin(2 * np.pi * q(f) * t + j)) * am / (1 + j * 0.45), 0.6 * (-1) ** j)
    return ring_filter(y, 30, 2400) + loopable(c, lambda m: reso(noise(c.rng, m, 0), 3600.0, 3)) * 0.1


@sfx("teleport", "Teleport", "tech", "Dissolve, vanish, and an airy pop", 1.6, "beam transporter vanish scifi", builds=True)
def _teleport(c):
    a = _hologram(C(c.rng, c.dur * 0.7, c.p))
    r = _riser_short(C(c.rng, c.dur * 0.62, {**c.p, "pitch": c.p["pitch"] + 7}))
    return mix((norm(a), 0.6), (norm(r), 0.6), (norm(_pop_deep(c)), 0.9, c.dur * 0.62), (norm(_tr_flash(C(c.rng, 0.7, c.p))), 0.4, c.dur * 0.62))


@sfx("alarm", "Alarm", "tech", "Facility alert, two tones", 2.0, "emergency siren warning evacuate")
def _alarm(c):
    n = c.n
    t = np.arange(n) / SR
    f = np.where((t * 2) % 1 < 0.5, 780, 590) * c.k
    f = ndimage.uniform_filter1d(f.astype(float), 300)
    y = bell(lp(pulse(f, n, 0.42), 4500), 1500, 1, 5) * np.interp(t, [0, 0.005, c.dur - 0.02, c.dur], [0, 1, 1, 0])
    return room(sat(y, 2), "warehouse", 0.3, 0.7)


@sfx("access_granted", "Access granted", "tech", "Positive terminal response", 0.6, "accepted login ok security")
def _granted(c):
    return tones(c, [(0, 880, 0.07, 0.8), (0.09, 1174.7, 0.07, 0.8), (0.18, 1760, 0.28, 1.0)], "square", 0.15)


@sfx("access_denied", "Access denied", "tech", "Negative terminal response", 0.7, "rejected login wrong security")
def _denied(c):
    return tones(c, [(0, 220, 0.2, 1.0), (0.24, 220, 0.34, 1.0)], "buzz", 0.12)


@sfx("robot_talk", "Robot chatter", "tech", "Little droid having opinions", 1.6, "droid r2 bleeps cute robot")
def _robot_talk(c):
    parts, pos = [], 0.0
    while pos < c.dur - 0.08:
        d = c.u(0.05, 0.2)
        m = int(d * SR)
        f0, f1 = c.u(500, 2600), c.u(500, 3200)
        f = c.k * curve([(0, f0), (0.5, c.u(500, 3200)), (1, f1)], m)
        y = fm(f, float(c.rng.choice([1, 1.5, 2])), c.u(0, 2.5), m) * np.sin(np.pi * np.linspace(0, 1, m)) ** 0.4
        if c.rng.random() < 0.3:
            y *= 0.5 + 0.5 * np.sign(sine(c.u(25, 60), m))
        parts.append((pan(y, c.u(-0.3, 0.3)), c.u(0.6, 1), pos))
        pos += d + c.u(0.005, 0.07)
    return room(mix(*parts), "corridor", 0.12, 0.25)


# --------------------------------------------------------------------------- nature and ambience


def loopable(c: C, make: Callable[[int], np.ndarray], xf: float = 0.6) -> np.ndarray:
    """Render a little extra and fold it over the start, so the end runs into the beginning without a seam."""
    n = c.n
    k = int(min(xf, c.dur * 0.4) * SR)
    x = st(make(n + k))
    r = np.linspace(0, np.pi / 2, k)[:, None]
    out = x[:n].copy()
    out[:k] = out[:k] * np.sin(r) + x[n : n + k] * np.cos(r)
    return out.astype(np.float32)


def _rain(c: C, m: int, heavy: float) -> np.ndarray:
    r = c.rng
    drops = []
    for f in (1900, 2700, 3800, 5200, 7400, 9500):
        t = tt(0.012)
        drops.append((np.sin(2 * np.pi * f * c.k * t) * 0.5 + r.standard_normal(len(t)) * 0.7) * np.exp(-t * (900 + f / 8)))
    near = [modal([f * c.k, f * 1.9 * c.k], (0.03, 0.015), (1, 0.4), 0.04, r) for f in (720, 980, 1350)]
    wash = bp(noise(r, m, -1.0), 700, 11000) * (0.85 + 0.3 * wander(r, m, 0.7))[:, None].astype(np.float32)
    body = lp(noise(r, m, -4), 420) * np.float32(0.25 * heavy)
    return wash * np.float32(0.05 + 0.13 * heavy) + sprinkle(r, m, 500 + 1800 * heavy, drops, 0.8) * 0.4 + sprinkle(r, m, 6 + 16 * (1 - heavy), near, 0.7) * np.float32(0.35 - 0.2 * heavy) + body


@sfx("rain_light", "Light rain", "nature", "Separate drops on leaves and stone", 12.0, "drizzle weather ambience cozy", loop=True)
def _rain_light(c):
    return loopable(c, lambda m: _rain(c, m, 0.2 * (0.5 + c.i)))


@sfx("rain_heavy", "Heavy rain", "nature", "Dense downpour", 12.0, "storm downpour weather ambience", loop=True)
def _rain_heavy(c):
    return loopable(c, lambda m: _rain(c, m, 0.7 + 0.5 * c.i))


@sfx("rain_window", "Rain on a window", "nature", "Heard from inside, soft and close", 12.0, "indoor cozy sleep weather", loop=True)
def _rain_window(c):
    def make(m: int) -> np.ndarray:
        taps = [modal([f * c.k, f * 2.6 * c.k], (0.025, 0.012), (1, 0.4), 0.035, c.rng) for f in (480, 640, 900, 1300)]
        return lp(_rain(c, m, 0.8), 1500, 24) * 0.8 + sprinkle(c.rng, m, 28 + 40 * c.i, taps, 0.8) * 0.4

    return loopable(c, make)


def _wind(c: C, m: int, howl: float) -> np.ndarray:
    r = c.rng
    g = np.clip(wander(r, m, 0.45, 0.1, 1.1), 0.08, 1.2)
    x = noise(r, m, -3)
    y = tvf(x, SR, (180 + 620 * g**1.4) * c.k, 0.8, "lowpass") * (g[:, None] ** 1.3).astype(np.float32)
    y += hp(noise(r, m, -2), 2500) * (0.10 * g[:, None] ** 2).astype(np.float32)
    for j, f in enumerate((410, 655, 980)):
        gl = np.clip(wander(r, m, 0.6, -0.4, 1.0), 0, 1) * g
        y += reso(x, f * c.k * (0.8 + 0.45 * g + 0.06 * wander(r, m, 3, -1, 1)), 14) * (gl[:, None] * howl * (0.5 - 0.12 * j)).astype(np.float32)
    return y


@sfx("wind", "Wind", "nature", "Open-air wind with slow gusts", 14.0, "weather breeze outdoor ambience", loop=True)
def _wind_sfx(c):
    return loopable(c, lambda m: _wind(c, m, 0.15 + 0.2 * c.i), 1.5)


@sfx("wind_howling", "Howling wind", "nature", "Storm whistling through gaps", 14.0, "storm blizzard cold haunted ambience", loop=True)
def _wind_howl(c):
    return loopable(c, lambda m: _wind(c, m, 1.3 + c.i), 1.5)


@sfx("ocean_waves", "Ocean waves", "nature", "Slow surf rolling up the beach", 18.0, "sea beach surf relax ambience", loop=True)
def _ocean(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        out = lp(noise(r, m, -5), 220) * 0.35
        t = np.arange(m) / SR
        pos = -2.0
        while pos < m / SR:
            d = r.uniform(6.5, 9.5)
            u = np.clip((t - pos) / d, 0, 1)
            swell = np.where(u < 0.38, (u / 0.38) ** 2.2, np.exp(-(u - 0.38) * 5.2)) * (u > 0) * (u < 1) * np.clip((1 - u) * 8, 0, 1)
            fc = 350 + 5200 * np.clip(swell, 0, 1) ** 1.5
            a = r.uniform(0.7, 1)
            w = lp(noise(r, m, -2.4), fc * c.k) * (swell * a)[:, None].astype(np.float32)
            foam = hp(noise(r, m, 0), 3800) * (np.where(u > 0.36, np.exp(-(u - 0.36) * 3.5), 0) * np.clip((u - 0.36) * 14, 0, 1) * np.clip((1 - u) * 5, 0, 1) * a * 0.13)[:, None].astype(np.float32)
            p = r.uniform(-0.4, 0.4)
            out += (w + foam) * np.array([1 - max(p, 0), 1 + min(p, 0)], np.float32)
            pos += d * r.uniform(0.62, 0.8)
        return out

    return loopable(c, make, 2.5)


def _thunder(c: C, d: float, near: float) -> np.ndarray:
    r = c.rng
    n = int(d * SR)
    t = np.arange(n) / SR
    env_ = np.zeros(n)
    for _ in range(int(9 + 6 * near)):
        o = r.exponential(d * 0.17)
        env_ += np.where(t > o, np.minimum(1, (t - o) / r.uniform(0.02, 0.12)) * np.exp(-(t - o) / r.uniform(0.15, 0.9)), 0) * r.uniform(0.3, 1)
    env_ *= np.exp(-t / (d * 0.4))
    fc = 90 + (300 + 2300 * near) * np.exp(-t / (0.25 + 0.4 * near))
    y = lp(noise(r, n, -4), fc * c.k, 24) * env_[:, None].astype(np.float32)
    if near > 0.4:
        k = int(0.5 * SR)
        crack = hp(noise(r, k, 0), 500) * (np.exp(-np.arange(k) / (0.05 * SR)) + 0.5 * np.exp(-np.arange(k) / (0.16 * SR)) * (wander(r, k, 60) > 0.55))[:, None].astype(np.float32)
        y = mix((norm(y), 1.0), (norm(crack), 0.8 * near), n=n)
    return y


@sfx("thunder", "Thunder", "nature", "Close strike with a long roll", 6.0, "storm lightning weather crack")
def _thunder_sfx(c):
    return room(sat(_thunder(c, c.dur, 0.45 + 0.55 * c.i), 1.8), "mountains", 0.5, 2.0, 0.8)


@sfx("thunder_distant", "Distant thunder", "nature", "Low roll over the horizon", 7.0, "storm far weather rumble", builds=True)
def _thunder_far(c):
    return room(_thunder(c, c.dur, 0.05), "mountains", 0.7, 2.0)


@sfx("thunderstorm", "Thunderstorm", "nature", "Heavy rain with rolling thunder", 20.0, "storm rain weather ambience", loop=True)
def _storm(c):
    def make(m: int) -> np.ndarray:
        y = norm(_rain(c, m, 1.0)) * 0.42
        pos = c.u(0.5, 3)
        while pos < m / SR - 1:
            th = norm(room(_thunder(c, c.u(4, 7), c.u(0, 0.45)), "mountains", 0.5, 1.0))
            y = mix((y, 1.0), (th, c.u(0.4, 0.95), pos), n=m)
            pos += c.u(5, 9)
        return y

    return loopable(c, make, 2.0)


@sfx("fire", "Fireplace", "nature", "Crackling logs", 10.0, "campfire burning cozy ambience", loop=True)
def _fire(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        roar = lp(noise(r, m, -4), 260 * c.k) * (0.6 + 0.6 * wander(r, m, 5))[:, None].astype(np.float32)
        hiss = bp(noise(r, m, 0), 2500, 9000) * (0.05 * np.clip(wander(r, m, 1.5, -0.4, 1), 0, 1))[:, None].astype(np.float32)
        act = np.clip(wander(r, m, 1.2, -0.3, 1.2), 0.05, 1.3)
        small = sprinkle(r, m, 26 * act, [_tick(c, f, d) for f, d in ((1500, 0.0016), (2600, 0.0012), (4300, 0.0008), (900, 0.0025))], 0.9)
        big = sprinkle(r, m, 1.3 * act, [mix((_tick(c, 700, 0.006), 1.0), (_tick(c, 2100, 0.002), 0.8))[:, 0], _tick(c, 1100, 0.005)], 0.7)
        return roar * 0.28 + hiss + small * 0.55 + big * 0.9

    return loopable(c, make)


@sfx("night_crickets", "Night crickets", "nature", "Warm summer night", 12.0, "insects evening summer ambience", loop=True)
def _crickets(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        t = np.arange(m) / SR
        out = lp(noise(r, m, -3), 700) * 0.022
        for j in range(8):
            f = r.uniform(3700, 5200) * c.k
            rate, per = r.uniform(26, 38), r.uniform(0.55, 1.4)
            chirps = r.integers(2, 5)
            ph = (t + r.uniform(0, per)) % per
            gate = (ph < chirps / rate) * np.sin(np.pi * ((ph * rate) % 1)) ** 2
            gate *= (wander(r, m, 0.3, -0.2, 1.2) > 0.25) if j > 3 else 1
            a = r.uniform(0.15, 1) ** 1.5
            y = np.sin(2 * np.pi * f * t + 0.4 * np.sin(2 * np.pi * rate * t)) * ndimage.uniform_filter1d(gate.astype(float), 60)
            out += pan(y, r.uniform(-1, 1)) * np.float32(a * 0.5)
        hum = np.sin(2 * np.pi * 6100 * c.k * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 61 * t)) * (0.4 + 0.4 * wander(r, m, 0.4))
        return out + wide(hum) * 0.04

    return loop_room(loopable(c, make), "forest", 0.12)


@sfx("cicadas", "Cicadas", "nature", "Hot midday buzz", 10.0, "summer heat insects ambience", loop=True)
def _cicadas(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        out = np.zeros((m, 2), np.float32)
        for _ in range(5):
            am = np.clip(sine(r.uniform(95, 140), m), 0, 1) * (0.35 + 0.65 * wander(r, m, 0.35))
            out += pan(reso(noise(r, m, 0, 1)[:, 0], r.uniform(4300, 6800) * c.k, 7) * am, r.uniform(-1, 1))
        return out

    return loopable(c, make)


def bird_phrase(c: C, kind: int) -> np.ndarray:
    r = c.rng
    parts, pos = [], 0.0
    base = r.uniform(2300, 4600) * c.k
    for _ in range(int(r.integers(2, 8))):
        d = r.uniform(0.045, 0.16) if kind else r.uniform(0.12, 0.3)
        m = int(d * SR)
        a, b, e = (base * 2 ** r.uniform(-0.45, 0.45) for _ in range(3))
        f = curve([(0, a), (0.4, b), (1, e)], m)
        if kind == 2:
            f = f * (1 + 0.09 * sine(r.uniform(35, 60), m))
        y = (sine(f, m) + 0.08 * sine(2 * f, m)) * np.sin(np.pi * np.linspace(0, 1, m)) ** 0.8
        parts.append((y, r.uniform(0.5, 1), pos))
        pos += d + r.uniform(0.015, 0.09)
    return mix(*parts)[:, 0]


@sfx("birds", "Birdsong", "nature", "Morning in the garden", 12.0, "morning forest spring ambience chirp", loop=True)
def _birds(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        out = np.zeros((m, 2), np.float32)
        homes = [(r.uniform(-1, 1), r.integers(0, 3), r.uniform(0.25, 1)) for _ in range(6)]
        for p, kind, a in homes:
            pos = r.uniform(0, 2.5)
            state = r.bit_generator.state
            while pos < m / SR - 0.3:
                if r.random() < 0.55:
                    r.bit_generator.state = state  # birds repeat themselves
                y = pan(lp(bird_phrase(c, int(kind)), 4500 + 7000 * a), p) * np.float32(a)
                i = int(pos * SR)
                k = min(len(y), m - i)
                out[i : i + k] += y[:k]
                pos += len(y) / SR + r.uniform(0.6, 3.6)
        return out * 0.6 + lp(noise(r, m, -3), 900) * 0.02 + _wind(c, m, 0.0) * 0.02

    return loop_room(loopable(c, make), "forest", 0.3)


@sfx("stream", "Stream", "nature", "Water running over stones", 12.0, "river brook creek water ambience", loop=True)
def _stream(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        out = np.zeros((m, 2), np.float32)
        for f, q, a in ((420, 1.4, 0.5), (760, 2.2, 0.55), (1250, 2.4, 0.5), (2100, 2.0, 0.35), (3800, 1.2, 0.18)):
            fc = f * c.k * 2 ** (wander(r, m, 11, -0.35, 0.35))
            out += reso(noise(r, m, -1), fc, q) * ((0.35 + 0.9 * wander(r, m, 13))[:, None] * a).astype(np.float32)
        return out * 0.5 + bubbles(m, SR, r, 26 + 30 * c.i) * 0.5

    return loopable(c, make)


@sfx("waterfall", "Waterfall", "nature", "Constant white roar", 10.0, "water roar falls ambience", loop=True)
def _waterfall(c):
    return loopable(c, lambda m: bp(noise(c.rng, m, -2.2), 60 * c.k, 9500) * (0.9 + 0.2 * wander(c.rng, m, 3))[:, None].astype(np.float32) + lp(noise(c.rng, m, -5), 160) * 0.5)


@sfx("leaves", "Rustling leaves", "nature", "Trees moving in a breeze", 10.0, "trees forest breeze ambience", loop=True)
def _leaves(c):
    def make(m: int) -> np.ndarray:
        g = np.clip(wander(c.rng, m, 0.7, -0.1, 1.1), 0.05, 1.1)
        ks = [_tick(c, f, 0.0011) for f in (2600, 3900, 5600, 7800)]
        return sprinkle(c.rng, m, 1500 * g**2 + 20, ks, 0.7) * 0.35 + bp(noise(c.rng, m, -1), 1500, 9000) * (0.14 * g[:, None] ** 2).astype(np.float32) + _wind(c, m, 0) * 0.12

    return loopable(c, make)


@sfx("room_tone", "Room tone", "nature", "Quiet indoor air to fill gaps", 10.0, "silence background fill office air", loop=True)
def _room_tone(c):
    def make(m: int) -> np.ndarray:
        t = np.arange(m) / SR
        hum = np.sin(2 * np.pi * 100 * t) * 0.05 + np.sin(2 * np.pi * 50 * t) * 0.04
        return lp(noise(c.rng, m, -4.5), 1400 * c.k) + bp(noise(c.rng, m, -1), 300, 6000) * 0.12 + st(hum)

    return loopable(c, make)


@sfx("city_rumble", "City", "nature", "Traffic wash with passing cars and a far horn", 16.0, "traffic street urban ambience cars", loop=True)
def _city(c):
    def make(m: int) -> np.ndarray:
        r = c.rng
        bed = lp(noise(r, m, -4), 700 * c.k) * (0.8 + 0.4 * wander(r, m, 0.4))[:, None].astype(np.float32)
        out = norm(bed) * 0.4
        pos = 0.5
        while pos < m / SR - 1:
            car = _whoosh_by(C(r, r.uniform(2.6, 4.5), {**c.p, "pitch": r.uniform(-7, 2), "intensity": 0.4}))
            car = lp(car, 2200) if r.random() < 0.6 else car
            out = mix((out, 1.0), (norm(car[:, :: int(r.choice([1, -1]))]), r.uniform(0.12, 0.42), pos), n=m)
            pos += r.uniform(1.8, 4.5)
        for _ in range(2):
            h = lp(saw(392 * c.k, int(0.35 * SR)) + saw(494 * c.k, int(0.35 * SR)), 1200) * np.hanning(int(0.35 * SR)) ** 0.3
            out = mix((out, 1.0), (room(pan(h, r.uniform(-0.8, 0.8)), "street", 0.8, 0.6), 0.03, r.uniform(1, max(1.5, m / SR - 2))), n=m)
        return out

    return loop_room(loopable(c, make, 1.5), "street", 0.25)


VOWELS = {"a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (290, 2250, 3000), "o": (570, 840, 2410), "u": (320, 870, 2240), "uh": (640, 1190, 2390)}


def voices(c: C, m: int, count: int, f_lo: float, f_hi: float, vowels: Sequence[str], syl: float, level: Callable[[np.random.Generator], np.ndarray] | None = None, breath: float = 0.15) -> np.ndarray:
    """A group of people: glottal buzz with moving pitch, chopped into syllables and shaped by vowel resonances."""
    r = c.rng
    out = np.zeros((m, 2), np.float32)
    for v in vowels:
        buzz = np.zeros((m, 2))
        for _ in range(max(1, count // len(vowels))):
            f = np.exp(r.uniform(np.log(f_lo), np.log(f_hi))) * c.k * 2 ** (wander(r, m, 2.5, -0.35, 0.35))
            src = saw(f, m, r.uniform(0, 1)) + noise(r, m, 0, 1)[:, 0] * breath
            am = np.clip(wander(r, m, syl, -0.5, 1.1), 0, 1) if syl else np.ones(m)
            if level is not None:
                am = am * level(r)
            buzz += pan(src * am, r.uniform(-1, 1)) * r.uniform(0.4, 1)
        buzz = lp(buzz, 1200)
        for f, g, q in zip(VOWELS[v], (1.0, 0.55, 0.28), (6, 8, 9)):
            out += reso(buzz, f * r.uniform(0.95, 1.08), q) * np.float32(g)
        out += buzz * 0.05
    return out


@sfx("crowd_murmur", "Crowd murmur", "nature", "Busy café or lobby, no words", 14.0, "people restaurant cafe talking walla ambience", loop=True)
def _murmur(c):
    def make(m: int) -> np.ndarray:
        y = voices(c, m, 30, 95, 240, ("a", "e", "i", "o", "u", "uh"), 5.5)
        clink = sprinkle(c.rng, m, 0.5, [modal([f, f * 2.3], (0.2, 0.1), (1, 0.4), 0.22, c.rng) for f in (2900, 3700)], 0.6)
        return norm(y) + clink * 0.03 + lp(noise(c.rng, m, -4), 500) * 0.05

    return loop_room(loopable(c, make, 1.0), "small_hall", 0.55)


@sfx("airplane_cabin", "Airplane cabin", "nature", "Steady jet interior", 10.0, "plane flight travel hum ambience", loop=True)
def _cabin(c):
    def make(m: int) -> np.ndarray:
        t = np.arange(m) / SR
        tone = total(np.sin(2 * np.pi * f * c.k * t) * a for f, a in ((86, 0.12), (172, 0.06), (243, 0.03)))
        return lp(noise(c.rng, m, -3.5), 2600 * c.k) + bp(noise(c.rng, m, 0), 2500, 7000) * 0.05 + st(tone)

    return loopable(c, make)


@sfx("train_ride", "Train ride", "nature", "Inside a carriage: rumble and rail joints", 12.0, "railway wagon travel clack ambience", loop=True)
def _train(c):
    step = c.dur / max(1, round(c.dur / 1.35))
    rum = loopable(c, lambda m: lp(noise(c.rng, m, -4.5), 480 * c.k) * (0.85 + 0.3 * wander(c.rng, m, 2))[:, None].astype(np.float32) + bp(noise(c.rng, m, -1), 900, 4500) * 0.05)
    clack = mix((norm(_thud(c, 105, 0.09, 0.9)), 1.0), (norm(_thud(c, 118, 0.09, 0.9)), 0.8, 0.13), (norm(_thud(c, 98, 0.09, 0.9)), 0.7, 0.42), (norm(_thud(c, 112, 0.09, 0.9)), 0.55, 0.55))
    out = norm(rum) * 0.55
    for j in range(round(c.dur / step)):
        out = mix((out, 1.0), (clack, c.u(0.3, 0.45), j * step + 0.05), n=c.n)
    return out


@sfx("underwater_ambience", "Underwater", "nature", "Submerged murk with rising bubbles", 12.0, "sea dive ocean bubbles ambience", loop=True)
def _uw(c):
    def make(m: int) -> np.ndarray:
        return lp(noise(c.rng, m, -4), (260 + 180 * wander(c.rng, m, 0.5)) * c.k, 24) + lp(bubbles(m, SR, c.rng, 1.6 + 3 * c.i), 1800) * 1.3

    return loopable(c, make, 1.0)


@sfx("space_ambience", "Deep space", "nature", "Vast, slowly breathing emptiness", 16.0, "scifi drone cosmos ambience void", loop=True)
def _space_amb(c):
    def make(m: int) -> np.ndarray:
        y = lp(noise(c.rng, m, -5), 160 * c.k) * 0.8
        for f in (55, 82.6, 110.3, 164.9):
            y += pan(sine(f * c.k * (1 + 0.002 * wander(c.rng, m, 0.3, -1, 1)), m) * wander(c.rng, m, 0.25), c.u(-0.8, 0.8)) * 0.5
        for f in (1240, 1860, 2480):
            y += reso(noise(c.rng, m, -1), f * c.k, 60) * (0.25 * np.clip(wander(c.rng, m, 0.35, -0.6, 1), 0, 1))[:, None].astype(np.float32)
        return y

    x = loopable(c, make, 3.0)
    return x + circular(x, "cathedral") * 0.6


def ring_filter(x: np.ndarray, lo: float, hi: float = 20000) -> np.ndarray:
    """Band-limit a loop in the frequency domain, which treats it as endless: the seam stays closed."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = 1 / np.sqrt(1 + (lo / np.maximum(f, 0.01)) ** 6) / np.sqrt(1 + (f / hi) ** 6)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * g[:, None], len(x), axis=0).astype(np.float32)


def loop_room(x: np.ndarray, space: str, wet: float) -> np.ndarray:
    return x + circular(x, space) * np.float32(wet)


def circular(x: np.ndarray, space: str) -> np.ndarray:
    """Reverb of a loop, wrapped so its tail comes round to the start."""
    ir = make_ir(space)
    n = len(x)
    reps = len(ir) // n + 1
    w = convolve(np.tile(x, (reps + 1, 1)), ir)
    return w[-n:]


@sfx("cave_drips", "Cave drips", "nature", "Water drops in a deep cave", 12.0, "water drop dungeon echo ambience", loop=True)
def _cave_drips(c):
    n = c.n
    y = np.zeros((n, 2), np.float32)
    for _ in range(max(3, int(c.dur * 1.1))):
        v = pan(_drip(c, c.u(700, 2100)), c.u(-1, 1)) * np.float32(c.u(0.2, 1))
        i = int(c.u(0, n))
        y[(np.arange(len(v)) + i) % n] += v
    bed = loopable(c, lambda m: lp(noise(c.rng, m, -5), 200)) * 0.03
    return y * 0.6 + circular(y, "cave") * 0.8 + bed


# --------------------------------------------------------------------------- musical


def piano(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    """Struck string with stiff partials, two slightly detuned strings and a felt knock."""
    t = tt(d)
    y = np.zeros(len(t))
    b = 0.00031 * (f / 261.6) ** 1.1
    t60 = np.clip(9.0 * (261.6 / f) ** 0.75, 0.8, 16)
    for k in range(1, max(3, min(26, int(9500 / f)))):
        fk = f * k * np.sqrt(1 + b * k * k)
        if fk > SR * 0.42:
            break
        a = np.abs(np.sin(np.pi * k * 0.122)) / k ** (1.55 - 0.7 * vel) + 0.0004
        dec = t60 / (1 + 0.21 * (k - 1) ** 1.1)
        e = 0.72 * np.exp(-6.9 * t / (dec * 0.45)) + 0.28 * np.exp(-6.9 * t / (dec * 1.6))
        y += a * e * (np.sin(2 * np.pi * fk * t + 0.3 * k) + 0.7 * np.sin(2 * np.pi * fk * 1.00055 * t + 1.1 * k))
    knock = lp(noise(rng, len(t), -2, 1)[:, 0], 900) * np.exp(-t / 0.012) * 0.035 * (0.5 + vel)
    return (y * np.minimum(1, t / 0.0018) + knock) * np.clip((d - t) / 0.06, 0, 1)


def _ring(c: C, f: float, ratios: Sequence[float], d: float, bright: float = 1.0, wet: float = 0.2, detune: float = 0.0009, space: str = "chamber") -> np.ndarray:
    a = [1 / (1 + j * 0.75) ** (1.4 - 0.7 * bright * c.i) for j in range(len(ratios))]
    dec = [d / (1 + 0.42 * j) for j in range(len(ratios))]
    y = np.stack([modal([f * c.k * r * (1 + s * detune * (1 + 0.3 * j)) for j, r in enumerate(ratios)], dec, a, d * 1.05, c.rng, 0.0006) for s in (-1, 1)], 1)
    t = tt(0.03)
    return room(mix((norm(y), 1.0), (hp(noise(c.rng, len(t), 0), 3000) * np.exp(-t / 0.003)[:, None], 0.08)), space, wet, 0.5)


@sfx("ding", "Ding", "musical", "Small clear bell", 1.6, "bell idea correct service")
def _ding(c):
    return _ring(c, 2093, (1, 2.0, 2.98, 4.2, 5.4), c.dur)


@sfx("chime", "Chimes", "musical", "Wind-chime sweep", 3.0, "wind chimes dreamy transition")
def _chime(c):
    parts = [(pan(modal([f * c.k, f * 2.756 * c.k], (1.6, 0.5), (1, 0.25), 1.8, c.rng), 2 * j / 22 - 1), c.u(0.4, 1), j * c.dur * 0.021 + c.u(0, 0.02)) for j, f in enumerate(np.geomspace(1500, 6200, 22))]
    return room(mix(*parts), "plate", 0.35, 0.8)


@sfx("bell", "Bell", "musical", "Hand bell", 2.6, "ring handbell school")
def _bell(c):
    return _ring(c, 1046.5, (1, 1.19, 2.0, 2.52, 3.01, 4.1, 5.43), c.dur, 1.2)


@sfx("church_bell", "Church bell", "musical", "Large bronze bell, one strike", 5.5, "tower toll cathedral big ben")
def _church_bell(c):
    return _ring(c, 294, BELL, c.dur, 0.8, 0.22, 0.0013, "church")


@sfx("gong", "Gong", "musical", "Tam-tam that blooms after the strike", 6.0, "asian tam tam zen")
def _gong(c):
    r = c.rng
    fr = np.sort(np.concatenate([[62, 93, 121], np.geomspace(140, 5200, 60) * r.uniform(0.95, 1.05, 60)])) * c.k
    t = tt(c.dur)
    y = np.zeros((len(t), 2))
    for f in fr:
        bloom = np.clip(f / 2500, 0, 1) * 0.55
        e = (1 - np.exp(-t / (0.004 + bloom))) * np.exp(-6.9 * t / (c.dur * 1.25 / (1 + f / 2400)))
        y += pan(np.sin(2 * np.pi * f * t + r.uniform(0, 6)) * e / (1 + (f / 700) ** 0.9), r.uniform(-0.8, 0.8))
    return room(mix((norm(y), 1.0), (norm(_thud(c, 70, 0.25)), 0.3)), "concert_hall", 0.25, 0.8)


@sfx("triangle_ping", "Triangle", "musical", "Orchestral triangle", 2.0, "metal ting orchestra")
def _triangle(c):
    return _ring(c, 2640, (1, 1.62, 2.38, 3.17, 4.4), c.dur, 1.4, 0.15)


def strings(c: C, freqs: Sequence[float], d: float, attack: float = 0.05, bright: float = 1.0) -> np.ndarray:
    n = int(d * SR)
    t = np.arange(n) / SR
    y = np.zeros((n, 2), np.float32)
    for f in freqs:
        for j in range(5):
            v = 0.0045 * np.sin(2 * np.pi * c.u(4.8, 6.2) * t + c.u(0, 6)) * np.minimum(1, t * 3)
            y += pan(saw(f * c.k * (1 + v) * 2 ** (c.u(-9, 9) / 1200), n, c.u(0, 1)), c.u(-0.9, 0.9))
    y = lp(y, 1300 + 3400 * bright) + reso(y, 2600.0, 1.2) * 0.2
    return y * (np.minimum(1, t / attack) * np.clip((d - t) / 0.12, 0, 1))[:, None].astype(np.float32)


def orchestra(c: C, notes: Sequence[float], d: float, hit: float = 1.0) -> np.ndarray:
    """Tutti chord: strings, brass, timpani and cymbal."""
    n = int(d * SR)
    t = np.arange(n) / SR
    s = strings(c, notes, d, 0.02, 0.7 + 0.4 * c.i) * np.exp(-t * 1.1)[:, None].astype(np.float32)
    e = np.minimum(1, t / 0.03) * np.exp(-t * 1.6)
    b = total(pan(brass(c, np.full(n, f * c.k / (2 if f > 350 else 1)), n, e), p) for f, p in zip(notes, np.linspace(-0.5, 0.5, len(notes))))
    f0 = min(notes) * c.k
    while f0 > 98:
        f0 /= 2
    tm = modal([f0, f0 * 1.5, f0 * 1.99, f0 * 2.44], (1.8, 1.2, 0.9, 0.6), (1, 0.6, 0.4, 0.3), d, c.rng, 0.002)
    return mix((norm(s), 0.75), (norm(b), 0.6), (norm(tm), 0.75 * hit), (norm(_cymbal(c, min(d, 2.0))), 0.16 * hit))


@sfx("sting_major", "Major sting", "musical", "Triumphant orchestral hit", 2.6, "win victory fanfare happy")
def _sting_major(c):
    return room(orchestra(c, (130.8, 196, 261.6, 329.6, 392, 523.3), c.dur), "concert_hall", 0.35, 1.2)


@sfx("sting_minor", "Minor sting", "musical", "Dark orchestral hit", 2.8, "dark drama villain sad")
def _sting_minor(c):
    return room(orchestra(c, (110, 164.8, 220, 261.6, 329.6, 440), c.dur), "concert_hall", 0.38, 1.3)


@sfx("orchestral_hit", "Orchestra hit", "musical", "The short eighties stab", 1.0, "stab 80s hip hop sample")
def _orch_hit(c):
    y = orchestra(c, (146.8, 220, 293.7, 349.2, 440, 587.3), 0.8)
    y = y * np.exp(-np.arange(len(y)) / (0.2 * SR))[:, None].astype(np.float32)
    return room(sat(y, 2), "small_hall", 0.25, 0.5)


@sfx("sting_suspense", "Suspense sting", "musical", "Dun dun dunnn", 3.4, "dramatic reveal soap dun")
def _sting_suspense(c):
    a = orchestra(c, (123.5, 185, 246.9), 0.5)
    b = orchestra(c, (103.8, 155.6, 207.7, 293.7), max(1.0, c.dur - 1.1), 1.3)
    return room(mix((norm(a), 0.75), (norm(a), 0.8, 0.42), (norm(b), 1.0, 0.92)), "concert_hall", 0.35, 1.2)


@sfx("sting_news", "News sting", "musical", "Urgent bulletin opener", 2.6, "breaking news broadcast intro tv")
def _sting_news(c):
    y = [(orchestra(c, ch, d, 0.7), a, o) for ch, d, a, o in (((146.8, 220, 293.7, 440), 0.35, 0.8, 0), ((146.8, 220, 293.7, 440), 0.25, 0.7, 0.25), ((164.8, 247, 329.6, 493.9), 0.35, 0.85, 0.42), ((196, 293.7, 392, 587.3), max(0.8, c.dur - 0.85), 1.0, 0.72))]
    tick = tones(c, [(j * 0.105, 1760 if j % 4 == 0 else 1318.5, 0.05, 0.5) for j in range(int(c.dur / 0.105))], "marimba", 0.1)
    return room(mix(*[(norm(x), a, o) for x, a, o in y], (norm(tick), 0.22)), "concert_hall", 0.22, 0.9)


def _drum(c: C, kind: str, vel: float = 1.0) -> np.ndarray:
    r = c.rng
    if kind == "kick":
        t = tt(0.42)
        y = sine(c.k * (47 + 120 * np.exp(-t / 0.018) + 260 * np.exp(-t / 0.0035)), len(t)) * perc(t, 0.0008, 0.36)
        return sat(mix((y, 1.0), (bp(noise(r, 500, 0, 1)[:, 0], 1800, 7000) * np.exp(-np.arange(500) / 60), 0.18)), 1.6) * np.float32(vel)
    if kind == "snare":
        t = tt(0.32)
        tone = sine(c.k * (182 + 60 * np.exp(-t / 0.008)), len(t)) * perc(t, 0.0006, 0.13) + 0.6 * sine(331 * c.k, len(t)) * perc(t, 0.0006, 0.09)
        wires = bp(noise(r, len(t), 0.5), 1400, 11000) * (perc(t, 0.0008, 0.22) + 0.35 * perc(t, 0.0004, 0.04))[:, None].astype(np.float32)
        return sat(mix((tone, 0.75), (norm(wires), 0.6 + 0.2 * vel)), 1.8) * np.float32(vel)
    if kind == "clap":
        t = tt(0.3)
        e = total(np.where(t >= o, np.exp(-(t - o) / 0.0055), 0) for o in (0, 0.0105, 0.0205)) + np.where(t >= 0.029, np.exp(-(t - 0.029) / 0.05), 0)
        return (reso(noise(r, len(t), 0), 1150 * c.k, 1.2) + bp(noise(r, len(t), 0), 1000, 8000) * 0.4) * (e * vel)[:, None].astype(np.float32)
    if kind == "rim":
        return st(modal([f * c.k for f in (1720, 2510, 480)], (0.03, 0.022, 0.04), (1, 0.7, 0.6), 0.06, r)) * np.float32(vel)
    if kind in ("hat", "hat_open"):
        d = 0.06 if kind == "hat" else 0.38
        t = tt(d * 1.4)
        m = total(np.sign(np.sin(2 * np.pi * f * 1.34 * c.k * t + j)) for j, f in enumerate((205.3, 304.4, 369.6, 522.7, 540, 800)))
        y = hp(m * 0.2 + noise(r, len(t), -1, 1)[:, 0] * 0.55, 5600, 24) * perc(t, 0.0004, d)
        return wide(y, 3, 0.35) * np.float32(vel)
    if kind == "tom":
        t = tt(0.55)
        y = sine(c.k * (98 + 55 * np.exp(-t / 0.03)), len(t)) * perc(t, 0.001, 0.45) + lp(noise(r, len(t), 0, 1)[:, 0], 3000) * perc(t, 0.0005, 0.03) * 0.3
        return sat(st(y), 1.4) * np.float32(vel)
    raise KeyError(kind)


def _cymbal(c: C, d: float) -> np.ndarray:
    n = int(d * SR)
    t = np.arange(n) / SR
    r = c.rng
    y = np.zeros((n, 2))
    fr = np.sort(np.exp(r.uniform(np.log(380), np.log(12500), 90))) * c.k
    for f in fr:
        if f < SR * 0.44:
            y += pan(np.sin(2 * np.pi * f * t + r.uniform(0, 6)) * np.exp(-6.9 * t / (d * (0.45 + 0.75 / (1 + f / 4000)))), r.uniform(-0.9, 0.9)) * r.uniform(0.3, 1)
    wash = hp(noise(r, n, 0.5), 3200) * perc(t, 0.0008, d * 0.75)[:, None].astype(np.float32)
    return (hp(y, 350) * np.float32(0.09) + wash * 0.55 + hp(noise(r, n, 0), 5000) * perc(t, 0.0004, 0.07)[:, None].astype(np.float32) * 0.6).astype(np.float32)


for _k, _nm, _ds, _d in (("kick", "Kick", "Punchy electronic kick", 0.4), ("snare", "Snare", "Crisp snare", 0.35), ("clap", "Clap", "Layered hand clap", 0.35), ("hat", "Closed hat", "Tight hi-hat", 0.1), ("hat_open", "Open hat", "Sizzling hi-hat", 0.5), ("rim", "Rimshot", "Dry stick on rim", 0.08), ("tom", "Tom", "Round floor tom", 0.6)):  # fmt: skip
    SFX[_k] = Sound(_k, _nm, "musical", _ds, "drum beat percussion one shot", _d, lambda c, k=_k: room(_drum(c, k), "drum_room", 0.1, 0.15))


@sfx("crash_cymbal", "Crash cymbal", "musical", "Full crash with a long tail", 2.8, "drum cymbal accent")
def _crash_cym(c):
    return room(_cymbal(c, c.dur), "drum_room", 0.15, 0.3)


@sfx("cymbal_swell", "Cymbal swell", "musical", "Soft mallets rolling up", 3.0, "roll build orchestra swell", builds=True)
def _cym_swell(c):
    n = c.n
    y = _cymbal(c, c.dur * 3)[:n]
    flat = noise(c.rng, n, 0)
    u = np.linspace(0, 1, n)
    y = hp(flat, 2600) * 0.35 + y / np.maximum(np.exp(-6.9 * u / 3 / 0.8), 0.05)[:, None].astype(np.float32)
    y = lp(y, 1800 + 13000 * u**1.6) * (np.interp(u, [0, 0.82, 0.86, 1], [0, 1, 0.9, 0]) ** 1.9 * (0.85 + 0.15 * wander(c.rng, n, 24)))[:, None].astype(np.float32)
    return room(y, "concert_hall", 0.25, 0.6)


@sfx("drum_roll", "Drum roll", "musical", "Snare roll that ends on a crash", 2.6, "suspense winner announcement circus")
def _drum_roll(c):
    parts, pos, end = [], 0.0, max(0.5, c.dur - 0.7)
    s = [_drum(c, "snare", 1.0) for _ in range(4)]
    while pos < end:
        parts.append((s[len(parts) % 4], (0.22 + 0.5 * (pos / end) ** 1.5) * c.u(0.8, 1.05), pos))
        pos += c.u(0.036, 0.043)
    parts += [(_drum(c, "kick"), 1.0, end), (s[0], 0.9, end), (_cymbal(c, 1.6), 0.5, end)]
    return room(mix(*parts), "concert_hall", 0.18, 0.4)


@sfx("rimshot_joke", "Ba dum tss", "musical", "The comedy drum fill", 1.8, "joke comedy badum tss punchline")
def _badum(c):
    return room(mix((_drum(c, "snare"), 0.75), (_drum(c, "tom"), 0.95, 0.17), (_cymbal(c, 1.4), 0.55, 0.46), (_drum(c, "kick"), 0.75, 0.46)), "drum_room", 0.25, 0.3)


@sfx("vinyl_scratch", "Record scratch", "musical", "Needle dragged: everything stops", 0.9, "stop dj freeze wait needle")
def _scratch(c):
    n = c.n
    sp = curve([(0, 1), (0.1, 3.6), (0.3, -4.2), (0.42, 0.2), (0.55, 4.6), (0.78, -2.2), (1, 0)], n)
    m = 4 * SR
    src = sat(total(saw(f * c.k, m) for f in (110, 220.7, 331, 442)) + noise(c.rng, m, -1, 1)[:, 0] * 1.6, 2)
    y = read_at(src, 2 * SR + np.cumsum(sp))
    y = reso(y, np.clip(700 + 900 * np.abs(sp), 300, 6000), 1.1) + bp(noise(c.rng, n, 0, 1)[:, 0], 1500, 7000) * np.abs(sp) * 0.14
    y = y * np.clip(np.abs(sp) * 1.3, 0, 1) * np.interp(np.arange(n), [0, 60, n - 500, n], [0, 1, 1, 0])
    return room(wide(sat(y, 1.8), 6, 0.25), "living_room", 0.08, 0.1)


@sfx("bass_drop", "Bass drop", "musical", "Riser cut, silence, then the floor falls in", 3.0, "dubstep edm drop wobble", builds=True)
def _bass_drop(c):
    pre = _riser_short(C(c.rng, 0.9, c.p))[: int(0.9 * SR)]
    d = max(0.8, c.dur - 1.0)
    n = int(d * SR)
    t = np.arange(n) / SR
    lfo_ = 0.5 + 0.5 * np.cos(2 * np.pi * np.where(t < d * 0.5, 4.3, 8.6) * t)
    b = saw(43.65 * c.k, n) + saw(43.9 * c.k, n) + pulse(87.3 * c.k, n, 0.35) * 0.7
    b = tvf(sat(b, 3), SR, 90 + 2600 * lfo_**2, 2.6) * np.exp(-t * 0.9)
    y = mix((norm(b), 0.8), (sine(43.65 * c.k, n) * np.exp(-t * 0.8), 0.6), (_drum(c, "kick"), 1.0), (norm(burst(c, 0.5, 120, 9000)), 0.3))
    return room(mix((norm(pre), 0.45), (y, 1.0, 1.0)), "arena", 0.12, 0.5)


@sfx("tada", "Ta-da", "musical", "Little fanfare for a reveal", 1.8, "fanfare reveal magic trumpet present")
def _tada(c):
    def chord(d: float, fs: Sequence[float]) -> np.ndarray:
        n = int(d * SR)
        t = np.arange(n) / SR
        e = np.minimum(1, t / 0.018) * np.interp(t / d, [0, 0.15, 0.7, 1], [1, 0.75, 0.6, 0])
        return total(pan(brass(c, f * c.k * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t)), n, e), p) for f, p in zip(fs, np.linspace(-0.6, 0.6, len(fs))))

    a, b = chord(0.17, (293.7, 370, 440, 587.3)), chord(max(0.6, c.dur - 0.45), (293.7, 440, 587.3, 740, 880))
    return room(mix((norm(a), 0.8), (norm(b), 1.0, 0.2), (_cymbal(c, 1.3), 0.25, 0.2), (norm(_thud(c, 73, 0.4)), 0.5, 0.2)), "concert_hall", 0.28, 0.6)


@sfx("harp_gliss", "Harp glissando", "musical", "Dreamy harp sweep upwards", 2.2, "dream flashback heaven angel")
def _harp(c):
    from .music import pluck

    scale = [s + 12 * o for o in range(4) for s in (0, 2, 4, 6, 7, 9, 11)]
    k = len(scale)
    parts = [(pan(pluck(130.8 * c.k * 2 ** (s / 12), 1.4, 0.55, c.rng, 0.42), j / k * 1.4 - 0.7), 0.5 + 0.5 * j / k, j * c.dur * 0.62 / k) for j, s in enumerate(scale)]
    return room(mix(*parts), "concert_hall", 0.45, 0.8)


@sfx("piano_note", "Piano note", "musical", "Single soft piano note", 3.0, "key note soft emotional")
def _piano_note(c):
    return room(wide(piano(261.6 * c.k, c.dur, 0.35 + 0.6 * c.i, c.rng), 9, 0.5), "small_hall", 0.22, 0.5)


@sfx("piano_chord", "Piano chord", "musical", "Warm open chord", 3.5, "emotional logo chord soft")
def _piano_chord(c):
    y = [(pan(piano(f * c.k, c.dur, 0.35 + 0.5 * c.i, c.rng), p), 0.8, 0.012 * j) for j, (f, p) in enumerate(((130.8, -0.5), (196, -0.2), (329.6, 0.1), (493.9, 0.35), (587.3, 0.5)))]
    return room(mix(*y), "concert_hall", 0.3, 0.8)


@sfx("guitar_strum", "Guitar strum", "musical", "Acoustic open chord", 2.6, "acoustic folk chord ukulele")
def _strum(c):
    from .music import pluck

    parts = [(pan(pluck(f * c.k, c.dur, 0.75, c.rng, 0.35), p), 0.9, 0.017 * j) for j, (f, p) in enumerate(((98, -0.5), (123.5, -0.3), (146.8, -0.1), (196, 0.1), (246.9, 0.3), (392, 0.5)))]
    return room(mix(*parts), "living_room", 0.2, 0.4)


@sfx("bass_808", "808", "musical", "Long tuned trap bass hit", 1.8, "trap sub kick bass")
def _808(c):
    n = c.n
    t = np.arange(n) / SR
    y = sat(sine(43.65 * c.k * (1 + 1.6 * np.exp(-t / 0.012)), n) * perc(t, 0.001, c.dur * 1.3), 1.5 + 2.5 * c.i)
    return mix((y, 1.0), (bp(noise(c.rng, 400, 0, 1)[:, 0], 1500, 6000) * np.exp(-np.arange(400) / 50), 0.12))


# --------------------------------------------------------------------------- foley


@sfx("paper", "Paper", "foley", "Sheet picked up and moved", 0.8, "sheet document rustle")
def _paper(c):
    n = c.n
    g = np.clip(wander(c.rng, n, 7, -0.2, 1.1), 0.03, 1) * curve([(0, 0.6), (0.2, 1), (1, 0)], n)
    return room(norm(sprinkle(c.rng, n, 420 * g, [_tick(c, f, d) for f, d in ((1800, 0.0018), (3000, 0.0012), (4800, 0.0009))], 1.0)) * 0.8 + norm(bp(noise(c.rng, n, 0), 1800 * c.k, 9000) * (g**1.5)[:, None].astype(np.float32)) * 0.45, "office", 0.12, 0.1)


@sfx("paper_crumple", "Crumpled paper", "foley", "Page crushed into a ball", 1.2, "crumple trash ball wrap")
def _crumple(c):
    n = c.n
    g = np.clip(wander(c.rng, n, 11, -0.1, 1.2), 0.05, 1.2) * curve([(0, 0.7), (0.3, 1), (1, 0.05)], n)
    y = sprinkle(c.rng, n, 2600 * g**1.5, [_tick(c, f, d) for f, d in ((900, 0.003), (1600, 0.002), (2700, 0.0016), (4200, 0.001), (6100, 0.0008))], 1.3)
    return room(sat(y, 1.5), "office", 0.12, 0.1)


@sfx("cloth", "Cloth", "foley", "Jacket or shirt movement", 0.7, "fabric jacket clothes rustle")
def _cloth(c):
    n = c.n
    g = np.clip(wander(c.rng, n, 9, -0.2, 1), 0.02, 1) * curve([(0, 0.4), (0.3, 1), (1, 0)], n)
    return room(bp(noise(c.rng, n, -2.5), 250 * c.k, 3800) * (g**1.3)[:, None].astype(np.float32) + bp(noise(c.rng, n, 0), 3000, 8000) * (0.05 * g[:, None]).astype(np.float32), "living_room", 0.08, 0.08)


def step(c: C, ground: str) -> np.ndarray:
    v = c.u(0.9, 1.12)
    if ground == "gravel":
        n = int(0.24 * SR)
        g = np.interp(np.linspace(0, 1, n), [0, 0.08, 0.35, 0.5, 1], [0, 1, 0.35, 0.6, 0])
        return mix((norm(sprinkle(c.rng, n, 2600 * g, [_tick(c, f * v, d) for f, d in ((1300, 0.0022), (2300, 0.0015), (3900, 0.001))], 0.9)), 0.9), (norm(_thud(c, 90 * v, 0.07, 0.2)), 0.35))
    if ground == "snow":
        n = int(0.32 * SR)
        g = np.interp(np.linspace(0, 1, n), [0, 0.1, 0.5, 1], [0, 0.7, 1, 0])
        return mix((norm(sprinkle(c.rng, n, 3400 * g, [_tick(c, f * v, 0.0016) for f in (700, 1100, 1900)], 0.6) + bp(noise(c.rng, n, -1), 500, 3200) * (0.12 * g[:, None]).astype(np.float32)), 1.0), (norm(_thud(c, 75, 0.08, 0.0)), 0.3))
    if ground == "heels":
        a = mix((modal([f * c.k * v for f in (1250, 2300, 3600, 5200)], (0.035, 0.03, 0.02, 0.012), (1, 0.8, 0.5, 0.3), 0.06, c.rng), 1.0), (norm(_thud(c, 210, 0.05, 0.4)), 0.6))
        return mix((norm(a), 1.0), (norm(_thud(c, 170 * v, 0.03, 0.9)), 0.25, 0.075))
    a = mix((norm(_thud(c, 105 * v, 0.09, 0.5)), 1.0), (norm(bp(noise(c.rng, 2400, -1), 500, 4200) * np.exp(-np.arange(2400) / 380)[:, None].astype(np.float32)), 0.32))
    return mix((a, 1.0), (norm(bp(noise(c.rng, 3000, -1), 700, 5000) * np.hanning(3000)[:, None].astype(np.float32)), 0.12, 0.07), (norm(_thud(c, 130 * v, 0.05, 0.6)), 0.4, 0.095))


def walk(c: C, ground: str, pace: float, space: str, wet: float) -> np.ndarray:
    k = max(1, round(c.dur * pace))
    parts = [(pan(step(c, ground).mean(1), 0.18 * (-1) ** j), c.u(0.8, 1), j / pace + c.u(0, 0.015)) for j in range(k)]
    return room(mix(*parts), space, wet, 0.25)


variants("foley", walk, [
    ("footsteps", "Footsteps", "Shoes on a hard floor", 2.4, "walk shoes floor person", {"ground": "hard", "pace": 1.9, "space": "corridor", "wet": 0.18}),
    ("footsteps_heels", "High heels", "Heels clicking through a hallway", 2.4, "walk woman stiletto floor", {"ground": "heels", "pace": 2.0, "space": "corridor", "wet": 0.3}),
    ("footsteps_gravel", "Footsteps on gravel", "Crunchy outdoor steps", 2.4, "walk stones path outside", {"ground": "gravel", "pace": 1.8, "space": "field", "wet": 0.15}),
    ("footsteps_snow", "Footsteps in snow", "Squeaky compacting snow", 2.6, "walk winter cold", {"ground": "snow", "pace": 1.6, "space": "field", "wet": 0.1}),
    ("footsteps_running", "Running", "Fast steps on asphalt", 2.0, "run chase jog", {"ground": "hard", "pace": 3.1, "space": "street", "wet": 0.2}),
])  # fmt: skip


def creak(c: C, n: int, f0: float, f1: float) -> np.ndarray:
    """Stick-slip friction: irregular impulses exciting wood."""
    rate = curve([(0, f0), (0.4, f1), (1, f0 * 0.8)], n) * (0.7 + 0.6 * wander(c.rng, n, 14))
    ph = np.cumsum(rate) / SR
    imp = np.zeros(n)
    hits = np.flatnonzero(np.diff(np.floor(ph)) > 0)
    hits = np.clip(hits + (c.rng.uniform(-0.3, 0.3, len(hits)) * SR / rate[hits]).astype(int), 0, n - 1)  # friction is never regular
    imp[hits] = c.rng.uniform(0.35, 1, len(hits))
    ir = modal([f * c.k for f in (380, 760, 1240, 1910, 2850)], (0.03, 0.025, 0.02, 0.014, 0.01), (0.7, 1, 0.9, 0.6, 0.4), 0.05, c.rng)
    return convolve(st(imp), st(ir))[:, 0] * np.sin(np.pi * np.linspace(0, 1, n)) ** 0.5


@sfx("door_open", "Creaky door", "foley", "Handle, then old hinges", 1.8, "hinge creak haunted wood open")
def _door_open(c):
    n = int(max(0.4, c.dur - 0.25) * SR)
    h = mix((norm(_click_core(c, 1300, 0.012)), 0.7), (norm(_thud(c, 180, 0.05, 0.8)), 0.6, 0.05))
    return room(mix((h, 0.7), (norm(creak(c, n, 28, 95)), 0.9, 0.2)), "corridor", 0.25, 0.4)


@sfx("door_close", "Door close", "foley", "Ordinary room door shutting", 0.8, "wood shut latch room")
def _door_close(c):
    wood = modal([f * c.k for f in (112, 178, 265, 410, 640)], (0.16, 0.13, 0.1, 0.07, 0.05), (1, 0.8, 0.6, 0.4, 0.25), 0.25, c.rng)
    return room(mix((norm(wood), 1.0), (norm(burst(c, 0.07, 150, 3000)), 0.5), (norm(_click_core(c, 1900, 0.009)), 0.4, 0.028)), "living_room", 0.25, 0.4)


@sfx("knock", "Knocking", "foley", "Knuckles on a wooden door", 0.9, "door visitor wood")
def _knock(c):
    def one() -> np.ndarray:
        v = c.u(0.96, 1.05)
        return modal([f * c.k * v for f in (205, 372, 590, 940, 1420)], (0.07, 0.06, 0.045, 0.03, 0.02), (1, 0.9, 0.6, 0.4, 0.25), 0.12, c.rng) + _thud(c, 150 * v, 0.05, 0.5)[: int(0.12 * SR)]

    k = max(2, round(c.dur / 0.24))
    return room(mix(*[(one(), c.u(0.75, 1), j * 0.21 + c.u(0, 0.02)) for j in range(k)]), "corridor", 0.22, 0.35)


@sfx("glass_clink", "Glasses clinking", "foley", "A toast", 1.2, "cheers toast wine champagne")
def _clink(c):
    def g(f: float) -> np.ndarray:
        return modal([f * r * c.k for r in GLASS], (0.9, 0.6, 0.4, 0.25, 0.15, 0.1), (1, 0.7, 0.5, 0.35, 0.2, 0.1), 1.0, c.rng, 0.0002)

    return room(mix((pan(g(2350), -0.3), 1.0), (pan(g(2790), 0.3), 0.9, 0.0012), (pan(g(2350), -0.2), 0.12, 0.09)), "living_room", 0.15, 0.3)


@sfx("glass_break", "Glass breaking", "foley", "Window smashed, shards raining down", 1.8, "smash window shatter crash")
def _glass_break(c):
    r = c.rng
    n = c.n
    e = np.exp(-np.linspace(0, 5.5, n))
    shards = [modal([f * c.k, f * 2.32 * c.k, f * 4.25 * c.k], (d, d * 0.6, d * 0.3), (1, 0.7, 0.4), d * 1.2, r, 0.0002) for f, d in ((2400, 0.16), (3200, 0.12), (4300, 0.1), (5600, 0.08), (7300, 0.06))]
    rain = sprinkle(r, n, 420 * e + 120 * np.exp(-((np.linspace(0, c.dur, n) - 0.45) ** 2) / 0.02), shards, 1.0)
    hit = burst(c, 0.12, 1200, 14000, 1)
    return room(mix((norm(hit), 0.8), (norm(rain), 0.9, 0.006), (norm(_thud(c, 160, 0.08, 0.6)), 0.4)), "living_room", 0.18, 0.3)


def _drip(c: C, f: float) -> np.ndarray:
    t = tt(0.16)
    return sine(f * c.k * (1 + 1.7 * np.clip(t / 0.03, 0, 1) ** 2), len(t)) * perc(t, 0.0015, 0.055)


@sfx("water_drip", "Water drip", "foley", "Single drop into a basin", 0.7, "drop tap sink leak")
def _water_drip(c):
    return room(mix((_drip(c, 980), 1.0), (_drip(c, 1540), 0.35, 0.075)), "bathroom", 0.35, 0.5)


@sfx("water_pour", "Pouring water", "foley", "Filling a glass: the pitch climbs", 3.0, "drink glass fill liquid")
def _pour(c):
    n = c.n
    u = np.linspace(0, 1, n)
    f = 480 * c.k * 2 ** (1.5 * u**1.4)
    e = np.interp(u, [0, 0.04, 0.94, 1], [0, 1, 0.9, 0])
    y = bubbles(n, SR, c.rng, 55) * 0.8 + reso(noise(c.rng, n, -1), f, 9) * 0.45 + reso(noise(c.rng, n, -1), f * 2.9, 6) * 0.2 + hp(noise(c.rng, n, 0), 4500) * 0.03
    return room(y * (e * (0.7 + 0.5 * wander(c.rng, n, 16)))[:, None].astype(np.float32), "kitchen", 0.12, 0.2)


@sfx("zip", "Zipper", "foley", "Zip pulled in one go", 0.55, "zipper jacket bag open close")
def _zip(c):
    n = c.n
    rate = curve([(0, 90), (0.5, 230), (1, 330)], n)
    ph = np.cumsum(rate) / SR
    imp = np.zeros(n)
    imp[np.flatnonzero(np.diff(np.floor(ph)) > 0)] = 1
    y = convolve(st(imp), mix((_tick(c, 3100, 0.0012), 1.0), (_tick(c, 5400, 0.0008), 1.0)))
    y = y + bp(noise(c.rng, n, 0), 2500, 9000) * 0.12
    y = reso(y, curve([(0, 2200), (1, 5200)], n) * c.k, 0.8) + y * 0.4
    return room(y * np.interp(np.linspace(0, 1, n), [0, 0.03, 0.95, 1], [0, 0.8, 1, 0])[:, None].astype(np.float32), "living_room", 0.08, 0.06)


@sfx("keys", "Keys", "foley", "Bunch of keys jingling", 1.0, "jingle keychain car house")
def _keys(c):
    n = c.n
    k = [modal([f * r * c.k for r in (1, 1.63, 2.41, 3.3)], (0.14, 0.11, 0.08, 0.05), (1, 0.8, 0.6, 0.4), 0.16, c.rng, 0.0002) for f in (2650, 3150, 3750, 4420)]
    g = np.clip(wander(c.rng, n, 8, -0.4, 1.2), 0, 1.2)
    g[: int(0.04 * SR)] = 1.2
    return room(sprinkle(c.rng, n, 95 * g, k, 0.8, 0.5), "living_room", 0.12, 0.15)


@sfx("cash_register", "Cash register", "foley", "Ka-ching", 1.4, "money sale price ching shop")
def _cash(c):
    ch = [(norm(_thud(c, 150, 0.05, 1.0)), 0.6, 0.0), (norm(_click_core(c, 1500, 0.012)), 0.5, 0.05), (norm(_click_core(c, 1900, 0.01)), 0.5, 0.1)]
    b = modal([f * c.k for f in (2489, 2501, 4978, 7050, 9400)], (1.2, 1.1, 0.6, 0.4, 0.2), (1, 0.8, 0.5, 0.3, 0.15), 1.3, c.rng, 0.0003)
    drawer = norm(sprinkle(c.rng, int(0.25 * SR), 180, [_tick(c, 2400, 0.002), _tick(c, 3900, 0.0015)], 0.8))
    coins = norm(sprinkle(c.rng, int(0.4 * SR), 40, [modal([f, f * 1.7, f * 2.6], (0.12, 0.08, 0.05), (1, 0.7, 0.4), 0.14, c.rng) for f in (3700, 4600, 5300)], 0.7))
    return room(mix(*ch, (wide(b), 0.75, 0.16), (drawer, 0.35, 0.2), (norm(_thud(c, 120, 0.08, 0.9)), 0.5, 0.4), (coins, 0.25, 0.42)), "living_room", 0.14, 0.2)


@sfx("coins", "Coins", "foley", "Handful of coins dropped on a table", 1.2, "money drop change")
def _coins(c):
    n = c.n
    k = [modal([f * c.k, f * 1.71 * c.k, f * 2.63 * c.k, f * 3.9 * c.k], (0.22, 0.16, 0.1, 0.06), (1, 0.8, 0.5, 0.3), 0.25, c.rng, 0.0002) for f in (3100, 3800, 4700, 5400)]
    return room(sprinkle(c.rng, n, 150 * np.exp(-np.linspace(0, 4, n)) + 500 * (np.arange(n) < 300), k, 0.8, 0.6), "living_room", 0.14, 0.2)


@sfx("light_switch", "Light switch", "foley", "Wall switch", 0.15, "click lamp electric")
def _switch(c):
    return room(mix((norm(modal([f * c.k for f in (1050, 1980, 3300)], (0.025, 0.02, 0.012), (1, 0.8, 0.5), 0.05, c.rng)), 1.0), (norm(_thud(c, 230, 0.03, 0.4)), 0.6, 0.002)), "bedroom", 0.15, 0.08)


@sfx("clock_tick", "Clock ticking", "foley", "Wall clock, tick-tock", 4.0, "time wait clock seconds", loop=True)
def _clock(c):
    k = max(1, round(c.dur))
    c2 = c.dur / k / 2
    a, b = (modal([f * c.k * r for f in (1450, 2650, 4100)], (0.028, 0.022, 0.014), (1, 0.7, 0.4), 0.06, c.rng) for r in (1.0, 0.86))
    out = np.zeros((c.n, 2), np.float32)
    for j in range(2 * k):
        v = st(a if j % 2 == 0 else b) * np.float32(1.0 if j % 2 == 0 else 0.8)
        i = int(j * c2 * SR)
        m = min(len(v), c.n - i)
        out[i : i + m] += v[:m]
    return out + circular(out, "living_room") * 0.18


@sfx("book_close", "Book close", "foley", "Thick book clapped shut", 0.5, "book shut library thump")
def _book(c):
    return room(mix((norm(_thud(c, 118, 0.1, 0.7)), 1.0), (norm(burst(c, 0.07, 300, 3500, -1)), 0.6), (norm(_paper(C(c.rng, 0.25, c.p))), 0.12, 0.02)), "living_room", 0.2, 0.2)


@sfx("pencil_write", "Pencil writing", "foley", "Graphite on paper", 1.6, "write draw sketch school")
def _pencil(c):
    n = c.n
    g = np.abs(sine(4.2 + 2.2 * wander(c.rng, n, 3), n, 0.9)) ** 0.7 * ((wander(c.rng, n, 4) > 0.28) | (np.arange(n) < 0.25 * SR))
    g = ndimage.uniform_filter1d(g, 500)
    y = reso(noise(c.rng, n, 0), 2900 * c.k * (0.8 + 0.4 * g), 1.2) + reso(noise(c.rng, n, 0), 900.0 * c.k, 1.4) * 0.4
    e = np.interp(np.arange(n), [0, 300, n - 2000, n], [0, 1, 1, 0])
    return room(y * (np.maximum(g, 0.02) * e)[:, None].astype(np.float32), "office", 0.08, 0.06)


@sfx("cork_pop", "Champagne", "foley", "Cork flies, bubbles follow", 1.8, "bottle celebration party open")
def _cork(c):
    n = int(1.5 * SR)
    fizz = bp(noise(c.rng, n, 0), 3500, 13000) * np.exp(-np.arange(n) / (0.5 * SR))[:, None].astype(np.float32) * 0.4 + sprinkle(c.rng, n, 900 * np.exp(-np.arange(n) / (0.6 * SR)), [_tick(c, f, 0.0006) for f in (5200, 7200, 9100)], 0.8) * 0.5
    return room(mix((norm(_cartoon_pop(c)), 1.0), (norm(burst(c, 0.08, 300, 5000)), 0.5), (norm(fizz), 0.3, 0.04)), "living_room", 0.2, 0.2)


@sfx("can_open", "Soda can", "foley", "Tab, hiss and fizz", 1.4, "drink soda beer open fizz")
def _can(c):
    n = int(1.2 * SR)
    t = np.arange(n) / SR
    hiss = bp(noise(c.rng, n, 0), 2500, 12000) * (np.exp(-t / 0.09) + 0.16 * np.exp(-t / 0.5))[:, None].astype(np.float32)
    tab = modal([f * c.k for f in (1650, 2900, 4300, 6100)], (0.05, 0.04, 0.03, 0.02), (1, 0.8, 0.7, 0.4), 0.08, c.rng)
    return room(mix((norm(tab), 0.7), (norm(hiss), 0.9, 0.035), (norm(tab), 0.55, 0.19), (norm(sprinkle(c.rng, n, 500 * np.exp(-t / 0.5), [_tick(c, 6100, 0.0006), _tick(c, 8200, 0.0005)], 0.8)), 0.25, 0.1)), "kitchen", 0.12, 0.15)


@sfx("match_strike", "Match", "foley", "Struck, flares and settles", 1.4, "fire light candle flame")
def _match(c):
    n = c.n
    t = np.arange(n) / SR
    scrape = bp(noise(c.rng, n, 0), 2200, 9000) * (np.where(t < 0.12, 1, np.exp(-(t - 0.12) / 0.02)) * np.minimum(1, t / 0.01) * (0.5 + 0.7 * wander(c.rng, n, 70)))[:, None].astype(np.float32)
    flare = lp(noise(c.rng, n, -2), 700 + 6500 * np.exp(-np.maximum(t - 0.12, 0) / 0.12)) * (np.where(t > 0.11, np.minimum(1, (t - 0.11) / 0.03) * (np.exp(-(t - 0.11) / 0.2) + 0.09), 0) * np.clip((c.dur - t) / 0.4, 0, 1))[:, None].astype(np.float32)
    return room(mix((norm(scrape), 0.6), (norm(flare), 1.0)), "living_room", 0.08, 0.1)


@sfx("scissors", "Scissors", "foley", "Two snips", 0.6, "cut snip hair paper")
def _scissors(c):
    def snip() -> np.ndarray:
        n = int(0.16 * SR)
        g = np.interp(np.linspace(0, 1, n), [0, 0.1, 0.8, 0.86, 1], [0, 0.3, 0.6, 1, 0])
        y = (reso(noise(c.rng, n, 0), curve([(0, 3800), (1, 6200)], n) * c.k, 5) * 0.7 + hp(noise(c.rng, n, 0), 5500) * 0.3) * g[:, None].astype(np.float32)
        return mix((norm(y), 0.6), (modal([f * c.k for f in (3900, 5650, 7900)], (0.06, 0.04, 0.03), (1, 0.7, 0.4), 0.08, c.rng), 0.5, 0.13))

    return room(mix((snip(), 1.0), (snip(), 0.9, max(0.22, c.dur * 0.5))), "living_room", 0.1, 0.08)


@sfx("tape_rip", "Tape rip", "foley", "Packing tape pulled off the roll", 0.7, "tear duct tape unbox")
def _rip(c):
    n = c.n
    g = np.interp(np.linspace(0, 1, n), [0, 0.02, 0.9, 1], [0, 0.8, 1, 0])
    y = sprinkle(c.rng, n, curve([(0, 700), (1, 2600)], n), [_tick(c, f, d) for f, d in ((1500, 0.002), (2700, 0.0014), (4600, 0.001))], 0.7) + bp(noise(c.rng, n, 0), 1500, 9000) * 0.25
    return room(reso(y, curve([(0, 1800), (1, 4600)], n) * c.k, 0.7) * g[:, None].astype(np.float32), "living_room", 0.1, 0.08)


@sfx("chain", "Chain", "foley", "Metal chain rattling", 1.4, "metal rattle prison links")
def _chain(c):
    n = c.n
    k = [modal([f * r * c.k for r in (1, 1.51, 2.32, 3.4, 4.9)], (0.1, 0.08, 0.06, 0.05, 0.03), (1, 0.9, 0.7, 0.5, 0.3), 0.12, c.rng, 0.0002) for f in (980, 1320, 1710, 2240)]
    g = np.clip(wander(c.rng, n, 6, -0.3, 1.2), 0.03, 1.2)
    g[: int(0.05 * SR)] = 1.1
    return room(sprinkle(c.rng, n, 130 * g, k, 0.8, 0.5), "garage", 0.18, 0.3)


@sfx("bubbles", "Bubbles", "foley", "Fish-tank bubbling", 4.0, "water aquarium boil potion", loop=True)
def _bubbles_sfx(c):
    return loopable(c, lambda m: bubbles(m, SR, c.rng, 14 + 20 * c.i) + lp(noise(c.rng, m, -4), 300) * 0.02)


# --------------------------------------------------------------------------- horror


@sfx("drone_dark", "Dark drone", "horror", "Uneasy low bed", 14.0, "ambient tension bed horror loop", loop=True)
def _drone(c):
    def make(m: int) -> np.ndarray:
        y = np.zeros((m, 2), np.float32)
        for j, f in enumerate((41.2, 41.5, 61.9, 82.9, 87.3, 124.1)):
            y += pan(lp(saw(f * c.k * (1 + 0.003 * wander(c.rng, m, 0.4, -1, 1)), m, c.u(0, 1)), 120 + 420 * wander(c.rng, m, 0.35), 24) * (0.4 + 0.6 * wander(c.rng, m, 0.4)), 0.8 * (-1) ** j)
        breath = reso(noise(c.rng, m, -3), 480 * c.k * (0.7 + 0.6 * wander(c.rng, m, 0.3)), 5) * (np.clip(wander(c.rng, m, 0.5, -0.3, 1), 0, 1) * 0.4)[:, None].astype(np.float32)
        return y + breath

    x = loopable(c, make, 3.0)
    return x + circular(x, "church") * 0.5


@sfx("stinger", "Jump scare", "horror", "Shrieking strings and a slam", 2.0, "scare jump shock scream")
def _stinger(c):
    n = c.n
    t = np.arange(n) / SR
    y = np.zeros((n, 2), np.float32)
    for f in (622, 659, 740, 988, 1047, 1109, 1480, 1568, 1661):
        y += pan(saw(f * c.k * (1 + 0.01 * np.sin(2 * np.pi * c.u(6, 9) * t + c.u(0, 6))) * (1 + 0.06 * np.exp(-t / 0.05)), n, c.u(0, 1)), c.u(-0.9, 0.9))
    y = bp(y, 400, 9000) * perc(t, 0.004, c.dur * 0.9)[:, None].astype(np.float32)
    return room(sat(mix((norm(y), 0.8), (norm(burst(c, 0.5, 100, 9000)), 0.7), (norm(sub_hit(c, 140, 38, 1.2, 2)), 0.9)), 2 + 2 * c.i), "church", 0.35, 1.2)


def heart(c: C, bpm: float) -> np.ndarray:
    a, b = norm(lp(_thud(c, 52, 0.17, 0.25), 300)), norm(lp(_thud(c, 62, 0.13, 0.2), 340))
    gap = 60 / bpm
    out = [(st(np.zeros(8)), 0.0, 0.0)]
    pos = 0.0
    while pos < c.dur - 0.25:
        out += [(a, 1.0, pos), (b, 0.72, pos + min(0.3, gap * 0.33))]
        pos += gap
    return room(mix(*out), "booth", 0.25, 0.15)


variants("horror", heart, [
    ("heartbeat", "Heartbeat", "Calm but tense", 4.0, "pulse tension suspense medical", {"bpm": 66}),
    ("heartbeat_fast", "Racing heartbeat", "Panic", 4.0, "pulse fear chase panic", {"bpm": 132}),
])  # fmt: skip


@sfx("violin_screech", "Violin stabs", "horror", "Shower-scene shrieks", 2.2, "psycho knife stab strings scream")
def _screech(c):
    k = max(2, round(c.dur / 0.36))
    parts = []
    for j in range(k):
        n = int(0.3 * SR)
        t = np.arange(n) / SR
        y = total(pan(saw(f * c.k * (1 + 0.05 * np.exp(-t / 0.02)) * 2 ** (c.u(-12, 12) / 1200), n, c.u(0, 1)), c.u(-0.7, 0.7)) for f in (1244.5, 1318.5, 1396.9, 2489, 2637))
        parts.append((bp(y, 900, 9500) * perc(t, 0.006, 0.34)[:, None].astype(np.float32), 1.0, j * 0.36))
    return room(sat(mix(*parts), 1.6), "small_hall", 0.3, 0.6)


@sfx("ghost_whisper", "Whispers", "horror", "Unintelligible voices around the head", 3.5, "voices haunted spirit creepy", builds=True)
def _ghost_whisper(c):
    n = c.n
    out = np.zeros((n, 2), np.float32)
    for j in range(5):
        x = np.zeros(n)
        for v in ("a", "e", "i", "u", "uh"):
            g = np.clip(wander(c.rng, n, 7, -0.9, 1.0), 0, 1)
            nz = noise(c.rng, n, -1, 1)[:, 0]
            x += total(reso(nz, f * 1.15 * c.k, 7) * a for f, a in zip(VOWELS[v], (0.5, 1.0, 0.7))) * g
        s = hp(noise(c.rng, n, 0, 1)[:, 0], 4800) * np.clip(wander(c.rng, n, 6, -1.6, 1.0), 0, 1) * 0.8
        out += binaural((x + s).astype(np.float32), SR, 2 * np.pi * (j / 5 + 0.12 * np.arange(n) / SR * (-1) ** j)) * np.float32(c.u(0.5, 1))
    return room(out * np.interp(np.linspace(0, 1, n), [0, 0.15, 0.8, 1], [0.1, 1, 0.9, 0])[:, None].astype(np.float32), "church", 0.35, 1.0)


@sfx("creak", "Floorboard creak", "horror", "Old wood under slow weight", 1.4, "wood floor stairs haunted house")
def _creak(c):
    return room(norm(creak(c, c.n, 17, 58)), "living_room", 0.3, 0.4)


@sfx("breath_scary", "Heavy breathing", "horror", "Slow breath close behind you", 4.0, "breathing stalker monster", builds=True)
def _breath(c):
    n = c.n
    t = np.arange(n) / SR
    ph = (t / 2.0) % 1
    g = np.where(ph < 0.42, np.abs(np.sin(np.pi * ph / 0.42)) ** 1.5 * 0.75, np.where(ph > 0.5, np.abs(np.sin(np.pi * (ph - 0.5) / 0.5)) ** 1.3, 0))
    f = np.where(ph < 0.46, 1650, 950) * c.k
    f = ndimage.uniform_filter1d(f.astype(float), 4000)
    y = reso(noise(c.rng, n, -1), f, 2.5) + reso(noise(c.rng, n, -1), f * 2.1, 3) * 0.5 + reso(noise(c.rng, n, -2), 380.0 * c.k, 2) * 0.5
    rasp = 1 - 0.35 * np.clip(sine(33, n), 0, 1)
    return room(y * (g * rasp)[:, None].astype(np.float32), "booth", 0.3, 0.2)


@sfx("music_box", "Music box", "horror", "Slightly out-of-tune lullaby", 6.0, "creepy toy lullaby child doll")
def _music_box(c):
    tune = [0, 7, 12, 7, 3, 7, 12, 15, 14, 7, 11, 7, 2, 7, 11, 14, 12, 7, 3, 7, 0]
    parts, pos = [], 0.0
    for s in tune:
        if pos > c.dur - 0.5:
            break
        f = 587.3 * c.k * 2 ** ((s + c.u(-0.16, 0.16)) / 12)
        parts.append((pan(modal([f, f * 2.0, f * 5.42, f * 8.9], (1.6, 0.9, 0.25, 0.12), (1, 0.3, 0.28, 0.12), 1.7, c.rng, 0.0004), c.u(-0.3, 0.3)), c.u(0.7, 1), pos))
        parts.append((_tick(c, 3300, 0.001), 0.05, pos + 0.08))
        pos += 0.29 * (1 + 0.35 * (pos / c.dur) ** 2)
    return room(mix(*parts), "chamber", 0.35, 1.0)


@sfx("monster_growl", "Monster growl", "horror", "Something large, very close", 2.0, "beast creature roar dinosaur", builds=False)
def _growl_sfx(c):
    n = c.n
    e = curve([(0, 0.1), (0.15, 0.8), (0.5, 1), (1, 0)], n)
    f = c.k * curve([(0, 58), (0.4, 84), (1, 46)], n) * (1 + 0.09 * wander(c.rng, n, 24, -1, 1))
    y = pulse(f, n, 0.12) + 0.7 * saw(f * 0.5, n) + noise(c.rng, n, -2, 1)[:, 0] * 0.6
    y = y * (0.55 + 0.45 * np.sign(sine(f * 0.25, n)))
    y = (reso(y, curve([(0, 300), (0.4, 720), (1, 260)], n) * c.k, 3) + reso(y, curve([(0, 900), (0.4, 1500), (1, 800)], n) * c.k, 4) * 0.6 + lp(y, 220) * 0.8) * e
    return room(sat(wide(y, 9, 0.5), 3 + 3 * c.i), "cave", 0.22, 0.8)


@sfx("scare_reverse", "Reverse scare", "horror", "Backwards breath that slams shut", 2.4, "suck backwards jump tension", builds=True)
def _scare_rev(c):
    a = _stinger(C(c.rng, c.dur * 0.9, c.p))[: int(c.dur * 0.86 * SR)][::-1]
    return mix((norm(a), 0.8), (norm(_hit_deep(C(c.rng, 1.2, c.p))), 1.0, c.dur * 0.86))


@sfx("metal_scrape", "Metal scrape", "horror", "Blade dragged along steel", 1.8, "knife scratch steel freddy")
def _scrape(c):
    n = c.n
    g = curve([(0, 0.2), (0.2, 1), (0.8, 0.8), (1, 0)], n) * (0.55 + 0.7 * wander(c.rng, n, 38))
    nz = noise(c.rng, n, 0)
    gl = curve([(0, 0.9), (0.6, 1.12), (1, 1.04)], n)
    y = total(reso(nz, f * c.k * gl * (1 + 0.015 * wander(c.rng, n, 20, -1, 1)), 45) * a for f, a in ((1730, 0.9), (2610, 1), (3870, 0.9), (5230, 0.6), (7450, 0.4)))
    return room(sat((y + hp(nz, 4500) * 0.15) * g[:, None].astype(np.float32), 1.8), "warehouse", 0.3, 0.8)


# --------------------------------------------------------------------------- sport and crowd


def whistle(c: C, d: float) -> np.ndarray:
    n = int(d * SR)
    t = np.arange(n) / SR
    pea = 0.5 + 0.5 * np.sin(2 * np.pi * 38 * t + 1.2 * np.sin(2 * np.pi * 7 * t))
    y = (sine(2850 * c.k * (1 + 0.012 * pea), n) + 0.8 * sine(3180 * c.k * (1 + 0.012 * pea), n)) * (0.45 + 0.55 * pea)
    e = np.interp(t, [0, 0.012, d - 0.03, d], [0, 1, 0.95, 0])
    return (y + reso(noise(c.rng, n, 0, 1)[:, 0], 3000 * c.k, 3) * 0.35) * e


@sfx("whistle", "Referee whistle", "sport", "Pea whistle, one blast", 0.7, "referee football start stop")
def _whistle(c):
    return room(whistle(c, c.dur), "gym", 0.3, 0.6)


@sfx("whistle_final", "Final whistle", "sport", "Two short, one long", 2.2, "referee full time end match")
def _whistle_final(c):
    return room(mix((whistle(c, 0.28), 1.0), (whistle(c, 0.28), 1.0, 0.42), (whistle(c, max(0.5, c.dur - 0.9)), 1.0, 0.84)), "stadium", 0.4, 0.8)


@sfx("buzzer", "Buzzer", "sport", "Scoreboard horn", 1.4, "basketball end time scoreboard wrong")
def _buzzer(c):
    n = c.n
    t = np.arange(n) / SR
    y = total(pulse(f * c.k, n, 0.4) for f in (174.6, 220.4, 349.5, 233.1))
    y = bell(lp(y, 3600), 900, 0.8, 6) * np.interp(t, [0, 0.008, c.dur - 0.03, c.dur], [0, 1, 1, 0])
    return room(sat(y, 3), "gym", 0.4, 0.9)


@sfx("air_horn", "Air horn", "sport", "Stadium or DJ horn, three blasts", 1.8, "dj reggae horn hype stadium")
def _air_horn(c):
    def blast(d: float) -> np.ndarray:
        n = int(d * SR)
        t = np.arange(n) / SR
        f = 1 + 0.035 * np.exp(-t / 0.02) - 0.05 * np.clip((t - d + 0.08) / 0.08, 0, 1)
        y = total(saw(b * c.k * f, n, 0.2 * j) for j, b in enumerate((466.2, 469, 587.3, 698.5)))
        return sat(bell(hp(y, 300), 1800, 0.8, 6) * np.interp(t, [0, 0.01, d - 0.03, d], [0, 1, 1, 0]), 3)

    return room(mix((blast(0.18), 0.9), (blast(0.18), 0.9, 0.25), (blast(max(0.3, c.dur - 0.8)), 1.0, 0.5)), "stadium", 0.35, 0.7)


@sfx("boxing_bell", "Boxing bell", "sport", "Round begins", 2.4, "ring fight round start ding")
def _boxing(c):
    b = _ring(c, 880, (1, 1.51, 2.37, 3.02, 4.21, 5.3), c.dur, 1.3, 0.25, 0.0016, "gym")
    return mix((b, 0.8), (b, 1.0, 0.24), (b, 0.9, 0.48))


def claps(c: C, m: int, rate: Any) -> np.ndarray:
    ks = []
    for _ in range(14):
        t = tt(0.045)
        f = c.u(850, 2300) * c.k
        ks.append(reso(noise(c.rng, len(t), 0, 1)[:, 0], f, c.u(1.2, 2.6)) * np.exp(-t / c.u(0.004, 0.009)) + hp(noise(c.rng, len(t), 0, 1)[:, 0], 2500) * np.exp(-t / 0.002) * 0.4)
    return sprinkle(c.rng, m, rate, ks, 0.6)


@sfx("applause", "Applause", "sport", "Audience clapping, swells and fades", 5.0, "clap audience theatre show")
def _applause(c):
    n = c.n
    u = np.linspace(0, 1, n)
    r = np.interp(u, [0, 0.12, 0.6, 1], [160, 650, 480, 12]) * (0.6 + 0.8 * c.i)
    y = claps(c, n, r)
    e = np.interp(u, [0, 0.05, 0.75, 1], [0.6, 1, 0.8, 0.2])
    return room(y * e[:, None].astype(np.float32), "auditorium", 0.45, 1.0)


@sfx("applause_small", "Small applause", "sport", "A dozen people in a room", 3.5, "clap meeting golf polite")
def _applause_small(c):
    n = c.n
    y = claps(c, n, np.interp(np.linspace(0, 1, n), [0, 0.1, 0.65, 1], [30, 70, 55, 2]))
    return room(y, "classroom", 0.35, 0.4)


@sfx("cheer", "Crowd cheer", "sport", "Stadium erupts", 5.0, "goal win stadium fans crowd yell", builds=False)
def _cheer(c):
    n = c.n
    u = np.linspace(0, 1, n)
    e = np.interp(u, [0, 0.07, 0.45, 1], [0.35, 1, 0.8, 0]) ** 1.2
    y = voices(c, n, 40, 200, 560, ("a", "e", "o", "a", "uh"), 1.6, breath=0.5)
    roar = bp(noise(c.rng, n, -2), 350, 4200)
    w = np.zeros((n, 2), np.float32)
    for _ in range(4):
        d = c.u(0.3, 0.7)
        m = int(d * SR)
        i = int(c.u(0.05, 0.6) * n)
        v = sine(c.u(1700, 2600) * curve([(0, 0.8), (0.4, 1.25), (1, 0.9)], m), m) * np.hanning(m)
        k = min(m, n - i)
        w[i : i + k] += pan(v, c.u(-0.9, 0.9))[:k]
    y = norm(y) * 0.9 + norm(roar) * 0.4 + w * 0.05 + norm(claps(c, n, 260 * e)) * 0.25
    return room(y * e[:, None].astype(np.float32), "stadium", 0.5, 1.4)


@sfx("crowd_ooh", "Crowd ooh", "sport", "Audience reacts to a near miss", 2.2, "reaction audience surprise wow", builds=True)
def _ooh(c):
    n = c.n
    e = curve([(0, 0.15), (0.25, 1), (0.6, 0.8), (1, 0)], n)
    glide = curve([(0, 1.0), (0.3, 1.18), (1, 0.8)], n)
    out = np.zeros((n, 2))
    for _ in range(34):
        f = np.exp(c.u(np.log(105), np.log(330))) * c.k * glide * 2 ** wander(c.rng, n, 3, -0.06, 0.06)
        o = int(c.u(0, 0.12) * SR)
        v = np.concatenate([np.zeros(o), saw(f, n, c.u(0, 1))[: n - o]]) + noise(c.rng, n, 0, 1)[:, 0] * 0.12
        out += pan(v, c.u(-1, 1))
    y = lp(out, 900)
    y = reso(y, 340.0, 4) + reso(y, 850.0, 6) * 0.5 + reso(y, 2300.0, 6) * 0.08
    return room(y * e[:, None].astype(np.float32), "auditorium", 0.5, 1.0)


@sfx("stadium_crowd", "Stadium crowd", "sport", "Constant roar of a full arena", 14.0, "football match fans ambience", loop=True)
def _stadium(c):
    def make(m: int) -> np.ndarray:
        y = norm(voices(c, m, 30, 130, 420, ("a", "o", "e", "uh"), 1.2, breath=0.4)) * 0.6 + norm(bp(noise(c.rng, m, -2.5), 200, 3000)) * 0.6
        return y * (0.7 + 0.5 * wander(c.rng, m, 0.35))[:, None].astype(np.float32)

    x = loopable(c, make, 2.0)
    return x + circular(x, "stadium") * 0.5


@sfx("ball_kick", "Ball kick", "sport", "Leather football struck", 0.4, "football soccer shoot pass")
def _kick_ball(c):
    return room(mix((norm(_thud(c, 118, 0.13, 0.6)), 1.0), (modal([f * c.k for f in (290, 465, 730)], (0.08, 0.05, 0.03), (1, 0.6, 0.3), 0.12, c.rng), 0.35), (norm(burst(c, 0.05, 400, 5000, 0)), 0.45)), "field", 0.2, 0.2)


@sfx("ball_bounce", "Ball bounce", "sport", "Basketball on a gym floor", 1.8, "basketball dribble gym")
def _bounce(c):
    parts, pos, gap, a = [], 0.0, 0.52, 1.0
    b = mix((norm(_thud(c, 92, 0.13, 0.5)), 1.0), (modal([f * c.k for f in (420, 690, 1010)], (0.12, 0.08, 0.05), (0.8, 0.6, 0.4), 0.16, c.rng), 0.35), (norm(burst(c, 0.03, 500, 5000, 0)), 0.3))
    while pos < c.dur and gap > 0.05:
        parts.append((b, a, pos))
        pos += gap
        gap *= 0.8
        a *= 0.8
    return room(mix(*parts), "gym", 0.35, 0.5)


@sfx("golf_swing", "Golf shot", "sport", "Swish, crisp contact", 0.8, "club swing tee hit", builds=True)
def _golf(c):
    a = whoosh(C(c.rng, 0.32, c.p), 500, 3400, 2500, 0.85, 1.6, "rl", 1.3, 0.05, 0.2, tail=0.05)
    k = modal([f * c.k for f in (2150, 3480, 5300)], (0.05, 0.035, 0.02), (1, 0.7, 0.4), 0.07, c.rng)
    return room(mix((norm(a), 0.4), (norm(k), 1.0, 0.27), (norm(_thud(c, 190, 0.05, 0.6)), 0.5, 0.27)), "forest", 0.25, 0.5)


# --------------------------------------------------------------------------- rendering


def _resolve(id: str, params: dict[str, Any] | None) -> tuple[Sound, dict[str, Any]]:
    if id not in SFX:
        words = [w for w in id.lower().replace("-", "_").split("_") if len(w) > 2]
        near = [k for k, s in SFX.items() if any(w in k or w in s.tags for w in words)]
        raise UserError(f"Unknown sound effect {id!r}", f"Close: {', '.join(near[:12]) or 'none'}. Categories: {', '.join(sorted({s.category for s in SFX.values()}))}.")
    s = SFX[id]
    p = {k: v["default"] for k, v in COMMON.items()}
    given = {k: v for k, v in (params or {}).items() if v is not None}
    bad = [k for k in given if k not in p]
    if bad:
        raise UserError(f"Sound {id} has no parameter {', '.join(map(repr, bad))}", f"Parameters: {', '.join(p)}")
    for k, v in given.items():
        try:
            p[k] = float(np.clip(float(v), COMMON[k]["min"], COMMON[k]["max"]))
        except (TypeError, ValueError):
            raise UserError(f"{id}.{k}: expected a number, got {v!r}") from None
    p["duration"] = p["duration"] or s.duration
    return s, p


def render(id: str, params: dict[str, Any] | None = None, seed: int = 0) -> np.ndarray:
    """Synthesise a sound: [n, 2] float32 at 48 kHz, peak about -3 dBFS. Tails may run past ``duration``; loops are exact."""
    s, p = _resolve(id, params)
    h = int(hashlib.sha1(f"{id}|{int(seed)}".encode()).hexdigest()[:12], 16)
    c = C(np.random.default_rng(h), p["duration"], p)
    y = np.nan_to_num(st(s.fn(c)).astype(np.float32))
    if s.loop:
        y = y[: c.n]
        y = ring_filter(y, 22)
        if s.category == "nature":  # single loud drops would leave the bed itself far too quiet
            c5 = 5.5 * float(np.sqrt((y**2).mean()))
            y = soft_ceiling(y / c5, 0.55) * np.float32(c5)
        if p["space"] > 0:
            y = y + circular(y, "concert_hall") * np.float32(p["space"] * 0.7)
    else:
        y = sosf(y, rbj("highpass", 18, SR))
        if p["space"] > 0:
            y = room(norm(y), "concert_hall", p["space"] * 0.6, 1.5 * p["space"])
        y = _trim(y, s.builds)
    if p["width"] < 1:
        m = y.mean(1, keepdims=True)
        y = m + (y - m) * np.float32(p["width"])
    return norm(y, db2lin(-3.0)).astype(np.float32)


def _trim(y: np.ndarray, builds: bool) -> np.ndarray:
    """No dead air in front, a tail that ends when it can no longer be heard, and clean edges."""
    a = np.abs(y).max(1)
    pk = float(a.max(initial=0)) or 1.0
    on = np.flatnonzero(a > pk * (0.0008 if builds else 0.01))
    end = np.flatnonzero(a > pk * 0.0012)
    if len(on) == 0:
        return y
    i, j = max(0, on[0] - int(0.001 * SR)), min(len(y), end[-1] + int(0.02 * SR))
    y = y[i:j].copy()
    k = min(24, len(y) // 4)
    f = min(int(0.03 * SR), len(y) // 6)
    if k > 1:
        y[:k] *= np.linspace(0, 1, k, dtype=np.float32)[:, None]
    if f > 1:
        y[-f:] *= (np.linspace(1, 0, f, dtype=np.float32) ** 1.5)[:, None]
    return y


def render_file(id: str, params: dict[str, Any] | None = None, seed: int = 0) -> str:
    """Render once and keep the WAV in the cache. Returns its path."""
    _, p = _resolve(id, params)
    key = hashlib.sha1(json.dumps([VERSION, id, p, int(seed)], sort_keys=True).encode()).hexdigest()[:16]
    f = cache_dir("sfx") / f"{id}-{key}.wav"
    if not f.exists():
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.wav")
        write_wav(tmp, render(id, params, seed))
        Path(tmp).replace(f)
    return str(f)


def anchor(y: np.ndarray) -> float:
    """Seconds from the start of a rendered sound to its strongest moment: put that on the cut."""
    e = ndimage.uniform_filter1d((y.astype(np.float64) ** 2).mean(1), int(0.012 * SR))
    d = ndimage.maximum_filter1d(e, 3)
    on = np.flatnonzero(d > d.max() * 0.5)
    return round(float(on[0]) / SR, 3) if len(on) else 0.0


def listing(category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
    """All sounds, optionally one category or those matching every word of a query."""
    out = [s.summary() for s in SFX.values() if category in (None, s.category)]
    if query:
        words = query.lower().split()
        out = [s for s in out if all(w in f"{s['id']} {s['name']} {s['category']} {s['desc']} {s['tags']}".lower() for w in words)]
    return out


@lru_cache(maxsize=1)
def categories() -> dict[str, int]:
    out: dict[str, int] = {}
    for s in SFX.values():
        out[s.category] = out.get(s.category, 0) + 1
    return out