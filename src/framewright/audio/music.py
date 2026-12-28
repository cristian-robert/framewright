"""Background music composed and synthesised on the spot: no samples, no licence questions.

    from framewright.audio import music
    audio, meta = music.compose("lofi", 42.0, seed=3)      # [n, 2] float32 at 48 kHz, exactly 42 s
    path, meta = music.compose_file("epic", 30, key="Dm")  # cached WAV

meta holds bpm, key, beats, bars and sections in seconds, so cuts can land on them. The piece always has an ending: the
last chord falls on a downbeat and rings out to the exact length.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.paths import cache_dir
from . import fx as _fx  # noqa: F401 - registers the effects first
from .fx_creative import dust
from .fx_dynamics import compress, limit_peaks, saturate, wobble
from .fx_eq import db2lin, match_eq, pass_filter, rbj, sosf, tvf
from .fx_space import convolve, echo_ir, make_ir
from .sfx import perc, piano, pulse, saw, sine, total, tt
from .source import SR, write_wav

VERSION = 3  # raise when the sound changes, so cached files are rendered again

# --------------------------------------------------------------------------- voices: (frequency, gate seconds, velocity 0..1, rng) -> mono or stereo


def adsr(t: np.ndarray, a: float, d: float, s: float, gate: float, r: float) -> np.ndarray:
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-np.maximum(t - a, 0) / max(d, 1e-4) * 3))
    g = max(gate, a)
    at_g = float(np.interp(g, t, e)) if len(t) else 0.0
    return np.where(t < g, e, at_g * np.exp(-(t - g) / max(r, 1e-3) * 4.6)) * np.clip((g + r * 1.05 - t) / (r * 0.2 + 1e-4), 0, 1)


def _lp(x: np.ndarray, f: float, slope: float = 12) -> np.ndarray:
    return pass_filter(np.asarray(x, np.float32), SR, "lowpass", f, slope)


def _spread(parts: list[np.ndarray]) -> np.ndarray:
    """Voices alternately left and right, first one in the middle."""
    out = np.zeros((len(parts[0]), 2))
    for i, y in enumerate(parts):
        p = 0.5 if i == 0 and len(parts) % 2 else 0.5 + 0.38 * (1 if i % 2 else -1)
        out[:, 0] += y * np.sqrt(1 - p)
        out[:, 1] += y * np.sqrt(p)
    return out / np.sqrt(len(parts))


def pluck(f: float, d: float, vel: float, rng: np.random.Generator, damp: float = 0.4) -> np.ndarray:
    """Plucked string: harmonics that die faster the higher they are, a pick position, a touch of finger noise."""
    t = tt(d)
    z = np.exp(2j * np.pi * f * t)
    w = z.copy()
    y = np.zeros(len(t))
    base = 2.6 * (196 / f) ** 0.55 * (1.35 - damp)
    pos = 0.19 + 0.05 * rng.random()
    top = 0.35 + 0.65 * vel
    for k in range(1, max(2, min(34, int(9000 / f)))):
        a = abs(np.sin(np.pi * k * pos)) / k ** (1.75 - 0.75 * top)
        dec = base / (1 + damp * 0.32 * (k - 1) + damp * 0.02 * k * k)
        y += a * np.exp(-6.9 * t / dec) * (w.imag * np.cos(0.7 * k) + w.real * np.sin(0.7 * k))
        w *= z
    n = min(len(t), int(0.03 * SR))
    y[:n] += _lp(rng.standard_normal(n), 2500 + 3000 * vel) * np.exp(-t[:n] / 0.004) * 0.16 * vel
    return y * np.minimum(1, t / 0.0012) * np.clip((d - t) / 0.05, 0, 1) * 0.8


def v_guitar(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    y = pluck(f, d + 0.9, vel, rng, 0.42) * np.interp(tt(d + 0.9), [0, d, d + 0.9], [1, 1, 0])
    return sosf(y.astype(np.float32), np.stack([rbj("peak", 115, SR, 1.5, 3), rbj("peak", 240, SR, 1.2, 2.5), rbj("peak", 2800, SR, 0.8, 2)]))


def v_muted(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    return _lp(pluck(f, 0.32, vel, rng, 1.25), 3200) * 1.3


def v_uke(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    y = pluck(f, min(d + 0.4, 1.1), vel, rng, 0.85)
    return sosf(y.astype(np.float32), np.stack([rbj("highpass", 180, SR), rbj("peak", 420, SR, 1.2, 4), rbj("peak", 1900, SR, 1, 2)]))


def v_clav(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(min(d, 0.5) + 0.05)
    y = pulse(f, len(t), 0.18) * perc(t, 0.0008, 0.55) * np.clip((t[-1] - t) / 0.03, 0, 1)
    y = tvf(y.astype(np.float32), SR, 900 + 3600 * vel * np.exp(-t / 0.06), 2.2)
    return y * 0.8


def v_piano(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    dur = min(d + 0.55, 5.0)
    y = piano(f, dur, 0.25 + 0.6 * vel, rng)
    t = tt(dur)
    y = y * np.where(t < d, 1, np.exp(-(t - d) / 0.12)) * 0.75
    pan = np.clip((np.log2(f / 261.6)) * 0.16, -0.35, 0.35)
    return np.stack([y * np.sqrt(0.5 - pan * 0.8), y * np.sqrt(0.5 + pan * 0.8)], 1) * 1.3


def v_felt(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    return _lp(v_piano(f, d, vel * 0.45, rng), 1500 + 900 * vel, 12) * 1.7


def v_epiano(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.35)
    k = (261.6 / f) ** 0.35
    body = np.sin(2 * np.pi * f * t + (0.35 + 1.1 * vel) * np.exp(-t / (0.5 * k)) * np.sin(2 * np.pi * f * t))
    tine = np.sin(2 * np.pi * f * t + 0.5 * vel * np.exp(-t * 22) * np.sin(2 * np.pi * min(14 * f, 9000) * t)) * np.exp(-t / 0.25) * 0.35
    y = (body * np.exp(-t / (1.5 * k)) + tine) * adsr(t, 0.002, 9, 1, d, 0.3)
    trem = 0.18 * np.sin(2 * np.pi * 4.6 * t)
    return np.stack([y * (1 + trem), y * (1 - trem)], 1) * 0.55


def v_pad(f: float, d: float, vel: float, rng: np.random.Generator, bright: float = 1.0, a: float = 0.35, r: float = 0.8) -> np.ndarray:
    t = tt(d + r)
    n = len(t)
    parts = [saw(f * 2 ** (c / 1200), n, rng.random()) for c in (-11, -4, 5, 12)]
    y = _spread(parts) + 0.35 * sine(f, n)[:, None]
    y = _lp(y, 700 + 1500 * bright * (0.5 + vel), 24)
    return y * adsr(t, min(a, d * 0.6), 4, 0.8, d, r)[:, None] * 0.6


def v_warm(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    return v_pad(f, d, vel, rng, 0.35, 0.5, 1.1)


def v_supersaw(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.18)
    n = len(t)
    y = _spread([saw(f * 2 ** (c / 1200), n, rng.random()) for c in (0, -17, 16, -8, 9, -24, 25)])
    y = pass_filter(y.astype(np.float32), SR, "highpass", max(120, f * 0.7), 12)
    return _lp(y, 3200 + 5000 * vel) * adsr(t, 0.006, 1.2, 0.7, d, 0.15)[:, None] * 0.75


def v_strings(f: float, d: float, vel: float, rng: np.random.Generator, a: float = 0.2, r: float = 0.45) -> np.ndarray:
    t = tt(d + r)
    n = len(t)
    parts = []
    for c in (-9, -3, 3, 8):
        vib = 1 + 0.0035 * np.sin(2 * np.pi * rng.uniform(4.9, 6.1) * t + rng.uniform(0, 6)) * np.minimum(1, t * 2.5)
        parts.append(saw(f * 2 ** (c / 1200) * vib, n, rng.random()))
    y = _lp(_spread(parts), 1700 + 2600 * vel)
    y = sosf(y, np.stack([rbj("peak", 480, SR, 1, 2), rbj("peak", 2500, SR, 1.2, 2.5), rbj("highpass", 90, SR)]))
    return y * adsr(t, min(a, d * 0.5), 3, 0.85, d, r)[:, None] * 0.65


def v_spicc(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(0.34)
    n = len(t)
    y = _spread([saw(f * 2 ** (c / 1200), n, rng.random()) for c in (-8, 0, 8)])
    y = tvf(y.astype(np.float32), SR, 700 + (1500 + 3500 * vel) * np.exp(-t / 0.07), 0.8)
    bow = pass_filter(rng.standard_normal((n, 2)).astype(np.float32), SR, "highpass", 1800, 12) * (np.exp(-t / 0.012) * 0.12)[:, None]
    return (y + bow) * perc(t, 0.005, 0.34)[:, None]


def v_choir(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.7)
    n = len(t)
    y = _spread([saw(f * 2 ** (c / 1200) * (1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.5, 6) * t + rng.uniform(0, 6))), n, rng.random()) for c in (-13, -5, 4, 11)])
    y = _lp(y, 2600)
    y = total(sosf(y, rbj("bandpass", fr, SR, q)) * g for fr, q, g in ((620, 3.5, 1.6), (1050, 5, 1.1), (2700, 6, 0.6))) + y * 0.12
    return y * adsr(t, min(0.3, d * 0.5), 4, 0.9, d, 0.7)[:, None] * 1.1


def v_brass(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.2)
    n = len(t)
    e = adsr(t, 0.05, 0.8, 0.75, d, 0.18)
    y = _spread([saw(f * 2 ** (c / 1200) * (1 - 0.015 * np.exp(-t / 0.04)), n, rng.random()) for c in (-6, 0, 7)])
    return tvf(y.astype(np.float32), SR, 250 + (900 + 2600 * vel) * e**1.6, 0.8) * e[:, None] * 0.9


def v_synpluck(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(0.55)
    n = len(t)
    y = _spread([saw(f * 1.003, n, 0.1), pulse(f * 0.997, n, 0.35, 0.3)])
    y = tvf(y.astype(np.float32), SR, 350 + (1200 + 4800 * vel) * np.exp(-t / 0.075), 1.5)
    return y * perc(t, 0.002, 0.6)[:, None] * 0.9


def v_tropic(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    """Round, marimba-like pluck of tropical pop."""
    t = tt(0.5)
    y = np.sin(2 * np.pi * f * t + 1.3 * np.exp(-t / 0.05) * np.sin(2 * np.pi * 2 * f * t)) * perc(t, 0.002, 0.5) + 0.25 * np.sin(2 * np.pi * 4 * f * t) * perc(t, 0.001, 0.09)
    return y * 0.7


def v_bell(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(1.6)
    y = np.sin(2 * np.pi * f * t + 1.1 * vel * np.exp(-t / 0.35) * np.sin(2 * np.pi * 3.5 * f * t)) * perc(t, 0.002, 1.9)
    return y * 0.45 * np.clip((1.6 - t) / 0.1, 0, 1)


def v_glock(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(1.3)
    y = total(a * np.sin(2 * np.pi * f * r * t) * np.exp(-6.9 * t / dec) for r, a, dec in ((1, 1, 1.5), (2.756, 0.32 * vel, 0.5), (5.404, 0.16 * vel, 0.2)) if f * r < 18000)
    return y * np.minimum(1, t / 0.0008) * np.clip((1.3 - t) / 0.1, 0, 1) * 0.5


def v_marimba(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(0.8)
    y = np.sin(2 * np.pi * f * t) * np.exp(-6.9 * t / 0.75) + 0.3 * vel * np.sin(2 * np.pi * 3.93 * f * t) * np.exp(-6.9 * t / 0.16) + 0.1 * vel * np.sin(2 * np.pi * min(9.2 * f, 15000) * t) * np.exp(-6.9 * t / 0.05)
    return y * np.minimum(1, t / 0.0015) * 0.7


def v_soft_lead(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.25)
    vib = f * (1 + 0.005 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.18) * 4, 0, 1))
    ph = 2 * np.pi * np.cumsum(vib) / SR
    y = np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.09 * np.sin(3 * ph)
    return y * adsr(t, 0.025, 1.5, 0.75, d, 0.22) * 0.5


def v_saw_lead(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.2)
    vib = f * (1 + 0.004 * np.sin(2 * np.pi * 5.6 * t) * np.clip((t - 0.2) * 4, 0, 1))
    y = _spread([saw(vib * r, len(t), rng.random()) for r in (1, 0.995, 1.005)])
    return _lp(y, 1500 + 2500 * vel, 24) * adsr(t, 0.012, 1.0, 0.8, d, 0.2)[:, None] * 0.6


def v_whistle(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.12)
    n = len(t)
    fr = f * (1 - 0.03 * np.exp(-t / 0.03) + 0.006 * np.sin(2 * np.pi * 5.8 * t) * np.clip((t - 0.1) * 5, 0, 1))
    y = np.sin(2 * np.pi * np.cumsum(fr) / SR)
    air = tvf(rng.standard_normal(n).astype(np.float32), SR, fr, 8, "bandpass") * 0.5
    return (y + air) * adsr(t, 0.03, 2, 0.85, d, 0.1) * 0.4


def v_drone(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 1.0)
    n = len(t)
    y = _spread([saw(f * r, n, rng.random()) for r in (1, 1.004, 0.997, 1.5)])
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 0.13 * t + rng.uniform(0, 6))
    return tvf(y.astype(np.float32), SR, 130 + 380 * lfo * (0.4 + vel), 1.3) * adsr(t, min(1.0, d * 0.4), 5, 0.9, d, 1.0)[:, None]


def b_sub(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.08)
    y = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    return np.tanh(y * 1.3) * adsr(t, 0.006, 2.5, 0.75, d, 0.07) * 0.8


def b_round(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    """Fingered electric bass."""
    y = pluck(f, d + 0.12, 0.35 + 0.4 * vel, rng, 0.55)
    t = tt(d + 0.12)
    y = y * np.where(t < d, 1, np.exp(-(t - d) / 0.03)) + 0.5 * np.sin(2 * np.pi * f * t) * adsr(t, 0.005, 1.6, 0.5, d, 0.08)
    return _lp(y, 900 + 900 * vel) * 1.1


def b_upright(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    y = pluck(f, d + 0.18, 0.3, rng, 0.75)
    t = tt(d + 0.18)
    y = y * np.where(t < d, 1, np.exp(-(t - d) / 0.04)) + 0.75 * np.sin(2 * np.pi * f * (1 + 0.012 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.55) * np.minimum(1, t / 0.008)
    return sosf(_lp(y, 1100), rbj("peak", 160, SR, 1, 3))


def b_slap(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.06)
    y = pluck(f, d + 0.06, 1.0, rng, 0.35) * 1.2 + 0.4 * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.4)
    y = tvf(y.astype(np.float32), SR, 700 + 5200 * vel * np.exp(-t / 0.09), 1.4)
    return y * np.where(t < d, 1, np.exp(-(t - d) / 0.015))


def b_saw(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.05)
    n = len(t)
    y = saw(f, n) + 0.6 * saw(f * 1.006, n, 0.4) + 0.5 * pulse(f, n, 0.45)
    y = tvf(y.astype(np.float32), SR, 160 + (500 + 1500 * vel) * np.exp(-t / 0.16), 1.6)
    return (y + 0.7 * np.sin(2 * np.pi * f * t)) * adsr(t, 0.003, 1.2, 0.8, d, 0.045) * 0.55


def b_808(f: float, d: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    t = tt(d + 0.12)
    ph = 2 * np.pi * np.cumsum(f * (1 + 1.1 * np.exp(-t / 0.014))) / SR
    y = np.tanh(np.sin(ph) * (1.6 + 1.6 * vel)) * np.exp(-t / 0.95)
    return _lp(y * adsr(t, 0.002, 9, 1, d, 0.1), 1900) * 0.85


VOICES: dict[str, Callable[[float, float, float, np.random.Generator], np.ndarray]] = {
    k[2:]: v for k, v in list(globals().items()) if k.startswith("v_") and callable(v)
} | {"bass_" + k[2:]: v for k, v in list(globals().items()) if k.startswith("b_") and callable(v)}  # fmt: skip

# --------------------------------------------------------------------------- drums


def _nz(rng: np.random.Generator, n: int, lo: float, hi: float, ch: int = 2) -> np.ndarray:
    return _lp(pass_filter(rng.standard_normal((n, ch)).astype(np.float32), SR, "highpass", lo, 12), hi)


def _st(y: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(y, np.float32)[:, None], 2, 1) if y.ndim == 1 else np.asarray(y, np.float32)


def _sat(y: np.ndarray, k: float) -> np.ndarray:
    return saturate(_st(y), SR, lambda u: np.tanh(u * k) / np.tanh(k), 2)


def d_kick(rng: np.random.Generator, base: float = 48, punch: float = 1.0, decay: float = 0.34, click: float = 0.2, drive: float = 1.5) -> np.ndarray:
    t = tt(decay * 1.25)
    y = sine(base + 95 * punch * np.exp(-t / 0.02) + 230 * punch * np.exp(-t / 0.004), len(t)) * perc(t, 0.001, decay)
    n = min(len(t), 700)
    y[:n] += _nz(rng, n, 1500, 7000, 1)[:, 0] * np.exp(-np.arange(n) / 70) * click
    return _sat(y, drive) * np.clip((t[-1] - t) / 0.02, 0, 1)[:, None].astype(np.float32)


def d_snare(rng: np.random.Generator, tone: float = 185, decay: float = 0.2, snap: float = 0.6, dark: float = 0.0, body: float = 0.7) -> np.ndarray:
    t = tt(decay * 1.5 + 0.05)
    b = sine(tone * (1 + 0.35 * np.exp(-t / 0.008)), len(t)) * perc(t, 0.0007, 0.13) + 0.5 * sine(tone * 1.81, len(t)) * perc(t, 0.0007, 0.08)
    w = _nz(rng, len(t), 900, 10500 - 6500 * dark) * (perc(t, 0.001, decay) + 0.4 * perc(t, 0.0004, 0.03))[:, None].astype(np.float32)
    return _sat(b[:, None] * body + w * snap * 0.42, 1.5)


def d_clap(rng: np.random.Generator, decay: float = 0.16) -> np.ndarray:
    t = tt(decay * 1.6 + 0.04)
    e = total(np.where(t >= o, np.exp(-(t - o) / 0.005), 0) for o in (0, 0.0095, 0.019)) * 0.8 + np.where(t >= 0.027, np.exp(-(t - 0.027) / (decay * 0.28)), 0)
    x = _nz(rng, len(t), 700, 9000)
    return (sosf(x, rbj("bandpass", 1250, SR, 1.1)) * 1.6 + x * 0.25) * (e * 0.6)[:, None].astype(np.float32)


def d_snap(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.16)
    return sosf(_nz(rng, len(t), 1200, 9000), rbj("bandpass", 2300, SR, 1.8)) * perc(t, 0.0006, 0.1)[:, None].astype(np.float32) * 2.2


def d_hat(rng: np.random.Generator, decay: float = 0.05, tone: float = 1.0) -> np.ndarray:
    t = tt(decay * 1.5)
    m = total(np.sign(np.sin(2 * np.pi * f * 1.41 * tone * t + j)) for j, f in enumerate((205.3, 304.4, 369.6, 522.7, 540, 800)))
    y = m[:, None] * 0.09 + rng.standard_normal((len(t), 2)) * 0.45
    return pass_filter(y.astype(np.float32), SR, "highpass", 7000, 24) * perc(t, 0.0004, decay)[:, None].astype(np.float32)


def d_shaker(rng: np.random.Generator, decay: float = 0.07) -> np.ndarray:
    t = tt(decay * 1.6)
    return _nz(rng, len(t), 4200, 12500) * (np.minimum(1, t / 0.014) * np.exp(-np.maximum(t - 0.014, 0) / (decay * 0.26)))[:, None].astype(np.float32) * 0.55


def d_bells(rng: np.random.Generator) -> np.ndarray:
    """Sleigh bells."""
    t = tt(0.32)
    y = np.zeros((len(t), 2))
    for _ in range(16):
        f = rng.uniform(3600, 8200)
        p = rng.uniform(0.15, 0.85)
        y += (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / rng.uniform(0.03, 0.09)) * (t >= 0))[:, None] * [np.sqrt(1 - p), np.sqrt(p)]
    return (y * 0.09).astype(np.float32)


def d_tom(rng: np.random.Generator, f: float = 105, decay: float = 0.4) -> np.ndarray:
    t = tt(decay * 1.3)
    y = sine(f * (1 + 0.5 * np.exp(-t / 0.028)), len(t)) * perc(t, 0.001, decay) + _nz(rng, len(t), 200, 2800, 1)[:, 0] * perc(t, 0.0006, 0.035) * 0.35
    return _sat(y, 1.4)


def d_taiko(rng: np.random.Generator, f: float = 66, decay: float = 0.95) -> np.ndarray:
    t = tt(decay * 1.2)
    fr = f * (1 + 0.5 * np.exp(-t / 0.03))
    y = sine(fr, len(t)) * perc(t, 0.0015, decay) + 0.45 * sine(fr * 1.59, len(t)) * perc(t, 0.0015, decay * 0.55) + 0.28 * sine(fr * 2.14, len(t)) * perc(t, 0.0015, decay * 0.35)
    y = y[:, None] * 0.7 + _nz(rng, len(t), 180, 3600) * (perc(t, 0.0008, 0.09) * 0.55)[:, None].astype(np.float32)
    return _sat(y, 1.6)


def d_crash(rng: np.random.Generator, decay: float = 2.2) -> np.ndarray:
    t = tt(decay)
    y = np.zeros((len(t), 2))
    for f in np.exp(rng.uniform(np.log(420), np.log(11500), 46)):
        p = rng.uniform(0.1, 0.9)
        y += (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-6.9 * t / (decay * (0.4 + 0.7 / (1 + f / 4000)))) * rng.uniform(0.3, 1))[:, None] * [np.sqrt(1 - p), np.sqrt(p)]
    w = pass_filter(rng.standard_normal((len(t), 2)).astype(np.float32), SR, "highpass", 3400, 12) * perc(t, 0.001, decay * 0.7)[:, None].astype(np.float32)
    return ((pass_filter(y.astype(np.float32), SR, "highpass", 450, 12) * 0.1 + w * 0.42) * np.clip((decay - t) / 0.2, 0, 1)[:, None]).astype(np.float32)


def d_ride(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.9)
    y = np.zeros((len(t), 2))
    for f in np.exp(rng.uniform(np.log(2600), np.log(11000), 22)):
        p = rng.uniform(0.3, 0.7)
        y += (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / rng.uniform(0.08, 0.3)))[:, None] * [np.sqrt(1 - p), np.sqrt(p)]
    n = pass_filter(rng.standard_normal((len(t), 2)).astype(np.float32), SR, "highpass", 6000, 12)
    return (y * 0.016 + n * (0.18 * np.exp(-t / 0.03) + 0.035 * np.exp(-t / 0.3))[:, None]).astype(np.float32) * np.clip((0.9 - t) / 0.1, 0, 1)[:, None].astype(np.float32)


def d_rim(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.07)
    y = total(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in ((1720, 0.7, 0.007), (2510, 0.5, 0.005), (470, 0.6, 0.01)))
    return _st(y * np.minimum(1, t / 0.0004))


def d_conga(rng: np.random.Generator, f: float = 210) -> np.ndarray:
    t = tt(0.3)
    return _st(sine(f * (1 + 0.12 * np.exp(-t / 0.01)), len(t)) * perc(t, 0.0008, 0.24) + _nz(rng, len(t), 400, 3500, 1)[:, 0] * perc(t, 0.0005, 0.02) * 0.4)


def d_stomp(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.3)
    return _sat(sine(62 * (1 + 0.7 * np.exp(-t / 0.014)), len(t))[:, None] * perc(t, 0.002, 0.24)[:, None] + _nz(rng, len(t), 90, 1300) * perc(t, 0.002, 0.07)[:, None].astype(np.float32) * 0.5, 1.4)


def d_click(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.03)
    return _st(np.sin(2 * np.pi * 3100 * t) * np.exp(-t / 0.0025) * 0.6 + np.sin(2 * np.pi * 1450 * t) * np.exp(-t / 0.004) * 0.4)


Drum = Callable[[np.random.Generator], np.ndarray]
KITS: dict[str, dict[str, Drum]] = {
    "dusty": {"k": lambda r: _lp(d_kick(r, 52, 0.7, 0.26, 0.1, 1.8), 3200), "s": lambda r: _lp(d_snare(r, 172, 0.17, 0.55, 0.55), 5200), "h": lambda r: _lp(d_hat(r, 0.04), 9500) * 0.8, "o": lambda r: d_hat(r, 0.2) * 0.6, "r": d_rim},
    "trap": {"k": lambda r: d_kick(r, 46, 1.2, 0.26, 0.3, 2), "s": lambda r: d_snare(r, 205, 0.19, 0.8), "c": lambda r: d_clap(r, 0.2), "h": lambda r: d_hat(r, 0.032, 1.15), "o": lambda r: d_hat(r, 0.26, 1.1), "r": d_rim},
    "house": {"k": lambda r: d_kick(r, 49, 1.0, 0.3, 0.25, 2.2), "c": lambda r: d_clap(r, 0.19), "s": lambda r: d_snare(r, 195, 0.15, 0.7), "h": lambda r: d_hat(r, 0.035), "o": lambda r: d_hat(r, 0.16), "x": d_shaker, "r": d_rim, "g": d_conga},
    "pop": {"k": lambda r: d_kick(r, 52, 0.9, 0.27, 0.25, 1.7), "s": lambda r: d_snare(r, 200, 0.18, 0.75), "c": d_clap, "h": d_hat, "o": lambda r: d_hat(r, 0.2), "x": d_shaker, "n": d_snap, "t": d_tom},
    "retro": {"k": lambda r: d_kick(r, 50, 0.9, 0.3, 0.3, 1.8), "s": lambda r: _gated(d_snare(r, 168, 0.3, 0.8, 0.15, 0.9)), "c": lambda r: d_clap(r, 0.25), "h": lambda r: d_hat(r, 0.045), "o": lambda r: d_hat(r, 0.24), "t": lambda r: _gated(d_tom(r, 92, 0.5))},
    "epic": {"k": lambda r: d_taiko(r, 56, 1.1), "s": lambda r: d_snare(r, 150, 0.3, 0.6, 0.35, 0.9), "t": lambda r: d_taiko(r, 84, 0.7), "h": lambda r: d_shaker(r, 0.05), "r": lambda r: d_taiko(r, 118, 0.4), "o": lambda r: d_shaker(r, 0.12)},
    "folk": {"k": d_stomp, "s": lambda r: d_clap(r, 0.13), "x": d_shaker, "h": d_shaker, "n": d_snap, "o": lambda r: d_shaker(r, 0.13)},
    "funk": {"k": lambda r: d_kick(r, 58, 0.7, 0.2, 0.3, 1.6), "s": lambda r: d_snare(r, 215, 0.14, 0.7), "h": lambda r: d_hat(r, 0.035), "o": lambda r: d_hat(r, 0.17), "g": d_conga, "t": lambda r: d_tom(r, 130, 0.3), "r": d_rim},
    "jazz": {"k": lambda r: _lp(d_kick(r, 60, 0.4, 0.22, 0.05, 1.1), 1800), "s": lambda r: d_brush(r), "h": lambda r: d_hat(r, 0.05) * 0.6, "o": d_ride, "r": d_rim},
    "minimal": {"k": lambda r: d_kick(r, 50, 0.7, 0.24, 0.12, 1.4), "c": lambda r: d_clap(r, 0.12), "s": d_rim, "h": lambda r: d_hat(r, 0.022), "o": lambda r: d_hat(r, 0.1), "r": d_click, "g": lambda r: d_conga(r, 280)},
    "holiday": {"k": lambda r: d_kick(r, 56, 0.6, 0.24, 0.1, 1.3), "s": lambda r: d_brush(r), "h": d_bells, "o": d_bells, "x": d_bells},
}  # fmt: skip


def d_brush(rng: np.random.Generator) -> np.ndarray:
    t = tt(0.26)
    return _nz(rng, len(t), 900, 7500) * (np.minimum(1, t / 0.006) * np.exp(-t / 0.055))[:, None].astype(np.float32) * 0.6 + _st(sine(190, len(t)) * perc(t, 0.001, 0.09) * 0.25)


def _gated(x: np.ndarray) -> np.ndarray:
    """Eighties gated room."""
    n = int(0.3 * SR)
    y = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))
    wet = convolve(y, make_ir("bright_chamber", SR, 1.6))
    e = np.clip((n - np.arange(len(y))) / (0.03 * SR), 0, 1)[:, None].astype(np.float32)
    return y + wet * 0.55 * e


# --------------------------------------------------------------------------- harmony

QUAL = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "7": (0, 4, 7, 10), "maj9": (0, 4, 7, 11, 14), "m9": (0, 3, 7, 10, 14), "add9": (0, 4, 7, 14), "madd9": (0, 3, 7, 14),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7sus": (0, 5, 7, 10), "9": (0, 4, 7, 10, 14), "13": (0, 4, 10, 14, 21), "6": (0, 4, 7, 9), "dim": (0, 3, 6), "m7b5": (0, 3, 6, 10), "5": (0, 7), "m6": (0, 3, 7, 9),
}  # fmt: skip
KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
FLATS = {"Db": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11, "E#": 5, "Fb": 4, "B#": 0}
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)

Chord = tuple[int, str]


def parse_key(key: str) -> tuple[int, str | None]:
    """'F# minor', 'Bbm', 'C' -> pitch class and mode."""
    k = key.strip().replace("♯", "#").replace("♭", "b")
    name = k[:1].upper() + (k[1] if len(k) > 1 and k[1] in "#b" else "")
    rest = k[len(name) :].strip().lower()
    pc = KEYS.index(name) if name in KEYS else FLATS.get(name)
    mode = {"": None, "m": "minor", "min": "minor", "minor": "minor", "maj": "major", "major": "major"}.get(rest, "?")
    if pc is None or mode == "?":
        raise UserError(f"Unknown key {key!r}", "Write it like C, F#m, Bb major or D minor.")
    return pc, mode


def voicing(root: int, qual: str, center: float, prev: list[int] | None, size: int = 4) -> list[int]:
    """Notes of a chord close to ``center``, chosen so each voice moves as little as possible from the last chord."""
    ivs = list(QUAL[qual])
    for drop in (7, 0):  # too many notes: the fifth goes first, then the root, which the bass has anyway
        if len(ivs) > size and drop in ivs:
            ivs.remove(drop)
    pcs = [(root + i) % 12 for i in ivs]
    best, score = None, 1e9
    lo = int(center) - 13
    base = sorted(p + 12 * ((lo - p) // 12 + 1) for p in pcs)
    shapes = []
    for rot in range(len(base)):
        v = sorted(n + (12 if i < rot else 0) for i, n in enumerate(base))
        shapes += [v, [n + 12 for n in v]]
        if len(v) >= 4:  # open up close clusters: second or third voice from the top goes down an octave
            for k in (2, 3):
                w = sorted([*v[:-k], v[-k] - 12, *v[len(v) - k + 1 :]])
                shapes += [w, [n + 12 for n in w]]
    for v in shapes:
        gaps = np.diff(v) if len(v) > 1 else np.array([12])
        if gaps.min() < 1:
            continue
        c = abs(np.mean(v) - center) * (0.55 if prev else 1.5)
        c += 1.3 * float((gaps == 2).sum()) + 3.5 * float((gaps == 1).sum()) + 3 * float(gaps[0] < 3) + 2 * max(0, v[-1] - v[0] - 17) + 2 * max(0, 7 - (v[-1] - v[0]))
        if prev:
            c += sum(min(abs(a - b) for b in prev) for a in v) * 0.8
        if c < score:
            best, score = v, c
    return best or base


# --------------------------------------------------------------------------- styles


@dataclass
class Layer:
    """One instrument part. ``play`` names the way it plays; ``on`` is the section energy it needs."""

    play: str
    voice: str
    gain: float  # dB
    on: float = 0.0
    off: float = 9.0
    center: float = 60
    pattern: Any = None
    pan: float = 0.0
    rev: float = 0.2
    dly: float = 0.0
    duck: float = 0.0
    human: float = 0.004
    low: float = 0.0  # high-pass, Hz
    length: float = 0.9
    seed: int = 0


@dataclass
class Style:
    name: str
    desc: str
    bpm: tuple[int, int]
    mode: str
    progs: list[list[Chord]]
    layers: list[Layer]
    kit: str = ""
    drums: dict[str, list[str]] = field(default_factory=dict)  # drum -> pattern per level: light, full
    drum_gain: float = 0.0
    drum_on: float = 0.55
    swing: float = 0.0
    end: Chord = (0, "maj")
    cadence: Chord | None = None
    space: str = "small_hall"
    space_wet: float = 1.0
    per_bar: float = 1.0  # chords per bar
    tags: str = ""
    fill: str = "snare"  # snare, tom, none
    build: bool = True  # noise swell into the main part
    tone: tuple[float, float] = (0.0, 0.0)  # low shelf, high shelf dB
    grit: float = 0.0  # tape wobble and dust
    crash: float = -14.0


L = Layer
# Rhythm letters over sixteen steps: X accent, x normal, o soft, . rest, - hold
STYLES: dict[str, Style] = {
    "lofi": Style("Lo-fi beats", "Dusty drums, warm electric piano, sleepy bass", (70, 84), "major", [[(2, "m9"), (7, "13"), (0, "maj9"), (9, "m7")], [(5, "maj9"), (4, "m7"), (2, "m9"), (0, "maj7")], [(0, "maj9"), (9, "m9"), (5, "maj7"), (7, "7sus")]], [
        L("comp", "epiano", -4, center=63, pattern=["X-------..x-----", "X-----x---------"], rev=0.25, dly=0.06, human=0.012),
        L("pad", "warm", -17, 0.5, center=60, rev=0.4), L("bass", "bass_sub", -4, 0.45, center=38, pattern=["X-----x-..x-----", "X---..x-x-----o-"], rev=0.0, human=0.008),
        L("lead", "bell", -17, 0.85, center=78, pattern="sparse", rev=0.5, dly=0.35), L("arp", "guitar", -14, 0.75, center=67, pattern="..x...x...x..x..", rev=0.3, dly=0.2, pan=-0.35, human=0.012),
    ], "dusty", {"k": ["X.......x.......", "X......x..x....."], "s": ["....X.......X...", "....X..o....X..o"], "h": ["x.x.x.x.x.x.x.x.", "x.xox.x.x.xox.xo"]}, -2, 0.55, 0.3, (0, "maj9"), (7, "13"), "living_room", 0.9, tags="study chill relax hip hop beats", fill="none", build=False, tone=(1.5, -5), grit=0.8, crash=-40),
    "corporate_uplifting": Style("Corporate uplifting", "Bright muted guitars, piano and claps: progress and optimism", (112, 122), "major", [[(0, "add9"), (7, "maj"), (9, "m7"), (5, "add9")], [(5, "add9"), (0, "maj"), (7, "sus4"), (9, "m7")], [(9, "m7"), (5, "add9"), (0, "maj"), (7, "maj")]], [
        L("arp", "muted", -8, center=67, pattern="x.x.x.xxx.x.x.xx", rev=0.2, dly=0.18, pan=-0.4), L("arp", "muted", -11, 0.5, center=72, pattern="..x.x..x..x.x..x", rev=0.25, dly=0.2, pan=0.45, seed=3),
        L("comp", "piano", -7, 0.3, center=64, pattern=["X-------x-------", "X-----x-----x---"], rev=0.3), L("pad", "pad", -14, 0.45, center=62, rev=0.4, duck=0.25), L("bass", "bass_round", -6, 0.55, center=40, pattern=["X-------x-------", "X.x.x.x.x.x.x.x."]),
        L("lead", "glock", -16, 0.9, center=81, pattern="hook", rev=0.4, dly=0.2), L("pad", "strings", -14, 0.85, center=72, rev=0.45),
    ], "pop", {"k": ["X.......X.......", "X...X...X...X..."], "c": ["....x.......x...", "....X.......X..."], "h": ["..x...x...x...x.", "x.x.x.x.x.x.x.x."], "x": ["", "xoxoxoxoxoxoxoxo"]}, -5, 0.6, 0.0, (0, "add9"), (7, "sus4"), tags="business presentation startup motivational positive advert", tone=(0, 1.5)),
    "cinematic_ambient": Style("Cinematic ambient", "Slow, wide pads and a lonely piano", (60, 72), "major", [[(0, "add9"), (4, "m7"), (5, "maj7"), (5, "maj7")], [(9, "madd9"), (5, "maj7"), (0, "add9"), (7, "sus4")], [(5, "maj9"), (0, "add9"), (9, "m7"), (7, "sus4")]], [
        L("pad", "warm", -5, center=57, rev=0.7), L("pad", "strings", -10, 0.45, center=67, rev=0.7), L("lead", "felt", -8, 0.0, center=74, pattern="sparse", rev=0.75, dly=0.35, human=0.02),
        L("bass", "bass_sub", -10, 0.4, center=36, pattern=["X---------------", "X---------------"]), L("arp", "bell", -19, 0.7, center=76, pattern="x.....x.....x...", rev=0.8, dly=0.4, human=0.015), L("pad", "choir", -15, 0.9, center=69, rev=0.8),
    ], space="cathedral", space_wet=0.55, end=(0, "add9"), cadence=(5, "maj7"), per_bar=0.5, tags="emotional space nature drone atmospheric calm", fill="none", tone=(0.5, 0), crash=-30),
    "cinematic_tension": Style("Cinematic tension", "Pulsing low strings, ticking and a growing drone", (92, 104), "minor", [[(0, "min"), (0, "min"), (8, "maj"), (7, "sus4")], [(0, "madd9"), (1, "maj"), (0, "min"), (10, "min")], [(0, "min"), (6, "dim"), (5, "min"), (7, "sus4")]], [
        L("drone", "drone", -8, center=36, rev=0.4), L("pulse", "spicc", -8, 0.4, center=50, pattern=["x.x.x.x.x.x.x.x.", "X.xxx.xxX.xxx.xx"], rev=0.35, dly=0.1), L("pad", "strings", -12, 0.55, center=62, rev=0.55),
        L("arp", "synpluck", -17, 0.3, center=72, pattern="x..x..x..x..x.x.", rev=0.5, dly=0.35, pan=0.3), L("bass", "bass_saw", -11, 0.8, center=36, pattern=["X-------------..", "X.x.x.x.X.x.x.x."]), L("pad", "brass", -13, 1.05, center=53, rev=0.4),
    ], "epic", {"k": ["X...............", "X.......x..x...."], "r": ["", "..x...x...x..xx."], "h": ["x...x...x...x...", "x.x.x.x.x.x.x.x."]}, -7, 0.55, 0.0, (0, "min"), (7, "sus4"), "concert_hall", 1.0, tags="thriller suspense crime investigation dark", fill="tom", tone=(1, -1)),
    "epic": Style("Epic orchestral", "Taikos, brass, choir and racing strings", (128, 142), "minor", [[(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")], [(0, "min"), (5, "min"), (8, "maj"), (7, "maj")], [(0, "min"), (10, "maj"), (8, "maj"), (10, "sus4")]], [
        L("pulse", "spicc", -8, 0.0, center=55, pattern=["x.x.x.x.x.x.x.x.", "XxxxXxxxXxxxXxxx"], rev=0.35), L("pad", "strings", -9, 0.3, center=64, rev=0.5), L("pad", "brass", -9, 0.85, center=55, rev=0.4), L("pad", "choir", -11, 0.8, center=69, rev=0.6),
        L("bass", "bass_saw", -11, 0.6, center=36, pattern=["X-------X-------", "X-----x-X---x---"]), L("lead", "brass", -10, 0.95, center=69, pattern="heroic", rev=0.45), L("drone", "drone", -15, center=36, rev=0.4),
    ], "epic", {"k": ["X.......x.......", "X..x..x.X..x..x."], "t": ["", "....x.x.....x.xx"], "s": ["", "........X......."], "r": ["", "..x...x...x...x."]}, -3, 0.55, 0.0, (0, "min"), (7, "maj"), "concert_hall", 1.0, tags="trailer battle heroic orchestra powerful game", fill="tom", tone=(0, 1), crash=-9),
    "trap": Style("Trap", "Long 808s, rolling hats and a dark bell line", (136, 148), "minor", [[(0, "min"), (0, "min"), (8, "maj"), (7, "min")], [(0, "madd9"), (8, "maj7"), (5, "m7"), (7, "min")], [(0, "min"), (1, "maj"), (0, "min"), (10, "min")]], [
        L("arp", "bell", -9, center=74, pattern="x.....x...x...x.", rev=0.4, dly=0.3), L("pad", "warm", -13, 0.0, center=60, rev=0.4), L("bass", "bass_808", -2, 0.6, center=35, pattern=["X---------------", "X-----..x-----x-"], human=0.0),
        L("lead", "soft_lead", -15, 0.9, center=76, pattern="sparse", rev=0.4, dly=0.3), L("pad", "choir", -17, 0.7, center=65, rev=0.5),
    ], "trap", {"k": ["X...............", "X.....x...x....."], "c": ["........X.......", "........X......."], "h": ["x.x.x.x.x.x.x.x.", "x.x.x.xxx.x.xTx."], "o": ["", "..............x."]}, -3, 0.55, 0.0, (0, "min"), (7, "min"), "chamber", 0.8, tags="hip hop rap dark beat urban 808", fill="hat", tone=(2, 0)),
    "house": Style("House", "Four on the floor, offbeat chords and a rolling bass", (121, 126), "minor", [[(0, "m7"), (8, "maj7"), (3, "maj7"), (10, "7")], [(0, "m9"), (5, "m7"), (8, "maj7"), (7, "m7")], [(5, "m9"), (0, "m7"), (8, "maj9"), (10, "7sus")]], [
        L("comp", "supersaw", -11, 0.35, center=64, pattern=["..X...X...X...X.", "..X..X..X.X..X.."], rev=0.3, dly=0.15, duck=0.5, human=0.0, length=0.55, low=220), L("comp", "epiano", -9, center=62, pattern=["X--x--x---x--x--", "X--x--x---x--x--"], rev=0.3, dly=0.1, duck=0.35),
        L("bass", "bass_saw", -6, 0.55, center=38, pattern=["..x...x...x...x.", "..x.x.x..xx...xo"], duck=0.5, human=0.0), L("pad", "pad", -13, 0.3, center=67, rev=0.4, duck=0.7), L("arp", "synpluck", -15, 0.85, center=76, pattern="x..x..x..x..x...", rev=0.35, dly=0.35),
    ], "house", {"k": ["X...X...X...X...", "X...X...X...X..."], "c": ["", "....X.......X..."], "o": ["", "..x...x...x...x."], "h": ["..x...x...x...x.", "xoxoxoxoxoxoxoxo"], "x": ["xoxoxoxoxoxoxoxo", "xoxoxoxoxoxoxoxo"]}, -3, 0.5, 0.06, (0, "m9"), (7, "m7"), "chamber", 0.8, tags="dance club edm deep fashion", fill="snare", tone=(1.5, 1)),
    "synthwave": Style("Synthwave", "Gated snare, arpeggiated bass, neon leads", (88, 104), "minor", [[(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")], [(0, "min"), (10, "maj"), (8, "maj"), (10, "sus4")], [(8, "maj7"), (10, "maj"), (0, "m7"), (0, "m7")]], [
        L("bass", "bass_saw", -4, center=38, pattern=["x.x.x.x.x.x.x.x.", "xxxxxxxxxxxxxxxx"], human=0.0, duck=0.25), L("pad", "pad", -7, center=62, rev=0.45, duck=0.3), L("arp", "synpluck", -13, 0.4, center=74, pattern="xxxxxxxxxxxxxxxx", rev=0.35, dly=0.35, pan=0.25, human=0.0),
        L("lead", "saw_lead", -13, 0.9, center=74, pattern="hook", rev=0.45, dly=0.35), L("pad", "supersaw", -19, 0.85, center=67, rev=0.4, duck=0.3, low=250),
    ], "retro", {"k": ["X.......X.......", "X.......X.x....."], "s": ["", "....X.......X..."], "h": ["x.x.x.x.x.x.x.x.", "x.x.x.x.x.x.x.x."], "o": ["", "..............x."]}, -3, 0.5, 0.0, (0, "min"), (10, "maj"), "small_hall", 1.0, tags="80s retro neon outrun drive", fill="tom", tone=(1, 1)),
    "acoustic_folk": Style("Acoustic folk", "Strummed guitar, stomps and claps", (96, 112), "major", [[(0, "maj"), (5, "add9"), (0, "maj"), (7, "sus4")], [(0, "add9"), (7, "maj"), (9, "m7"), (5, "add9")], [(5, "maj"), (0, "maj"), (7, "maj"), (0, "maj")]], [
        L("strum", "guitar", -5, center=57, pattern=["D...D.U...U.D.U.", "D.DUD.DU.UD.DUDU"], rev=0.18, pan=-0.25, human=0.006), L("arp", "guitar", -9, 0.0, center=69, pattern="x.x.x.x.x.x.x.x.", rev=0.25, pan=0.4, human=0.008), L("bass", "bass_upright", -6, 0.5, center=40, pattern=["X-------x-------", "X-----x-x-----x-"]),
        L("lead", "whistle", -17, 0.9, center=79, pattern="hook", rev=0.35, dly=0.12), L("comp", "piano", -13, 0.7, center=64, pattern=["X---------------", "X-------X-------"], rev=0.3),
    ], "folk", {"k": ["X.......X.......", "X.......X..x...."], "s": ["", "....X.......X..."], "x": ["", "xoxoxoxoxoxoxoxo"]}, -5, 0.6, 0.08, (0, "maj"), (7, "maj"), "living_room", 1.0, tags="guitar campfire travel warm indie organic", fill="none", build=False),
    "funk": Style("Funk", "Slap bass, clavinet and tight drums", (100, 112), "major", [[(0, "9"), (0, "9"), (5, "9"), (0, "9")], [(2, "m7"), (7, "9"), (2, "m7"), (7, "13")], [(0, "9"), (3, "9"), (5, "9"), (0, "9")]], [
        L("bass", "bass_slap", -3, center=40, pattern=["X..x..x.X.....x.", "X..x..o8x.x8..xo"], human=0.004), L("comp", "clav", -11, 0.35, center=62, pattern=["..x..x....x..x..", ".xx..xx..xx..x.x"], rev=0.12, pan=0.35, length=0.4), L("comp", "epiano", -12, 0.0, center=64, pattern=["X-----x---------", "X-----x---x-----"], rev=0.2, pan=-0.2),
        L("comp", "brass", -12, 0.95, center=67, pattern=["..............XX", "..X...........XX"], rev=0.25, length=0.5), L("strum", "muted", -13, 0.6, center=67, pattern=["..D...D...D...D.", "D.UDU.D.D.UDU.DU"], rev=0.12, pan=-0.45, length=0.2),
    ], "funk", {"k": ["X.....x...x.....", "X..x..x...x..x.."], "s": ["....X.......X...", "....X..o.o..X..o"], "h": ["x.x.x.x.x.x.x.x.", "xxxxxxxxxxxxxx.x"], "o": ["", "..............x."], "g": ["", "..x..xx...x..xx."]}, -3, 0.35, 0.12, (0, "9"), (7, "13"), "drum_room", 0.8, tags="groove slap disco fun sport party", fill="snare", build=False, tone=(1, 1)),
    "chillhop": Style("Chillhop", "Jazzy guitar chords over a laid-back beat", (84, 94), "minor", [[(5, "m9"), (10, "13"), (3, "maj9"), (8, "maj7")], [(0, "m9"), (5, "m7"), (8, "maj7"), (7, "7")], [(8, "maj9"), (7, "m7"), (5, "m9"), (0, "m7")]], [
        L("strum", "guitar", -6, center=62, pattern=["D.....D...U.....", "D..U..D...U..D.."], rev=0.25, pan=-0.3, human=0.012), L("comp", "epiano", -10, 0.4, center=65, pattern=["X---------x-----", "X------x--x-----"], rev=0.3, dly=0.08, pan=0.25), L("bass", "bass_round", -4, 0.45, center=39, pattern=["X-----x---x-----", "X--x..x-..x-x-o-"]),
        L("lead", "soft_lead", -16, 0.85, center=75, pattern="jazzy", rev=0.35, dly=0.25), L("pad", "warm", -18, 0.6, center=60, rev=0.4),
    ], "dusty", {"k": ["X.......x.......", "X..x....x.x....."], "s": ["....X.......X...", "....X..o....X.o."], "h": ["x.x.x.x.x.x.x.x.", "xox.xoxxxox.xox."], "o": ["", "......x........."]}, -2, 0.5, 0.26, (0, "m9"), (7, "7"), "living_room", 1.0, tags="jazz hop coffee cafe laid back", fill="none", build=False, tone=(1.5, -2), grit=0.4, crash=-40),
    "documentary": Style("Documentary", "Curious piano figure, soft strings, light pulse", (92, 104), "major", [[(0, "add9"), (9, "m7"), (5, "add9"), (7, "sus4")], [(9, "m7"), (0, "maj7"), (5, "maj7"), (0, "add9")], [(2, "m7"), (5, "add9"), (0, "maj"), (7, "sus4")]], [
        L("arp", "piano", -6, center=67, pattern="x..x..x.x..x..x.", rev=0.4, dly=0.1, human=0.006), L("pad", "strings", -12, 0.4, center=62, rev=0.5), L("pulse", "spicc", -15, 0.75, center=60, pattern=["x.x.x.x.x.x.x.x.", "x.xxx.xxx.xxx.xx"], rev=0.35), L("bass", "bass_sub", -9, 0.5, center=38, pattern=["X---------------", "X-------X-------"]),
        L("arp", "marimba", -15, 0.6, center=72, pattern="..x...x..x....x.", rev=0.35, dly=0.2, pan=0.4, seed=5), L("lead", "soft_lead", -18, 0.95, center=76, pattern="sparse", rev=0.5, dly=0.2),
    ], "minimal", {"k": ["", "X.......x......."], "h": ["", "..x...x...x...x."], "r": ["", "......x.....x..."]}, -10, 0.8, 0.0, (0, "add9"), (7, "sus4"), "concert_hall", 0.8, tags="science nature story explainer curious education", fill="none"),
    "hopeful_piano": Style("Hopeful piano", "Tender piano that opens up with strings", (72, 84), "major", [[(0, "add9"), (7, "maj"), (9, "m7"), (5, "add9")], [(5, "maj7"), (7, "maj"), (4, "m7"), (9, "m7")], [(9, "m7"), (5, "add9"), (0, "add9"), (7, "sus4")]], [
        L("arp", "piano", -4, center=62, pattern="x.x.x.x.x.x.x.x.", rev=0.4, human=0.009), L("lead", "piano", -6, 0.3, center=77, pattern="lyrical", rev=0.45, dly=0.08, human=0.009), L("pad", "strings", -10, 0.55, center=65, rev=0.55), L("bass", "piano", -9, 0.0, center=41, pattern=["X---------------", "X-------X-------"], rev=0.3, human=0.006),
        L("pad", "warm", -15, 0.4, center=60, rev=0.5), L("pad", "strings", -13, 0.9, center=76, rev=0.6), L("bass", "bass_sub", -15, 0.75, center=36, pattern=["X---------------", "X---------------"]),
    ], space="concert_hall", end=(0, "add9"), cadence=(7, "sus4"), tags="emotional inspiring wedding charity heartfelt", fill="none", crash=-24),
    "kids_fun": Style("Kids fun", "Ukulele, glockenspiel, whistle and claps", (116, 128), "major", [[(0, "maj"), (5, "maj"), (7, "maj"), (0, "maj")], [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")], [(5, "maj"), (0, "maj"), (7, "7"), (0, "maj")]], [
        L("strum", "uke", -4, center=66, pattern=["D...D...D.U.D.U.", "D..UD.DUD..UD.DU"], rev=0.15, pan=-0.3), L("arp", "glock", -14, 0.3, center=84, pattern="x...x...x.x.x...", rev=0.3, dly=0.1, pan=0.35), L("bass", "bass_upright", -5, 0.45, center=43, pattern=["X---....5---....", "X---x---5---x---"]),
        L("lead", "whistle", -11, 0.7, center=81, pattern="hook", rev=0.25), L("comp", "marimba", -12, 0.6, center=69, pattern=["....x.......x...", "..x...x...x...x."], rev=0.2, pan=0.2),
    ], "folk", {"k": ["X.......X.......", "X.......X......."], "s": ["", "....X.......X..."], "n": ["....x.......x...", ""], "x": ["", "x.xox.xox.xox.xo"]}, -5, 0.45, 0.12, (0, "maj"), (7, "7"), "living_room", 1.0, tags="children happy playful ukulele cartoon cute family", fill="none", build=False, tone=(0, 1)),
    "tech_minimal": Style("Tech minimal", "Clean plucks, clicks and a steady pulse", (108, 118), "minor", [[(0, "m7"), (0, "m7"), (8, "maj7"), (8, "maj7")], [(0, "madd9"), (3, "maj7"), (8, "maj7"), (10, "sus2")], [(5, "m7"), (8, "maj7"), (0, "m7"), (0, "m7")]], [
        L("arp", "synpluck", -7, center=72, pattern="x..x.x..x..x.x..", rev=0.3, dly=0.35, human=0.0), L("arp", "tropic", -13, 0.5, center=79, pattern="..x...x..x...x..", rev=0.35, dly=0.3, pan=0.4, human=0.0, seed=7), L("pad", "warm", -11, 0.25, center=60, rev=0.4, duck=0.35),
        L("bass", "bass_sub", -5, 0.45, center=38, pattern=["X-----x---------", "X..x..x.X..x..x."], human=0.0, duck=0.2), L("pulse", "tropic", -17, 0.75, center=60, pattern=["x.x.x.x.x.x.x.x.", "xxxxxxxxxxxxxxxx"], rev=0.2, pan=-0.35, human=0.0),
    ], "minimal", {"k": ["X.......X.......", "X...X...X...X..."], "c": ["", "....x.......x..."], "h": ["..x...x...x...x.", "..x.x.x...x.x.xx"], "r": ["", "...x..x....x..x."]}, -5, 0.5, 0.0, (0, "m7"), (10, "sus2"), "chamber", 0.8, tags="technology product app software clean modern data", fill="none", tone=(0.5, 1)),
    "vlog_pop": Style("Vlog pop", "Sunny tropical plucks, snaps and a bouncy bass", (100, 112), "major", [[(5, "maj7"), (7, "maj"), (9, "m7"), (0, "add9")], [(0, "add9"), (7, "maj"), (9, "m7"), (5, "add9")], [(9, "m7"), (5, "maj7"), (0, "add9"), (7, "maj")]], [
        L("arp", "tropic", -5, center=72, pattern="x..x..x.x..x..x.", rev=0.3, dly=0.22, human=0.002), L("comp", "supersaw", -16, 0.8, center=65, pattern=["X-----x---------", "X--X--X---X--X--"], rev=0.3, duck=0.5, low=250, length=0.7), L("pad", "pad", -13, 0.25, center=62, rev=0.4, duck=0.45),
        L("bass", "bass_sub", -4, 0.5, center=40, pattern=["X-----x---x-----", "X--x--x-..x-x---"], duck=0.2, human=0.0), L("lead", "tropic", -11, 0.85, center=79, pattern="hook", rev=0.35, dly=0.25), L("strum", "guitar", -14, 0.4, center=62, pattern=["D.......D.U.....", "D..U..D.D.U...U."], rev=0.2, pan=-0.4),
    ], "pop", {"k": ["X.......X.......", "X...X...X...X..."], "n": ["....x.......x...", "....X.......X..."], "c": ["", "....x.......x..."], "x": ["", "xoxoxoxoxoxoxoxo"], "o": ["", "..x...x...x...x."]}, -4, 0.45, 0.08, (0, "add9"), (7, "maj"), tags="travel summer lifestyle youtube happy tropical", tone=(1, 1.5)),
    "action": Style("Action", "Fast strings, big drums and distorted bass", (140, 156), "minor", [[(0, "min"), (0, "min"), (8, "maj"), (10, "maj")], [(0, "min"), (3, "maj"), (5, "min"), (7, "maj")], [(0, "5"), (1, "maj"), (0, "5"), (10, "min")]], [
        L("pulse", "spicc", -7, center=57, pattern=["X.xxX.xxX.xxX.xx", "XxxXxxXxxXxxXxXx"], rev=0.25), L("bass", "bass_saw", -5, 0.3, center=36, pattern=["X.x.x.x.X.x.x.x.", "XxxXxxXxxXxxXxXx"], human=0.0, duck=0.2), L("pad", "brass", -9, 0.75, center=55, rev=0.35), L("pad", "supersaw", -17, 0.9, center=62, rev=0.3, low=200),
        L("lead", "brass", -11, 1.0, center=67, pattern="heroic", rev=0.35), L("arp", "synpluck", -15, 0.6, center=74, pattern="xxxxxxxxxxxxxxxx", rev=0.3, dly=0.2, pan=0.35, human=0.0),
    ], "epic", {"k": ["X.......X.......", "X..x..X..x..X.x."], "s": ["", "....X.......X..."], "t": ["", "..x..x..x..x..xx"], "h": ["x.x.x.x.x.x.x.x.", "xxxxxxxxxxxxxxxx"]}, -2, 0.5, 0.0, (0, "min"), (7, "maj"), "concert_hall", 0.7, tags="chase sport trailer fight racing intense", fill="tom", tone=(1, 1), crash=-9),
    "holiday": Style("Holiday", "Sleigh bells, glockenspiel and warm strings", (108, 120), "major", [[(0, "maj"), (9, "m7"), (2, "m7"), (7, "7")], [(0, "maj"), (5, "maj"), (0, "maj"), (7, "7")], [(5, "maj7"), (0, "6"), (2, "7"), (7, "7sus")]], [
        L("arp", "glock", -10, center=81, pattern="x...x.x.x...x.x.", rev=0.35, dly=0.08, pan=0.25), L("comp", "piano", -6, center=65, pattern=["X---....x---....", "X---x---X---x---"], rev=0.3), L("pad", "strings", -10, 0.4, center=67, rev=0.45), L("bass", "bass_upright", -5, 0.4, center=41, pattern=["X-------5-------", "X---3---5---6---"]),
        L("lead", "bell", -11, 0.75, center=79, pattern="hook", rev=0.4), L("pad", "choir", -15, 0.9, center=69, rev=0.5),
    ], "holiday", {"h": ["X.x.X.x.X.x.X.x.", "XoxoXoxoXoxoXoxo"], "k": ["", "X.......X......."], "s": ["", "....x.......x..."]}, -6, 0.3, 0.16, (0, "6"), (7, "7sus"), "concert_hall", 0.8, tags="christmas winter xmas festive snow santa", fill="none", build=False),
    "jazz_lounge": Style("Jazz lounge", "Brushes, walking bass and piano voicings", (104, 126), "major", [[(2, "m9"), (7, "13"), (0, "maj9"), (9, "7")], [(0, "maj9"), (9, "7"), (2, "m9"), (7, "13")], [(4, "m7"), (9, "7"), (2, "m9"), (7, "13")]], [
        L("comp", "piano", -6, center=64, pattern=["X--.......x-....", "..x...X-....x-.."], rev=0.25, human=0.012), L("bass", "bass_upright", -7, 0.0, center=42, pattern="walk", human=0.006), L("lead", "piano", -9, 0.75, center=77, pattern="jazzy", rev=0.3, human=0.012), L("comp", "guitar", -15, 0.5, center=62, pattern=["X.......X.......", "x...X...x...X..."], rev=0.15, pan=-0.35, length=0.3),
    ], "jazz", {"o": ["X...x..xX...x..x", "X...x..xX...x..x"], "h": ["....x.......x...", "....x.......x..."], "s": ["", "......o.......o."], "k": ["", "o.......o......."]}, -6, 0.3, 0.33, (0, "maj9"), (7, "13"), "living_room", 1.0, tags="swing cafe restaurant elegant piano bar", fill="none", build=False, tone=(1, -1), crash=-30),
    "boom_bap": Style("Boom bap", "Hard-hitting nineties hip hop with piano loops", (86, 96), "minor", [[(0, "m7"), (8, "maj7"), (5, "m7"), (7, "7")], [(0, "m9"), (0, "m9"), (5, "m9"), (7, "7")]], [
        L("comp", "piano", -6, center=62, pattern=["X--x--....x-....", "X--x--....x-..x-"], rev=0.2, human=0.006), L("bass", "bass_round", -5, 0.4, center=38, pattern=["X--...x-..x-....", "X--x..x-..x-..xo"]), L("pad", "strings", -16, 0.6, center=67, rev=0.35), L("arp", "bell", -17, 0.8, center=77, pattern="..x.....x..x....", rev=0.35, dly=0.25),
    ], "funk", {"k": ["X.......x.x.....", "X..x....x.x....."], "s": ["....X.......X...", "....X..o....X..o"], "h": ["x.x.x.x.x.x.x.x.", "x.xox.x.x.xox.x."]}, -1, 0.35, 0.24, (0, "m9"), (7, "7"), "living_room", 0.9, tags="hip hop rap 90s street old school", fill="none", build=False, tone=(2, -1.5), grit=0.35, crash=-30),
    "drum_and_bass": Style("Drum and bass", "Fast breaks under calm pads", (170, 176), "minor", [[(0, "m9"), (8, "maj9"), (3, "maj7"), (10, "sus2")], [(5, "m9"), (8, "maj7"), (0, "m9"), (7, "m7")]], [
        L("pad", "pad", -8, center=62, rev=0.5, duck=0.2), L("arp", "bell", -14, 0.3, center=76, pattern="x.....x.....x...", rev=0.45, dly=0.35), L("bass", "bass_saw", -4, 0.55, center=36, pattern=["X---------------", "X-----x-..x---x-"], human=0.0), L("lead", "soft_lead", -15, 0.85, center=76, pattern="sparse", rev=0.4, dly=0.3), L("comp", "epiano", -11, 0.4, center=65, pattern=["X---------------", "X-----x---------"], rev=0.3),
    ], "house", {"k": ["X.........x.....", "X.........x....."], "s": ["....X.......X...", "....X..o.o..X..o"], "h": ["x.x.x.x.x.x.x.x.", "xoxxxoxoxoxxxoxo"], "o": ["", "......x........."]}, -3, 0.55, 0.0, (0, "m9"), (7, "m7"), "chamber", 0.9, per_bar=0.5, tags="dnb jungle liquid energetic gaming sport", fill="snare", tone=(1.5, 1)),
}  # fmt: skip


# --------------------------------------------------------------------------- arrangement

ENERGY = {"intro": 0.36, "verse": 0.62, "build": 0.7, "main": 1.0, "chorus": 1.0, "drop": 1.05, "break": 0.42, "bridge": 0.5, "main2": 1.06, "outro": 0.5}


@dataclass
class Section:
    name: str
    bar: int
    bars: int
    energy: float
    cycle: int = 0  # long pieces go round several times, each with other chords and another tune


def plan(bars: int) -> list[tuple[str, int]]:
    """Section lengths that add up to ``bars``, in groups of four or two where there is room."""
    if bars <= 0:
        return []
    if bars <= 2:
        return [("main", bars)]
    if bars <= 5:
        return [("intro", 1), ("main", bars - 1)]
    if bars <= 8:
        return [("intro", 2), ("main", bars - 2)]
    if bars <= 12:
        return [("intro", 2), ("build", 2), ("main", bars - 6), ("outro", 2)]
    if bars >= 60:
        turns = max(2, round((bars - 8) / 26))
        each, spare = divmod((bars - 8) // 4, turns)
        out = [("intro", 4)]
        for t in range(turns):
            k = each + (1 if t < spare else 0)  # in groups of four bars
            m1 = (k - 2 + 1) // 2
            out += [("build", 4), ("main", 4 * m1), ("main2", 4 * (k - 2 - m1)), ("break", 4)]
        out.append(("outro", bars - sum(n for _, n in out)))
        return [s for s in out if s[1] > 0]
    unit = 4 if bars >= 20 else 2
    if bars < 28:
        out = [("intro", unit), ("build", unit), ("main", 0), ("break", unit), ("main2", 0), ("outro", 2)]
    else:
        out = [("intro", 4), ("build", 4), ("main", 0), ("break", 4), ("build", 4 if bars >= 44 else 0), ("main2", 0), ("outro", 4)]
        out = [s for s in out if s[1] or s[0].startswith("main")]
    rest = bars - sum(n for _, n in out)
    a = max(unit, round(rest / 2 / unit) * unit)
    long = {"main": a, "main2": rest - a}
    out = [(n, long.get(n, b)) for n, b in out]
    if long["main2"] <= 0:
        out = [("intro", unit), ("main", bars - unit - 2), ("outro", 2)]
    return out


def user_plan(sections: Any, bars: int, bar_s: float) -> list[tuple[str, int]]:
    """Accept names, or dicts with name and bars or duration."""
    if isinstance(sections, str):
        sections = [s.strip() for s in sections.split(",") if s.strip()]
    items: list[tuple[str, float]] = []
    for s in sections:
        d = {"name": s} if isinstance(s, str) else dict(s)
        name = str(d.get("name", "main")).lower()
        if name.rstrip("0123456789") not in {k.rstrip("0123456789") for k in ENERGY}:
            raise UserError(f"Unknown section {name!r}", f"Sections: {', '.join(ENERGY)}")
        w = d.get("bars") or {"intro": 1, "outro": 1, "build": 1, "break": 1}.get(name, 2)
        if "start" in d and "end" in d:
            w = (float(d["end"]) - float(d["start"])) / bar_s
        elif d.get("duration"):
            w = float(d["duration"]) / bar_s
        items.append((name, float(w)))
    if not items or len(items) > max(1, bars):
        raise UserError(f"{len(items)} sections do not fit in {bars} bars", "Ask for fewer sections or a longer piece.")
    tot = sum(w for _, w in items)
    edges = np.round(np.cumsum([0.0] + [w / tot * bars for _, w in items])).astype(int)
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    edges = np.minimum(edges, bars - (len(edges) - 1 - np.arange(len(edges))))
    return [(n, int(b - a)) for (n, _), a, b in zip(items, edges, edges[1:])]


@dataclass
class Track:
    layer: Layer
    buf: np.ndarray


class Composer:
    """Turns a style into sound, one bar at a time."""

    def __init__(self, st: Style, n: int, bpm: float, tonic: int, intensity: float, seed: int, sections: list[Section], bars: int):
        self.st, self.n, self.bpm, self.tonic, self.sections, self.bars = st, n, bpm, tonic, sections, bars
        self.rng = np.random.default_rng(seed)
        self.beat = 60 / bpm
        self.step = self.beat / 4
        self.i = intensity
        self.notes: dict[tuple[Any, ...], np.ndarray] = {}
        self.hits: dict[tuple[str, int], np.ndarray] = {}
        self.kicks: list[float] = []
        self.first = int(self.rng.integers(0, len(st.progs)))
        self.scale = MAJOR if st.mode == "major" else MINOR
        self.penta = (0, 2, 4, 7, 9) if st.mode == "major" else (0, 3, 5, 7, 10)
        self.chords = self._chords()
        self.voiced: dict[tuple[float, int], list[list[int]]] = {}

    # ---- harmony

    def _chords(self) -> list[list[Chord]]:
        """Chords of every bar (one or two per bar, or one held over two), with a cadence before the end."""
        out: list[list[Chord]] = []
        for s in self.sections:
            other = s.name in ("break", "bridge", "build") and s.bars >= 4
            prog = self.st.progs[(self.first + s.cycle + other) % len(self.st.progs)]
            for b in range(s.bars):
                if self.st.per_bar < 1:
                    out.append([prog[(b // 2) % len(prog)]])
                else:
                    out.append([prog[b % len(prog)]])
        if out and len(out) > 1 and self.st.cadence:
            out[-1] = [self.st.cadence]
        out.append([self.st.end])  # the final chord
        return out

    def voicings(self, center: float, size: int = 4) -> list[list[int]]:
        key = (center, size)
        if key not in self.voiced:
            prev = None
            out = []
            for ch in self.chords:
                v = voicing(self.tonic + ch[0][0], ch[0][1], center, prev, size)
                out.append(v)
                prev = v
            self.voiced[key] = out
        return self.voiced[key]

    def bass_note(self, bar: int, center: float) -> int:
        pc = (self.tonic + self.chords[bar][0][0]) % 12
        return min((pc + 12 * o for o in range(1, 6)), key=lambda m: abs(m - center))

    # ---- timing

    def time(self, bar: int, step: float) -> float:
        swing = self.st.swing * self.step if int(step) % 2 == 1 else 0.0
        return (bar * 16 + step) * self.step + swing

    # ---- sound

    def note(self, voice: str, m: int, d: float, vel: float) -> np.ndarray:
        q = max(1, round(float(np.clip(vel, 0.05, 1)) * 5))
        d = max(0.04, round(d * 50) / 50)
        key = (voice, m, d, q)
        if key not in self.notes:
            rng = np.random.default_rng([m, q, int(d * 50), len(voice)])
            y = VOICES[voice](440 * 2 ** ((m - 69) / 12), d, q / 5, rng)
            self.notes[key] = _st(np.asarray(y))
        return self.notes[key]

    def add(self, tr: Track, t: float, m: int, d: float, vel: float, pan: float = 0.0) -> None:
        if tr.layer.human:
            t += float(np.clip(self.rng.normal(0, tr.layer.human / 2), -tr.layer.human, tr.layer.human))
        y = self.note(tr.layer.voice, m, d, vel)
        i = max(0, round(t * SR))
        k = min(len(y), self.n - i)
        if k <= 0:
            return
        g = np.float32(0.35 + 0.65 * vel)
        if pan:
            tr.buf[i : i + k] += y[:k] * (np.array([min(1, 1 - pan), min(1, 1 + pan)], np.float32) * g)
        else:
            tr.buf[i : i + k] += y[:k] * g

    def hit(self, buf: np.ndarray, name: str, t: float, vel: float, human: float = 0.003) -> None:
        kit = KITS[self.st.kit or "pop"]
        if name not in kit:
            return
        rr = int(self.rng.integers(0, 3))
        if (name, rr) not in self.hits:
            self.hits[(name, rr)] = kit[name](np.random.default_rng([rr, ord(name)]))
        y = self.hits[(name, rr)]
        if name == "k":
            self.kicks.append(t)
        else:
            t += float(self.rng.normal(0, human / 2))
        i = max(0, round(t * SR))
        k = min(len(y), self.n - i)
        if k > 0:
            pan = {"h": 0.18, "o": -0.2, "x": -0.32, "g": 0.35, "r": -0.25, "t": 0.12, "n": 0.1}.get(name, 0.0)
            buf[i : i + k] += y[:k] * (np.array([1 - max(pan, 0), 1 + min(pan, 0)], np.float32) * np.float32(vel))

    # ---- parts

    def events(self, pat: str) -> list[tuple[int, int, str]]:
        """(step, length in steps, letter) from a rhythm string."""
        out = []
        for i, ch in enumerate(pat):
            if ch in ".-":
                continue
            j = i + 1
            while j < len(pat) and pat[j] == "-":
                j += 1
            if j == i + 1:  # no ties: rings until the next event, at most a quarter
                while j < len(pat) and pat[j] == "." and j - i < 4:
                    j += 1
            out.append((i, j - i, ch))
        return out

    def level(self, ch: str) -> float:
        return {"X": 0.95, "x": 0.72, "o": 0.38, "D": 0.85, "U": 0.6}.get(ch, 0.72) * float(self.rng.uniform(0.92, 1.06))

    def play(self, tr: Track, s: Section) -> None:
        la = tr.layer
        full = s.energy >= max(0.85, la.on + 0.12)
        pat = la.pattern
        if isinstance(pat, list):
            pat = pat[1 if full else 0]
        getattr(self, "p_" + la.play)(tr, s, pat)

    def p_pad(self, tr: Track, s: Section, _pat: Any) -> None:
        vs = self.voicings(tr.layer.center)
        b = s.bar
        while b < s.bar + s.bars:
            k = 1
            while b + k < s.bar + s.bars and vs[b + k] == vs[b]:
                k += 1
            d = k * 4 * self.beat
            for m in vs[b]:
                self.add(tr, self.time(b, 0), m, d * 0.98, 0.45 + 0.3 * min(s.energy, 1))
            b += k

    def p_drone(self, tr: Track, s: Section, _pat: Any) -> None:
        m = min((self.tonic + 12 * o for o in range(1, 6)), key=lambda q: abs(q - tr.layer.center))
        self.add(tr, self.time(s.bar, 0), m, s.bars * 4 * self.beat, 0.3 + 0.5 * min(1, s.energy))

    def p_comp(self, tr: Track, s: Section, pat: str) -> None:
        vs = self.voicings(tr.layer.center)
        for b in range(s.bar, s.bar + s.bars):
            for i, k, ch in self.events(pat):
                v = self.level(ch) * (0.8 + 0.2 * min(1, s.energy))
                for j, m in enumerate(vs[b]):
                    self.add(tr, self.time(b, i) + 0.004 * j * (tr.layer.human > 0.005), m, k * self.step * tr.layer.length, v * (0.85 if 0 < j < len(vs[b]) - 1 else 1))

    def p_strum(self, tr: Track, s: Section, pat: str) -> None:
        for b in range(s.bar, s.bar + s.bars):
            r, q = self.chords[b][0]
            pcs = {(self.tonic + r + i) % 12 for i in QUAL[q]}
            lo = int(tr.layer.center) - 12
            strings = [m for m in range(lo, lo + 26) if m % 12 in pcs][:6]
            ev = self.events(pat)
            for x, (i, _k, ch) in enumerate(ev):
                nxt = ev[x + 1][0] if x + 1 < len(ev) else 16
                order = strings if ch == "D" else strings[::-1][:4]
                v = self.level(ch) * (1.0 if i % 8 == 0 else 0.82)
                for j, m in enumerate(order):
                    self.add(tr, self.time(b, i) + j * (0.011 if ch == "D" else 0.007), m, max(0.1, (nxt - i) * self.step * tr.layer.length), v * (1 - 0.06 * j), 0.12 * (j / 3 - 0.8))

    def p_arp(self, tr: Track, s: Section, pat: str) -> None:
        vs = self.voicings(tr.layer.center)
        shapes = ((0, 2, 1, 3, 2, 4, 3, 1), (0, 1, 2, 3, 4, 3, 2, 1), (0, 2, 4, 2, 3, 1, 2, 0), (4, 2, 3, 1, 2, 0, 1, 3))
        sh = shapes[(tr.layer.seed + int(self.shape_seed)) % len(shapes)]
        for b in range(s.bar, s.bar + s.bars):
            tones_ = [*vs[b], vs[b][0] + 12, vs[b][1] + 12]
            for x, (i, k, ch) in enumerate(self.events(pat)):
                m = tones_[sh[x % len(sh)] % len(tones_)]
                acc = 1.0 if i % 4 == 0 else 0.82
                self.add(tr, self.time(b, i), m, max(k, 2) * self.step * 1.1, self.level(ch) * acc * (0.75 + 0.25 * min(1, s.energy)))

    def p_pulse(self, tr: Track, s: Section, pat: str) -> None:
        for b in range(s.bar, s.bar + s.bars):
            root = self.bass_note(b, tr.layer.center)
            q = QUAL[self.chords[b][0][1]]
            fifth, third = root + (q[2] if len(q) > 2 else 7), root + q[1]
            for i, _k, ch in self.events(pat):
                m = root if ch == "X" or i % 8 < 6 else (fifth if b % 2 == 0 else third)
                self.add(tr, self.time(b, i), m, self.step * 0.8, self.level(ch) * (0.7 + 0.3 * min(1, s.energy)))
                if ch == "X" and s.energy > 0.8:
                    self.add(tr, self.time(b, i), m + 12, self.step * 0.8, self.level(ch) * 0.7)

    def p_bass(self, tr: Track, s: Section, pat: str) -> None:
        for b in range(s.bar, s.bar + s.bars):
            root = self.bass_note(b, tr.layer.center)
            q = QUAL[self.chords[b][0][1]]
            nxt = self.bass_note(min(b + 1, len(self.chords) - 1), tr.layer.center)
            if pat == "walk":
                third, fifth = root + q[1], root + (q[2] if len(q) > 2 else 7)
                line = [root, third, fifth, nxt + (1 if self.rng.random() < 0.5 else -1)]
                for i, m in enumerate(line):
                    self.add(tr, self.time(b, i * 4), m, self.beat * 0.92, 0.8 if i % 2 == 0 else 0.7)
                continue
            for i, k, ch in self.events(pat):
                m = {"5": root + (q[2] if len(q) > 2 else 7), "8": root + 12, "3": root + q[1], "6": root + 9}.get(ch, root)
                if ch == "o":
                    m = nxt - 2 if (nxt - 2 - self.tonic) % 12 in self.scale else nxt - 1 if (nxt - 1 - self.tonic) % 12 in self.scale else root  # lead into the next chord
                self.add(tr, self.time(b, i), m, k * self.step * 0.95, self.level(ch))

    def motif(self, kind: str) -> list[tuple[int, int, int]]:
        """Two bars of melody as (step, length, scale walk)."""
        r = self.motif_rng
        rhythms = {
            "sparse": (((0, 6), (10, 6), (16, 12)), ((4, 6), (12, 4), (18, 10)), ((0, 10), (20, 8))),
            "hook": (((0, 3), (3, 3), (6, 4), (12, 4), (16, 3), (19, 3), (22, 6)), ((0, 2), (4, 2), (6, 4), (12, 2), (14, 4), (20, 4), (24, 6)), ((0, 4), (6, 2), (8, 4), (14, 2), (16, 4), (22, 2), (24, 6))),
            "lyrical": (((0, 6), (6, 2), (8, 8), (16, 6), (22, 2), (24, 8)), ((0, 4), (4, 4), (8, 6), (14, 2), (16, 12)), ((2, 2), (4, 4), (8, 8), (18, 2), (20, 4), (24, 8))),
            "heroic": (((0, 6), (6, 2), (8, 8), (16, 4), (20, 4), (24, 8)), ((0, 8), (8, 4), (12, 4), (16, 12), (28, 4))),
            "jazzy": (((2, 2), (4, 3), (7, 3), (14, 4), (20, 2), (22, 3), (25, 5)), ((0, 2), (3, 3), (6, 4), (15, 3), (18, 3), (23, 6)), ((6, 2), (8, 2), (11, 5), (22, 2), (24, 6))),
        }[kind]
        rh = rhythms[int(r.integers(0, len(rhythms)))]
        walk, out = int(r.integers(0, 3)), []
        for i, k in rh:
            out.append((i, k, walk))
            walk = int(np.clip(walk + r.choice([-2, -1, -1, 1, 1, 2]), -2, 5))
        return out

    def p_lead(self, tr: Track, s: Section, kind: str) -> None:
        name = (tr.layer.voice, s.cycle)
        if name not in self.motifs:
            a = self.motif(kind)
            b = [(i, k, w + d) for (i, k, w), d in zip(a, [0] * (len(a) - 2) + [1, -1])]
            self.motifs[name] = [a, a, b, self.motif(kind)]
        phr = self.motifs[name]
        c = tr.layer.center
        base = min((self.tonic + 12 * o for o in range(1, 9)), key=lambda q: abs(q - c + 4))
        ladder = [base + p + 12 * o for o in (-1, 0, 1) for p in self.penta]
        for b in range(s.bar, s.bar + s.bars):
            rel = b - s.bar
            r, q = self.chords[b][0]
            tones_ = {(self.tonic + r + i) % 12 for i in QUAL[q]}
            if kind == "sparse" and rel % 4 == 3:
                continue
            for i, k, w in phr[(rel // 2) % 4]:
                if i // 16 != rel % 2:
                    continue
                m = ladder[int(np.clip(5 + w, 0, len(ladder) - 1))]
                if i % 4 == 0 or k >= 4:  # long and strong notes belong to the chord
                    m = min((x for x in range(m - 4, m + 5) if x % 12 in tones_), key=lambda x: abs(x - m))
                self.add(tr, self.time(b, i % 16), m, k * self.step * 0.92, 0.62 + 0.2 * (i % 8 == 0) + float(self.rng.uniform(-0.05, 0.05)))

    # ---- drums

    def drums(self, buf: np.ndarray) -> None:
        st = self.st
        for x, s in enumerate(self.sections):
            if s.energy < st.drum_on:
                continue
            full = s.energy >= 0.85
            for b in range(s.bar, s.bar + s.bars):
                last = b == s.bar + s.bars - 1
                fill = last and st.fill != "none" and s.bars >= 2 and x < len(self.sections)
                for name, pats in st.drums.items():
                    pat = pats[1 if full else 0]
                    for i, ch in enumerate(pat):
                        if ch == "." or (fill and i >= 12 and name in "sct" and st.fill != "hat"):
                            continue
                        v = self.level(ch if ch != "T" else "x")
                        if name in "hx" and i % 4 == 2:
                            v *= 0.85
                        self.hit(buf, name, self.time(b, i), v * (0.7 if name in "hox" else 1))
                        if ch == "T":  # hat triplet
                            for j in (1, 2):
                                self.hit(buf, name, self.time(b, i) + j * self.step * 2 / 3, v * 0.6)
                if fill:
                    self.fill(buf, b, full)
            if x and s.energy >= 0.8:
                self.crash(buf, self.time(s.bar, 0))

    def fill(self, buf: np.ndarray, bar: int, full: bool) -> None:
        kind = self.st.fill
        if kind == "hat":
            for j in range(12):
                self.hit(buf, "h", self.time(bar, 12) + j * self.step / 3, 0.25 + 0.03 * j)
            return
        name = "t" if kind == "tom" and "t" in KITS[self.st.kit] else "s"
        for j, i in enumerate((12, 13, 14, 15) if full else (12, 14, 15)):
            self.hit(buf, name, self.time(bar, i), 0.5 + 0.12 * j)

    def crash(self, buf: np.ndarray, t: float, gain: float = 0.0) -> None:
        if ("crash", 0) not in self.hits:
            self.hits[("crash", 0)] = d_crash(np.random.default_rng(7))
        y = self.hits[("crash", 0)]
        i = round(t * SR)
        k = min(len(y), self.n - i)
        if k > 0:
            buf[i : i + k] += y[:k] * np.float32(db2lin(self.st.crash + 9 + gain))

    # ---- the whole piece

    def render(self) -> np.ndarray:
        st, n = self.st, self.n
        self.shape_seed = self.rng.integers(0, 4)
        self.motif_rng = np.random.default_rng(self.rng.integers(0, 1 << 30))
        self.motifs: dict[tuple[str, int], list[Any]] = {}
        tracks = [Track(la, np.zeros((n, 2), np.float32)) for la in st.layers]
        for tr in tracks:
            for s in self.sections:
                if tr.layer.on <= s.energy < tr.layer.off:
                    self.play(tr, s)
        self.ending(tracks)
        dr = np.zeros((n, 2), np.float32)
        if st.kit:
            self.drums(dr)
            if any(s.energy >= st.drum_on for s in self.sections):
                t = self.time(self.bars, 0)
                self.hit(dr, "k", t, 0.9)
                self.crash(dr, t, -2)
        duck = self.duck_curve()
        out = np.zeros((n, 2), np.float32)
        rev, dly = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
        for tr in tracks:
            la, y = tr.layer, tr.buf
            if not np.any(y):
                continue
            if la.low:
                y = pass_filter(y, SR, "highpass", la.low, 12)
            elif la.play not in ("bass", "drone"):
                y = pass_filter(y, SR, "highpass", 150 if la.play != "pad" else 210, 12)
            y = y * np.float32(db2lin(la.gain))
            if la.duck and duck is not None:
                y = y * (1 - la.duck * duck)[:, None]
            if la.pan:
                y = y * np.array([min(1, 1 - la.pan), min(1, 1 + la.pan)], np.float32)
            out += y
            rev += y * np.float32(la.rev)
            if la.dly:
                dly += y * np.float32(la.dly)
        tonal = self.shape_tone(out)
        if np.any(dly):
            t = self.beat * 0.75
            taps = [((k + 1) * t, 0.5**k, 0.5 + 0.42 * (1 if k % 2 else -1), k + 1) for k in range(6)]
            d = convolve(np.repeat(dly.mean(1, keepdims=True), 2, 1), echo_ir(SR, taps, 280, 4200))
            tonal = tonal + d * 1.4
            rev += d * 0.35
        if st.kit:
            g = np.float32(db2lin(st.drum_gain + 4.5))
            dr = compress(dr, SR, -14, 2.2, 12, 90)[0] * g
            tonal = tonal + dr
            rev += pass_filter(dr, SR, "highpass", 300, 12) * np.float32(0.09)
        wet = convolve(pass_filter(rev, SR, "highpass", 220, 12), make_ir(st.space, SR))
        mix = tonal + wet * np.float32(1.15 * st.space_wet) + self.swells()
        return self.master(mix)

    def ending(self, tracks: list[Track]) -> None:
        """Everybody lands on the last chord and lets it ring."""
        t = self.time(self.bars, 0)
        ring = max(0.25, self.n / SR - t)
        top = max((s.energy for s in self.sections[-2:]), default=0.6)
        for tr in tracks:
            la = tr.layer
            if la.on > top or la.play == "lead" and la.voice not in ("piano", "felt", "glock", "bell"):
                continue
            d = min(ring * 0.9, 6.0)
            if la.play in ("bass", "drone", "pulse"):
                self.add(tr, t, self.bass_note(self.bars, la.center), d if la.play != "pulse" else 0.3, 0.85)
            elif la.play == "lead":
                self.add(tr, t + 0.02, max(self.voicings(la.center - 6)[self.bars]), d, 0.6)
            else:
                v = self.voicings(la.center)[self.bars]
                gap = 0.018 if la.play == "strum" else 0.03 if la.voice in ("piano", "felt", "epiano", "guitar") else 0.0
                for j, m in enumerate(v):
                    self.add(tr, t + j * gap, m, d, 0.75)

    def duck_curve(self) -> np.ndarray | None:
        """1 right after a kick, back to 0 within a beat."""
        if not self.kicks:
            return None
        c = np.zeros(self.n, np.float32)
        m = int(min(self.beat * 0.85, 0.42) * SR)
        u = np.arange(m) / m
        e = ((1 - u) ** 1.6 * np.minimum(1, np.arange(m) / 150)).astype(np.float32)
        for t in self.kicks:
            i = round(t * SR)
            k = min(m, self.n - i)
            if k > 0:
                c[i : i + k] = np.maximum(c[i : i + k], e[:k])
        return c

    def shape_tone(self, x: np.ndarray) -> np.ndarray:
        """Quieter sections are also darker; builds open up; everything breathes between sections."""
        pts_t, pts_f, pts_g = [0.0], [], []
        for s in self.sections:
            a, b = self.time(s.bar, 0), self.time(s.bar + s.bars, 0)
            e = min(s.energy, 1.1)
            f0 = 2300 * 7.5 ** min(e, 1.0)
            g0 = -4.5 * (1 - min(e, 1)) * 1.1
            f1, g1 = f0, g0
            if s.name == "build":
                f0, f1, g0 = f0 * 0.45, 13000, g0 - 1
            elif s.name == "outro":
                f1, g1 = f0 * 0.6, g0 - 1.5
            pts_t += [a + 0.02, b - 0.02]
            pts_f += [f0, f1]
            pts_g += [g0, g1]
        if not pts_f:
            return x
        pts_t = pts_t[1:]
        grid = np.arange(0, self.n + 480, 480) / SR
        f = np.exp(np.interp(grid, pts_t, np.log(pts_f)))
        g = np.interp(grid, pts_t, pts_g)
        pos = np.arange(self.n) / 480
        fc = np.interp(pos, np.arange(len(grid)), f)
        gn = db2lin(np.interp(pos, np.arange(len(grid)), g)).astype(np.float32)
        y = x if f.min() > 12500 else tvf(x, SR, np.minimum(fc, 18000), 0.6, "lowpass", block=192)
        return y * gn[:, None]

    def swells(self) -> np.ndarray:
        """Soft noise lift into the main parts."""
        out = np.zeros((self.n, 2), np.float32)
        if not self.st.build:
            return out
        for a, s in zip(self.sections, self.sections[1:]):
            if s.energy > 0.85 and s.energy > a.energy + 0.2:
                d = min(2 * 4 * self.beat, a.bars * 4 * self.beat, 5.0)
                m = int(d * SR)
                e = round(self.time(s.bar, 0) * SR)
                if m < 1000 or e - m < 0:
                    continue
                u = np.linspace(0, 1, m)
                nz = np.random.default_rng(e).standard_normal((m, 2)).astype(np.float32)
                y = tvf(nz, SR, 500 * 16**u, 0.9, "bandpass") * (u**2.4 * np.clip((1 - u) * 60, 0, 1))[:, None].astype(np.float32)
                out[e - m : e] += y * np.float32(0.05 + 0.05 * self.i)
        return out

    def master(self, x: np.ndarray) -> np.ndarray:
        st = self.st
        lo, hi = st.tone
        x = sosf(x, rbj("highpass", 30, SR))
        # Whatever the key, chords and seed did to the balance, pull it back towards that of a finished record.
        x = match_eq(x, SR, {"target": "music", "amount": 0.6, "max_db": 7.0}, lambda _name: None)
        x = sosf(x, np.stack([rbj("low_shelf", 110, SR, 0.7, lo), rbj("high_shelf", 7000, SR, 0.7, hi + 2.5 * (self.i - 0.6)), rbj("peak", 2700, SR, 0.7, -1.5)]))  # a small dip where speech lives
        if st.grit:
            x = wobble(x, SR, 0.35 * st.grit, np.random.default_rng(5))
            x = x + dust(self.n, SR, np.random.default_rng(8), 1.1 * st.grit, 0.05 * st.grit) * np.float32(max(float(np.abs(x).max()), 0.1))
        m, s = x.mean(1, keepdims=True), (x[:, :1] - x[:, 1:]) / 2
        s = pass_filter(s, SR, "highpass", 140, 12)
        x = np.concatenate([m + s, m - s], 1)
        x = x / max(float(np.sqrt((x**2).mean())), 1e-6) * np.float32(db2lin(-18))
        x, _ = compress(x, SR, -16, 1.8, 25, 220, 10)
        return x


def loudness(x: np.ndarray) -> float:
    import pyloudnorm as pyln

    y = x if len(x) >= SR // 2 else np.resize(x, (SR // 2, 2))
    v = pyln.Meter(SR).integrated_loudness(y.astype(np.float64))
    return float(v) if np.isfinite(v) else -70.0


def compose(style: str, duration: float, bpm: float | None = None, key: str | None = None, intensity: float = 0.6, seed: int = 0, sections: Any = None, lufs: float = -16.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Write and render a piece of exactly ``duration`` seconds.

    key: "C" is a tonic in the style's own mode; "C major" for a minor style is read as its relative, A minor. intensity 0..1 thins out or fills up the
    arrangement. sections: optional list of names, or of {name, bars | duration}. Returns audio and
    {bpm, key, beats, bars, sections}.
    """
    if style not in STYLES:
        raise UserError(f"Unknown music style {style!r}", f"Styles: {', '.join(STYLES)}")
    if not 0.5 <= duration <= 3600:
        raise UserError(f"Music length {duration} s is out of range", "Use 0.5 to 3600 seconds.")
    st = STYLES[style]
    n = round(duration * SR)
    rng = np.random.default_rng([int(seed), hash_text(style)])
    intensity = float(np.clip(intensity, 0, 1))
    fixed = bpm is not None
    if bpm is not None and not 40 <= bpm <= 240:
        raise UserError(f"{bpm} bpm is out of range", "Use 40 to 240.")
    tempo = float(bpm) if bpm is not None else float(round(st.bpm[0] + (st.bpm[1] - st.bpm[0]) * (0.25 + 0.4 * intensity + 0.3 * float(rng.random()))))
    bar = 240 / tempo
    tail = min(2.6, max(1.0, 0.75 * bar), duration * 0.4)
    bars = int((duration - tail) / bar + 1e-9)
    if not fixed:
        # Bend the tempo a little so the last chord lands where it has just enough time to ring.
        best = None
        for b in {max(1, bars), bars + 1}:
            for want in (tail, tail * 1.5, *((0.55, 0.9) if duration < 9 else ())):  # a short piece plays on almost to its end
                t = b * 240 / (duration - want)
                near = abs(t / tempo - 1)
                rank = (near >= 0.125, -b * 240 / t) if duration < 9 else (False, near)  # short: the one that plays longest at a natural tempo
                if best is None or rank < best[2]:
                    best = (t, b, rank)
        if best and (0.875 if duration < 9 else 0.93) < best[0] / tempo < (1.125 if duration < 9 else 1.07):
            tempo, bars = round(best[0], 2), best[1]
        elif bars < 1 and duration > 1.6:
            tempo, bars = float(np.clip(240 / (duration - tail), 50, 220)), 1
        bar = 240 / tempo
        bars = min(bars, int((duration - 0.3) / bar + 1e-9))
    tonic = int(rng.choice([0, 2, 3, 5, 7, 9, 10]))
    if key:
        tonic, mode = parse_key(key)
        if mode and mode != st.mode:
            tonic = (tonic + (9 if st.mode == "minor" else 3)) % 12
    lay = user_plan(sections, bars, bar) if sections else plan(bars)
    secs: list[Section] = []
    b = turn = 0
    for name, k in lay:
        base = ENERGY.get(name, ENERGY.get(name.rstrip("0123456789"), 1.0))
        secs.append(Section(name.rstrip("0123456789"), b, k, base * (0.55 + 0.75 * intensity), turn))
        turn += name == "break"
        b += k
    com = Composer(st, n, tempo, tonic, intensity, int(rng.integers(0, 1 << 30)), secs, bars)
    x = com.render()
    end_t = bars * bar
    # Let the last chord ring, then close exactly on the end.
    t = np.arange(n) / SR
    left = max(duration - end_t, 0.05)
    x = x * np.clip((duration - t) / min(left * 0.75, 2.5), 0, 1)[:, None].astype(np.float32) ** 1.3
    head = min(64, n)
    x[:head] *= np.linspace(0, 1, head, dtype=np.float32)[:, None]
    lv = loudness(x)
    if lv > -69:
        x = limit_peaks(x * np.float32(db2lin(lufs - lv)), SR, -1.2, 120, 5)
        x = limit_peaks(x * np.float32(db2lin(np.clip(lufs - loudness(x), -3, 3))), SR, -1.2, 120, 5)
    beats = [round(i * 60 / tempo, 4) for i in range(int(duration * tempo / 60) + 1) if i * 60 / tempo < duration]
    out = [{"name": s.name, "start": round(s.bar * bar, 4), "end": round((s.bar + s.bars) * bar, 4)} for s in secs]
    if out:
        if out[-1]["name"] == "outro":
            out[-1]["end"] = round(duration, 4)
        else:
            out.append({"name": "outro", "start": round(end_t, 4), "end": round(duration, 4)})
    else:
        out = [{"name": "outro", "start": 0.0, "end": round(duration, 4)}]
    meta = {
        "style": style, "bpm": round(tempo, 3), "key": f"{KEYS[tonic]}{'m' if st.mode == 'minor' else ''}", "seed": int(seed), "duration": duration, "beats": beats, "bars": [t for i, t in enumerate(beats) if i % 4 == 0], "sections": out, "last_hit": round(end_t, 4), "lufs": round(loudness(x), 1),
    }  # fmt: skip
    return x.astype(np.float32), meta


def hash_text(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def compose_file(style: str, duration: float, bpm: float | None = None, key: str | None = None, intensity: float = 0.6, seed: int = 0, sections: Any = None, lufs: float = -16.0) -> tuple[str, dict[str, Any]]:
    """compose(), kept in the cache as WAV. Returns (path, meta)."""
    ident = hashlib.sha1(json.dumps([VERSION, style, duration, bpm, key, intensity, seed, sections, lufs], sort_keys=True, default=str).encode()).hexdigest()[:16]
    f = cache_dir("music") / f"{style}-{ident}.wav"
    info = f.with_suffix(".json")
    if not (f.exists() and info.exists()):
        x, meta = compose(style, duration, bpm, key, intensity, seed, sections, lufs)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.wav")
        write_wav(tmp, x)
        Path(tmp).replace(f)
        info.write_text(json.dumps(meta))
    return str(f), json.loads(info.read_text())


def listing() -> list[dict[str, Any]]:
    return [{"id": k, "name": s.name, "desc": s.desc, "bpm": list(s.bpm), "mode": s.mode, "tags": s.tags} for k, s in STYLES.items()]


