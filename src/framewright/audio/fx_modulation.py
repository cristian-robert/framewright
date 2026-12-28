"""Movement: chorus, flanger, phaser, tremolo, vibrato, panning, rotary speaker, ring modulation, frequency shift."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pedalboard as pb
from scipy import ndimage

from .fx_dynamics import band_split, beats, read_at, saturate, soft_ceiling
from .fx_eq import at, col, pedals, rbj, sosf, val
from .fx_space import DIVISIONS
from .registry import P, fx

SHAPES = ["sine", "triangle", "square", "saw_up", "saw_down", "random", "pulse"]


def phase(n: int, sr: int, rate: Any) -> np.ndarray:
    """Running LFO phase in cycles; the rate may be a curve."""
    if np.ndim(rate) == 0:
        return np.arange(n) * (float(rate) / sr)
    return np.cumsum(np.asarray(rate, np.float64)) / sr


def lfo(ph: np.ndarray, shape: str = "sine", seed: int = 5) -> np.ndarray:
    """Periodic wave in -1..1, corners rounded over a couple of milliseconds so nothing clicks."""
    f = ph % 1.0
    if shape == "sine":
        return np.sin(2 * np.pi * ph)
    if shape == "triangle":
        return 1 - 4 * np.abs((f + 0.25) % 1 - 0.5)
    if shape == "random":
        k = int(ph.max(initial=0)) + 3
        r = np.random.default_rng(seed).uniform(-1, 1, k)
        i = ph.astype(int)
        s = f * f * (3 - 2 * f)
        return r[i] * (1 - s) + r[i + 1] * s
    w = {"square": np.where(f < 0.5, 1.0, -1.0), "pulse": np.where(f < 0.25, 1.0, -1.0), "saw_up": 2 * f - 1, "saw_down": 1 - 2 * f}[shape]
    return ndimage.uniform_filter1d(ndimage.uniform_filter1d(w, 97, mode="nearest"), 97, mode="nearest")


def rate_of(p: dict[str, Any], env: Callable[[str], np.ndarray | None]) -> Any:
    if p.get("sync", "off") != "off":
        return 1 / (60 / p["bpm"] * beats(p["sync"]))
    return val(p, env, "rate")


_SYNC = {"sync": P("off", desc="lock the speed to a note length at bpm", options=DIVISIONS), "bpm": P(120.0, 40, 220)}


def stereo_plugin(x: np.ndarray, sr: int, make: Callable[[], pb.Plugin], rate: float, spread: float) -> np.ndarray:
    """Run a mono-LFO plugin on each side, the right one starting ``spread`` cycles later."""
    lag = int(spread / max(rate, 0.02) * sr)
    left = pedals(x[:, :1], sr, make())
    right = pedals(np.pad(x[:, 1:], ((lag, 0), (0, 0))), sr, make())[lag:]
    return np.concatenate([left, right], 1)


@fx("chorus", "Chorus", "modulation", "Several slightly detuned copies: wide and lush", {
    "rate": P(0.7, 0.02, 10, unit="Hz"), "depth_ms": P(2.2, 0.1, 12, unit="ms"), "delay_ms": P(12.0, 2, 40, unit="ms"), "voices": P(3.0, 1, 6), "wet": P(0.5, 0, 1), "width": P(1.0, 0, 1),
}, presets={"lush": {}, "80s_guitar": {"rate": 1.1, "depth_ms": 1.6, "voices": 2}, "slow_pad": {"rate": 0.25, "depth_ms": 4, "voices": 5, "wet": 0.6}, "ensemble": {"rate": 0.9, "voices": 6, "depth_ms": 2.8, "wet": 0.75}, "seasick": {"rate": 0.8, "depth_ms": 9, "voices": 1, "wet": 0.7}}, tags="ensemble thicken detune juno")  # fmt: skip
def chorus(x, sr, p, env):
    n = len(x)
    ph = phase(n, sr, val(p, env, "rate"))
    k = max(1, round(p["voices"]))
    dep = at(val(p, env, "depth_ms"), np.arange(n)) * sr / 1000
    out = np.zeros_like(x)
    for v in range(k):
        side = 0.0 if k == 1 else (2 * v / (k - 1) - 1) * p["width"]
        for ch in (0, 1):
            m = np.sin(2 * np.pi * (ph * (1 + 0.07 * v) + v / k + 0.25 * ch * p["width"]))
            d = np.maximum((p["delay_ms"] * (1 + 0.13 * v)) * sr / 1000 + dep * m, 2)
            g = np.sqrt(np.clip(0.5 * (1 + (side if ch else -side)), 0.04, 1) * 2)
            out[:, ch] += read_at(x[:, ch], np.arange(n) - d) * np.float32(g)
    w = val(p, env, "wet")
    out = sosf(out, rbj("highpass", 90, sr)) / np.float32(np.sqrt(k))
    return soft_ceiling(x * col(1 - 0.4 * np.asarray(w)) + out * col(w))


@fx("flanger", "Flanger", "modulation", "Jet-plane whoosh from a moving comb filter", {
    "rate": P(0.25, 0.02, 10, unit="Hz"), "delay_ms": P(3.0, 0.3, 10, unit="ms"), "depth": P(0.8, 0, 1), "feedback": P(0.6, -0.95, 0.95, "negative is hollow"), "wet": P(0.5, 0, 1), "stereo": P(0.25, 0, 0.5, "LFO offset between sides"),
}, presets={"jet": {"feedback": 0.8, "rate": 0.12, "delay_ms": 4}, "gentle": {"feedback": 0.3, "wet": 0.35}, "metal_tube": {"feedback": 0.9, "depth": 0.25, "delay_ms": 5, "rate": 0.5}, "hollow": {"feedback": -0.75}}, tags="jet comb whoosh")  # fmt: skip
def flanger(x, sr, p, env):
    mod = min(p["depth"] * p["delay_ms"] * 0.95, 9.5) / 10  # the plugin swings 10 ms at full depth
    y = stereo_plugin(x, sr, lambda: pb.Chorus(p["rate"], mod, p["delay_ms"], p["feedback"], 1.0), p["rate"], p["stereo"])
    w = val(p, env, "wet")
    return soft_ceiling((x * col(1 - 0.35 * np.asarray(w)) + y * col(w)) * np.float32(1 - 0.25 * abs(p["feedback"])))


@fx("phaser", "Phaser", "modulation", "Sweeping notches, smoother than a flanger", {
    "rate": P(0.4, 0.02, 10, unit="Hz"), "depth": P(0.7, 0, 1), "center": P(1100.0, 100, 6000, unit="Hz"), "feedback": P(0.45, 0, 0.95), "wet": P(0.5, 0, 1), "stereo": P(0.25, 0, 0.5),
}, presets={"classic": {}, "slow_swirl": {"rate": 0.1, "feedback": 0.65, "depth": 0.9}, "fast_warble": {"rate": 3.5, "depth": 0.5}, "vocal_space": {"rate": 0.2, "wet": 0.35, "center": 1800}}, tags="sweep swirl notches")  # fmt: skip
def phaser(x, sr, p, env):
    y = stereo_plugin(x, sr, lambda: pb.Phaser(p["rate"], p["depth"], p["center"], p["feedback"], 1.0), p["rate"], p["stereo"])
    w = np.asarray(val(p, env, "wet"))
    return soft_ceiling(x * col(1 - 0.5 * w) + y * col(w))


@fx("tremolo", "Tremolo", "modulation", "Rhythmic volume wobble", {
    "rate": P(5.0, 0.05, 40, unit="Hz"), "depth": P(0.6, 0, 1), "shape": P("sine", options=SHAPES), **_SYNC,
}, presets={"amp": {}, "helicopter": {"rate": 11, "depth": 0.95, "shape": "square"}, "nervous": {"rate": 8, "shape": "random", "depth": 0.8}, "eighths": {"sync": "1/8", "shape": "square", "depth": 0.8}, "tremble": {"rate": 7, "depth": 0.5, "shape": "triangle"}}, tags="wobble amplitude tremble")  # fmt: skip
def tremolo(x, sr, p, env):
    d = val(p, env, "depth")
    w = 0.5 + 0.5 * lfo(phase(len(x), sr, rate_of(p, env)) + 0.25, p["shape"])
    return x * col(1 - np.asarray(d) * (1 - w))


@fx("vibrato", "Vibrato", "modulation", "Pitch wobble", {
    "rate": P(5.5, 0.05, 20, unit="Hz"), "depth": P(40.0, 0, 400, "peak pitch change", "ct"), "shape": P("sine", options=["sine", "triangle", "random"]),
}, presets={"singer": {"depth": 35}, "drunk": {"rate": 0.9, "depth": 160, "shape": "random"}, "ghost": {"rate": 6.5, "depth": 130}, "warped_record": {"rate": 0.56, "depth": 60}}, tags="pitch wobble warble")  # fmt: skip
def vibrato(x, sr, p, env):
    n = len(x)
    rate = val(p, env, "rate")
    ph = phase(n, sr, rate)
    amp = (2 ** (at(val(p, env, "depth"), np.arange(n)) / 1200) - 1) * sr / (2 * np.pi * np.maximum(rate, 0.05))
    d = amp * lfo(ph, p["shape"]) * (0.55 if p["shape"] == "random" else 1)
    return read_at(x, np.arange(n) - (amp + d) + float(np.asarray(amp).max(initial=0) if np.ndim(amp) == 0 else amp[0]))


@fx("auto_pan", "Auto pan", "modulation", "Moves the sound left and right by itself", {
    "rate": P(0.4, 0.02, 20, unit="Hz"), "width": P(0.9, 0, 1), "shape": P("sine", options=SHAPES), "start": P(0.0, 0, 1, "phase of the first moment"), **_SYNC,
}, presets={"slow_drift": {"rate": 0.12}, "bar": {"sync": "1/1"}, "eighth_ping": {"sync": "1/8", "shape": "square"}, "wander": {"rate": 0.5, "shape": "random"}}, tags="autopan stereo movement")  # fmt: skip
def auto_pan(x, sr, p, env):
    m = lfo(phase(len(x), sr, rate_of(p, env)) + p["start"], p["shape"]) * val(p, env, "width")
    return pan_stereo(x, m)


def pan_stereo(x: np.ndarray, pos: Any) -> np.ndarray:
    """Pan a stereo sound without dropping a side: as it moves, the far channel folds into the near one."""
    a = np.clip(np.asarray(pos, np.float32), -1, 1)
    r, l_ = np.clip(a, 0, 1), np.clip(-a, 0, 1)
    lo = x[:, 0] * np.cos(r * np.pi / 2) + x[:, 1] * np.sin(l_ * np.pi / 2) * 0.5
    hi = x[:, 1] * np.cos(l_ * np.pi / 2) + x[:, 0] * np.sin(r * np.pi / 2) * 0.5
    return soft_ceiling(np.stack([lo, hi], 1).astype(np.float32))


@fx("rotary", "Rotary speaker", "modulation", "Spinning horn and drum of an organ cabinet", {
    "speed": P("fast", options=["slow", "fast", "speed_up", "slow_down"]), "depth": P(0.7, 0, 1), "drive": P(0.3, 0, 1), "wet": P(1.0, 0, 1),
}, presets={"organ_fast": {}, "organ_slow": {"speed": "slow"}, "spin_up": {"speed": "speed_up"}, "broken_fan": {"speed": "fast", "depth": 1.0, "drive": 0.7}}, tags="leslie organ spin doppler")  # fmt: skip
def rotary(x, sr, p, env):
    n = len(x)
    t = np.arange(n) / sr
    m = x.mean(1, keepdims=True)
    if p["drive"] > 0:
        g = 1 + p["drive"] * 8
        top = max(float(np.percentile(np.abs(m), 99.5)), 1e-4)
        m = saturate(m / top, sr, lambda u: np.tanh(u * g) / np.tanh(g) ** 0.5 / g**0.5, 2) * np.float32(top)
    lo, hi = band_split(m, sr, [800])
    ramp = np.clip(t / 1.6, 0, 1)
    k = {"slow": 0 * t, "fast": 0 * t + 1, "speed_up": ramp, "slow_down": 1 - ramp}[p["speed"]]
    ph_h = np.cumsum(0.8 + (6.7 - 0.8) * k) / sr
    ph_d = np.cumsum(0.66 + (5.7 - 0.66) * k**1.6) / sr
    out = np.zeros_like(x)
    for ch, off in enumerate((0.0, 0.27)):
        a = np.cos(2 * np.pi * (ph_h + off))
        horn = read_at(hi[:, 0], np.arange(n) - (0.0007 * sr * p["depth"] * (1 - a) + 2))  # Doppler from the horn mouth
        bright = sosf(horn, rbj("high_shelf", 3000, sr, 0.7, -9))
        w = (0.5 + 0.5 * a) ** 0.8
        horn = horn * w.astype(np.float32) + bright * (1 - w).astype(np.float32)
        horn *= (1 - p["depth"] * 0.55 * (1 - w)).astype(np.float32)
        b = np.cos(2 * np.pi * (-ph_d + off))
        drum = lo[:, 0] * (1 - p["depth"] * 0.32 * (0.5 - 0.5 * b)).astype(np.float32)
        out[:, ch] = horn * 1.15 + drum
    w = val(p, env, "wet")
    return soft_ceiling(x * col(1 - np.asarray(w)) + out * col(w))


@fx("ring_mod", "Ring modulator", "modulation", "Multiplies by a tone: metallic, clangy, Dalek", {
    "freq": P(180.0, 0.5, 8000, unit="Hz"), "wave": P("sine", options=["sine", "triangle", "square"]), "wet": P(0.8, 0, 1), "drift": P(0.0, 0, 1, "slow random movement of the tone"),
}, presets={"dalek": {"freq": 30, "wet": 1.0}, "bell": {"freq": 620}, "broken_robot": {"freq": 95, "wave": "square", "wet": 0.7}, "alien": {"freq": 340, "drift": 0.6}}, tags="ringshifter metallic dalek")  # fmt: skip
def ring_mod(x, sr, p, env):
    n = len(x)
    f = at(val(p, env, "freq"), np.arange(n))
    if p["drift"] > 0:
        f = f * 2 ** (p["drift"] * lfo(phase(n, sr, 0.8), "random") * 0.5)
    c = lfo(np.cumsum(f) / sr, "sine") if p["wave"] == "sine" else np.tanh(np.sin(2 * np.pi * np.cumsum(f) / sr) * (1.6 if p["wave"] == "triangle" else 6))
    w = val(p, env, "wet")
    return soft_ceiling(x * col(1 - np.asarray(w)) + x * col(c * 1.35) * col(w))


_AP = ((0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737), (0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278))


def quadrature(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two copies 90 degrees apart, from a pair of all-pass chains."""
    a, b = (sosf(x, np.array([[c * c, 0, -1, 1, 0, -c * c] for c in cs])) for cs in _AP)
    return np.concatenate([np.zeros_like(a[:1]), a[:-1]]), b


def freq_shift(x: np.ndarray, sr: int, hz: Any) -> np.ndarray:
    i, q = quadrature(x)
    ph = 2 * np.pi * phase(len(x), sr, hz)
    return i * col(np.cos(ph)) + q * col(np.sin(ph))


@fx("freq_shift", "Frequency shifter", "modulation", "Slides every partial by the same Hz: inharmonic, eerie", {
    "shift": P(60.0, -2000, 2000, unit="Hz"), "wet": P(1.0, 0, 1), "stereo": P(False, desc="shift up on one side, down on the other"),
}, presets={"uneasy": {"shift": 25}, "alien": {"shift": 220}, "sinking": {"shift": -90}, "barber_swirl": {"shift": 0.6, "wet": 0.5, "stereo": True}}, tags="bode ssb inharmonic")  # fmt: skip
def frequency_shift(x, sr, p, env):
    h = val(p, env, "shift")
    if p["stereo"]:
        y = np.concatenate([freq_shift(x[:, :1], sr, h), freq_shift(x[:, 1:], sr, -np.asarray(h))], 1)
    else:
        y = freq_shift(x, sr, h)
    w = np.asarray(val(p, env, "wet"))
    return soft_ceiling(x * col(1 - w) + y * col(w))


@fx("wow_flutter", "Wow and flutter", "modulation", "Unsteady tape or turntable speed", {
    "wow": P(0.5, 0, 1, "slow"), "flutter": P(0.3, 0, 1, "fast"), "drift": P(0.3, 0, 1, "random"),
}, presets={"old_cassette": {"wow": 0.6, "flutter": 0.6, "drift": 0.5}, "warped_vinyl": {"wow": 1.0, "flutter": 0.05, "drift": 0.1}, "dying_batteries": {"wow": 0.8, "drift": 1.0}}, tags="tape speed unstable cassette")  # fmt: skip
def wow_flutter(x, sr, p, env):
    n = len(x)
    t = np.arange(n) / sr
    d = 0.0022 * p["wow"] * np.sin(2 * np.pi * 0.55 * t) + 0.00012 * p["flutter"] * (np.sin(2 * np.pi * 6.3 * t) + 0.6 * np.sin(2 * np.pi * 10.7 * t + 1)) + 0.0035 * p["drift"] * lfo(phase(n, sr, 0.9), "random")
    return read_at(x, np.arange(n) - (d - d[0]) * sr)
