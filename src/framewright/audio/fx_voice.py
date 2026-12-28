"""Voice: pitch and formant shifting, characters, tuning, devices and one-knob chains."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pedalboard as pb
from scipy import ndimage, signal

from ..core.errors import UserError
from .fx_creative import binaural, dust, notes
from .fx_dynamics import (
    HOP,
    apply_gain_db,
    band_split,
    compress,
    level_match,
    limit_peaks,
    ride_gain,
    saturate,
    smooth_rms_db,
    soft_ceiling,
)
from .fx_eq import at, col, db2lin, pass_filter, rbj, sosf, stft_map, tvf, val
from .fx_modulation import freq_shift, lfo, phase
from .fx_restore import noise_reduction
from .fx_space import convolve, make_ir
from .registry import FX, P, fx

NO_ENV: Callable[[str], np.ndarray | None] = lambda _name: None


def use(x: np.ndarray, sr: int, fid: str, **params: Any) -> np.ndarray:
    """Run another registered effect inside a chain."""
    spec = FX[fid]
    p = {k: v["default"] for k, v in spec.params.items()}
    p |= spec.presets.get(params.pop("preset", ""), {})
    unknown = set(params) - set(p)
    if unknown:
        raise KeyError(f"{fid} has no parameter {unknown}")
    y = np.asarray(spec.fn(x, sr, p | params, NO_ENV), np.float32)
    return y[: len(x)]


# --------------------------------------------------------------------------- pitch and formants


def shift(x: np.ndarray, sr: int, semitones: Any, formants: bool = True) -> np.ndarray:
    """Pitch shift with unchanged length. ``formants`` keeps the mouth the same size, so it stays the same person."""
    if np.ndim(semitones) == 0 and abs(float(semitones)) < 0.005:
        return x
    n = len(x)
    if np.ndim(semitones) == 0:
        s: Any = float(semitones)
    else:  # the stretcher applies a moving pitch about 74 ms early (measured), so hand it over late
        lag = int(0.0737 * sr)
        s = np.pad(np.asarray(semitones, np.float64), (lag, 4096), mode="edge")[: n + 4096]
    y = pb.time_stretch(np.ascontiguousarray(np.pad(x, ((0, 4096), (0, 0))).T, np.float32), sr, 1.0, s, high_quality=True, transient_mode="smooth", preserve_formants=formants).T
    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def envelope_of(mag: np.ndarray, lifter: int) -> np.ndarray:
    """Spectral envelope [frames, bins] by cepstral smoothing of the log magnitude."""
    lg = np.log(np.maximum(mag, 1e-7))
    c = np.fft.irfft(lg, axis=1)
    w = np.zeros(c.shape[1])
    w[:lifter] = 1
    w[lifter // 2 : lifter] = np.cos(np.linspace(0, np.pi / 2, lifter - lifter // 2)) ** 2
    w[-lifter + 1 :] = w[1:lifter][::-1]
    return np.fft.rfft(c * w, axis=1).real


def formant(x: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Move the resonances of the throat without changing the note: up is a smaller head, down a bigger one."""
    if abs(semitones) < 0.05:
        return x
    r = 2 ** (semitones / 12)
    win = 2048
    bins = np.arange(win // 2 + 1)
    src = np.clip(bins / r, 0, win // 2)
    i = np.minimum(src.astype(int), win // 2 - 1)
    f = src - i

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        env = envelope_of(np.abs(sp).mean(2), 72)
        warped = env[:, i] * (1 - f) + env[:, i + 1] * f
        g = np.exp(np.clip(warped - env, -5, 3.2)).astype(np.float32)
        return sp * g[:, :, None]

    return stft_map(x, fn, win, win // 4)


def recolor(x: np.ndarray, sr: int, pitch: Any, size: float) -> np.ndarray:
    """Pitch and formants moved independently (both in semitones, relative to the original voice)."""
    return formant(shift(x, sr, pitch, True), sr, size)


def track_pitch(x: np.ndarray, sr: int, lo: float = 65, hi: float = 800) -> tuple[np.ndarray, np.ndarray, int]:
    """Fundamental per 5 ms (Hz) with a 0..1 voicing score, by normalised autocorrelation."""
    m = x.mean(1) if x.ndim == 2 else x
    q = 3
    y = signal.resample_poly(m, 1, q).astype(np.float32)
    r = sr / q
    win, hop = int(0.045 * r), int(0.005 * r)
    k = len(y) // hop + 1
    y = np.pad(y, (win // 2, win))
    fr = np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:k]
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    a, b = int(r / hi), min(int(r / lo) + 2, win - 2)
    f0, conf = np.zeros(k), np.zeros(k)
    for s in range(0, k, 2048):
        w = fr[s : s + 2048].astype(np.float64)
        w = w - w.mean(1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(w, nfft, axis=1)) ** 2, axis=1)[:, :win]
        e = np.cumsum(w**2, axis=1)
        tot = e[:, -1:]
        head = np.concatenate([tot, e[:, ::-1][:, 1:]], 1)  # energy of the first win - lag samples
        tail = np.concatenate([tot, tot - e[:, :-1]], 1)
        nsdf = 2 * ac / np.maximum(head + tail, 1e-9)
        z = nsdf[:, a : b + 1]
        best = z.max(1, keepdims=True)
        peak = (z[:, 1:-1] >= z[:, :-2]) & (z[:, 1:-1] > z[:, 2:]) & (z[:, 1:-1] > best * 0.87)
        j = np.argmax(peak, 1) + 1
        row = np.arange(len(z))
        p0, p1, p2 = z[row, j - 1], z[row, j], z[row, j + 1]
        d = np.clip(0.5 * (p0 - p2) / np.where(np.abs(p0 - 2 * p1 + p2) < 1e-9, 1e-9, p0 - 2 * p1 + p2), -1, 1)
        f0[s : s + 2048] = r / (a + j + d)
        conf[s : s + 2048] = np.where(peak.any(1), p1, 0) * (tot[:, 0] / win > 1e-7)
    conf = np.clip(conf, 0, 1)
    ok = conf > 0.6
    if ok.any():  # octave slips: pull lone frames to their neighbourhood
        idx = np.arange(k)
        lg = np.interp(idx, idx[ok], np.log2(f0[ok]))
        med = ndimage.median_filter(lg, 41, mode="nearest")
        for o in (1.0, -1.0):
            slip = np.abs(lg - med - o) < 0.25
            lg = np.where(slip, lg - o, lg)
        f0 = 2 ** ndimage.median_filter(lg, 5, mode="nearest")
    return f0, conf, hop * q


def psola(x: np.ndarray, sr: int, f0: np.ndarray, voiced: np.ndarray, hop: int, semitones: np.ndarray) -> np.ndarray:
    """Retune a single voice exactly: cut it into pitch periods and lay them down again at the new spacing.

    Keeps the formants, has no smearing and no latency. Unvoiced sounds pass through untouched.
    """
    n = len(x)
    m = sosf(x.mean(1) if x.ndim == 2 else x, rbj("lowpass", 900, sr))
    k = len(f0) - 1
    per = np.where(voiced, sr / np.maximum(f0, 40), 0.0055 * sr)
    marks, sizes = [], []
    pos = 0.0
    while pos < n:
        j = min(int(pos / hop), k)
        t = float(per[j])
        i = int(pos)
        if voiced[j]:  # sit on the strongest swing near where the next period should be
            w = int(t * (0.12 if marks and voiced[min(int(marks[-1] / hop), k)] else 0.5))
            a, b = max(0, i - w), min(n, i + w + 1)
            if b - a > 2:
                i = a + int(np.argmax(m[a:b]))
        if marks and i <= marks[-1] + 16:
            i = int(marks[-1] + max(16, t))
        marks.append(i)
        sizes.append(t)
        pos = i + t
    mk = np.array(marks)
    gap = np.diff(mk, append=mk[-1] + sizes[-1])
    pad = int(sr / 40) + 8
    src = np.pad(x, ((pad, pad), (0, 0)))
    out, win = np.zeros((n + 2 * pad, x.shape[1]), np.float32), np.zeros(n + 2 * pad, np.float32)
    ts = float(mk[0])
    hann: dict[int, np.ndarray] = {}
    while ts < n:
        j = int(np.searchsorted(mk, ts))
        if j >= len(mk) or (j > 0 and ts - mk[j - 1] < mk[j] - ts):
            j -= 1
        t = max(16, min(int(sizes[j]), pad - 4))
        fr = min(int(mk[j] / hop), k)
        i = int(np.floor(ts))
        f = np.float32(ts - i)
        c = mk[j] + pad
        g = src[c - t : c + t]
        if voiced[fr] and f > 0.01:  # sub-sample placement, or the note would jitter
            g0, g1, g2 = src[c - t - 1 : c + t - 1], g, src[c - t + 1 : c + t + 1]
            g = g1 + f * (0.5 * (g0 - g2) + f * 0.5 * (g0 - 2 * g1 + g2))
        if t not in hann:
            hann[t] = (0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * t) + 0.5) / t)).astype(np.float32)
        w = hann[t]
        o = i + pad - t
        e = min(len(out), o + 2 * t)
        out[o:e] += (g * w[:, None])[: e - o]
        win[o:e] += w[: e - o]
        s = float(semitones[min(int(ts / hop), len(semitones) - 1)]) if voiced[fr] else 0.0
        ts += sizes[j] / 2 ** (s / 12) if abs(s) > 0.02 else gap[j]
    return (out / np.maximum(win, 0.35)[:, None])[pad : pad + n]


SCALES = {
    "chromatic": range(12), "major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10), "harmonic_minor": (0, 2, 3, 5, 7, 8, 11), "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10), "blues": (0, 3, 5, 6, 7, 10), "dorian": (0, 2, 3, 5, 7, 9, 10), "mixolydian": (0, 2, 4, 5, 7, 9, 10), "octaves": (0,), "fifths": (0, 7),
}  # fmt: skip
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def snap_notes(note: np.ndarray, voiced: np.ndarray, key: str, scale: str, sticky: float = 0.18) -> np.ndarray:
    """Nearest scale note per frame, with a little stickiness so it does not flutter between two notes."""
    pcs = sorted((KEYS.index(key) + s) % 12 for s in SCALES[scale])
    grid = np.array([o * 12 + s for o in range(11) for s in pcs], float)
    out = np.empty_like(note)
    cur = None
    for i, v in enumerate(note.tolist()):
        if cur is None or not voiced[i]:
            cur = float(grid[np.argmin(np.abs(grid - v))])
        else:
            near = float(grid[np.argmin(np.abs(grid - v))])
            if near != cur and abs(near - v) + sticky < abs(cur - v):
                cur = near
        out[i] = cur
    return out


@fx("autotune", "Autotune", "voice", "Pulls the voice onto the notes of a key; fast is the famous robot-singer sound", {
    "key": P("C", options=KEYS), "scale": P("minor", options=list(SCALES)), "speed": P(0.9, 0, 1, "1 snaps instantly, 0.2 is transparent"), "amount": P(1.0, 0, 1), "transpose": P(0.0, -24, 24, unit="st"), "formant": P(0.0, -12, 12, unit="st"), "vibrato": P(0.0, 0, 1, "adds singer's vibrato on held notes"),
}, presets={"hard": {"speed": 1.0}, "natural": {"speed": 0.35, "amount": 0.8}, "trap_melody": {"speed": 1.0, "scale": "minor_pentatonic", "transpose": 2}, "monotone_song": {"scale": "fifths", "speed": 1.0}, "sung_speech": {"scale": "major_pentatonic", "speed": 0.75, "vibrato": 0.6}}, tags="pitch correction tune t-pain sing")  # fmt: skip
def autotune(x, sr, p, env):
    f0, conf, hop = track_pitch(x, sr)
    voiced = conf > 0.62
    if not voiced.any():
        return shift(x, sr, p["transpose"])
    note = 69 + 12 * np.log2(np.maximum(f0, 20) / 440)
    want = snap_notes(note, voiced, p["key"], p["scale"])
    d = (want - note) * p["amount"]
    tau = 0.25 * (1 - p["speed"]) ** 1.6
    if tau > 0.004:
        k = 1 - np.exp(-hop / sr / tau)
        cur, r = 0.0, d.tolist()
        for i in range(len(r)):
            cur = r[i] if i and not voiced[i - 1] and voiced[i] and p["speed"] > 0.6 else cur + (r[i] - cur) * k
            r[i] = cur
        d = np.array(r)
    d = np.clip(d, -7, 7)
    if p["vibrato"] > 0:
        held = ndimage.uniform_filter1d((np.abs(np.diff(want, prepend=want[0])) < 0.1).astype(float), 60) > 0.97
        d = d + ndimage.uniform_filter1d(held.astype(float), 40) * 0.35 * p["vibrato"] * np.sin(2 * np.pi * 5.6 * np.arange(len(d)) * hop / sr)
    if voiced.mean() < 0.12:
        # Not one clear voice (music, a crowd): bend the whole sound instead of cutting it into periods.
        d = np.interp(np.arange(len(x)) / hop, np.arange(len(d)), d * ndimage.uniform_filter1d(voiced.astype(float), 5))
        y = shift(x, sr, d)
    else:
        y = psola(x, sr, f0, voiced, hop, d)
    return soft_ceiling(formant(shift(y, sr, val(p, env, "transpose")), sr, p["formant"]))


@fx("pitch", "Pitch shift", "voice", "Changes pitch without speed; formants can stay or follow", {
    "semitones": P(3.0, -36, 36, unit="st"), "formant": P(0.0, -12, 12, "extra throat size change", "st"), "keep_formants": P(True, desc="on keeps the same person, off is the tape effect"),
}, presets={"up_third": {"semitones": 4}, "down_fourth": {"semitones": -5}, "octave_up": {"semitones": 12}, "octave_down": {"semitones": -12}, "tape_fast": {"semitones": 5, "keep_formants": False}}, tags="pitch shifter transpose")  # fmt: skip
def pitch(x, sr, p, env):
    return soft_ceiling(formant(shift(x, sr, val(p, env, "semitones"), p["keep_formants"]), sr, p["formant"]))


@fx("formant", "Formant shift", "voice", "Smaller or bigger throat at the same pitch", {
    "semitones": P(4.0, -12, 12, "up is smaller", "st"),
}, presets={"small_head": {"semitones": 5}, "big_chest": {"semitones": -4}, "slightly_fuller": {"semitones": -1.5}}, tags="timbre gender throat vocal transformer")  # fmt: skip
def formant_fx(x, sr, p, env):
    return soft_ceiling(formant(x, sr, p["semitones"]))


def diatonic(note: np.ndarray, steps: int, key: str, scale: str) -> np.ndarray:
    """Shift in semitones that moves each note by ``steps`` scale degrees."""
    pcs = sorted((KEYS.index(key) + s) % 12 for s in SCALES[scale])
    grid = np.array([o * 12 + s for o in range(-1, 12) for s in pcs], float)
    i = np.argmin(np.abs(grid[None] - note[:, None]), 1)
    return grid[np.clip(i + steps, 0, len(grid) - 1)] - grid[i]


@fx("harmonizer", "Harmonizer", "voice", "Adds backing voices that follow the melody in key", {
    "voices": P("3, 5", desc="scale steps per voice, e.g. '3, 5' (thirds and fifths up), '-4, 8'"), "key": P("C", options=KEYS), "scale": P("major", options=[s for s in SCALES if s not in ("octaves", "fifths", "chromatic")]),
    "level": P(0.6, 0, 1), "width": P(0.8, 0, 1), "tune": P(True, desc="also tune the voices to the key"), "dry": P(1.0, 0, 1),
}, presets={"thirds": {"voices": "3"}, "triad": {}, "choir": {"voices": "-8, -4, 3, 5, 8", "level": 0.5}, "octaves": {"voices": "-8, 8"}, "dark_low": {"voices": "-8, -5", "level": 0.7, "scale": "minor"}}, tags="harmony choir backing vocals intervals")  # fmt: skip
def harmonizer(x, sr, p, env):
    try:
        steps = [int(float(v)) for v in str(p["voices"]).replace(" ", ",").split(",") if v]
    except ValueError:
        raise UserError(f"harmonizer.voices: {p['voices']!r} is not a list of numbers", "Example: 3, 5") from None
    f0, conf, hop = track_pitch(x, sr)
    note = 69 + 12 * np.log2(np.maximum(f0, 20) / 440)
    voiced = conf > 0.62
    tgt = snap_notes(note, voiced, p["key"], p["scale"])
    out = np.zeros_like(x)
    m = np.repeat(x.mean(1, keepdims=True), 2, 1)
    pos = np.arange(len(x)) / hop
    k = max(1, len(steps))
    for v, s in enumerate(steps[:8]):
        d = diatonic(tgt, s - 1 if s > 0 else s + 1, p["key"], p["scale"])  # musicians count the first note as 1
        d = ndimage.median_filter(d, 9, mode="nearest") + ((tgt - note) * voiced if p["tune"] else 0)
        d = ndimage.uniform_filter1d(d, 5, mode="nearest") + 0.05 * (-1) ** v
        y = shift(m, sr, np.interp(pos, np.arange(len(d)), d))
        lag = int((0.011 + 0.006 * v) * sr)
        y = np.concatenate([np.zeros((lag, 2), np.float32), y])[: len(x)]
        pan = 0.5 + 0.5 * p["width"] * (-1) ** v * (1 - 0.4 * (v // 2) / k)
        out += y * np.array([np.sqrt(1 - pan), np.sqrt(pan)], np.float32)
    out = pass_filter(out, sr, "highpass", 110, 12)
    return soft_ceiling(x * p["dry"] + out * col(val(p, env, "level")) * np.float32(1.4 / np.sqrt(k)))


# --------------------------------------------------------------------------- synthetic voices


def carrier(n: int, sr: int, midis: list[float], detune: float = 0.08) -> np.ndarray:
    """Bright saw chord to be shaped by a voice."""
    t = np.arange(n) / sr
    y = np.zeros(n)
    for k in midis:
        for d in (-detune, 0, detune):
            f = 440 * 2 ** ((k + d - 69) / 12)
            h = np.arange(1, max(2, int(min(9000, sr * 0.4) / f)))
            u = (f * t + 0.37 * k + d) % 1.0
            # Band-limited saw: naive ramp minus a smoothed step around the jump.
            dt = f / sr
            blep = np.where(u < dt, u / dt * 2 - (u / dt) ** 2 - 1, np.where(u > 1 - dt, ((u - 1) / dt) ** 2 + 2 * (u - 1) / dt + 1, 0))
            y += (2 * u - 1 - blep) * (len(h) > 0)
    return y / max(1, len(midis) * 3)


def cross_synth(voice: np.ndarray, car: np.ndarray, sr: int, noise: float, win: int = 1024, lifter: int = 40, seed: int = 3) -> np.ndarray:
    """Give a carrier the moving spectral envelope of a voice (what a vocoder does, with continuous bands)."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(win, 1 / sr)
    both = np.stack([voice, car], 1).astype(np.float32)

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        v, c = np.abs(sp[:, :, 0]), sp[:, :, 1]
        ev, ec = envelope_of(v, lifter), envelope_of(np.abs(c) + 1e-5, lifter)
        g = np.exp(np.clip(ev, -11, 8))
        y = c * np.exp(-ec) * g
        # Consonants: hand the top end over to noise when it dominates.
        hi, lo = (v[:, f > 3500] ** 2).mean(1), (v[:, (f > 150) & (f < 1800)] ** 2).mean(1)
        s = np.clip(np.log10((hi + 1e-10) / (lo + 1e-10)) + 0.9, 0, 1)[:, None] * noise
        nz = np.exp(2j * np.pi * rng.random(v.shape)) * g * 0.9
        y = y * (1 - s) + nz * np.clip(s + noise * 0.12 * (f > 3000), 0, 1)
        return np.stack([y, y], 2).astype(np.complex64)

    return stft_map(both, fn, win, win // 4)


@fx("vocoder", "Vocoder", "voice", "A synth chord that talks", {
    "notes": P("A2, E3, A3, C4", desc="comma-separated chord"), "noise": P(0.7, 0, 1, "keeps S and T understandable"), "bands": P(0.5, 0, 1, "fewer to more detail"), "wet": P(1.0, 0, 1), "chorus": P(0.4, 0, 1),
}, presets={"minor_chord": {}, "major_chord": {"notes": "C3, G3, C4, E4"}, "bass_robot": {"notes": "A1, A2", "chorus": 0.1}, "sad_android": {"notes": "D3, F3, A3, C4"}, "talk_box": {"notes": "A2", "bands": 0.9, "chorus": 0.0}, "synth_choir": {"notes": "C3, E3, G3, B3, D4", "chorus": 0.8}}, tags="robot synth chord daft talkbox electronic")  # fmt: skip
def vocoder(x, sr, p, env):
    v, _ = compress(x, sr, -28, 3, 5, 80)
    v = pass_filter(v.mean(1), sr, "highpass", 90, 12)
    v = sosf(v, rbj("high_shelf", 3000, sr, 0.7, 5))
    c = carrier(len(x), sr, [float(k) for k in notes(p["notes"])])
    y = cross_synth(v, c, sr, p["noise"], lifter=int(24 + 40 * p["bands"]))
    if p["chorus"] > 0:
        y = use(y, sr, "chorus", wet=0.6 * p["chorus"], voices=3, rate=0.5)
    y = level_match(y, x)
    w = np.asarray(val(p, env, "wet"))
    return limit_peaks(x * col(1 - w) + y * col(w), sr, -0.5)


def monotone(x: np.ndarray, sr: int, hz: float) -> np.ndarray:
    """Classic robotisation: every frame restarted in phase, so the pitch is the frame rate."""
    hop = max(32, round(sr / hz))

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        s = np.abs(sp)
        s[:, 1::2] *= -1  # centre the pulse in the window
        return s.astype(np.complex64)

    return stft_map(x, fn, hop * 4, hop)


@fx("robot", "Robot", "voice", "Flat, metallic machine voice", {
    "pitch": P(95.0, 40, 300, "speaking pitch", "Hz"), "metal": P(0.4, 0, 1), "grit": P(0.25, 0, 1), "amount": P(1.0, 0, 1),
}, presets={"classic": {}, "small_droid": {"pitch": 210, "metal": 0.6}, "war_machine": {"pitch": 58, "metal": 0.7, "grit": 0.7}, "voice_assistant": {"pitch": 150, "metal": 0.12, "grit": 0.0, "amount": 0.85}, "space_robot": {"pitch": 120, "metal": 0.8, "grit": 0.15}}, tags="android machine cyborg droid")  # fmt: skip
def robot(x, sr, p, env):
    y = sosf(monotone(x, sr, p["pitch"]), rbj("highpass", 40, sr))
    if p["metal"] > 0:  # short tuned comb: a metal throat
        d = int(sr / (p["pitch"] * 6.02))
        ir = np.zeros(d * 14 + 1, np.float32)
        ir[::d] = (0.62 ** np.arange(15)) * (-1.0) ** np.arange(15)
        y = y * (1 - 0.5 * p["metal"]) + level_match(convolve(y, np.repeat(ir[:, None], 2, 1)), y) * np.float32(0.75 * p["metal"])
    y = sosf(y, np.stack([rbj("highpass", 90, sr), rbj("peak", 2200, sr, 0.8, 4)]))
    if p["grit"] > 0:
        y = use(y, sr, "bitcrush", bits=10 - 4 * p["grit"], sample_rate=16000 - 8000 * p["grit"], wet=0.8)
    y = level_match(y, x)
    return limit_peaks(x * (1 - p["amount"]) + y * p["amount"], sr, -0.5)


def whisperise(x: np.ndarray, sr: int, seed: int = 8) -> np.ndarray:
    n = len(x)
    nz = np.random.default_rng(seed).standard_normal(n)
    y = cross_synth(sosf(x.mean(1), rbj("highpass", 180, sr)), nz, sr, 0.0, win=1024, lifter=44)
    return sosf(y, np.stack([rbj("highpass", 350, sr, 0.6), rbj("low_shelf", 900, sr, 0.6, -7), rbj("peak", 2600, sr, 0.7, 4), rbj("high_shelf", 6000, sr, 0.7, 3)]))


@fx("whisper", "Whisper", "voice", "Turns speech into breath", {
    "amount": P(1.0, 0, 1, "blend from voice to whisper"), "close": P(0.5, 0, 1, "distance of the lips to the ear"),
}, presets={"secret": {}, "asmr": {"close": 1.0}, "ghostly": {"amount": 0.75, "close": 0.2}}, tags="asmr breath unvoiced secret")  # fmt: skip
def whisper(x, sr, p, env):
    y, _ = compress(whisperise(x, sr), sr, -30, 3, 5, 90)
    y = level_match(sosf(y, rbj("low_shelf", 220, sr, 0.7, 8 * p["close"])), x) * np.float32(0.75)
    a = np.asarray(val(p, env, "amount"))
    return limit_peaks(x * col(np.cos(a * np.pi / 2)) + y * col(np.sin(a * np.pi / 2)), sr, -1)


# --------------------------------------------------------------------------- characters

Chain = list[tuple[str, dict[str, Any]]]
CHARACTERS: dict[str, dict[str, Any]] = {
    # id: pitch and throat size in semitones, then a chain of other effects
    "chipmunk": {"name": "Chipmunk", "desc": "Sped-up cartoon rodent", "pitch": 8, "size": 5.5, "tags": "squirrel alvin cute high", "chain": [("presence", {"amount_db": 2})]},
    "helium": {"name": "Helium", "desc": "Same pitch-ish, tiny throat: balloon gas", "pitch": 1.5, "size": 6.5, "tags": "balloon funny", "chain": []},
    "elf": {"name": "Elf", "desc": "Small, light and magical", "pitch": 5, "size": 3.2, "tags": "fairy pixie santa helper", "chain": [("chorus", {"wet": 0.18, "rate": 1.1}), ("reverb_plate", {"wet": 0.12, "predelay_ms": 20})]},
    "child": {"name": "Child", "desc": "Younger, smaller voice", "pitch": 5.5, "size": 3.6, "tags": "kid baby kiddo", "chain": []},
    "male_to_female": {"name": "Male to female", "desc": "Higher pitch and shorter throat", "pitch": 6, "size": 2.6, "tags": "gender woman queen", "chain": [("high_shelf", {"gain_db": 1.5, "freq": 6000})]},
    "female_to_male": {"name": "Female to male", "desc": "Lower pitch and longer throat", "pitch": -6, "size": -2.8, "tags": "gender man", "chain": [("low_shelf", {"gain_db": 2, "freq": 160})]},
    "granny": {"name": "Granny", "desc": "Thin, shaky old voice", "pitch": 3, "size": 1.5, "tags": "old lady grandma witch", "chain": [("vibrato", {"rate": 6.3, "depth": 42, "shape": "random"}), ("tremolo", {"rate": 6.8, "depth": 0.28, "shape": "random"}), ("highpass", {"cutoff": 260, "slope": "12"})]},
    "witch": {"name": "Witch", "desc": "Cackling, nasal and unsettling", "pitch": 4, "size": 3, "tags": "halloween evil hag", "chain": [("peak", {"freq": 1300, "gain": 6}), ("overdrive", {"drive": 0.12, "tone": 0.8}), ("vibrato", {"rate": 5, "depth": 30}), ("reverb_church", {"space": "cave", "wet": 0.18})]},
    "deep": {"name": "Deep voice", "desc": "Lower and fuller, still natural", "pitch": -4, "size": -2, "tags": "low bass movie", "chain": [("low_shelf", {"gain_db": 3, "freq": 140})]},
    "movie_trailer": {"name": "Trailer voice", "desc": "In a world… huge, close and compressed", "pitch": -4.5, "size": -2.4, "tags": "announcer epic cinema voice of god", "chain": [("low_shelf", {"gain_db": 4, "freq": 130}), ("compressor", {"threshold_db": -28, "ratio": 5, "makeup_db": 7}), ("presence", {"amount_db": 4}), ("reverb_hall", {"space": "small_hall", "wet": 0.1, "predelay_ms": 35})]},
    "giant": {"name": "Giant", "desc": "Slow mountain of a creature", "pitch": -8, "size": -5.5, "tags": "ogre troll huge", "chain": [("sub_enhancer", {"amount": 0.7, "freq": 130}), ("reverb_church", {"space": "cave", "wet": 0.2, "size": 1.4})]},
    "monster": {"name": "Monster", "desc": "Growling beast with a gravel throat", "pitch": -7, "size": -4.5, "tags": "beast werewolf zombie growl", "chain": [("growl", {"amount": 0.7}), ("overdrive", {"drive": 0.3, "tone": 0.45}), ("sub_enhancer", {"amount": 0.6})]},
    "demon": {"name": "Demon", "desc": "Several voices at once, from below", "pitch": -5, "size": -3.5, "tags": "devil possessed hell satan", "chain": [("layers", {"steps": (-7, -12, 0.35), "level": 0.8}), ("growl", {"amount": 0.35}), ("overdrive", {"drive": 0.2, "tone": 0.5}), ("reverse_reverb", {"wet": 0.16, "dry": 1.0, "length": 0.4}), ("reverb_church", {"space": "chapel", "wet": 0.13})]},
    "zombie": {"name": "Zombie", "desc": "Broken throat, half whisper", "pitch": -3, "size": -2.5, "tags": "undead horror", "chain": [("growl", {"amount": 1.0}), ("whisper", {"amount": 0.45}), ("wow_flutter", {"wow": 0.4, "drift": 0.8})]},
    "alien": {"name": "Alien", "desc": "Liquid, inharmonic visitor", "pitch": 2, "size": 3, "tags": "ufo extraterrestrial et", "chain": [("ring_mod", {"freq": 48, "wet": 0.45}), ("freq_shift", {"shift": 55, "wet": 0.6}), ("flanger", {"rate": 0.8, "wet": 0.4}), ("chorus", {"wet": 0.35, "depth_ms": 4})]},
    "insect": {"name": "Insect", "desc": "Buzzing hive mind", "pitch": 7, "size": 6, "tags": "bug fly swarm", "chain": [("tremolo", {"rate": 38, "depth": 0.85, "shape": "saw_down"}), ("doubler", {"voices": 4, "detune": 30, "amount": 0.7})]},
    "ghost": {"name": "Ghost", "desc": "Airy, wavering, already half gone", "pitch": 0, "size": 1.5, "tags": "spirit ethereal wispy haunted", "chain": [("whisper", {"amount": 0.55}), ("vibrato", {"rate": 4.2, "depth": 70}), ("reverse_reverb", {"wet": 0.3, "dry": 0.9, "length": 0.6}), ("reverb_church", {"space": "ice_cave", "wet": 0.18})]},
    "santa": {"name": "Santa", "desc": "Warm, round and jolly", "pitch": -3.5, "size": -3.2, "tags": "christmas grandpa ho ho", "chain": [("low_shelf", {"gain_db": 4, "freq": 180}), ("tremolo", {"rate": 5.5, "depth": 0.12}), ("reverb_room", {"space": "living_room", "wet": 0.14})]},
    "drunk": {"name": "Drunk", "desc": "Sliding pitch, sleepy tone", "pitch": -1.5, "size": -1, "tags": "tired dizzy tipsy", "chain": [("vibrato", {"rate": 0.8, "depth": 170, "shape": "random"}), ("lowpass", {"cutoff": 5200, "slope": "12"})]},
    "anonymous": {"name": "Anonymous witness", "desc": "Disguised voice for interviews", "pitch": -4.5, "size": -2, "tags": "disguise hidden identity documentary", "chain": [("layers", {"steps": (-0.35,), "level": 0.6}), ("lowpass", {"cutoff": 3800, "slope": "24"}), ("mp3_artifacts", {"codec": "gsm"})]},
    "villain": {"name": "Masked villain", "desc": "Breathing mask, dark and close", "pitch": -5.5, "size": -3, "tags": "darth vader bane mask", "chain": [("speaker_box", {"device": "tin_can", "amount": 0.35, "drive": 0.2}), ("compressor", {"threshold_db": -30, "ratio": 5, "makeup_db": 8}), ("flanger", {"rate": 0.05, "depth": 0.1, "delay_ms": 6, "wet": 0.22, "feedback": 0.4}), ("reverb_chamber", {"space": "drum_room", "wet": 0.16})]},
    "trickster": {"name": "Trickster", "desc": "Voice jumps between tiny and huge", "pitch": 0, "size": 0, "tags": "trickster chaos split losing sanity", "chain": [("layers", {"steps": (7, -8), "level": 0.8}), ("tremolo", {"rate": 3, "depth": 0.4, "shape": "random"})]},
    "energetic": {"name": "Energetic", "desc": "A touch higher, brighter and punchier", "pitch": 1.2, "size": 0.7, "tags": "hype bright excited sales", "chain": [("compressor", {"threshold_db": -26, "ratio": 4, "makeup_db": 6}), ("presence", {"amount_db": 4}), ("exciter", {"amount": 0.35})]},
    "sweet": {"name": "Sweet", "desc": "Softer, warmer and slightly higher", "pitch": 1.5, "size": 0.9, "tags": "soft gentle bestie", "chain": [("tilt_eq", {"tilt": 1.5}), ("deesser", {"amount_db": 8}), ("reverb_plate", {"wet": 0.12, "predelay_ms": 25})]},
}  # fmt: skip


def growl(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Vocal-fry roughness: amplitude and pitch jitter at a few tens of Hz, only while the voice sounds."""
    n = len(x)
    rng = np.random.default_rng(13)
    jit = np.interp(np.arange(n), np.arange(0, n + 1200, 600), rng.uniform(22, 42, len(np.arange(0, n + 1200, 600))))
    ph = np.cumsum(jit) / sr
    am = 1 - amount * 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * ph)) ** 2
    y = x * col(am)
    sub = y * col(np.where(np.floor(ph) % 2 == 0, 1, 1 - 0.5 * amount))
    return level_match(sub, x)


def layers(x: np.ndarray, sr: int, steps: tuple[float, ...], level: float) -> np.ndarray:
    out = x.copy()
    for i, s in enumerate(steps):
        y = shift(x, sr, s, formants=abs(s) < 3)
        lag = int((0.008 + 0.007 * i) * sr)
        out += np.concatenate([np.zeros((lag, 2), np.float32), y])[: len(x)] * np.float32(level)
    return level_match(out, x)


def run_chain(x: np.ndarray, sr: int, chain: Chain, strength: float) -> np.ndarray:
    for fid, params in chain:
        if fid == "growl":
            x = growl(x, sr, params["amount"] * strength)
        elif fid == "layers":
            x = layers(x, sr, params["steps"], params["level"] * strength)
        elif fid == "peak":
            x = sosf(x, rbj("peak", params["freq"], sr, 1.2, params["gain"] * strength))
        else:
            y = use(x, sr, fid, **params)
            x = x * (1 - strength) + y * strength if strength < 1 else y
    return x


def _character(fid: str, c: dict[str, Any]) -> None:
    @fx(fid, c["name"], "voice", c["desc"], {
        "pitch": P(float(c["pitch"]), -24, 24, unit="st"), "size": P(float(c["size"]), -12, 12, "throat size: up is smaller", "st"), "character": P(1.0, 0, 1, "strength of everything else"),
    }, presets={"subtle": {"pitch": c["pitch"] * 0.6, "size": c["size"] * 0.6, "character": 0.55}, "extreme": {"pitch": c["pitch"] * 1.35 if c["pitch"] else 0.0, "size": float(np.clip(c["size"] * 1.35, -9, 9)), "character": 1.0}}, tags="voice changer " + c["tags"])  # fmt: skip
    def _run(x, sr, p, env):
        y = recolor(x, sr, val(p, env, "pitch"), p["size"])
        y = run_chain(level_match(y, x), sr, c["chain"], p["character"])
        return limit_peaks(level_match(y, x), sr, -0.5)


for _id, _c in CHARACTERS.items():
    _character(_id, _c)


# --------------------------------------------------------------------------- devices and places


def _noise(n: int, sr: int, lo: float, hi: float, seed: int, ch: int = 1) -> np.ndarray:
    y = np.random.default_rng(seed).standard_normal((n, ch)).astype(np.float32)
    y = pass_filter(pass_filter(y, sr, "highpass", lo, 12), sr, "lowpass", hi, 12)
    return np.repeat(y, 2, 1) if ch == 1 else y


def _ref(x: np.ndarray) -> float:
    return max(float(np.sqrt((x**2).mean())), 0.01)


@fx("telephone", "Telephone", "voice", "Narrow phone line", {
    "quality": P(0.5, 0, 1, "0 is a bad old line, 1 a clean mobile call"), "noise": P(0.3, 0, 1), "amount": P(1.0, 0, 1),
}, presets={"landline": {"quality": 0.6, "noise": 0.2}, "mobile": {"quality": 0.9, "noise": 0.0}, "old_line": {"quality": 0.1, "noise": 0.8}, "other_end_in_film": {"quality": 0.7, "noise": 0.1}}, tags="phone call line gsm")  # fmt: skip
def telephone(x, sr, p, env):
    q = p["quality"]
    y, _ = compress(np.repeat(x.mean(1, keepdims=True), 2, 1), sr, -28, 4, 3, 70)
    lo, hi = 420 - 140 * q, 2600 + 900 * q
    y = pass_filter(pass_filter(y, sr, "highpass", lo, 24), sr, "lowpass", hi, 36)
    y = sosf(y, rbj("peak", 1900, sr, 1.0, 5 - 2 * q))
    top = max(float(np.percentile(np.abs(y), 99.5)), 1e-4)
    y = saturate(y / top, sr, lambda u: np.tanh(u * (3.2 - 2 * q)), 2) * np.float32(top)
    y = use(y, sr, "mp3_artifacts", codec="gsm")
    y = level_match(pass_filter(y, sr, "lowpass", hi * 1.1, 24), x)
    if p["noise"] > 0:
        y = y + (_noise(len(x), sr, 500, 3000, 31) + sosf(dust(len(x), sr, np.random.default_rng(5), 0.5, 1.5), rbj("lowpass", 3000, sr))) * np.float32(_ref(x) * 0.09 * p["noise"])
    return limit_peaks(x * (1 - p["amount"]) + y * p["amount"], sr, -0.5)


@fx("walkie_talkie", "Walkie-talkie", "voice", "Two-way radio: squeezed, clipped, with squelch between phrases", {
    "drive": P(0.6, 0, 1), "static": P(0.5, 0, 1), "squelch": P(True, desc="click and noise burst when a phrase ends"),
}, presets={"handheld": {}, "police": {"drive": 0.45, "static": 0.35}, "pilot": {"drive": 0.5, "static": 0.7, "squelch": False}, "battlefield": {"drive": 0.95, "static": 1.0}}, tags="radio police pilot cb military comms")  # fmt: skip
def walkie_talkie(x, sr, p, env):
    n = len(x)
    y, _ = compress(np.repeat(x.mean(1, keepdims=True), 2, 1), sr, -34, 8, 2, 60)
    y = pass_filter(pass_filter(y, sr, "highpass", 480, 24), sr, "lowpass", 2900, 24)
    top = max(float(np.percentile(np.abs(y), 99)), 1e-4)
    g = 1.5 + 9 * p["drive"]
    y = saturate(y / top, sr, lambda u: np.clip(u * g, -1, 1) * 0.7 + np.tanh(u * g) * 0.3, 2)
    y = level_match(pass_filter(sosf(y.astype(np.float32), rbj("peak", 1700, sr, 1.1, 5)), sr, "lowpass", 3300, 24), x)
    ref = _ref(x)
    lv = smooth_rms_db(x, sr, 0.05)
    talk = lv > max(np.percentile(lv, 92) - 24, -58)
    talk = ndimage.binary_closing(np.pad(talk, 400), iterations=int(0.12 * sr / HOP))[400:-400]
    nz = _noise(n, sr, 600, 4200, 41)
    bed = np.repeat(np.where(talk, 1.0, 0.25), HOP)[:n]
    y = y + nz * col(ndimage.uniform_filter1d(bed, 400) * ref * 0.16 * p["static"])
    if p["squelch"]:
        for e in np.flatnonzero(np.diff(talk.astype(int)) == -1) * HOP:
            m = min(int(0.13 * sr), n - e)
            if m > 200:
                w = np.exp(-np.arange(m) / (0.05 * sr))
                w[: min(m, 60)] *= np.linspace(0, 1, min(m, 60))
                y[e : e + m] += nz[e : e + m] * col(w * ref * 1.5)
    return limit_peaks(y, sr, -0.5)


@fx("old_radio", "Old radio", "voice", "AM broadcast from a wooden set", {
    "age": P(0.6, 0, 1), "static": P(0.4, 0, 1), "drift": P(0.3, 0, 1, "fading reception"),
}, presets={"1940s": {"age": 0.85, "static": 0.55}, "am_talk": {"age": 0.4, "static": 0.25, "drift": 0.1}, "shortwave": {"age": 0.7, "static": 0.8, "drift": 1.0}, "announcer_1950s": {"age": 0.55, "static": 0.1, "drift": 0.0}}, tags="am broadcast vintage 1950s hollywood shortwave")  # fmt: skip
def old_radio(x, sr, p, env):
    n = len(x)
    y, _ = compress(np.repeat(x.mean(1, keepdims=True), 2, 1), sr, -30, 5, 4, 90)
    y = pass_filter(pass_filter(y, sr, "highpass", 130 + 180 * p["age"], 12), sr, "lowpass", 6500 - 3300 * p["age"], 24)
    top = max(float(np.percentile(np.abs(y), 99.5)), 1e-4)
    y = saturate(y / top, sr, lambda u: np.tanh(u * (1 + 2.5 * p["age"]) + 0.15) - np.tanh(0.15), 2) * np.float32(top)
    y = use(y.astype(np.float32), sr, "speaker_box", device="transistor_radio" if p["age"] > 0.7 else "tube_tv", drive=0.3, amount=0.8)
    y = level_match(sosf(y, rbj("highpass", 60, sr)), x)
    ref = _ref(x)
    if p["drift"] > 0:
        f = 0.5 + 0.5 * lfo(phase(n, sr, 0.35), "random", 17)
        y = tvf(y, sr, 1500 + 5000 * f, 0.7) * col(1 - 0.6 * p["drift"] * (1 - f)) * np.float32(p["drift"]) + y * np.float32(1 - p["drift"])
        t = np.arange(n) / sr
        whistle = np.sin(2 * np.pi * np.cumsum(900 + 500 * lfo(phase(n, sr, 0.2), "random", 3)) / sr) * 0.02 * p["drift"]
        y = y + col(whistle * ref * 4 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t)))
    if p["static"] > 0:
        y = y + (_noise(n, sr, 400, 5000, 51) * np.float32(0.14) + sosf(dust(n, sr, np.random.default_rng(6), 1.6, 1.4), rbj("lowpass", 4500, sr))) * np.float32(ref * p["static"])
    return limit_peaks(y, sr, -0.5)


@fx("megaphone", "Megaphone", "voice", "Shouted through a horn, with street echo", {
    "drive": P(0.6, 0, 1), "echo": P(0.4, 0, 1), "space": P("street", options=["street", "alley", "stadium", "parking_garage", "field"]),
}, presets={"protest": {}, "stadium": {"space": "stadium", "echo": 0.8}, "toy": {"drive": 0.9, "echo": 0.0}, "police_officer": {"drive": 0.5, "space": "street", "echo": 0.5}}, tags="bullhorn loudhailer speaker shout")  # fmt: skip
def megaphone(x, sr, p, env):
    y, _ = compress(x, sr, -30, 5, 3, 70)
    y = use(y, sr, "speaker_box", device="pa_horn", drive=p["drive"])
    if p["echo"] > 0:
        y = y + convolve(y, make_ir(p["space"], sr)) * np.float32(p["echo"] * 0.6)
    return limit_peaks(level_match(y, x), sr, -0.5)


@fx("pa_announcement", "PA announcement", "voice", "Station, airport or store loudspeakers", {
    "place": P("station", options=["station", "airport", "store", "school"]), "wet": P(0.6, 0, 1), "chime": P(False, desc="ding-dong before the message"),
}, presets={"station": {}, "airport": {"place": "airport"}, "supermarket": {"place": "store", "wet": 0.35}, "school_intercom": {"place": "school"}}, tags="tannoy airport train announcement market broadcast")  # fmt: skip
def pa_announcement(x, sr, p, env):
    y, _ = compress(x, sr, -28, 4, 4, 80)
    if p["chime"]:
        t = np.arange(int(1.6 * sr)) / sr
        c = np.zeros((len(t), 2), np.float32)
        for o, f in ((0.0, 659.3), (0.5, 523.3)):
            u = np.maximum(t - o, 0)
            c += col((t >= o) * np.exp(-u * 3.2) * (np.sin(2 * np.pi * f * u) + 0.25 * np.sin(2 * np.pi * 2.76 * f * u) * np.exp(-u * 6)) * 0.18)
        m = min(len(c), len(y))
        y = y.copy()
        y[:m] = y[:m] * 0.15 + c[:m]
    dev, space, k = {"station": ("pa_horn", "arena", 0.9), "airport": ("tv", "arena", 0.8), "store": ("laptop", "warehouse", 0.6), "school": ("transistor_radio", "corridor", 0.7)}[p["place"]]
    y = use(y, sr, "speaker_box", device=dev, drive=0.35)
    y = y * np.float32(1 - 0.4 * p["wet"]) + convolve(y, make_ir(space, sr, 0.8)) * np.float32(p["wet"] * k)
    return limit_peaks(level_match(y, x), sr, -0.5)


@fx("intercom", "Intercom", "voice", "Door phone or baby monitor", {
    "buzz": P(0.4, 0, 1), "drive": P(0.5, 0, 1),
}, presets={"door": {}, "spaceship": {"buzz": 0.15, "drive": 0.3}, "baby_monitor": {"buzz": 0.7, "drive": 0.65}}, tags="door phone monitor speaker")  # fmt: skip
def intercom(x, sr, p, env):
    n = len(x)
    t = np.arange(n) / sr
    y, _ = compress(x, sr, -32, 6, 3, 80)
    hum = sum(np.sin(2 * np.pi * 50 * k * t + k) / k for k in (2, 3, 5, 7, 9, 12, 17)) * 0.25
    y = y + col(hum * _ref(x) * 0.5 * p["buzz"]) + _noise(n, sr, 800, 5000, 61) * np.float32(_ref(x) * 0.12 * p["buzz"])
    y = use(y, sr, "speaker_box", device="toy", drive=p["drive"])
    y = pass_filter(y, sr, "lowpass", 3800, 24)
    return limit_peaks(level_match(y, x), sr, -0.5)


@fx("next_room", "Next room", "voice", "Heard through a wall, a door or a floor", {
    "barrier": P("wall", options=["door", "wall", "floor_above", "window", "car_window"]), "amount": P(1.0, 0, 1), "level_db": P(-4.0, -24, 6, unit="dB"),
}, presets={"neighbours": {}, "behind_door": {"barrier": "door"}, "party_upstairs": {"barrier": "floor_above", "level_db": 0}, "outside_window": {"barrier": "window"}}, tags="muffled wall door neighbour indoor muffler womb")  # fmt: skip
def next_room(x, sr, p, env):
    fc, slope, bump, space, wet = {"door": (900, 18, 260, "corridor", 0.35), "wall": (420, 24, 170, "living_room", 0.5), "floor_above": (230, 24, 85, "living_room", 0.4), "window": (1500, 12, 400, "field", 0.3), "car_window": (1100, 18, 200, "car", 0.5)}[p["barrier"]]
    y = x * np.float32(0.7) + convolve(x, make_ir(space, sr)) * np.float32(wet)
    y = pass_filter(y, sr, "lowpass", fc, 24 if slope > 12 else 12)
    y = sosf(y, np.stack([rbj("peak", bump, sr, 1.1, 5), rbj("high_shelf", fc * 2, sr, 0.6, -8)]))
    y = np.repeat(y.mean(1, keepdims=True), 2, 1) * 0.7 + y * 0.3
    y = level_match(y, x) * np.float32(db2lin(p["level_db"]))
    a = np.asarray(val(p, env, "amount"))
    return soft_ceiling(x * col(1 - a) + y * col(a))


def bubbles(n: int, sr: int, rng: np.random.Generator, rate: float) -> np.ndarray:
    """Air bubbles: short sine blips that rise in pitch as they shrink."""
    out = np.zeros((n + sr, 2), np.float32)
    clusters = rng.poisson(rate * n / sr)
    for _ in range(clusters):
        i0 = rng.integers(0, max(1, n))
        for _k in range(int(rng.integers(2, 9))):
            i = i0 + int(rng.exponential(0.06) * sr)
            if i >= n:
                continue
            d = rng.uniform(0.02, 0.09)
            m = int(d * sr)
            t = np.arange(m) / sr
            f0 = rng.uniform(320, 1500)
            y = np.sin(2 * np.pi * (f0 * t + f0 * rng.uniform(1, 5) * t * t)) * np.exp(-t * 5 / d) * np.minimum(1, t * 900) * rng.uniform(0.2, 1)
            pan = rng.uniform(0.1, 0.9)
            out[i : i + m] += (y[:, None] * [np.sqrt(1 - pan), np.sqrt(pan)]).astype(np.float32)
    return out[:n]


@fx("underwater", "Underwater", "voice", "Submerged, wobbling and bubbly", {
    "depth": P(0.6, 0, 1), "bubbles": P(0.4, 0, 1), "movement": P(0.5, 0, 1),
}, presets={"pool": {"depth": 0.35}, "deep_sea": {"depth": 1.0, "bubbles": 0.25}, "drowning": {"depth": 0.75, "bubbles": 1.0, "movement": 1.0}, "in_womb": {"depth": 0.95, "bubbles": 0.0, "movement": 0.25}}, tags="submerged water mermaid drowned bubbles womb")  # fmt: skip
def underwater(x, sr, p, env):
    n = len(x)
    m = 0.5 + 0.5 * lfo(phase(n, sr, 0.9), "random", 19)
    dep = at(val(p, env, "depth"), np.arange(n))
    fc = (2600 * 0.13**dep) * (1 + p["movement"] * (m - 0.4))
    y = use(x, sr, "chorus", rate=0.35, depth_ms=4 * p["movement"] + 0.5, voices=2, wet=0.5)
    y = pass_filter(y, sr, "lowpass", fc, 24, 0.12)
    y = y * 0.75 + pass_filter(convolve(y, make_ir("tunnel", sr, 0.35)), sr, "lowpass", 1400, 12) * 0.45
    y = level_match(y, x)
    if p["bubbles"] > 0:
        b = bubbles(n, sr, np.random.default_rng(23), 2.2 * p["bubbles"] + 0.4)
        y = y + pass_filter(b, sr, "lowpass", 2600, 12) * np.float32(_ref(x) * 1.1 * p["bubbles"])
    return limit_peaks(y, sr, -0.5)


@fx("cave", "Cave", "voice", "Speaking deep inside a cave", {
    "size": P(1.0, 0.5, 2.5), "wet": P(0.55, 0, 1.2), "drips": P(0.3, 0, 1, "water drops"), "ice": P(False, desc="hard, glittering ice walls"),
}, presets={"cavern": {}, "small_grotto": {"size": 0.6, "wet": 0.4}, "ice_cave": {"ice": True}, "abyss": {"size": 2.2, "wet": 0.9}}, tags="cavern grotto echo ice")  # fmt: skip
def cave(x, sr, p, env):
    n = len(x)
    src = x
    if p["drips"] > 0:
        rng = np.random.default_rng(29)
        d = np.zeros((n + sr, 2), np.float32)
        for i in rng.integers(0, n, rng.poisson(0.9 * n / sr) + 1):
            t = np.arange(int(0.05 * sr)) / sr
            f = rng.uniform(900, 2600)
            d[i : i + len(t)] += col(np.sin(2 * np.pi * (f * t + 6 * f * t * t)) * np.exp(-t * 90)) * np.float32(rng.uniform(0.3, 1))
        src = x + d[:n] * np.float32(_ref(x) * 0.9 * p["drips"])
    wet = convolve(src, make_ir("ice_cave" if p["ice"] else "cave", sr, 1.0, round(p["size"], 2)))
    return limit_peaks(x * 0.8 + wet * col(val(p, env, "wet")) * 0.9, sr, -0.5)


@fx("in_your_head", "Inner thoughts", "voice", "Voice-over from inside the head: close, soft, floating", {
    "amount": P(0.6, 0, 1), "echo": P(0.4, 0, 1),
}, presets={"thoughts": {}, "psychic": {"amount": 0.9, "echo": 0.7}, "dream": {"amount": 0.8, "echo": 1.0}}, tags="thought psychic dream inner monologue ethereal")  # fmt: skip
def in_your_head(x, sr, p, env):
    a = p["amount"]
    w = level_match(whisperise(x, sr), x) * np.float32(0.35 * a)
    y = sosf(x, np.stack([rbj("highpass", 130, sr), rbj("low_shelf", 250, sr, 0.7, 2 * a), rbj("high_shelf", 5000, sr, 0.7, 3 * a)]))
    side = binaural((x + w).mean(1), sr, np.full(len(x), np.pi / 2)) + binaural((x + w).mean(1), sr, np.full(len(x), -np.pi / 2))[:, ::1]
    y = y + w + side * np.float32(0.25 * a)
    y = use(y, sr, "ping_pong", time_ms=230, feedback=0.35, wet=0.22 * p["echo"], high_cut=4200)
    y = y + convolve(y, make_ir("plate", sr, 1.4)) * np.float32(0.25 * p["echo"])
    return limit_peaks(level_match(y, x), sr, -0.5)


@fx("space_helmet", "Astronaut helmet", "voice", "Inside a helmet, over a comms link", {
    "helmet": P(0.6, 0, 1), "comms": P(0.6, 0, 1), "beeps": P(True, desc="quindar tones around phrases"),
}, presets={"moon": {}, "diver": {"comms": 0.2, "helmet": 0.9, "beeps": False}}, tags="astronaut nasa helmet comms space")  # fmt: skip
def space_helmet(x, sr, p, env):
    n = len(x)
    y = use(x, sr, "speaker_box", device="tin_can", drive=0.1, amount=0.6 * p["helmet"])
    r = use(y, sr, "walkie_talkie", drive=0.35, static=0.6, squelch=False)
    y = y * np.float32(1 - p["comms"]) + r * np.float32(p["comms"])
    if p["beeps"]:
        lv = smooth_rms_db(x, sr, 0.05)
        talk = ndimage.binary_closing(np.pad(lv > max(np.percentile(lv, 92) - 24, -58), 800), iterations=int(0.35 * sr / HOP))[800:-800]
        d = np.diff(talk.astype(int), prepend=0)
        for e, f in [(i, 2525.0) for i in np.flatnonzero(d == 1)] + [(i, 2475.0) for i in np.flatnonzero(d == -1)]:
            i = max(0, int(e) * HOP - int(0.12 * sr))
            m = min(int(0.22 * sr), n - i)
            if m > 500:
                y[i : i + m] += col(np.sin(2 * np.pi * f * np.arange(m) / sr) * np.clip(np.minimum(np.arange(m), m - np.arange(m)) / 200, 0, 1) * _ref(x) * 0.5)
    return limit_peaks(level_match(y, x), sr, -0.5)


@fx("glitched_ai", "Glitched AI", "voice", "Corrupted computer voice: tuned, doubled, breaking up", {
    "pitch": P(130.0, 60, 300, unit="Hz"), "corruption": P(0.4, 0, 1), "mix": P(0.8, 0, 1),
}, presets={"rogue_ai": {}, "friendly_ai": {"corruption": 0.0, "mix": 0.45, "pitch": 190}, "meltdown": {"corruption": 1.0, "pitch": 80}}, tags="computer glitch cyber psyelectro electronic")  # fmt: skip
def glitched_ai(x, sr, p, env):
    y = monotone(x, sr, p["pitch"]) * 0.7 + shift(monotone(x, sr, p["pitch"]), sr, 12.0, False) * 0.25
    y = sosf(y, rbj("highpass", 45, sr))
    y = level_match(x * np.float32(1 - p["mix"]) + level_match(y, x) * np.float32(p["mix"]), x)
    y = y + freq_shift(y, sr, 7.0)[:, ::-1] * np.float32(0.35)
    if p["corruption"] > 0:
        y = use(y, sr, "glitch", amount=0.7 * p["corruption"], step="1/32", bpm=110, crush=0.9, gaps=0.5, seed=3)
    y = y + convolve(y, make_ir("short_plate", sr)) * np.float32(0.18)
    return limit_peaks(level_match(y, x), sr, -0.5)


# --------------------------------------------------------------------------- one-knob chains


@fx("podcast_voice", "Podcast voice", "voice", "One knob: clean, level and polish a spoken recording", {
    "amount": P(0.6, 0, 1), "warmth": P(0.4, 0, 1), "denoise": P(0.4, 0, 1), "target_lufs": P(-18.0, -30, -10, "about this loud when done", "LUFS"),
}, presets={"natural": {"amount": 0.4}, "studio": {}, "tight_radio": {"amount": 0.95, "warmth": 0.6, "target_lufs": -16}}, tags="podcast speech polish clean one knob studio sound")  # fmt: skip
def podcast_voice(x, sr, p, env):
    a = p["amount"]
    y = pass_filter(x, sr, "highpass", 75, 24)
    if p["denoise"] > 0:
        y = noise_reduction(y, sr, 4 + 20 * p["denoise"], 0.45)
    y = apply_gain_db(y, ride_gain(y, sr, -22, 0.35 + 0.55 * a, 0.5, 16, 14))
    y = use(y, sr, "deesser", amount_db=4 + 7 * a, sensitivity=0.4 + 0.2 * a)
    y = sosf(y, np.stack([rbj("peak", 300, sr, 1.0, -3 * a), rbj("low_shelf", 150, sr, 0.7, 4 * p["warmth"]), rbj("peak", 3600, sr, 0.8, 3 * a), rbj("high_shelf", 9500, sr, 0.7, 2.5 * a)]))
    y, _ = compress(y, sr, -25, 1.5 + 2 * a, 8, 110, 10)
    y, _ = compress(y, sr, -20, 1.2 + 1.5 * a, 25, 250, 12)
    return use(y, sr, "loudness_match", lufs=p["target_lufs"], ceiling_db=-1.0)


@fx("broadcast_voice", "Broadcast voice", "voice", "Big, dense radio-presenter sound", {
    "amount": P(0.7, 0, 1), "bass": P(0.5, 0, 1), "air": P(0.5, 0, 1),
}, presets={"morning_show": {}, "late_night": {"bass": 0.9, "air": 0.3}, "news": {"amount": 0.55, "bass": 0.3, "air": 0.6}}, tags="radio dj announcer dense presenter the voice")  # fmt: skip
def broadcast_voice(x, sr, p, env):
    a = p["amount"]
    y = apply_gain_db(pass_filter(x, sr, "highpass", 65, 24), ride_gain(x, sr, -20, 0.7 * a, 0.6, 14, 14))
    y = use(y, sr, "clean_silence", reduction_db=10 * a, fade_ms=160)
    y = use(y, sr, "multiband_compressor", preset="broadcast", low_gain=1 + 5 * p["bass"], high_gain=1 + 4 * p["air"], makeup_db=4 + 4 * a)
    y = use(y, sr, "deesser", amount_db=10, sensitivity=0.55)
    y = use(y, sr, "tube", drive=0.15 + 0.25 * a, bias=0.4, compress=0.3)
    y = x * np.float32(1 - a) + y * np.float32(a) if a < 0.3 else y
    return use(y, sr, "loudness_match", lufs=-15.0, ceiling_db=-1.0)


@fx("enhance_voice", "Enhance voice", "voice", "Clears up a bad recording: noise, room and dullness in one go", {
    "amount": P(0.6, 0, 1), "denoise": P(0.6, 0, 1), "dereverb": P(0.4, 0, 1), "brightness": P(0.4, 0, 1),
}, presets={"phone_video": {}, "noisy_street": {"denoise": 1.0, "dereverb": 0.2}, "echoey_room": {"dereverb": 0.9, "denoise": 0.4}, "gentle": {"amount": 0.35}}, tags="vocal enhancer clarity restore speech cleanup crisp")  # fmt: skip
def enhance_voice(x, sr, p, env):
    a = p["amount"]
    y = pass_filter(x, sr, "highpass", 85, 24)
    y = noise_reduction(y, sr, 4 + 26 * p["denoise"] * a, 0.5)
    if p["dereverb"] > 0:
        y = use(y, sr, "dereverb", amount=p["dereverb"] * a, room=0.6)
    y = use(y, sr, "match_eq", target="speech", amount=0.55 * a, max_db=7)
    if p["brightness"] > 0:
        y = use(y, sr, "exciter", amount=0.5 * p["brightness"] * a, freq=3500)
    y = use(y, sr, "deesser", amount_db=8, sensitivity=0.5)
    y = apply_gain_db(y, ride_gain(y, sr, -21, 0.6 * a, 0.5, 14, 12))
    return limit_peaks(y, sr, -1)


@fx("voice_over_music", "Voice focus", "voice", "Makes speech cut through music or crowd noise", {
    "amount": P(0.6, 0, 1), "center": P(True, desc="pull the voice to the middle"),
}, presets={"focus": {}, "strong": {"amount": 1.0}}, tags="intelligibility focus dialogue clarity crisper singer")  # fmt: skip
def voice_over_music(x, sr, p, env):
    a = p["amount"]
    lo, mid, hi = band_split(x, sr, [220, 5200])
    m, _ = compress(mid, sr, -30, 1.5 + 2.5 * a, 5, 90)
    y = lo * np.float32(db2lin(-9 * a)) + sosf(m, rbj("peak", 2700, sr, 0.7, 6 * a)) * np.float32(db2lin(5 * a)) + hi * np.float32(db2lin(-3 * a))
    if p["center"]:
        s = (y[:, :1] - y[:, 1:]) / 2 * np.float32(1 - 0.85 * a)
        c = y.mean(1, keepdims=True)
        y = np.concatenate([c + s, c - s], 1)
    return limit_peaks(level_match(y, x) * np.float32(1.1), sr, -1)


