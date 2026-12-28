"""Spectral repair: takes a sound out of a box in time and frequency and carries what surrounds it across the hole.

The band of the box is lifted out with a linear-phase filter and replaced by real pieces of the same band from just before and just after,
each placed where its waveform continues the one it follows. Copied sound keeps its texture, its stereo picture and a natural phase, which
invented noise does not. Every sample outside the box in time stays exactly as it was.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from .registry import P, fx

SIDE = 1.5  # seconds of surroundings used on each side
Box = tuple[float, float]


def lift(x: np.ndarray, sr: int, f0: float, f1: float) -> np.ndarray:
    """The part of x between f0 and f1, without any delay."""
    lo, hi = f0 > 25, f1 < sr * 0.46
    if not lo and not hi:
        return x.copy()
    edge = min(f0 if lo else f1, (f1 - f0) if lo and hi else f1)
    taps, beta = signal.kaiserord(70, float(np.clip(edge * 0.25, 25, 600)) / (sr / 2))
    taps |= 1
    h = np.asarray(signal.firwin(taps, [f0, f1] if lo and hi else f0 if lo else f1, window=("kaiser", beta), pass_zero=not lo, fs=sr))  # type: ignore[arg-type]
    y = signal.fftconvolve(np.pad(x, ((taps // 2, taps // 2), (0, 0))), h[:, None], mode="valid", axes=0)
    return y[: len(x)]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


def join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross-fade a into b at constant loudness, whether the two are in step or unrelated."""
    k = (np.arange(len(a)) + 0.5) / len(a)
    k = (k * k * (3 - 2 * k))[:, None]
    r = float((a * b).sum() / (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-20))
    return (a * (1 - k) + b * k) / np.sqrt((1 - k) ** 2 + k**2 + 2 * max(0.0, r) * k * (1 - k))


def carry_on(ctx: np.ndarray, n: int, over: int) -> np.ndarray | None:
    """n more samples after ctx: pieces of ctx, each starting where the waveform fits what came before it, at the level ctx ends with."""
    m = len(ctx)
    over = min(over, m // 5)
    if over < 16:
        return None
    step = min(int(2.5 * over), m // 2 - over)
    size = over + step
    level = rms(ctx[-min(m, 4 * over) :])
    starts = m - size + 1
    csum = np.concatenate([[0.0], np.cumsum((ctx**2).sum(1))])
    power = lambda a, k: np.maximum(csum[a + k] - csum[a], 0) / (k * ctx.shape[1])  # noqa: E731
    at = np.arange(starts)
    body = np.sqrt(power(at + over, step))
    off = np.abs(20 * np.log10((body + 1e-7) / (level + 1e-7)))
    head = np.sqrt(power(at, over) * over * ctx.shape[1]) + 1e-9
    used = np.zeros(starts)
    out, have = np.zeros((over + n + size, ctx.shape[1])), over
    out[:over] = ctx[-over:]
    while have < over + n:
        tail = out[have - over : have]
        fit = sum(signal.fftconvolve(ctx[: starts + over - 1, c], tail[::-1, c], mode="valid") for c in range(ctx.shape[1]))
        like = fit / (head * (np.sqrt((tail**2).sum()) + 1e-9))
        p = int(np.argmax(like - 0.04 * off - used))
        g = float(np.clip((level + 1e-7) / (body[p] + 1e-7), 0.35, 2.0))
        out[have - over : have] = join(tail, ctx[p : p + over] * g)
        out[have : have + step] = ctx[p + over : p + size] * g
        used[max(0, p - step // 2) : p + step // 2] += 0.35  # the same piece over and over would buzz
        have += step
    return out[over : over + n]


def fill(before: np.ndarray, after: np.ndarray, n: int, over: int) -> np.ndarray:
    """n samples that lead from one side to the other: the left side carried forwards, the right side backwards, joined where they agree best."""
    a = carry_on(before, n, over)
    b = carry_on(after[::-1], n, over)
    if a is None or b is None:
        got = a if a is not None else b[::-1] if b is not None else None
        return got if got is not None else np.zeros((n, before.shape[1]))
    b = b[::-1]
    la, lb = (max(rms(q), 1e-7) for q in (before[-4 * over :], after[: 4 * over]))
    t = ((np.arange(n) + 0.5) / n)[:, None]
    a, b = a * (lb / la) ** t, b * (la / lb) ** (1 - t)  # both follow one level line from left to right
    w = min(2 * over, n)
    cs = np.concatenate([[0.0], np.cumsum((a * b).sum(1))])
    lo, hi = int((n - w) * 0.25), int((n - w) * 0.75)
    i = lo + int(np.argmax(cs[lo + w : hi + w + 1] - cs[lo : hi + 1]))
    return np.concatenate([a[:i], join(a[i : i + w], b[i : i + w]), b[i + w :]])


def heal(x: np.ndarray, sr: int, box: Box, f0: float, f1: float, strength: float = 1.0) -> np.ndarray:
    """x with the band f0..f1 redrawn between two sample positions, which may lie outside x when a clip was cut through the box."""
    i, j = max(0, round(box[0])), min(len(x), round(box[1]))
    f0, f1 = sorted((float(np.clip(f0, 0, sr / 2)), float(np.clip(f1, 0, sr / 2))))
    if j - i < 16 or f1 - f0 < 1 or strength <= 0:
        return x
    side = int(SIDE * sr)
    lo, hi = max(0, i - side), min(len(x), j + side)
    seg = np.asarray(x[lo:hi], np.float64)
    a, b = i - lo, j - lo
    over = int(np.clip(1.5 / max(f0, 1), 0.012, 0.04) * sr)
    ramp = int(min(np.clip(1.5 / (f1 - f0), 0.004, 0.02) * sr, (b - a) / 6))
    k = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / max(1, ramp))
    w = np.ones(b - a)
    if a > 0:
        w[:ramp] = k
    if b < len(seg):
        w[len(w) - ramp :] = k[::-1]
    w = w[:, None] * min(1.0, strength)
    now = seg
    for _ in range(2):  # the filter smears the unwanted sound over its surroundings; the second pass takes them from the repaired sound
        band = lift(now, sr, f0, f1)
        new = fill(band[:a], band[b:], b - a, over)
        now = seg.copy()
        now[a:b] += w * (new - lift(seg, sr, f0, f1)[a:b])
    out = np.array(x, np.float32)
    out[i:j] = now[a:b]
    return out


def box_of(ramp: np.ndarray, sr: int, rate: int = 240) -> Box | None:
    """Where a curve that runs straight from 0 to 1 starts and ends, in samples; ends outside the clip are found from its slope."""
    inside = np.flatnonzero((ramp > 0) & (ramp < 1))
    if len(inside) < 2:
        return None
    a, b = int(inside[0]), int(inside[-1])
    edge = sr // rate + 1  # the curve is sampled at control rate, so its corners are blunt
    if b - a > 3 * edge:
        a, b = a + edge * (ramp[a] < 0.02 or a > 0), b - edge
    k = (float(ramp[b]) - float(ramp[a])) / (b - a)
    if k <= 0:
        return None
    start = a - float(ramp[a]) / k
    return start, start + 1 / k


@fx("spectral_repair", "Spectral repair", "restore", "Takes a cough, ring or squeak out of a box in time and frequency and fills it from its surroundings; use op repair_sound", {
    "box": P({"kf": [{"t": 0.5, "v": 0}, {"t": 0.7, "v": 1}]}, desc="where: two keyframes in clip seconds, 0 at the start and 1 at the end of the sound to remove. They move with every trim and split"),
    "f0": P(20.0, 0, 24000, "lowest frequency of the sound", "Hz"), "f1": P(20000.0, 20, 24000, "highest frequency", "Hz"), "strength": P(1.0, 0, 1, "1 takes it out completely, 0.7 by 10 dB"),
}, tags="spectral healing heal cough ring click squeak remove spectrogram repair")  # fmt: skip
def spectral_repair(x, sr, p, env):
    ramp = env("box")
    box = box_of(ramp, sr) if ramp is not None else None
    return heal(x, sr, box, p["f0"], p["f1"], p["strength"]) if box else x


# --------------------------------------------------------------------------- looking at a box


def spectrum(x: np.ndarray, sr: int, win: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Mean power in twelve bands an octave: (frequencies, power)."""
    m = x.mean(1) if x.ndim == 2 else x
    if len(m) < win:
        m = np.pad(m, (0, win - len(m)))
    fr = np.lib.stride_tricks.sliding_window_view(m, win)[:: win // 4]
    pw = (np.abs(np.fft.rfft(fr * np.hanning(win), axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(win, 1 / sr)
    c = np.geomspace(50, min(20000, sr * 0.45), 104)
    half = 2 ** (1 / 24)
    lo, hi = np.searchsorted(f, c / half), np.searchsorted(f, c * half)
    cs = np.concatenate([[0.0], np.cumsum(pw)])
    hi = np.maximum(hi, lo + 1)
    return c, (cs[hi] - cs[lo]) / (hi - lo)


def find_band(x: np.ndarray, sr: int, i: int, j: int) -> tuple[float, float] | None:
    """The frequencies in which samples i..j stand out from what surrounds them."""
    gap = int(0.03 * sr)
    sides = [q for q in (x[max(0, i - gap - sr) : max(0, i - gap)], x[j + gap : j + gap + sr]) if len(q) >= 2048]
    if not sides:
        return None
    f, inside = spectrum(x[i:j], sr)
    around = np.max([spectrum(q, sr)[1] for q in sides], 0)
    more = 10 * np.log10((inside + 1e-9) / (around + 1e-9))
    level = 10 * np.log10(inside + 1e-9)
    out = np.flatnonzero((ndimage.median_filter(more, 3) > 7) & (level > level[more > 7].max(initial=-99) - 35))
    if not len(out):
        return None
    return float(max(0.0, f[out[0]] / 2 ** (1.5 / 12))), float(min(sr / 2, f[out[-1]] * 2 ** (1.5 / 12)))


def box_levels(was: np.ndarray, now: np.ndarray, sr: int, i: int, j: int, f0: float, f1: float) -> dict[str, float]:
    """Level of the band before, after and around the box, and just outside its two ends, in dB."""
    lo, hi = max(0, i - sr), min(len(was), j + sr)
    a, b = i - lo, j - lo
    p, q = lift(was[lo:hi].astype(np.float64), sr, f0, f1), lift(now[lo:hi].astype(np.float64), sr, f0, f1)
    db = lambda v: round(20 * float(np.log10(rms(v) + 1e-6)), 1)  # noqa: E731
    near, gap = int(0.012 * sr), int(0.06 * sr)
    around = np.concatenate([q[: max(0, a - gap)], q[b + gap :]])
    d = {"was_db": db(p[a:b]), "now_db": db(q[a:b])}
    if len(around) > sr // 20:
        d["around_db"] = db(around)
    d["start_db"], d["end_db"] = db(p[max(0, a - near) : a]) if a else -120.0, db(p[b : b + near]) if b < len(p) else -120.0
    return d
