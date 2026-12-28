"""The chain behind enhance_speech: echo, tone, level, dynamics, loudness."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..audio.engine import limit, measure
from ..audio.source import SR

N, H = 2048, 512
# long-term level of a close, well recorded voice per third-octave band, dB relative to 500 Hz (after Byrne et al. 1994, softened above 4 kHz)
TARGET = {100: -9, 125: -4, 160: -2, 200: 0, 250: 0.5, 315: 0, 400: 0.5, 500: 0, 630: -1, 800: -3.5, 1000: -5.5, 1250: -6.5, 1600: -7.5, 2000: -9, 2500: -9.5, 3150: -10, 4000: -11, 5000: -12.5, 6300: -13.5, 8000: -15, 10000: -17.5, 12500: -21}


def stft(x: np.ndarray) -> np.ndarray:
    win = np.hanning(N + 1)[:-1].astype(np.float32)
    y = np.pad(x, (N, N + (-len(x)) % H))
    v = np.lib.stride_tricks.sliding_window_view(y, N)[::H]
    return np.fft.rfft(v * win, axis=1).astype(np.complex64)


def istft(s: np.ndarray, n: int) -> np.ndarray:
    win = np.hanning(N + 1)[:-1].astype(np.float32)
    f = np.fft.irfft(s, N, axis=1).astype(np.float32) * win
    out = np.zeros(len(f) * H + N, np.float32)
    for k in range(N // H):
        part = f[k :: N // H]
        flat = part.reshape(-1)
        out[k * H : k * H + len(flat)] += flat
    return out[N : N + n] / 1.5  # sum of squared Hann windows at 75 % overlap


def dereverb(x: np.ndarray, amount: float, progress: Callable[[float], None]) -> np.ndarray:
    """Takes out late echo. Linear prediction finds what repeats from 40 ms on (WPE, Nakatani 2010); a soft gain removes what is left."""
    out = np.empty_like(x)
    block, pad = SR * 30, SR
    for i in range(0, len(x), block):
        a, b = max(0, i - pad), min(len(x), i + block + pad)
        s = stft(x[a:b])
        d = _wpe(s)
        # what the prediction could not explain: energy that only decays after louder frames
        p = np.abs(d) ** 2
        late = np.zeros_like(p)
        fall = math.exp(-6.9 * 2 * H / SR / 0.45)  # decay of a 0.45 s room per frame
        env = np.zeros(p.shape[1], p.dtype)
        back = 4
        for t in range(back, len(p)):
            env = np.maximum(env * fall, p[t - back])
            late[t] = env
        g = np.sqrt(np.maximum(1 - 0.10 * amount * late / (p + 1e-12), (1 - 0.75 * amount) ** 2))
        g = np.apply_along_axis(lambda v: np.convolve(v, [0.25, 0.5, 0.25], "same"), 1, g)
        g[1:] = np.maximum(g[1:], g[:-1] * 0.6)
        d = s * (1 - amount) + d * amount
        y = istft(d * g, b - a)
        out[i : min(len(x), i + block)] = y[i - a : i - a + min(len(x), i + block) - i]
        progress(min(1.0, (i + block) / len(x)))
    return out


def _wpe(s: np.ndarray, taps: int = 10, delay: int = 4, rounds: int = 2) -> np.ndarray:
    T, _F = s.shape
    if T < taps * 8:
        return s
    top = int(9000 / SR * N)  # little speech echo above
    X = s[:, 1:top].T  # F, T
    past = np.zeros((X.shape[0], taps, T), np.complex64)
    for k in range(taps):
        past[:, k, delay + k :] = X[:, : T - delay - k]
    Y = X
    for _ in range(rounds):
        w = np.abs(Y) ** 2
        w = 1 / np.maximum(w, 1e-5 * w.mean(1, keepdims=True) + 1e-14)
        pw = past * w[:, None]
        R = pw @ past.conj().transpose(0, 2, 1)
        r = pw @ X.conj()[:, :, None]
        R += (1e-4 * np.trace(R, axis1=1, axis2=2).real[:, None, None] / taps + 1e-20) * np.eye(taps)
        G = np.linalg.solve(R.astype(np.complex128), r.astype(np.complex128)).astype(np.complex64)
        Y = X - (G.conj().transpose(0, 2, 1) @ past)[:, 0]
    out = s.copy()
    out[:, 1:top] = Y.T
    return out


def frames_db(m: np.ndarray, hop: int = 480) -> np.ndarray:
    n = max(1, len(m) // hop)
    return 10 * np.log10((m[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-10) if len(m) >= hop else np.array([-100.0])


def spoken(lv: np.ndarray) -> np.ndarray:
    """Frames with voice in them."""
    lo, hi = np.percentile(lv, 10), np.percentile(lv, 95)
    return lv > max(hi - 32, lo + 0.35 * (hi - lo), -62)


def tone(m: np.ndarray, k: float) -> tuple[np.ndarray, dict[str, float]]:
    """Gain per band (dB) that brings the voice's average colour close to a studio voice."""
    s = np.abs(stft(m[: SR * 600])) ** 2
    lv = 10 * np.log10(s.sum(1) + 1e-12)
    on = lv > np.percentile(lv, 95) - 22
    p = s[on].mean(0) if on.any() else s.mean(0)
    f = np.fft.rfftfreq(N, 1 / SR)
    c = np.array(list(TARGET))
    have = np.array([10 * np.log10(p[(f >= b / 2 ** (1 / 6)) & (f < b * 2 ** (1 / 6))].sum() + 1e-14) if ((f >= b / 2 ** (1 / 6)) & (f < b * 2 ** (1 / 6))).any() else np.nan for b in c])
    have = np.where(np.isnan(have), np.interp(c, c[~np.isnan(have)], have[~np.isnan(have)]), have)
    want = np.array([float(v) for v in TARGET.values()])
    core = (c >= 200) & (c <= 3150)
    have -= (have - want)[core].mean()
    d = want - have
    # bands with nothing in them (phone line, low sample rate) must not be pumped up
    empty = have < want - 24
    d = np.convolve(np.pad(d, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid")
    d = np.clip(d * 0.6 * k, -7, 5)
    d[c < 200] = np.minimum(d[c < 200], 2)
    d[empty] = np.minimum(d[empty], 0)
    d -= d[core].mean()
    return d, {str(int(b)): round(float(v), 1) for b, v in zip(c, d) if b in (125, 250, 500, 1000, 2000, 4000, 8000)}


def apply_tone(x: np.ndarray, d: np.ndarray) -> np.ndarray:
    from scipy.signal import oaconvolve

    size = 4096
    f = np.fft.rfftfreq(size, 1 / SR)
    c = np.array(list(TARGET), float)
    g = np.interp(np.log2(np.maximum(f, 20)), np.log2(c), d)
    g = 10 ** (g / 20) * np.clip((f - 45) / 35, 0, 1) ** 2  # rumble out below 80 Hz
    ir = np.roll(np.fft.irfft(g), size // 2) * np.hanning(size)
    return oaconvolve(x, ir[:, None], axes=0)[size // 2 : size // 2 + len(x)].astype(np.float32)


def ride(x: np.ndarray, k: float) -> tuple[np.ndarray, float]:
    """Slow gain that brings every phrase to the same level, like a hand on the fader. Pauses keep the gain around them."""
    from scipy.ndimage import gaussian_filter1d

    m = x.mean(1)
    lv = frames_db(m)
    on = spoken(lv)
    if on.sum() < 20:
        return x, 0.0
    p = 10 ** (lv / 10) * on
    w = gaussian_filter1d(on.astype(float), 60) + 1e-4  # 0.6 s
    near = 10 * np.log10(gaussian_filter1d(p, 60) / w + 1e-10)
    goal = float(np.median(near[on]))
    g = np.clip((goal - near) * min(1.0, 0.25 + 0.75 * k) * 0.9, -10, 14)
    g[w < 0.05] = np.nan
    idx = np.arange(len(g))
    ok = ~np.isnan(g)
    if not ok.any():
        return x, 0.0
    g = np.interp(idx, idx[ok], g[ok])
    g = gaussian_filter1d(g, 15)
    gain = 10 ** (np.interp(np.arange(len(x)) / 480, idx + 0.5, g) / 20)
    return (x * gain[:, None]).astype(np.float32), float(np.percentile(g[on], 95) - np.percentile(g[on], 5))


def deess(x: np.ndarray, k: float) -> np.ndarray:
    """Lower 5-10 kHz only while it is louder than the voice around it."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from scipy.signal import butter, sosfiltfilt

    sos = butter(2, [4800, 11000], "band", fs=SR, output="sos")
    hi = sosfiltfilt(sos, x, axis=0).astype(np.float32)
    a, b = frames_db(hi.mean(1), 240), frames_db(x.mean(1), 240)
    n = min(len(a), len(b))
    over = np.where(b[:n] > -55, a[:n] - b[:n] + 7, 0)  # sibilants: most of the sound sits in this band
    cut = gaussian_filter1d(maximum_filter1d(np.clip(over * 0.9 * k, 0, 9 * k), 3), 1.0)
    g = 10 ** (-np.interp(np.arange(len(x)) / 240, np.arange(n) + 0.5, cut) / 20)
    return x - hi * (1 - g[:, None]).astype(np.float32)


def master(x: np.ndarray, k: float, lufs: float, progress: Callable[[float, str], None]) -> tuple[np.ndarray, dict[str, object]]:
    import pedalboard as pb

    did: dict[str, object] = {}
    mono = bool(np.abs(x[:, 0] - x[:, 1]).max(initial=0) < 1e-3)
    if k > 0.05:
        ch = [dereverb(x[:, c], min(1.0, 0.9 * k), lambda f, c=c: progress(0.5 * (c + f) / (1 if mono else 2), "removing the echo")) for c in range(1 if mono else 2)]
        x = np.stack([ch[0], ch[-1]], 1)
        did["dereverb"] = round(min(1.0, 0.9 * k), 2)
    progress(0.55, "tone")
    d, shown = tone(x.mean(1), k)
    x = apply_tone(x, d)
    did["eq_db"] = shown
    progress(0.7, "levelling")
    x, span = ride(x, k)
    did["level_ride_db"] = round(span, 1)
    x = deess(x, k)
    # light glue: the threshold follows the voice, so quiet recordings are treated the same as loud ones
    lv = frames_db(x.mean(1))
    voice = float(np.percentile(lv[spoken(lv)], 70)) if spoken(lv).any() else -24.0
    x = np.ascontiguousarray(pb.Pedalboard([pb.Compressor(threshold_db=voice - 2, ratio=1 + 1.8 * k, attack_ms=8, release_ms=140)])(x.T, SR).T)
    did["compression"] = f"{1 + 1.8 * k:.1f}:1"
    progress(0.85, "loudness")
    for _ in range(2):  # the limiter takes a little loudness back
        now = measure(x[: SR * 1800])["lufs"]
        if now <= -65:
            break
        x = limit(x * 10 ** ((lufs - now) / 20), -1.0)
    did["loudness_lufs"] = lufs
    progress(1.0, "done")
    return x.astype(np.float32), did
