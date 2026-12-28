"""Equalisers and filters, plus the filter and spectral helpers the other audio modules share.

fx_* modules import helpers only from each other (eq <- dynamics <- space <- modulation <- voice), never from fx.py,
so any of them can be imported first.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pedalboard as pb
from scipy import signal
from scipy.signal import _sosfilt  # the C loop behind sosfilt: calling it per block is 20x cheaper than the wrapper

from ..core.errors import UserError
from .registry import P, fx

# --------------------------------------------------------------------------- shared helpers


def db2lin(d: Any) -> Any:
    return np.power(10.0, np.asarray(d, np.float64) / 20.0)


def lin2db(a: Any) -> Any:
    return 20.0 * np.log10(np.maximum(np.asarray(a, np.float64), 1e-7))


def pedals(x: np.ndarray, sr: int, *plugins: pb.Plugin) -> np.ndarray:
    return pb.Pedalboard(list(plugins))(np.ascontiguousarray(x.T, np.float32), sr).T


def val(p: dict[str, Any], env: Callable[[str], np.ndarray | None], name: str) -> Any:
    """The keyframed curve of a parameter when there is one, else its number."""
    e = env(name)
    return p[name] if e is None else e


def at(v: Any, idx: np.ndarray) -> np.ndarray:
    """Read a number-or-curve at sample positions."""
    v = np.asarray(v, np.float64)
    return np.full(len(idx), float(v)) if v.ndim == 0 else v[np.minimum(idx, len(v) - 1)]


def col(v: Any) -> Any:
    """Shape a curve so it multiplies a stereo block."""
    v = np.asarray(v, np.float32)
    return v[:, None] if v.ndim == 1 else v


def rbj(kind: str, f: Any, sr: int, q: Any = 0.7071, gain: Any = 0.0) -> np.ndarray:
    """Cookbook biquads as second-order sections. Works on arrays: the result is [..., 6]."""
    f = np.clip(np.asarray(f, np.float64), 5.0, sr * 0.49)
    w = 2 * np.pi * f / sr
    c, s = np.cos(w), np.sin(w)
    al = s / (2 * np.maximum(np.asarray(q, np.float64), 0.02))
    a = np.power(10.0, np.asarray(gain, np.float64) / 40)
    if kind == "lowpass":
        b0, b1, b2, a0, a1, a2 = (1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al
    elif kind == "highpass":
        b0, b1, b2, a0, a1, a2 = (1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al
    elif kind == "bandpass":
        b0, b1, b2, a0, a1, a2 = al, 0 * c, -al, 1 + al, -2 * c, 1 - al
    elif kind == "notch":
        b0, b1, b2, a0, a1, a2 = 1 + 0 * al, -2 * c, 1 + 0 * al, 1 + al, -2 * c, 1 - al
    elif kind == "allpass":
        b0, b1, b2, a0, a1, a2 = 1 - al, -2 * c, 1 + al, 1 + al, -2 * c, 1 - al
    elif kind == "peak":
        b0, b1, b2, a0, a1, a2 = 1 + al * a, -2 * c, 1 - al * a, 1 + al / a, -2 * c, 1 - al / a
    elif kind in ("low_shelf", "high_shelf"):
        k = 1.0 if kind == "low_shelf" else -1.0
        r = 2 * np.sqrt(a) * al
        b0 = a * ((a + 1) - k * (a - 1) * c + r)
        b1 = k * 2 * a * ((a - 1) - k * (a + 1) * c)
        b2 = a * ((a + 1) - k * (a - 1) * c - r)
        a0 = (a + 1) + k * (a - 1) * c + r
        a1 = -k * 2 * ((a - 1) + k * (a + 1) * c)
        a2 = (a + 1) + k * (a - 1) * c - r
    else:
        raise UserError(f"Unknown filter type {kind!r}", "Types: lowpass, highpass, bandpass, notch, allpass, peak, low_shelf, high_shelf")
    return np.stack(np.broadcast_arrays(b0 / a0, b1 / a0, b2 / a0, np.ones_like(a0), a1 / a0, a2 / a0), -1)


def sosf(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Filter in blocks, so an hour of audio does not turn into gigabytes of float64."""
    sos = np.atleast_2d(np.asarray(sos, np.float64))
    a = x if x.ndim == 2 else x[:, None]
    out = np.empty(a.shape, np.float32)
    zi = np.zeros((len(sos), 2, a.shape[1]))
    for i in range(0, len(a), 1 << 20):
        y, zi = signal.sosfilt(sos, a[i : i + (1 << 20)].astype(np.float64), axis=0, zi=zi)
        out[i : i + (1 << 20)] = y
    return out if x.ndim == 2 else out[:, 0]


def zero_phase(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return sosf(sosf(x, sos)[::-1], sos)[::-1]


def butter_q(order: int) -> list[float]:
    """Q of each biquad in an even-order Butterworth filter."""
    return [1 / (2 * np.cos((2 * k + 1) * np.pi / (2 * order))) for k in range(order // 2)]


def tvf(x: np.ndarray, sr: int, fc: Any, q: Any = 0.7071, kind: str = "lowpass", gain: Any = 0.0, stages: Sequence[float] | None = None, block: int = 48) -> np.ndarray:
    """Time-varying biquad: cutoff, q and gain may be per-sample curves. ``stages`` lists the Q of each cascaded section."""
    mono = x.ndim == 1
    a = np.array((x[:, None] if mono else x).T, np.float64, order="C")
    n = a.shape[1]
    if n == 0:
        return x
    pos = np.minimum(np.arange(0, n, block) + block // 2, n - 1)
    f, g = at(fc, pos), at(gain, pos)
    qs = [at(q, pos)] if stages is None else [np.full(len(pos), s) for s in stages]
    sos = np.ascontiguousarray(np.stack([rbj(kind, f, sr, qq, g) for qq in qs], 1))
    for ch in range(a.shape[0]):
        zi = np.zeros((1, len(qs), 2))
        row = a[ch : ch + 1]
        for k in range(len(pos)):
            _sosfilt._sosfilt(sos[k], row[:, k * block : (k + 1) * block], zi)
    out = a.T.astype(np.float32)
    return out[:, 0] if mono else out


def pass_filter(x: np.ndarray, sr: int, kind: str, fc: Any, slope: float = 12, reso: float = 0.0) -> np.ndarray:
    """Butterworth low or high pass, 12 to 48 dB per octave, optional resonance at the corner."""
    qs = butter_q(2 * int(np.clip(round(slope / 12), 1, 4)))
    qs[-1] *= 1 + reso * 9
    if np.ndim(fc) == 0:
        return sosf(x, np.stack([rbj(kind, fc, sr, q) for q in qs]))
    return tvf(x, sr, fc, kind=kind, stages=qs)


def stft_map(x: np.ndarray, fn: Callable[[np.ndarray, int], np.ndarray], win: int = 2048, hop: int | None = None, chunk: int = 256) -> np.ndarray:
    """Spectral processing with flat memory. fn(frames [m, bins, channels], index of the first frame) -> same shape.

    Frame i is centred on sample i * hop + hop - win / 2. Chunks arrive in order, so fn may keep state between them;
    a larger ``chunk`` shows it more of the future.
    """
    hop = hop or win // 4
    mono = x.ndim == 1
    a = np.asarray(x[:, None] if mono else x, np.float32)
    n, ch = a.shape
    w = np.sqrt(signal.get_window("hann", win)).astype(np.float32)
    norm = float((w**2).sum()) / hop
    pad = win
    m = (n + pad) // hop + 1
    out = np.zeros((n + pad + win + hop, ch), np.float32)
    for i in range(0, m, chunk):
        k = min(chunk, m - i)
        lo = i * hop - pad + hop
        need = (k - 1) * hop + win
        seg = np.zeros((need, ch), np.float32)
        s0, s1 = max(0, lo), min(n, lo + need)
        if s1 > s0:
            seg[s0 - lo : s1 - lo] = a[s0:s1]
        fr = np.lib.stride_tricks.sliding_window_view(seg, win, axis=0)[::hop][:k]  # [k, ch, win]
        sp = np.fft.rfft(fr * w, axis=2).astype(np.complex64)
        y = fn(sp.transpose(0, 2, 1), i).transpose(0, 2, 1)
        fr = np.fft.irfft(y, win, axis=2).astype(np.float32) * w
        acc = np.zeros((need, ch), np.float32)
        parts = win // hop
        for r in range(parts):  # add frames that do not overlap each other in one go
            sel = fr[r::parts]
            if len(sel):
                flat = sel.transpose(0, 2, 1).reshape(-1, ch)
                acc[r * hop : r * hop + len(flat)] += flat
        o = i * hop
        out[o : o + need] += acc
    y = out[pad - hop : pad - hop + n] / norm
    return y[:, 0] if mono else y


def fir_curve(freqs: Sequence[float], gains: Sequence[float], sr: int, taps: int = 4097) -> np.ndarray:
    """Linear-phase FIR through [frequency, dB] points, interpolated on a log axis."""
    f = np.fft.rfftfreq(taps - 1, 1 / sr)
    g = np.interp(np.log2(np.maximum(f, 1)), np.log2(np.maximum(freqs, 1)), gains)
    h = np.fft.irfft(db2lin(g), taps - 1)
    h = np.roll(h, (taps - 1) // 2)
    return (h * signal.get_window("hann", taps - 1)).astype(np.float32)


def fir_apply(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Convolve with a centred FIR and take its delay out again."""
    d = len(h) // 2
    y = signal.oaconvolve(np.pad(x, ((0, d), (0, 0))), h[:, None], axes=0)[d : d + len(x)]
    return y.astype(np.float32)


def parse_list(v: Any, what: str, example: str) -> list[Any]:
    """Accept a JSON string or a ready list."""
    if isinstance(v, str):
        if not v.strip():
            return []
        try:
            v = json.loads(v)
        except json.JSONDecodeError as e:
            raise UserError(f"{what} is not valid JSON: {e.msg}", f"Example: {example}") from None
    if v is None:
        return []
    if isinstance(v, dict):
        v = [v]
    if not isinstance(v, (list, tuple)):
        raise UserError(f"{what} must be a list", f"Example: {example}")
    return list(v)


def power_spectrum(x: np.ndarray, win: int = 4096) -> np.ndarray:
    """Mean power per bin of the mono sum, louder frames only (so pauses do not colour the result)."""
    m = x.mean(1) if x.ndim == 2 else x
    if len(m) < win:
        m = np.pad(m, (0, win - len(m)))
    step = max(win // 2, len(m) // 2000)
    fr = np.lib.stride_tricks.sliding_window_view(m, win)[::step]
    e = (fr**2).mean(1)
    fr = fr[e >= np.percentile(e, 50)]
    return (np.abs(np.fft.rfft(fr * np.hanning(win), axis=1)) ** 2).mean(0)


# --------------------------------------------------------------------------- equalisers

BANDS_EXAMPLE = '[{"type": "peak", "freq": 3000, "gain": 3, "q": 1.2}, {"type": "highpass", "freq": 80}]'
KINDS = ("peak", "low_shelf", "high_shelf", "highpass", "lowpass", "bandpass", "notch")


@fx("parametric_eq", "Parametric EQ", "eq", "Five sweepable bands, plus any number of extra bands as a list", {
    "low_freq": P(100.0, 20, 500, "low shelf corner", "Hz"), "low_gain": P(0.0, -24, 24, unit="dB"),
    "lowmid_freq": P(300.0, 60, 1500, unit="Hz"), "lowmid_gain": P(0.0, -24, 24, unit="dB"), "lowmid_q": P(1.0, 0.1, 18),
    "mid_freq": P(1000.0, 200, 5000, unit="Hz"), "mid_gain": P(0.0, -24, 24, unit="dB"), "mid_q": P(1.0, 0.1, 18),
    "highmid_freq": P(3500.0, 800, 12000, unit="Hz"), "highmid_gain": P(0.0, -24, 24, unit="dB"), "highmid_q": P(1.0, 0.1, 18),
    "high_freq": P(9000.0, 2000, 18000, "high shelf corner", "Hz"), "high_gain": P(0.0, -24, 24, unit="dB"),
    "bands": P("", desc=f"extra bands, JSON list of {{type, freq, gain, q}}; types: {', '.join(KINDS)}. Example: {BANDS_EXAMPLE}"),
    "output_db": P(0.0, -24, 24, unit="dB"),
}, presets={
    "warm": {"low_gain": 2.5, "lowmid_freq": 250, "lowmid_gain": 1.5, "high_gain": -2},
    "bright": {"highmid_gain": 1.5, "high_gain": 4, "lowmid_gain": -1.5},
    "smile": {"low_gain": 4, "mid_gain": -3, "mid_q": 0.6, "high_gain": 4},
    "mud_cut": {"lowmid_freq": 280, "lowmid_gain": -4.5, "lowmid_q": 1.1},
    "harshness_cut": {"highmid_freq": 3200, "highmid_gain": -4, "highmid_q": 1.6, "high_gain": -1},
    "make_room_for_voice": {"mid_freq": 2200, "mid_gain": -5, "mid_q": 0.7, "lowmid_gain": -2},
    "vocal_air": {"bands": [{"type": "highpass", "freq": 75}, {"type": "high_shelf", "freq": 12000, "gain": 4}], "highmid_gain": 1.5},
}, tags="equalizer peq bands channel eq mud bright warm")  # fmt: skip
def parametric_eq(x, sr, p, env):
    for kind, b in (("low_shelf", "low"), ("peak", "lowmid"), ("peak", "mid"), ("peak", "highmid"), ("high_shelf", "high")):
        g = val(p, env, f"{b}_gain")
        if np.ndim(g) == 0 and abs(g) < 0.01:
            continue
        f = val(p, env, f"{b}_freq")
        q = val(p, env, f"{b}_q") if kind == "peak" else 0.7071
        moving = any(np.ndim(v) for v in (f, g, q))
        x = tvf(x, sr, f, q, kind, g) if moving else sosf(x, rbj(kind, f, sr, q, g))
    sos = []
    for b in parse_list(p["bands"], "parametric_eq.bands", BANDS_EXAMPLE):
        if not isinstance(b, dict) or "freq" not in b:
            raise UserError("parametric_eq.bands: each band needs at least a freq", f"Example: {BANDS_EXAMPLE}")
        kind = str(b.get("type", "peak"))
        if kind not in KINDS:
            raise UserError(f"parametric_eq.bands: unknown type {kind!r}", f"Types: {', '.join(KINDS)}")
        sos.append(rbj(kind, float(b["freq"]), sr, float(b.get("q", 1.0 if kind == "peak" else 0.7071)), float(b.get("gain", b.get("gain_db", 0)))))
    if sos:
        x = sosf(x, np.stack(sos))
    return x * col(db2lin(val(p, env, "output_db")))


GRAPHIC = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def _g(*v: float) -> dict[str, float]:
    return {f"b{f}": float(g) for f, g in zip(GRAPHIC, v)}


@fx("graphic_eq", "Graphic EQ (10 band)", "eq", "One slider per octave, linear phase", {
    **{f"b{f}": P(0.0, -18, 18, f"{f} Hz", "dB") for f in GRAPHIC}, "output_db": P(0.0, -24, 24, unit="dB"),
}, presets={
    "rock": _g(4, 3, 1.5, -1, -2, -0.5, 1.5, 3, 4, 4), "pop": _g(-1, 1, 3, 3.5, 2, 0, -1, -1, 1, 1.5), "jazz": _g(3, 2, 1, 2, -1, -1, 0, 1, 2, 3),
    "classical": _g(3, 2.5, 2, 1, -0.5, -0.5, 0, 1.5, 2.5, 3), "electronic": _g(5, 4, 1, 0, -2, 1, 0.5, 1, 4, 5), "loudness": _g(6, 4, 1, 0, -1.5, 0, 0, 1, 3, 5),
    "speech": _g(-12, -6, -1, 0, 0, 1.5, 3, 3, 1, -2), "small_speakers": _g(-12, -6, 2, 4, 2, 0, 1, 2, 2, 0), "bass_cut": _g(-14, -10, -5, -1, 0, 0, 0, 0, 0, 0), "night": _g(-8, -5, -1, 1, 1, 1, 0.5, 0, -2, -4),
}, tags="equalizer octave sliders")  # fmt: skip
def graphic_eq(x, sr, p, env):
    g = [p[f"b{f}"] for f in GRAPHIC]
    if any(abs(v) > 0.01 for v in g):
        x = fir_apply(x, fir_curve(GRAPHIC, g, sr))
    return x * col(db2lin(val(p, env, "output_db")))


CURVE_EXAMPLE = "[[60, -12], [200, 0], [3000, 3], [12000, -4]]"


@fx("curve_eq", "Curve EQ (FFT filter)", "eq", "Draw any frequency response through points, linear phase", {
    "points": P("[[40, -18], [120, 0], [2500, 0], [5000, 3], [16000, 0]]", desc=f"JSON list of [Hz, dB], e.g. {CURVE_EXAMPLE}"),
    "amount": P(1.0, 0, 2, "scales the whole curve"),
}, presets={
    "voice_clean": {"points": [[40, -30], [90, 0], [250, -2], [500, -1], [3000, 2.5], [6000, 1], [14000, 2]]},
    "am_radio": {"points": [[200, -40], [400, 0], [3000, 3], [5000, 0], [6500, -40]]},
    "kill_mids": {"points": [[200, 0], [500, -18], [3000, -18], [6000, 0]]},
    "kill_lows": {"points": [[180, -60], [260, 0]]}, "only_vocals_range": {"points": [[180, -40], [300, 0], [5000, 0], [8000, -40]]},
}, tags="fft filter scientific arbitrary response linear phase")  # fmt: skip
def curve_eq(x, sr, p, env):
    pts = sorted((float(a[0]), float(a[1])) for a in parse_list(p["points"], "curve_eq.points", CURVE_EXAMPLE) if isinstance(a, (list, tuple)) and len(a) == 2)
    if not pts:
        raise UserError("curve_eq.points is empty", f"Example: {CURVE_EXAMPLE}")
    return fir_apply(x, fir_curve([a for a, _ in pts], [g * p["amount"] for _, g in pts], sr, 8193))


_SLOPE = P("24", desc="dB per octave", options=["12", "24", "36", "48"])


@fx("highpass", "High pass (low cut)", "eq", "Remove everything below the cutoff", {"cutoff": P(80.0, 10, 16000, unit="Hz"), "slope": _SLOPE, "resonance": P(0.0, 0, 1)},
    presets={"voice": {"cutoff": 80}, "rumble": {"cutoff": 45, "slope": "48"}, "thin": {"cutoff": 400}, "tinny": {"cutoff": 1200}}, tags="low cut hpf rumble")  # fmt: skip
def highpass(x, sr, p, env):
    return pass_filter(x, sr, "highpass", val(p, env, "cutoff"), float(p["slope"]), p["resonance"])


@fx("lowpass", "Low pass (high cut)", "eq", "Remove everything above the cutoff", {"cutoff": P(4000.0, 20, 20000, unit="Hz"), "slope": _SLOPE, "resonance": P(0.0, 0, 1)},
    presets={"warm": {"cutoff": 9000, "slope": "12"}, "muffled": {"cutoff": 900}, "behind_door": {"cutoff": 420, "slope": "36"}, "sub_only": {"cutoff": 120, "slope": "48"}}, tags="high cut lpf muffle")  # fmt: skip
def lowpass(x, sr, p, env):
    return pass_filter(x, sr, "lowpass", val(p, env, "cutoff"), float(p["slope"]), p["resonance"])


@fx("bandpass", "Band pass", "eq", "Keep only a range of frequencies", {"low": P(300.0, 20, 15000, unit="Hz"), "high": P(3400.0, 50, 20000, unit="Hz"), "slope": _SLOPE},
    presets={"phone": {}, "mid_focus": {"low": 600, "high": 2500, "slope": "12"}, "tight": {"low": 900, "high": 1500, "slope": "36"}}, tags="telephone range")  # fmt: skip
def bandpass(x, sr, p, env):
    lo, hi = val(p, env, "low"), val(p, env, "high")
    return pass_filter(pass_filter(x, sr, "highpass", np.minimum(lo, hi), float(p["slope"])), sr, "lowpass", np.maximum(lo, hi), float(p["slope"]))


@fx("notch", "Notch", "eq", "Cut one narrow frequency, with optional harmonics", {"freq": P(1000.0, 20, 18000, unit="Hz"), "q": P(12.0, 0.5, 80, "higher is narrower"), "depth_db": P(40.0, 0, 60, unit="dB"), "harmonics": P(0.0, 0, 8)},
    presets={"feedback": {"freq": 2800, "q": 20}, "whine_15k": {"freq": 15734, "q": 40}, "boxy": {"freq": 450, "q": 1.5, "depth_db": 8}}, tags="simple notch band stop whine whistle")  # fmt: skip
def notch(x, sr, p, env):
    f, q = val(p, env, "freq"), val(p, env, "q")
    for k in range(1, int(p["harmonics"]) + 2):
        if np.max(f) * k > sr * 0.47:
            break
        # A deep narrow bell keeps the phase tidy and lets the depth be chosen.
        w = q * db2lin(p["depth_db"] / 2)
        x = tvf(x, sr, np.asarray(f) * k, w, "peak", -p["depth_db"]) if np.ndim(f) or np.ndim(q) else sosf(x, rbj("peak", f * k, sr, w, -p["depth_db"]))
    return x


def _shelf(kind: str, x: np.ndarray, sr: int, f: Any, g: Any, q: float = 0.7071) -> np.ndarray:
    return tvf(x, sr, f, q, kind, g) if np.ndim(f) or np.ndim(g) else sosf(x, rbj(kind, f, sr, q, g))


@fx("low_shelf", "Low shelf", "eq", "Raise or lower everything below a frequency", {"freq": P(150.0, 20, 2000, unit="Hz"), "gain_db": P(4.0, -24, 24, unit="dB"), "q": P(0.7, 0.2, 2)},
    presets={"fuller": {"gain_db": 4}, "leaner": {"gain_db": -6, "freq": 200}}, tags="bass")  # fmt: skip
def low_shelf(x, sr, p, env):
    return _shelf("low_shelf", x, sr, val(p, env, "freq"), val(p, env, "gain_db"), p["q"])


@fx("high_shelf", "High shelf", "eq", "Raise or lower everything above a frequency", {"freq": P(7000.0, 500, 18000, unit="Hz"), "gain_db": P(4.0, -24, 24, unit="dB"), "q": P(0.7, 0.2, 2)},
    presets={"air": {"freq": 11000, "gain_db": 5}, "darker": {"freq": 5000, "gain_db": -6}}, tags="treble air")  # fmt: skip
def high_shelf(x, sr, p, env):
    return _shelf("high_shelf", x, sr, val(p, env, "freq"), val(p, env, "gain_db"), p["q"])


@fx("tilt_eq", "Tilt EQ", "eq", "One knob from darker to brighter around a pivot", {"tilt": P(2.0, -12, 12, "dB at the extremes, positive is brighter", "dB"), "pivot": P(900.0, 200, 4000, unit="Hz")},
    presets={"brighter": {"tilt": 3}, "darker": {"tilt": -3}, "much_darker": {"tilt": -7}}, tags="tone balance")  # fmt: skip
def tilt_eq(x, sr, p, env):
    t, f = val(p, env, "tilt"), val(p, env, "pivot")
    return _shelf("high_shelf", _shelf("low_shelf", x, sr, f, -t, 0.4), sr, f, t, 0.4)


@fx("bass", "Bass boost", "eq", "More low end without mud", {"amount_db": P(6.0, -18, 18, unit="dB"), "freq": P(90.0, 30, 300, unit="Hz"), "tight": P(0.4, 0, 1, "trims the boom above the boost")},
    presets={"subtle": {"amount_db": 3}, "club": {"amount_db": 9, "freq": 70, "tight": 0.7}, "cut": {"amount_db": -9, "freq": 120, "tight": 0}}, tags="bass boost low end sub")  # fmt: skip
def bass(x, sr, p, env):
    g, f = val(p, env, "amount_db"), val(p, env, "freq")
    y = _shelf("low_shelf", x, sr, f, g, 0.8)
    if p["tight"] > 0 and np.max(g) > 0:
        y = sosf(y, rbj("peak", float(np.max(f)) * 3, sr, 0.9, -p["tight"] * float(np.max(g)) * 0.45))
    return sosf(y, rbj("highpass", 24, sr))


@fx("treble", "Treble", "eq", "Raise or lower the highs", {"amount_db": P(4.0, -18, 18, unit="dB"), "freq": P(5500.0, 1500, 14000, unit="Hz")},
    presets={"crisp": {"amount_db": 5}, "soft": {"amount_db": -5}}, tags="highs brightness")  # fmt: skip
def treble(x, sr, p, env):
    return _shelf("high_shelf", x, sr, val(p, env, "freq"), val(p, env, "amount_db"))


@fx("presence", "Presence", "eq", "Bring a voice forward or push it back", {"amount_db": P(4.0, -12, 12, unit="dB"), "freq": P(3800.0, 1500, 7000, unit="Hz"), "width": P(1.0, 0.3, 3, "octaves, roughly")},
    presets={"forward": {"amount_db": 4}, "in_your_face": {"amount_db": 7, "width": 1.6}, "step_back": {"amount_db": -5, "width": 1.6}}, tags="clarity intelligibility voice")  # fmt: skip
def presence(x, sr, p, env):
    f, g, q = val(p, env, "freq"), val(p, env, "amount_db"), 1.2 / p["width"]
    return tvf(x, sr, f, q, "peak", g) if np.ndim(f) or np.ndim(g) else sosf(x, rbj("peak", f, sr, q, g))


VOICE_EQ: dict[str, list[tuple[str, float, float, float]]] = {
    "clear": [("highpass", 80, 0.71, 0), ("peak", 280, 1.0, -3), ("peak", 3200, 0.9, 2.5), ("high_shelf", 9500, 0.7, 2)],
    "deep_male": [("highpass", 65, 0.71, 0), ("low_shelf", 140, 0.7, 2.5), ("peak", 350, 1.1, -3.5), ("peak", 3000, 0.9, 2.5), ("high_shelf", 9000, 0.7, 1.5)],
    "thin_male": [("highpass", 70, 0.71, 0), ("peak", 150, 0.8, 4), ("peak", 420, 1.2, -2), ("peak", 2500, 1.0, 1), ("high_shelf", 9000, 0.7, -1)],
    "female": [("highpass", 110, 0.71, 0), ("peak", 230, 0.9, 1.5), ("peak", 480, 1.2, -2.5), ("peak", 4200, 0.9, 2), ("high_shelf", 11000, 0.7, 2.5)],
    "child": [("highpass", 150, 0.71, 0), ("peak", 350, 0.8, 1.5), ("peak", 3500, 1.4, -2.5), ("high_shelf", 10000, 0.7, 1)],
    "radio_dj": [("highpass", 60, 0.71, 0), ("low_shelf", 170, 0.7, 4.5), ("peak", 420, 0.9, -4), ("peak", 3800, 0.8, 4), ("high_shelf", 10000, 0.7, 3)],
    "laptop_mic": [("highpass", 120, 0.71, 0), ("peak", 200, 0.8, 4), ("peak", 900, 1.0, -3), ("peak", 2600, 1.6, -2.5), ("high_shelf", 8000, 0.7, 4)],
    "phone_mic": [("highpass", 100, 0.71, 0), ("peak", 180, 0.9, 4.5), ("peak", 1100, 0.9, -2.5), ("peak", 3300, 1.3, -2), ("high_shelf", 7500, 0.7, 3.5)],
    "lavalier": [("highpass", 85, 0.71, 0), ("peak", 650, 1.0, -3), ("peak", 4500, 0.7, 4), ("high_shelf", 9000, 0.7, 3)],
    "boomy_room": [("highpass", 110, 0.71, 0), ("peak", 190, 0.9, -5), ("peak", 420, 1.0, -3.5), ("peak", 3500, 0.8, 3), ("high_shelf", 9000, 0.7, 2)],
    "harsh": [("highpass", 80, 0.71, 0), ("peak", 200, 0.8, 1.5), ("peak", 3100, 1.4, -4), ("peak", 6500, 1.8, -3)],
    "asmr": [("highpass", 60, 0.71, 0), ("low_shelf", 180, 0.7, 3), ("peak", 700, 0.8, -3), ("high_shelf", 7000, 0.6, 7)],
}  # fmt: skip


@fx("voice_eq", "Voice EQ", "eq", "Ready-made tone curves for speech", {
    "style": P("clear", desc="which voice or microphone", options=list(VOICE_EQ)), "amount": P(1.0, 0, 2),
}, presets={k: {"style": k} for k in VOICE_EQ}, tags="speech dialogue microphone male female")  # fmt: skip
def voice_eq(x, sr, p, env):
    sos = [rbj(k, f, sr, q, g * p["amount"]) for k, f, q, g in VOICE_EQ[p["style"]]]
    return sosf(x, np.stack(sos))


TARGETS = {
    "speech": ([50, 100, 160, 250, 500, 1000, 2000, 4000, 8000, 14000], [-30, -8, 0, 0, -1, -8, -14, -19, -27, -36]),
    "music": ([30, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 14000], [0, 2, 0, -4, -7, -10, -14, -18, -23, -30]),
    "bright": ([30, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 14000], [-4, -1, -2, -5, -7, -9, -11, -14, -18, -24]),
    "warm": ([30, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 14000], [0, 3, 2, -2, -6, -11, -17, -23, -30, -40]),
}


@fx("match_eq", "Match EQ", "eq", "Measures the clip and nudges its tone towards a target balance", {
    "target": P("speech", options=list(TARGETS)), "amount": P(0.6, 0, 1), "max_db": P(8.0, 1, 18, "largest correction", "dB"),
}, presets={"speech": {}, "music": {"target": "music"}, "bright": {"target": "bright"}, "warm": {"target": "warm"}}, tags="auto eq tone match balance")  # fmt: skip
def match_eq(x, sr, p, env):
    ps = power_spectrum(x)
    f = np.fft.rfftfreq((len(ps) - 1) * 2, 1 / sr)
    if ps.max() < 1e-9:
        return x
    c = np.geomspace(50, 14000, 22)
    have = np.array([10 * np.log10(ps[(f >= a / 1.2) & (f < a * 1.2)].mean() + 1e-12) for a in c])
    tf, tg = TARGETS[p["target"]]
    want = np.interp(np.log(c), np.log(tf), tg)
    d = want - have
    d -= np.median(d[(c > 150) & (c < 5000)])
    d = np.convolve(np.pad(d, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    d = np.clip(d * p["amount"], -p["max_db"], p["max_db"])
    d = np.where(have < have.max() - 65, np.minimum(d, 0), d)  # nothing there: do not lift the noise floor
    return fir_apply(x, fir_curve(list(c), list(d), sr))


@fx("hum_remover", "Hum remover", "eq", "Notches mains hum and its harmonics", {
    "freq": P("50", desc="mains frequency", options=["50", "60"]), "harmonics": P(8.0, 1, 24), "depth_db": P(36.0, 6, 60, unit="dB"), "width": P(1.2, 0.3, 6, "Hz of each notch", "Hz"),
}, presets={"europe_50hz": {"freq": "50"}, "america_60hz": {"freq": "60"}, "heavy": {"harmonics": 20, "width": 2.0, "depth_db": 48}}, tags="dehum mains buzz ground loop 50hz 60hz")  # fmt: skip
def hum_remover(x, sr, p, env):
    return remove_hum(x, sr, float(p["freq"]), int(p["harmonics"]), p["depth_db"], p["width"])


def remove_hum(x: np.ndarray, sr: int, f0: float, harmonics: int, depth: float, width: float) -> np.ndarray:
    sos = [rbj("peak", f0 * k, sr, f0 * k / width * db2lin(depth * 0.9 ** (k - 1) / 2), -depth * 0.9 ** (k - 1)) for k in range(1, harmonics + 1) if f0 * k < sr * 0.45]
    # Start the filters settled on the first second, otherwise the hum rings on until they catch it.
    lead = min(len(x), sr)
    return sosf(np.concatenate([x[:lead][::-1], x]), np.stack(sos))[lead:]


@fx("filter_sweep", "Filter sweep", "eq", "Resonant DJ-style filter; keyframe the cutoff or let it sweep by itself", {
    "mode": P("lowpass", options=["lowpass", "highpass", "bandpass"]), "cutoff": P(1200.0, 30, 18000, "keyframe this to draw the sweep", "Hz"),
    "resonance": P(0.35, 0, 1), "auto": P("none", desc="built-in movement over the whole clip", options=["none", "open", "close", "open_close", "lfo"]),
    "from_hz": P(250.0, 30, 18000, unit="Hz"), "to_hz": P(16000.0, 30, 18000, unit="Hz"), "rate": P(0.25, 0.01, 20, "LFO speed", "Hz"),
}, presets={
    "open_up": {"auto": "open"}, "close_down": {"auto": "close"}, "up_and_back": {"auto": "open_close"},
    "highpass_rise": {"mode": "highpass", "auto": "open", "from_hz": 30, "to_hz": 6000}, "wah": {"mode": "bandpass", "auto": "lfo", "rate": 1.8, "from_hz": 400, "to_hz": 2600, "resonance": 0.5},
    "slow_waves": {"auto": "lfo", "rate": 0.15, "from_hz": 500, "to_hz": 7000},
}, tags="autofilter dj build wah resonance cutoff automation")  # fmt: skip
def filter_sweep(x, sr, p, env):
    n = len(x)
    c = env("cutoff")
    if c is None:
        if p["auto"] == "none":
            c = p["cutoff"]
        else:
            t = np.arange(n) / max(1, n - 1)
            k = {"open": t, "close": 1 - t, "open_close": np.sin(np.pi * t) ** 2, "lfo": 0.5 - 0.5 * np.cos(2 * np.pi * p["rate"] * np.arange(n) / sr)}[p["auto"]]
            c = p["from_hz"] * (p["to_hz"] / p["from_hz"]) ** k
    r = val(p, env, "resonance")
    if p["mode"] == "bandpass":
        return tvf(x, sr, c, 0.7 + np.asarray(r) * 7, "bandpass") * 1.6
    y = tvf(tvf(x, sr, c, 0.54, p["mode"]), sr, c, 1.3 + np.asarray(r) * 6, p["mode"])
    return y * col(1 - 0.35 * np.asarray(r))
