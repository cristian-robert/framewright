"""Dynamics: everything that rides the level, plus saturation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage, signal

from .fx_eq import at, col, db2lin, lin2db, pass_filter, rbj, sosf, val, zero_phase
from .registry import P, fx

HOP = 24  # gain computers run at 2 kHz, fast enough for a 1 ms attack

# --------------------------------------------------------------------------- helpers


def level_db(x: np.ndarray, hop: int = HOP, mode: str = "peak") -> np.ndarray:
    """Linked-stereo level per hop in dB."""
    n = len(x)
    m = max(1, -(-n // hop))
    a = np.abs(x).max(1) if x.ndim == 2 else np.abs(x)
    a = np.pad(a, (0, m * hop - n)).reshape(m, hop)
    return lin2db(a.max(1)) if mode == "peak" else 10 * np.log10(np.maximum((a.astype(np.float64) ** 2).mean(1), 1e-14))


def smooth_rms_db(x: np.ndarray, sr: int, window: float, hop: int = HOP) -> np.ndarray:
    """RMS over a centred window, sampled per hop."""
    p = 10 ** (level_db(x, hop, "rms") / 10)
    return 10 * np.log10(np.maximum(ndimage.uniform_filter1d(p, max(1, int(window * sr / hop)), mode="nearest"), 1e-14))


def ballistics(target: np.ndarray, attack: float, release: float, sr: int, hop: int = HOP, start: float | None = None) -> np.ndarray:
    """One-pole smoothing with separate times (seconds) for falling and rising gain. Falling is the attack."""
    ka = 1 - np.exp(-hop / sr / max(attack, 1e-5))
    kr = 1 - np.exp(-hop / sr / max(release, 1e-5))
    out = target.tolist()
    cur = out[0] if start is None else start
    for i, t in enumerate(out):
        cur += (t - cur) * (ka if t < cur else kr)
        out[i] = cur
    return np.array(out)


def apply_gain_db(x: np.ndarray, g: np.ndarray, hop: int = HOP) -> np.ndarray:
    pos = (np.arange(len(x), dtype=np.float32) - hop / 2) / hop
    return x * col(db2lin(np.interp(pos, np.arange(len(g)), g)))


def knee_gain(level: np.ndarray, thr: Any, ratio: Any, knee: float = 6.0) -> np.ndarray:
    """Static curve of a downward compressor: gain change in dB."""
    over = level - thr
    slope = 1 / np.maximum(ratio, 1) - 1
    soft = slope * (over + knee / 2) ** 2 / (2 * max(knee, 1e-3))
    return np.where(over <= -knee / 2, 0.0, np.where(over >= knee / 2, slope * over, soft))


def compress(x: np.ndarray, sr: int, thr: Any, ratio: Any, attack_ms: float, release_ms: float, knee: float = 6.0, look_ms: float = 1.0, mode: str = "peak") -> tuple[np.ndarray, np.ndarray]:
    """Feed-forward compressor with look-ahead. Returns the audio and the gain curve in dB per hop."""
    lv = level_db(x, HOP, mode)
    idx = np.arange(len(lv)) * HOP
    g = knee_gain(lv, at(thr, idx), at(ratio, idx), knee)
    k = int(look_ms / 1000 * sr / HOP)
    if k:
        g = np.concatenate([g[k:], np.full(min(k, len(g)), g[-1])])[: len(g)]
        g = ndimage.minimum_filter1d(g, k + 1, origin=0, mode="nearest")
    g = ballistics(g, attack_ms / 1000, release_ms / 1000, sr, start=0.0)
    return apply_gain_db(x, g), g


def limit_peaks(x: np.ndarray, sr: int, ceiling_db: Any = -1.0, release_ms: float = 80.0, look_ms: float = 4.0) -> np.ndarray:
    """Look-ahead limiter: gain reaches the target before the peak, so nothing is clipped."""
    ceil = db2lin(ceiling_db)
    pk = np.abs(x).max(1)
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    if need.min(initial=1.0) >= 1:
        return x
    look = max(2, int(look_ms / 1000 * sr))
    hold = ndimage.minimum_filter1d(need, 2 * look + 1, mode="nearest")
    rel = ballistics(lin2db(np.pad(hold, (0, -len(hold) % HOP), mode="edge").reshape(-1, HOP).min(1)), 1e-5, release_ms / 1000, sr)
    g = np.minimum(np.repeat(db2lin(rel), HOP)[: len(x)], hold)
    g = ndimage.uniform_filter1d(g, look, mode="nearest")
    y = x * col(g)
    return np.clip(y, -col(ceil), col(ceil)).astype(np.float32)


def saturate(x: np.ndarray, sr: int, fn: Any, oversample: int = 4) -> np.ndarray:
    """Run a waveshaper oversampled so its harmonics do not fold back."""
    out = np.empty_like(x, np.float32)
    blk, pad = 1 << 18, 256
    for i in range(0, len(x), blk):
        a, b = max(0, i - pad), min(len(x), i + blk + pad)
        up = signal.resample_poly(x[a:b], oversample, 1, axis=0)
        dn = signal.resample_poly(fn(up), 1, oversample, axis=0)[: b - a]
        k = min(blk, len(x) - i)
        out[i : i + k] = dn[i - a : i - a + k]
    return out


def level_match(y: np.ndarray, x: np.ndarray, limit_db: float = 24.0) -> np.ndarray:
    """Give y the loudness of x, so a colour effect is judged on colour."""
    a, b = float(np.sqrt((x.astype(np.float64) ** 2).mean())), float(np.sqrt((y.astype(np.float64) ** 2).mean()))
    if a < 1e-6 or b < 1e-9:
        return y
    return y * np.float32(np.clip(a / b, db2lin(-limit_db), db2lin(limit_db)))


def band_split(x: np.ndarray, sr: int, freqs: list[float]) -> list[np.ndarray]:
    """Split into bands that add back up to the input exactly (zero-phase low passes, each band the difference)."""
    out, rest = [], x
    for f in freqs:
        lo = zero_phase(rest, np.stack([rbj("lowpass", f, sr, 0.7071)]))
        out.append(lo)
        rest = rest - lo
    return [*out, rest]


# --------------------------------------------------------------------------- effects


@fx("limiter", "Limiter", "dynamics", "Push the level up against a ceiling that is never exceeded", {
    "drive_db": P(0.0, -12, 30, "gain before the limiter", "dB"), "ceiling_db": P(-1.0, -24, 0, unit="dB"), "release_ms": P(80.0, 5, 1000, unit="ms"), "lookahead_ms": P(4.0, 0.5, 15, unit="ms"),
}, presets={"safety": {"ceiling_db": -1}, "loud": {"drive_db": 6}, "very_loud": {"drive_db": 12, "release_ms": 50}, "social": {"drive_db": 8, "ceiling_db": -1.5}}, tags="hard limiter brickwall peak loudness maximizer")  # fmt: skip
def limiter(x, sr, p, env):
    return limit_peaks(x * col(db2lin(val(p, env, "drive_db"))), sr, val(p, env, "ceiling_db"), p["release_ms"], p["lookahead_ms"])


def gate_gain(lv: np.ndarray, sr: int, thr: Any, floor: float, attack_ms: float, hold_ms: float, release_ms: float, hyst: float = 4.0) -> np.ndarray:
    """Gate with hysteresis and hold: opens at the threshold, closes a little lower."""
    m = len(lv)
    thr = at(thr, np.arange(m) * HOP)
    opened = lv > thr
    lab, k = ndimage.label(lv > thr - hyst)
    keep = np.zeros(k + 1, bool)
    keep[np.unique(lab[opened])] = True
    keep[0] = False
    on = keep[lab]
    h = int(hold_ms / 1000 * sr / HOP)
    la = max(1, int(attack_ms / 1000 * sr / HOP))
    if h:
        on = ndimage.maximum_filter1d(on, 2 * h + 1, origin=min(h, h), mode="nearest")
    on = np.concatenate([on[la:], np.full(min(la, m), on[-1])])[:m] | on  # open just before the word starts
    g = np.where(on, 0.0, floor)
    return -ballistics(-g, attack_ms / 2500, release_ms / 2500, sr)


@fx("gate", "Noise gate", "dynamics", "Silence between the loud parts", {
    "threshold_db": P(-40.0, -80, 0, unit="dB"), "range_db": P(60.0, 3, 90, "how far it closes", "dB"), "attack_ms": P(2.0, 0.1, 100, unit="ms"), "hold_ms": P(60.0, 0, 1000, unit="ms"), "release_ms": P(150.0, 5, 2000, unit="ms"),
}, presets={"voice": {"threshold_db": -42, "range_db": 24, "hold_ms": 120, "release_ms": 250}, "tight": {"threshold_db": -32, "hold_ms": 15, "release_ms": 50}, "drums": {"threshold_db": -28, "attack_ms": 0.5, "hold_ms": 30, "release_ms": 90}}, tags="noise gate autogate silence")  # fmt: skip
def gate(x, sr, p, env):
    return apply_gain_db(x, gate_gain(level_db(x), sr, val(p, env, "threshold_db"), -p["range_db"], p["attack_ms"], p["hold_ms"], p["release_ms"]))


@fx("expander", "Expander", "dynamics", "Gently lower quiet parts: a softer gate", {
    "threshold_db": P(-35.0, -80, 0, unit="dB"), "ratio": P(2.0, 1, 10), "range_db": P(24.0, 3, 80, unit="dB"), "attack_ms": P(4.0, 0.1, 100, unit="ms"), "release_ms": P(180.0, 5, 2000, unit="ms"),
}, presets={"room_tame": {}, "strong": {"ratio": 4, "range_db": 40}, "music_open_up": {"threshold_db": -24, "ratio": 1.4, "range_db": 8}}, tags="downward expansion")  # fmt: skip
def expander(x, sr, p, env):
    lv = np.maximum(level_db(x), smooth_rms_db(x, sr, 0.02) + 3)
    thr = at(val(p, env, "threshold_db"), np.arange(len(lv)) * HOP)
    g = np.maximum(np.minimum(0, (lv - thr) * (p["ratio"] - 1)), -p["range_db"])
    return apply_gain_db(x, -ballistics(-g, p["attack_ms"] / 1000, p["release_ms"] / 1000, sr))


@fx("upward_compressor", "Upward compressor", "dynamics", "Lifts quiet detail and leaves peaks alone", {
    "threshold_db": P(-24.0, -60, 0, unit="dB"), "ratio": P(2.0, 1, 10), "max_lift_db": P(14.0, 1, 40, unit="dB"), "floor_db": P(-55.0, -90, -20, "below this nothing is lifted, so noise stays down", "dB"), "attack_ms": P(15.0, 0.5, 200, unit="ms"), "release_ms": P(160.0, 5, 2000, unit="ms"),
}, presets={"detail": {}, "whisper_lift": {"threshold_db": -18, "ratio": 3.5, "max_lift_db": 20}, "drum_room": {"threshold_db": -16, "ratio": 3, "attack_ms": 5, "release_ms": 80}}, tags="parallel low level compression")  # fmt: skip
def upward_compressor(x, sr, p, env):
    lv = smooth_rms_db(x, sr, 0.03)
    thr = at(val(p, env, "threshold_db"), np.arange(len(lv)) * HOP)
    g = np.clip((thr - lv) * (1 - 1 / p["ratio"]), 0, p["max_lift_db"])
    g *= np.clip((lv - p["floor_db"]) / 12 + 0.5, 0, 1)
    return apply_gain_db(x, ballistics(g, p["attack_ms"] / 1000, p["release_ms"] / 1000, sr))


@fx("multiband_compressor", "Multiband compressor", "dynamics", "Four bands, each with its own compressor", {
    "low_cross": P(120.0, 40, 400, unit="Hz"), "mid_cross": P(1500.0, 400, 4000, unit="Hz"), "high_cross": P(6500.0, 3000, 14000, unit="Hz"),
    "low_threshold": P(-24.0, -60, 0, unit="dB"), "low_ratio": P(3.0, 1, 20), "low_gain": P(0.0, -18, 18, unit="dB"),
    "lowmid_threshold": P(-24.0, -60, 0, unit="dB"), "lowmid_ratio": P(2.5, 1, 20), "lowmid_gain": P(0.0, -18, 18, unit="dB"),
    "highmid_threshold": P(-26.0, -60, 0, unit="dB"), "highmid_ratio": P(2.5, 1, 20), "highmid_gain": P(0.0, -18, 18, unit="dB"),
    "high_threshold": P(-30.0, -60, 0, unit="dB"), "high_ratio": P(2.5, 1, 20), "high_gain": P(0.0, -18, 18, unit="dB"),
    "attack_ms": P(12.0, 0.1, 200, unit="ms"), "release_ms": P(140.0, 5, 2000, unit="ms"), "makeup_db": P(5.0, -12, 24, unit="dB"),
}, presets={
    "broadcast": {"low_ratio": 4, "low_gain": 1.5, "lowmid_ratio": 3, "highmid_ratio": 3, "highmid_gain": 2, "high_gain": 2.5, "makeup_db": 7},
    "master_glue": {"low_threshold": -18, "low_ratio": 2, "lowmid_threshold": -18, "lowmid_ratio": 1.6, "highmid_threshold": -20, "highmid_ratio": 1.6, "high_threshold": -24, "high_ratio": 1.6, "attack_ms": 25, "release_ms": 200, "makeup_db": 1.5},
    "tame_bass": {"low_threshold": -30, "low_ratio": 6, "lowmid_ratio": 1, "highmid_ratio": 1, "high_ratio": 1, "makeup_db": 0},
    "over_the_top": {"low_threshold": -38, "low_ratio": 8, "lowmid_threshold": -38, "lowmid_ratio": 8, "highmid_threshold": -40, "highmid_ratio": 8, "high_threshold": -44, "high_ratio": 8, "high_gain": 3, "attack_ms": 4, "release_ms": 70, "makeup_db": 14},
    "clear_dialogue": {"low_gain": -2, "lowmid_threshold": -28, "lowmid_ratio": 3, "lowmid_gain": -1, "highmid_gain": 2.5, "high_gain": 1.5, "makeup_db": 7},
}, tags="multipressor broadcast mastering 4 band ott")  # fmt: skip
def multiband_compressor(x, sr, p, env):
    out = np.zeros_like(x)
    for name, band, k in zip(("low", "lowmid", "highmid", "high"), band_split(x, sr, sorted((p["low_cross"], p["mid_cross"], p["high_cross"]))), (2.0, 1.2, 0.8, 0.5)):
        y, _ = compress(band, sr, val(p, env, f"{name}_threshold"), val(p, env, f"{name}_ratio"), p["attack_ms"] * k, p["release_ms"] * k)
        out += y * col(db2lin(val(p, env, f"{name}_gain")))
    return soft_ceiling(out * col(db2lin(val(p, env, "makeup_db"))))


def soft_ceiling(x: np.ndarray, start: float = 0.8) -> np.ndarray:
    """Untouched below ``start``, rounds off towards full scale above it."""
    a = np.abs(x)
    if a.max(initial=0) <= start:
        return x
    k = 1 - start
    return np.where(a > start, np.sign(x) * (start + k * np.tanh((a - start) / k)), x).astype(np.float32)


@fx("deesser", "De-esser", "dynamics", "Softens sharp S and T sounds", {
    "freq": P(6200.0, 2500, 12000, "where the sibilance sits", "Hz"), "sensitivity": P(0.5, 0, 1), "amount_db": P(8.0, 1, 24, "largest cut", "dB"), "mode": P("split", desc="split cuts only the high band; wide dips everything", options=["split", "wide"]),
}, presets={"gentle": {"amount_db": 5, "sensitivity": 0.4}, "strong": {"amount_db": 14, "sensitivity": 0.7}, "female": {"freq": 7200}, "male": {"freq": 5400}, "lisp_free_wide": {"mode": "wide", "amount_db": 6}}, tags="sibilance ess s sounds")  # fmt: skip
def deesser(x, sr, p, env):
    lo, hi = band_split(x, sr, [p["freq"] * 0.8])
    ess = smooth_rms_db(hi, sr, 0.008)
    # Compare with the voice itself, so it works at any recording level.
    body = ndimage.maximum_filter1d(smooth_rms_db(lo, sr, 0.03), int(0.25 * sr / HOP), mode="nearest")
    over = ess - (body - 12 - (at(val(p, env, "sensitivity"), np.arange(len(ess)) * HOP) - 0.5) * 24)
    over = np.where(ess > -55, over, -1)
    g = -np.clip(over, 0, p["amount_db"])
    g = ndimage.minimum_filter1d(g, 5, mode="nearest")
    g = ballistics(g, 0.0015, 0.035, sr)
    return apply_gain_db(x, g) if p["mode"] == "wide" else lo + apply_gain_db(hi, g)


@fx("transient_shaper", "Transient shaper", "dynamics", "More or less punch and sustain, at any level", {
    "attack": P(0.5, -1, 1, "punch"), "sustain": P(0.0, -1, 1, "body and room"), "output_db": P(0.0, -24, 24, unit="dB"),
}, presets={"punch": {"attack": 0.7}, "tight": {"attack": 0.3, "sustain": -0.7}, "soften": {"attack": -0.6}, "roomy": {"sustain": 0.6}}, tags="enveloper punch attack sustain drums")  # fmt: skip
def transient_shaper(x, sr, p, env):
    lv = level_db(x)
    lv = np.maximum(lv, -70)
    fast, slow = -ballistics(-lv, 0.001, 0.06, sr), -ballistics(-lv, 0.025, 0.06, sr)
    long = -ballistics(-lv, 0.001, 0.6, sr)
    idx = np.arange(len(lv)) * HOP
    hit = np.clip(fast - slow, 0, 18)
    tail = np.clip(long - fast, 0, 24)
    g = hit * at(val(p, env, "attack"), idx) * 0.85 + tail * at(val(p, env, "sustain"), idx) * 0.8
    g = np.clip(ndimage.uniform_filter1d(g, 3, mode="nearest"), -30, 15)
    return soft_ceiling(apply_gain_db(x, g) * col(db2lin(val(p, env, "output_db"))))


@fx("leveler", "Speech leveler", "dynamics", "Rides the fader so speech keeps one loudness, pauses stay quiet", {
    "target_db": P(-20.0, -40, -8, "speech level to hold (RMS)", "dB"), "amount": P(0.85, 0, 1), "speed": P(0.5, 0, 1, "0 follows sentences, 1 follows words"), "max_boost_db": P(15.0, 0, 30, unit="dB"), "max_cut_db": P(15.0, 0, 30, unit="dB"),
}, presets={"podcast": {"target_db": -20}, "interview": {"target_db": -21, "speed": 0.75, "max_boost_db": 20}, "gentle": {"amount": 0.5, "speed": 0.2}, "loud_social": {"target_db": -16, "amount": 0.95, "speed": 0.7}}, tags="speech volume leveler autolevel ride gain vocal rider agc")  # fmt: skip
def leveler(x, sr, p, env):
    return soft_ceiling(apply_gain_db(x, ride_gain(x, sr, p["target_db"], p["amount"], p["speed"], p["max_boost_db"], p["max_cut_db"])))


def ride_gain(x: np.ndarray, sr: int, target: float, amount: float, speed: float, boost: float, cut: float) -> np.ndarray:
    # Measure the voice range only: rumble and hiss must not steer the fader.
    v = pass_filter(pass_filter(x, sr, "highpass", 120), sr, "lowpass", 6000)
    lv = smooth_rms_db(v, sr, 0.05)
    loud = np.percentile(lv, 95)
    gate = max(loud - 26, -60)
    talk = (lv > gate).astype(np.float64)
    if talk.sum() < 3 or loud < -65:
        return np.zeros(len(lv))
    win = max(3, int((1.6 * (1 - speed) + 0.35) * sr / HOP))
    # Loudness of speech around each moment, ignoring the gaps. Pauses hold the value of the nearest words.

    def w(a: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter1d(ndimage.uniform_filter1d(a, win, mode="constant"), win, mode="constant")

    p10 = 10 ** (lv / 10)
    den = w(talk)
    good = den > 0.02
    local = np.where(good, 10 * np.log10(np.maximum(w(p10 * talk) / np.maximum(den, 1e-9), 1e-12)), 0)
    idx = np.arange(len(lv))
    local = np.interp(idx, idx[good], local[good])
    g = np.clip((target - local) * amount, -cut, boost)
    return ndimage.uniform_filter1d(g, max(3, win // 3), mode="nearest")


@fx("soft_clipper", "Soft clipper", "dynamics", "Rounds peaks off for loudness and grit", {
    "drive_db": P(6.0, 0, 36, unit="dB"), "shape": P(0.5, 0, 1, "0 is smooth, 1 is hard"), "ceiling_db": P(-1.0, -18, 0, unit="dB"),
}, presets={"loudness": {"drive_db": 4, "shape": 0.6}, "crunch": {"drive_db": 14, "shape": 0.5}, "fuzz": {"drive_db": 28, "shape": 0.9}}, tags="clip distortion overdrive")  # fmt: skip
def soft_clipper(x, sr, p, env):
    c, k = db2lin(p["ceiling_db"]), 1 + p["shape"] * 7
    # |x| / (1 + |x|^k)^(1/k): k = 1 is very round, high k approaches a hard clip
    y = saturate(x * col(db2lin(val(p, env, "drive_db"))) / np.float32(c), sr, lambda u: u / (1 + np.abs(u) ** k) ** (1 / k))
    return np.clip(y * np.float32(c), -c, c)


@fx("tube", "Tube saturation", "dynamics", "Warm asymmetric valve drive with even harmonics", {
    "drive": P(0.4, 0, 1), "bias": P(0.35, 0, 1, "more bias adds more second harmonic"), "tone": P(0.0, -1, 1, "darker to brighter"), "compress": P(0.3, 0, 1),
}, presets={"warmth": {"drive": 0.25}, "preamp": {"drive": 0.5, "bias": 0.5}, "hot": {"drive": 0.85, "bias": 0.6, "compress": 0.5}}, tags="valve warmth harmonic preamp overdrive")  # fmt: skip
def tube(x, sr, p, env):
    y = x
    if p["compress"] > 0:
        y, _ = compress(y, sr, -24 + (1 - p["compress"]) * 14, 1 + p["compress"] * 2, 12, 160, 12)
    ref = db2lin(-16) / max(float(np.sqrt((y**2).mean())), 1e-4)  # drive relative to the programme level
    g = min(ref, 12.0) * db2lin(at(val(p, env, "drive"), np.arange(len(x))) * 26 - 4).astype(np.float32)
    b = 0.6 * p["bias"]
    off = np.float32(np.tanh(b))
    y = saturate(y * col(g), sr, lambda u: np.tanh(u + b) - off)
    y = sosf(y, np.stack([rbj("highpass", 18, sr), rbj("high_shelf", 6000, sr, 0.7, p["tone"] * 7 - 1.5 * p["drive"])]))
    return soft_ceiling(level_match(y, x))


@fx("tape", "Tape saturation", "dynamics", "Rounds transients, adds head bump, wow and a little hiss", {
    "drive": P(0.4, 0, 1), "speed": P("15", desc="inches per second: slower is darker", options=["3.75", "7.5", "15", "30"]), "wow": P(0.15, 0, 1), "hiss": P(0.1, 0, 1),
}, presets={"studio": {"drive": 0.3, "speed": "30", "wow": 0.03, "hiss": 0}, "warm": {}, "cassette": {"drive": 0.5, "speed": "3.75", "wow": 0.4, "hiss": 0.45}, "worn": {"drive": 0.6, "speed": "3.75", "wow": 0.85, "hiss": 0.6}}, tags="analog reel cassette warmth wow flutter")  # fmt: skip
def tape(x, sr, p, env):
    ips = float(p["speed"])
    n = len(x)
    rng = np.random.default_rng(7)
    y = x
    if p["wow"] > 0:
        y = wobble(y, sr, p["wow"], rng)
    ref = min(db2lin(-16) / max(float(np.sqrt((y**2).mean())), 1e-4), 12.0)
    g = ref * db2lin(at(val(p, env, "drive"), np.arange(n)) * 24 - 6).astype(np.float32)
    # Pre-emphasis into the shaper: highs saturate first, as on real tape.
    y = sosf(y * col(g), rbj("high_shelf", 4000, sr, 0.6, 5))
    y = saturate(y, sr, lambda u: np.tanh(u * 0.9) + 0.08 * np.tanh(u) ** 3)
    top = {3.75: 8500, 7.5: 13000, 15: 17000, 30: 20000}[ips]
    bump = {3.75: 45, 7.5: 60, 15: 85, 30: 120}[ips]
    y = sosf(y, np.stack([rbj("high_shelf", 4000, sr, 0.6, -5), rbj("peak", bump, sr, 0.9, 2.2), rbj("highpass", bump * 0.45, sr, 0.8), rbj("lowpass", top, sr, 0.65)]))
    y = level_match(y, x)
    if p["hiss"] > 0:
        h = sosf(rng.standard_normal((n, 2)).astype(np.float32), np.stack([rbj("highpass", 900, sr), rbj("lowpass", top, sr)]))
        y = y + h * np.float32(db2lin(-72 + 26 * p["hiss"]))
    return soft_ceiling(y)


def wobble(x: np.ndarray, sr: int, depth: float, rng: np.random.Generator, wow: float = 0.7, flutter: float = 7.3) -> np.ndarray:
    """Tape speed instability: slow wow, faster flutter and a random drift, as a moving delay."""
    n = len(x)
    t = np.arange(n) / sr
    ph = rng.uniform(0, 6.28, 4)
    m = max(4, int(n / sr * 6) + 4)
    drift = np.interp(np.linspace(0, m - 1, n), np.arange(m), ndimage.gaussian_filter1d(rng.standard_normal(m), 2))
    d = 0.0016 * np.sin(2 * np.pi * wow * t + ph[0]) + 0.0009 * drift + 0.00007 * np.sin(2 * np.pi * flutter * t + ph[1]) + 0.00004 * np.sin(2 * np.pi * flutter * 1.7 * t + ph[2])
    d *= depth * sr
    return read_at(x, np.arange(n) - (d - d[0]))


def read_at(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Read audio at fractional positions with cubic interpolation; silence outside."""
    n = len(x)
    if n < 4:
        return x.copy()
    pos = np.asarray(pos, np.float64)
    i = np.floor(pos).astype(np.int64)
    f = (pos - i).astype(np.float32)
    inside = (i >= 0) & (i < n)
    if x.ndim == 2:
        f, inside = f[:, None], inside[:, None]
    a0, a1, a2, a3 = (x[np.clip(i + k, 0, n - 1)] for k in (-1, 0, 1, 2))
    y = a1 + 0.5 * f * (a2 - a0 + f * (2 * a0 - 5 * a1 + 4 * a2 - a3 + f * (3 * (a1 - a2) + a3 - a0)))
    return (y * inside).astype(np.float32)


@fx("pump", "Pump (ducking to a beat)", "dynamics", "Rhythmic volume dips like sidechained dance music, no key track needed", {
    "bpm": P(120.0, 40, 220), "division": P("1/4", desc="one dip per", options=["1/1", "1/2", "1/4", "1/8", "1/16"]), "depth_db": P(12.0, 1, 48, unit="dB"), "recover": P(0.6, 0.1, 1, "share of the step used to come back"), "offset_ms": P(0.0, -1000, 1000, "shift the grid", "ms"), "bass_only": P(False, desc="duck only below 200 Hz"),
}, presets={"house": {"bpm": 124}, "deep": {"depth_db": 24, "recover": 0.8}, "subtle": {"depth_db": 5}, "half_time": {"bpm": 140, "division": "1/2", "depth_db": 15}}, tags="sidechain duck edm pumping")  # fmt: skip
def pump(x, sr, p, env):
    step = 60 / p["bpm"] * beats(p["division"])
    ph = np.mod(np.arange(len(x)) / sr - p["offset_ms"] / 1000, step) / step
    r = np.clip(ph / p["recover"], 0, 1)
    shape = np.where(ph > 1 - 0.004 / step, (1 - ph) * step / 0.004, r * r * (3 - 2 * r))  # 4 ms dip-in, no click
    g = col(db2lin(-at(val(p, env, "depth_db"), np.arange(len(x))) * (1 - shape)))
    if p["bass_only"]:
        lo, hi = band_split(x, sr, [200])
        return lo * g + hi
    return x * g


def beats(div: str) -> float:
    """Length of a note value in quarter-note beats: 1/8 -> 0.5, 1/8T -> 1/3, 1/8D -> 0.75."""
    k = {"T": 2 / 3, "D": 1.5}.get(div[-1], 1.0)
    a, b = div.rstrip("TD").split("/")
    return 4 * int(a) / int(b) * k


@fx("dynamics", "Dynamics curve", "dynamics", "Expander, compressor and limiter in one unit", {
    "gate_db": P(-50.0, -90, -10, "below this it is turned down", "dB"), "threshold_db": P(-22.0, -60, 0, unit="dB"), "ratio": P(3.0, 1, 20), "knee_db": P(8.0, 0, 30, unit="dB"),
    "attack_ms": P(6.0, 0.1, 200, unit="ms"), "release_ms": P(120.0, 5, 2000, unit="ms"), "makeup_db": P(7.0, -12, 30, unit="dB"), "ceiling_db": P(-1.0, -24, 0, unit="dB"),
}, presets={"voice": {}, "voice_heavy": {"threshold_db": -28, "ratio": 5, "makeup_db": 13}, "music": {"threshold_db": -16, "ratio": 2, "attack_ms": 25, "release_ms": 200, "makeup_db": 2, "gate_db": -80}, "parallel_style": {"threshold_db": -40, "ratio": 2, "knee_db": 20, "makeup_db": 14}}, tags="compand dynamics processing channel strip")  # fmt: skip
def dynamics(x, sr, p, env):
    lv = np.maximum(level_db(x), smooth_rms_db(x, sr, 0.02) + 3)
    down = np.maximum(np.minimum(0, (lv - p["gate_db"]) * 1.5), -30)
    x = apply_gain_db(x, -ballistics(-down, 0.003, 0.2, sr))
    y, _ = compress(x, sr, val(p, env, "threshold_db"), val(p, env, "ratio"), p["attack_ms"], p["release_ms"], p["knee_db"])
    return limit_peaks(y * col(db2lin(val(p, env, "makeup_db"))), sr, p["ceiling_db"])


@fx("overdrive", "Overdrive / distortion", "dynamics", "Guitar-style drive, from edge to fuzz", {
    "drive": P(0.5, 0, 1), "type": P("overdrive", options=["overdrive", "distortion", "fuzz", "foldback", "rectify"]), "tone": P(0.5, 0, 1, "dark to bright"), "level_db": P(0.0, -24, 12, unit="dB"),
}, presets={"edge": {"drive": 0.25}, "metal": {"type": "distortion", "drive": 0.85, "tone": 0.6}, "fuzz": {"type": "fuzz", "drive": 0.8}, "broken_speaker": {"type": "foldback", "drive": 0.6, "tone": 0.3}}, tags="distortion guitar suite fuzz drive foldback")  # fmt: skip
def overdrive(x, sr, p, env):
    d = at(val(p, env, "drive"), np.arange(len(x)))
    ref = min(db2lin(-16) / max(float(np.sqrt((x**2).mean())), 1e-4), 12.0)
    y = pass_filter(x, sr, "highpass", 90, 12) * col(ref * db2lin(d * 38 + 2))
    fns = {
        "overdrive": lambda u: np.where(u > 0, 1 - np.exp(-np.abs(u)), -np.tanh(0.8 * np.abs(u)) * 0.9),
        "distortion": lambda u: np.clip(u * 1.5, -1, 1) * 0.6 + np.tanh(3 * u) * 0.4,
        "fuzz": lambda u: np.sign(u) * (1 - np.exp(-4 * np.abs(u))) * 0.8 + 0.2 * np.tanh(u - 0.6),
        "foldback": lambda u: np.sin(np.clip(u, -9, 9) * 1.3),
        "rectify": lambda u: np.tanh(np.abs(u) * 1.6) - 0.45,
    }
    y = saturate(y, sr, fns[p["type"]])
    y = sosf(y, np.stack([rbj("highpass", 60, sr), rbj("lowpass", 1800 * 7 ** p["tone"], sr, 0.6)]))
    return soft_ceiling(level_match(y, x) * col(db2lin(val(p, env, "level_db"))))


@fx("loudness_match", "Loudness normaliser", "dynamics", "Sets the whole clip to a loudness target with a safe ceiling", {
    "lufs": P(-16.0, -36, -6, "integrated loudness", "LUFS"), "ceiling_db": P(-1.0, -9, 0, unit="dB"), "max_gain_db": P(30.0, 0, 48, unit="dB"),
}, presets={"podcast": {"lufs": -16}, "youtube": {"lufs": -14}, "tv_ebu": {"lufs": -23}, "tv_us": {"lufs": -24}, "background_music": {"lufs": -28}}, tags="normalize lufs r128 volume match")  # fmt: skip
def loudness_match(x, sr, p, env):
    import pyloudnorm as pyln

    y = x if len(x) >= sr * 0.5 else np.resize(x, (int(sr * 0.5), 2))
    have = pyln.Meter(sr).integrated_loudness(y.astype(np.float64))
    if not np.isfinite(have) or have < -70:
        return x
    return limit_peaks(x * np.float32(db2lin(min(p["lufs"] - have, p["max_gain_db"]))), sr, p["ceiling_db"])


@fx("dynamic_eq", "Dynamic EQ", "dynamics", "A bell that only cuts or lifts while its range is loud", {
    "freq": P(3000.0, 40, 16000, unit="Hz"), "q": P(1.4, 0.3, 12), "threshold": P(0.5, 0, 1, "0 reacts always, 1 only on the loudest moments"), "amount_db": P(-8.0, -24, 24, "negative cuts", "dB"), "attack_ms": P(5.0, 0.5, 200, unit="ms"), "release_ms": P(90.0, 5, 1000, unit="ms"),
}, presets={"tame_harsh": {}, "tame_boom": {"freq": 160, "q": 1, "amount_db": -9, "release_ms": 180}, "tame_nasal": {"freq": 1100, "q": 2, "amount_db": -7}, "lift_air": {"freq": 11000, "q": 0.6, "amount_db": 6, "threshold": 0.3}}, tags="soothe resonance dynamic equalizer")  # fmt: skip
def dynamic_eq(x, sr, p, env):
    band = sosf(x, rbj("bandpass", p["freq"], sr, p["q"]))  # unity gain at the centre, so x + (g - 1) * band is a bell
    lv = smooth_rms_db(band, sr, 0.015)
    act = lv[lv > max(lv.max() - 40, -70)]
    if len(act) == 0:
        return x
    lo, hi = np.percentile(act, 100 * min(p["threshold"], 0.97)), np.percentile(act, 99)
    k = np.clip((lv - lo) / max(hi - lo, 3), 0, 1)
    k = -ballistics(-k, p["attack_ms"] / 1000, p["release_ms"] / 1000, sr)
    g = db2lin(p["amount_db"] * np.interp((np.arange(len(x)) - HOP / 2) / HOP, np.arange(len(k)), k)) - 1
    return x + band * col(g)

