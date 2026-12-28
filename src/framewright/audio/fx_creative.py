"""Creative processing: lo-fi, glitch, tape stops, gating, harmonics, stereo tricks and binaural movement."""

from __future__ import annotations

from typing import Any

import numpy as np
import pedalboard as pb
from scipy import ndimage, signal

from ..core.errors import UserError
from .fx_dynamics import (
    HOP,
    apply_gain_db,
    ballistics,
    band_split,
    beats,
    compress,
    level_match,
    read_at,
    saturate,
    smooth_rms_db,
    soft_ceiling,
    wobble,
)
from .fx_eq import at, col, db2lin, pass_filter, rbj, sosf, stft_map, tvf, val, zero_phase
from .fx_modulation import phase
from .fx_space import DIVISIONS, convolve, make_ir
from .registry import P, fx

# --------------------------------------------------------------------------- lo-fi


def crush(x: np.ndarray, sr: int, bits: Any, rate: Any) -> np.ndarray:
    """Sample-and-hold to a lower rate, then quantise. The aliasing is the point."""
    n = len(x)
    if np.ndim(rate) or rate < sr:
        ph = np.cumsum(at(rate, np.arange(n))) / sr
        k = np.floor(ph)
        start = np.maximum.accumulate(np.where(np.diff(k, prepend=-1) > 0, np.arange(n), 0))
        x = x[start]
    q = 2 ** (at(bits, np.arange(n)) - 1) if np.ndim(bits) else 2.0 ** (bits - 1)
    q = col(q)
    return (np.floor(x * q) / q + 0.5 / q).astype(np.float32)


@fx("bitcrush", "Bitcrusher", "creative", "Fewer bits and a lower sample rate: gritty digital dirt", {
    "bits": P(8.0, 1, 16), "sample_rate": P(12000.0, 500, 48000, unit="Hz"), "wet": P(1.0, 0, 1),
}, presets={"sampler_12bit": {"bits": 12, "sample_rate": 26000}, "crunchy": {}, "destroyed": {"bits": 3, "sample_rate": 4000}, "alias_ring": {"bits": 12, "sample_rate": 3000}}, tags="bit reduction decimator downsample digital")  # fmt: skip
def bitcrush(x, sr, p, env):
    y = crush(x, sr, val(p, env, "bits"), val(p, env, "sample_rate"))
    w = np.asarray(val(p, env, "wet"))
    return x * col(1 - w) + (y - y.mean(0)) * col(w)


@fx("eight_bit", "8-bit console", "creative", "Old game console: four-bit steps, square edges, no air", {
    "bits": P(4.0, 1, 8), "sample_rate": P(8000.0, 2000, 22000, unit="Hz"), "pulse": P(0.4, 0, 1, "pushes waves towards squares"), "arcade_box": P(0.5, 0, 1, "cabinet tone"),
}, presets={"handheld": {}, "arcade": {"bits": 5, "sample_rate": 11025, "arcade_box": 0.9}, "one_bit": {"bits": 1.6, "pulse": 0.9, "sample_rate": 11025}}, tags="retro game chiptune nes gameboy")  # fmt: skip
def eight_bit(x, sr, p, env):
    m, _ = compress(x, sr, -26, 6, 2, 60)
    top = max(float(np.percentile(np.abs(m), 99.7)), 1e-4)
    u = pass_filter(m / top, sr, "lowpass", p["sample_rate"] * 0.45, 24)
    u = u * (1 - p["pulse"]) + np.tanh(u * 6) * p["pulse"] * 0.6
    y = crush(np.clip(u, -1, 1), sr, p["bits"], p["sample_rate"])
    y = y * col(np.clip((np.repeat(smooth_rms_db(u, sr, 0.02), HOP)[: len(x)] + 46) / 10, 0, 1))  # no buzzing in pauses
    y = sosf(y - y.mean(0), np.stack([rbj("highpass", 60 + 180 * p["arcade_box"], sr), rbj("peak", 1900, sr, 0.8, 5 * p["arcade_box"]), rbj("lowpass", 12000 - 5000 * p["arcade_box"], sr)]))
    return soft_ceiling(level_match(y, x))


def dust(n: int, sr: int, rng: np.random.Generator, density: float, level: float = 1.0) -> np.ndarray:
    """Record crackle: many tiny ticks, a few bigger pops, each ringing for a fraction of a millisecond."""
    out = np.zeros((n + 512, 2), np.float32)
    for rate, amp, spread in ((density * 38, 0.09, 0.8), (density * 3.2, 0.32, 0.6), (density * 0.3, 0.9, 0.3)):
        k = rng.poisson(rate * n / sr)
        i = rng.integers(0, max(n, 1), k)
        a = amp * rng.lognormal(0, spread, k) * rng.choice([-1, 1], k)
        pan = rng.uniform(0.15, 0.85, k)
        for ch, g in ((0, 1 - pan), (1, pan)):
            np.add.at(out[:, ch], i, (a * np.sqrt(g)).astype(np.float32))
            np.add.at(out[:, ch], i + 1, (-0.6 * a * np.sqrt(g)).astype(np.float32))
    out = sosf(out, np.stack([rbj("lowpass", 7500, sr, 0.8), rbj("highpass", 300, sr), rbj("peak", 2800, sr, 0.9, 5)]))
    return out[:n] * np.float32(level)


@fx("vinyl", "Vinyl record", "creative", "Crackle, dust, rumble, narrow tone and a slightly warped disc", {
    "crackle": P(0.5, 0, 1), "warp": P(0.3, 0, 1), "tone": P(0.5, 0, 1, "0 is a clean LP, 1 an old 78"), "noise": P(0.4, 0, 1),
}, presets={"lp": {"tone": 0.25, "crackle": 0.35, "warp": 0.15}, "dusty": {"crackle": 0.9}, "gramophone_78": {"tone": 1.0, "crackle": 1.0, "noise": 0.8, "warp": 0.5}}, tags="record crackle gramophone turntable dust")  # fmt: skip
def vinyl(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(21)
    ref = max(float(np.sqrt((x**2).mean())), db2lin(-34))
    y = x
    if p["warp"] > 0:
        t = np.arange(n) / sr
        d = 0.0024 * p["warp"] * (np.sin(2 * np.pi * 0.555 * t) + 0.25 * np.sin(2 * np.pi * 1.11 * t + 1))
        y = read_at(y, np.arange(n) - (d - d[0]) * sr)
    lo, hi = 35 + 190 * p["tone"] ** 2, 16000 * 0.26 ** p["tone"]
    y = pass_filter(pass_filter(y, sr, "highpass", lo, 12), sr, "lowpass", hi, 12)
    y = sosf(y, rbj("peak", 1500, sr, 0.6, 5 * p["tone"] ** 2))
    if p["tone"] > 0.6:
        y = saturate(y / (4 * ref), sr, lambda u: np.tanh(u * 1.8) / 1.5, 2) * np.float32(4 * ref)
        y = y * (1 - p["tone"]) + y.mean(1, keepdims=True) * p["tone"]
    nz = sosf(rng.standard_normal((n, 2)).astype(np.float32), np.stack([rbj("highpass", 500, sr), rbj("lowpass", min(hi, 9000), sr)])) * 0.035
    spin = 0.7 + 0.3 * np.sin(2 * np.pi * 0.555 * np.arange(n) / sr)
    rum = sosf(rng.standard_normal((n, 1)).astype(np.float32), np.stack([rbj("lowpass", 55, sr), rbj("lowpass", 90, sr), rbj("highpass", 18, sr)])) * 1.4
    k = np.float32(ref * 4.5)
    return soft_ceiling(y + dust(n, sr, rng, 0.25 + 2 * p["crackle"], 1.0) * k * np.float32(p["crackle"]) + (nz * col(spin) + rum * 0.5) * k * np.float32(p["noise"] * 0.7))


@fx("lofi", "Lo-fi", "creative", "Warm, dusty, wobbly: instant study-beats mood", {
    "amount": P(0.6, 0, 1), "wobble": P(0.4, 0, 1), "dust": P(0.3, 0, 1), "cutoff": P(5200.0, 800, 16000, unit="Hz"),
}, presets={"chill": {}, "old_sampler": {"amount": 0.9, "wobble": 0.15, "cutoff": 7500}, "faded_memory": {"amount": 0.8, "wobble": 0.9, "dust": 0.6, "cutoff": 2600}}, tags="lo-fi chillhop cassette warm")  # fmt: skip
def lofi(x, sr, p, env):
    n, a = len(x), p["amount"]
    rng = np.random.default_rng(9)
    y = wobble(x, sr, p["wobble"] * 1.3, rng) if p["wobble"] > 0 else x
    y, _ = compress(y, sr, -26, 1 + 3 * a, 8, 140, 10)
    top = max(float(np.percentile(np.abs(y), 99.5)), 1e-4)
    y = crush(saturate(y / top, sr, lambda u: np.tanh(u * (1 + 1.8 * a)), 2), sr, 12 - 3.5 * a, 48000 - 26000 * a) * np.float32(top)
    y = sosf(y, np.stack([rbj("highpass", 40 + 90 * a, sr), rbj("peak", 240, sr, 0.8, 2.5 * a)]))
    y = level_match(pass_filter(y, sr, "lowpass", val(p, env, "cutoff"), 24, 0.03), x)
    if p["dust"] > 0:
        y = y + dust(n, sr, rng, 1.2, 0.35 * p["dust"]) * np.float32(max(float(np.sqrt((x**2).mean())), 0.02) * 3)
    return soft_ceiling(y)


@fx("mp3_artifacts", "Bad codec", "creative", "Squashed by a cheap encoder: swirly, watery highs", {
    "quality": P(9.5, 0, 10, "10 is worst"), "codec": P("mp3", options=["mp3", "gsm"]),
}, presets={"bad_mp3": {}, "old_mobile": {"codec": "gsm"}}, tags="mp3 compression artifacts low bitrate video call")  # fmt: skip
def mp3_artifacts(x, sr, p, env):
    n = len(x)
    y = np.pad(x, ((0, 4096), (0, 0)))
    if p["codec"] == "gsm":
        y = pb.Pedalboard([pb.GSMFullRateCompressor()])(np.ascontiguousarray(y.T), sr).T
    else:
        low = signal.resample_poly(y, 1, 3, axis=0).astype(np.float32)
        low = pb.Pedalboard([pb.MP3Compressor(p["quality"])])(np.ascontiguousarray(low.T), sr // 3).T
        y = signal.resample_poly(low, 3, 1, axis=0)
    return align(y.astype(np.float32), x)[:n]


def align(y: np.ndarray, x: np.ndarray, reach: int = 4000) -> np.ndarray:
    """Take out the delay a codec added."""
    n = min(len(x), len(y), 1 << 18)
    c = signal.fftconvolve(y[:n].mean(1), x[:n].mean(1)[::-1])[n - 1 : n - 1 + reach]
    k = int(np.argmax(np.abs(c)))
    return np.concatenate([y[k:], np.zeros((k, y.shape[1]), np.float32)])[: len(x)] if k else y[: len(x)]


# --------------------------------------------------------------------------- time


@fx("reverse", "Reverse", "creative", "Plays the clip backwards", {}, tags="backwards")
def reverse(x, sr, p, env):
    return x[::-1].copy()


@fx("reverse_reverb", "Reverse reverb", "creative", "A swell that is sucked into every word", {
    "wet": P(0.45, 0, 1.5), "dry": P(0.9, 0, 1), "length": P(1.0, 0.2, 3, "tail multiplier"), "space": P("concert_hall", options=["living_room", "chamber", "plate", "concert_hall", "church", "cathedral"]),
}, presets={"ghost": {}, "possessed": {"wet": 1.0, "dry": 0.5, "space": "church", "length": 0.7}, "vocal_riser": {"wet": 0.9, "length": 1.6}}, tags="preverb ghost swell horror")  # fmt: skip
def reverse_reverb(x, sr, p, env):
    ir = make_ir(p["space"], sr, round(0.8 * p["length"], 2), 1.0, 0.2)
    wet = convolve(x[::-1], ir)[::-1]
    return soft_ceiling(x * p["dry"] + wet * col(val(p, env, "wet")))


@fx("reverse_delay", "Reverse delay", "creative", "Echoes that play backwards", {
    "time_ms": P(450.0, 60, 3000, unit="ms"), "sync": P("off", options=DIVISIONS), "bpm": P(120.0, 40, 220), "wet": P(0.5, 0, 1), "dry": P(0.9, 0, 1),
}, presets={"dreamy": {}, "psychedelic": {"time_ms": 800, "wet": 0.8, "dry": 0.6}}, tags="backwards echo psychedelic")  # fmt: skip
def reverse_delay(x, sr, p, env):
    n = len(x)
    t = p["time_ms"] / 1000 if p["sync"] == "off" else 60 / p["bpm"] * beats(p["sync"])
    k = max(256, int(t * sr))
    out = np.zeros((n + 2 * k, 2), np.float32)
    w = np.sin(np.pi * (np.arange(2 * k) + 0.5) / (2 * k)).astype(np.float32)[:, None] ** 2
    src = np.pad(x, ((k, 2 * k), (0, 0)))
    for i in range(0, n, k):  # windows of twice the time, half overlapped, each played backwards
        out[i : i + 2 * k] += src[i : i + 2 * k][::-1] * w
    return soft_ceiling(x * p["dry"] + out[:n] * col(val(p, env, "wet")))


def edge_window(n: int, sr: int, ms: float = 2.0) -> np.ndarray:
    e = min(max(1, int(ms / 1000 * sr)), max(1, n // 2))
    w = np.ones(n, np.float32)
    r = np.sin(np.linspace(0, np.pi / 2, e)) ** 2
    w[:e] *= r
    w[-e:] *= r[::-1]
    return w


@fx("stutter", "Stutter", "creative", "Grabs a slice and repeats it, on the beat", {
    "bpm": P(120.0, 40, 220), "slice": P("1/16", options=DIVISIONS[1:]), "length_beats": P(1.0, 0.25, 8, "how long each stutter lasts"), "every_beats": P(4.0, 0.5, 32, "one stutter per this many beats"),
    "position": P(1.0, 0, 1, "0 at the start of each stretch, 1 at its end"), "offset_ms": P(0.0, -2000, 2000, unit="ms"), "decay": P(0.0, 0, 1, "fade across repeats"), "pitch": P(0.0, -12, 12, "each repeat drifts by this much in total", "st"),
}, presets={"fill": {}, "constant": {"every_beats": 2, "length_beats": 1, "slice": "1/8"}, "machine_gun": {"slice": "1/32", "length_beats": 1}, "rising": {"pitch": 7, "length_beats": 2, "slice": "1/16"}, "falling": {"pitch": -9, "length_beats": 2}}, tags="repeat beat roll glitch")  # fmt: skip
def stutter(x, sr, p, env):
    n, b = len(x), 60 / p["bpm"] * sr
    k = max(64, int(beats(p["slice"]) * b))
    every, length = p["every_beats"] * b, min(p["length_beats"], p["every_beats"]) * b
    out = x.copy()
    start = p["offset_ms"] / 1000 * sr + (every - length) * p["position"]
    if start > n - k * 2:  # shorter than one stretch: still stutter once
        start = max(0.0, n - length) * p["position"]
    while start < n:
        a = int(start)
        reps = max(1, round(length / k))
        for r in range(reps):
            i = a + r * k
            if i >= n or i + k <= 0 or a < 0:
                continue
            u = r / max(1, reps - 1)
            ratio = 2 ** (p["pitch"] * u / 12)
            seg = read_at(x[a : a + k + 4], np.arange(k) * ratio % k) if p["pitch"] else x[a : a + k]
            m = min(len(seg), n - i)
            out[i : i + m] = seg[:m] * edge_window(len(seg), sr)[:m, None] * np.float32(1 - 0.85 * p["decay"] * u)
        start += every
    return out


@fx("gater", "Trance gate", "creative", "Chops the sound in a rhythm pattern", {
    "bpm": P(120.0, 40, 220), "step": P("1/16", options=DIVISIONS[1:]), "pattern": P("1011 0110 1011 0100", desc="steps: 1 open, 0 closed, digits 2-9 are partial levels"), "depth": P(1.0, 0, 1), "length": P(0.75, 0.05, 1, "share of a step that stays open"), "smooth_ms": P(4.0, 0.5, 60, unit="ms"), "offset_ms": P(0.0, -1000, 1000, unit="ms"),
}, presets={"trance": {}, "eighths": {"pattern": "10", "step": "1/16", "length": 1.0}, "triplet_roll": {"pattern": "110", "step": "1/8T"}, "sparse": {"pattern": "1000 0010 0100 0000"}, "breathing": {"pattern": "1", "step": "1/4", "smooth_ms": 60, "length": 0.6}}, tags="trance gate rhythm chop")  # fmt: skip
def gater(x, sr, p, env):
    pat = [c for c in str(p["pattern"]) if c.isdigit()]
    if not pat:
        raise UserError("gater.pattern needs at least one digit", "Example: 1011 0110")
    lv = np.array([1.0 if c == "1" else int(c) / 9 if c != "0" else 0.0 for c in pat])
    step = beats(p["step"]) * 60 / p["bpm"] * sr
    pos = (np.arange(len(x)) - p["offset_ms"] / 1000 * sr) / step
    i = np.floor(pos).astype(int)
    g = lv[i % len(lv)]
    follow = lv[(i + 1) % len(lv)] > 0
    g = np.where(((pos - i) < p["length"]) | ((p["length"] > 0.95) & follow), g, 0)
    k = max(2, int(p["smooth_ms"] / 1000 * sr))
    g = ndimage.uniform_filter1d(ndimage.uniform_filter1d(g, k, mode="nearest"), k, mode="nearest")
    return x * col(1 - at(val(p, env, "depth"), np.arange(len(x))) * (1 - g))


def _stop_curve(p: dict[str, Any], n: int, sr: int, start: bool) -> tuple[int, int]:
    d = int(min(p["duration"], n / sr) * sr)
    a = int(p["at"] * sr) if p["at"] >= 0 else (0 if start else n - d)
    return min(a, n), d


@fx("tape_stop", "Tape stop", "creative", "Slows down and drops in pitch until it stands still", {
    "duration": P(1.0, 0.05, 10, "seconds to a full stop", "s"), "at": P(-1.0, -1, 36000, "when it begins; -1 ends with the clip", "s"), "curve": P(1.0, 0.3, 4, "1 is even, higher brakes late"), "then": P("silence", desc="what follows the stop", options=["silence", "resume"]),
}, presets={"end_of_clip": {}, "quick": {"duration": 0.35}, "power_failure": {"duration": 2.2, "curve": 0.7}, "brake_and_go": {"duration": 0.6, "at": 0.4, "then": "resume"}}, tags="turntable brake slow down power off vinyl stop")  # fmt: skip
def tape_stop(x, sr, p, env):
    n = len(x)
    a, d = _stop_curve(p, n, sr, False)
    d = min(d, n - a)
    if d < 32:
        return x
    u = np.arange(d) / d
    speed = (1 - u) ** p["curve"]
    pos = a + np.cumsum(speed) - 1
    y = tvf(read_at(x, pos), sr, 400 + 16000 * speed, 0.7)
    y = y * col(np.clip(speed * 8, 0, 1) ** 0.5)
    rest = x[a + d :].copy() if p["then"] == "resume" else np.zeros((n - a - d, 2), np.float32)
    return np.concatenate([x[:a], y, rest])


@fx("tape_start", "Tape start", "creative", "Spins up from standstill to normal speed", {
    "duration": P(0.8, 0.05, 10, "seconds to full speed", "s"), "at": P(-1.0, -1, 36000, "when it begins; -1 at the start of the clip", "s"), "curve": P(1.0, 0.3, 4),
}, presets={"start": {}, "slow_wake": {"duration": 2.5, "curve": 1.5}, "snap": {"duration": 0.25}}, tags="spin up turntable power on")  # fmt: skip
def tape_start(x, sr, p, env):
    n = len(x)
    a, d = _stop_curve(p, n, sr, True)
    d = min(d, n - a)
    if d < 32:
        return x
    speed = (np.arange(d) / d) ** p["curve"]
    trav = np.cumsum(speed)
    pos = a + d - trav[-1] + trav  # lands exactly where normal playback continues
    y = tvf(read_at(x, pos), sr, 400 + 16000 * speed, 0.7) * col(np.clip(speed * 8, 0, 1) ** 0.5)
    return np.concatenate([np.zeros((a, 2), np.float32) if p["at"] < 0 else x[:a], y, x[a + d :]])


@fx("glitch", "Glitch", "creative", "Random repeats, reverses, drops, crushes and gaps; same seed, same result", {
    "amount": P(0.5, 0, 1, "how often"), "bpm": P(120.0, 40, 220), "step": P("1/16", options=DIVISIONS[1:]), "seed": P(1.0, 0, 9999), "crush": P(0.6, 0, 1), "gaps": P(0.4, 0, 1),
}, presets={"digital": {}, "subtle": {"amount": 0.2, "gaps": 0.1}, "breakdown": {"amount": 0.95, "crush": 1.0, "gaps": 0.7, "step": "1/32"}, "broken_stream": {"amount": 0.5, "gaps": 1.0, "crush": 0.2}}, tags="digital error buffer data mosh interference")  # fmt: skip
def glitch(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(int(p["seed"]))
    k = max(256, int(beats(p["step"]) * 60 / p["bpm"] * sr))
    out = x.copy()
    i = 0
    first = True
    while i < n:
        span = k * int(rng.choice([1, 2, 2, 3, 4]))
        if rng.random() < p["amount"] * 0.75 or (first and p["amount"] > 0 and i > n * 0.25):
            first = False
            seg = x[i : i + span]
            m = len(seg)
            kind = rng.choice(["repeat", "repeat", "reverse", "drop", "rise", "crush", "gap", "ring"], p=_norm([3, 2, 1.5, 1.2, 1, 3 * p["crush"], 3 * p["gaps"], 1.2 * p["crush"]]))
            if m < 64:
                break
            if kind == "repeat":
                q = max(96, k // int(rng.choice([1, 2, 3, 4, 8])))
                y = seg[np.arange(m) % min(q, m)] * np.resize(edge_window(min(q, m), sr, 1), m)[:, None]
            elif kind == "reverse":
                y = seg[::-1]
            elif kind in ("drop", "rise"):
                r = np.linspace(1, 0.35 if kind == "drop" else 1.9, m)
                y = read_at(x[i : i + 2 * m], np.cumsum(r) - 1)
            elif kind == "crush":
                y = crush(seg, sr, float(rng.uniform(3, 6)), float(rng.uniform(1500, 7000)))
                y = y - y.mean(0)
            elif kind == "ring":
                y = seg * np.sign(np.sin(2 * np.pi * rng.uniform(60, 900) * np.arange(m) / sr))[:, None].astype(np.float32) * 0.8
            else:
                y = seg * 0
                j = int(m * rng.uniform(0.2, 0.7))
                y[:j] = seg[:j]
                y[max(0, j - 48) : j] *= np.linspace(1, 0, min(48, j))[:, None].astype(np.float32)
            out[i : i + m] = y * edge_window(m, sr, 1.5)[:, None] if kind != "gap" else y
        i += span
    return soft_ceiling(out.astype(np.float32))


def _norm(w: list[float]) -> np.ndarray:
    a = np.asarray(w, float)
    return a / a.sum()


@fx("granulate", "Granular cloud", "creative", "Breaks the sound into overlapping grains, scattered in time and pitch", {
    "grain_ms": P(90.0, 10, 500, unit="ms"), "density": P(40.0, 4, 200, "grains per second"), "spray_ms": P(180.0, 0, 2000, "how far grains wander", "ms"), "pitch": P(0.0, -24, 24, unit="st"), "pitch_spread": P(0.1, 0, 12, unit="st"), "reverse": P(0.15, 0, 1, "chance of a backwards grain"), "wet": P(0.8, 0, 1),
}, presets={"cloud": {}, "sparkle": {"pitch": 12, "grain_ms": 50, "density": 60, "pitch_spread": 5, "wet": 0.6}, "smear": {"grain_ms": 280, "spray_ms": 600}, "broken_memory": {"grain_ms": 140, "density": 10, "spray_ms": 900, "reverse": 0.5}}, tags="granular texture ambient smear")  # fmt: skip
def granulate(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(4)
    g = max(64, int(p["grain_ms"] / 1000 * sr))
    k = max(1, int(p["density"] * n / sr))
    w = np.hanning(g).astype(np.float32)[:, None]
    out = np.zeros((n + g, 2), np.float32)
    at_ = np.sort(rng.integers(0, max(n, 1), k))
    for i in at_:
        r = 2 ** ((p["pitch"] + rng.normal(0, 1) * p["pitch_spread"]) / 12)
        s = i + int(rng.uniform(-1, 1) * p["spray_ms"] / 1000 * sr)
        s = int(np.clip(s, 0, max(0, n - int(g * r) - 4)))
        seg = x[s : s + int(g * r) + 4]
        y = read_at(seg, np.arange(g) * r)
        if rng.random() < p["reverse"]:
            y = y[::-1]
        pan = rng.uniform(0.2, 0.8)
        out[i : i + g] += y * w * np.array([np.sqrt(1 - pan), np.sqrt(pan)], np.float32)
    wet = level_match(out[:n], x)
    a = np.asarray(val(p, env, "wet"))
    return soft_ceiling(x * col(1 - a) + wet * col(a))


@fx("freeze", "Freeze", "creative", "Holds one moment as an endless pad", {
    "at": P(0.5, 0, 36000, "moment to hold", "s"), "attack": P(0.4, 0.02, 5, "fade into the pad", "s"), "wet": P(0.8, 0, 1), "keep_source": P(0.3, 0, 1, "original level after the freeze"),
}, presets={"pad": {}, "dramatic": {"attack": 1.2, "wet": 1.0, "keep_source": 0.0}}, tags="spectral freeze hold sustain drone")  # fmt: skip
def freeze(x, sr, p, env):
    n = len(x)
    a = int(min(p["at"] * sr, max(0, n - 1024)))
    win = 8192
    rng = np.random.default_rng(2)
    seg = np.pad(x[max(0, a - win // 2) : a + win], ((0, win + 4096), (0, 0)))[: win + 4096]
    fr = np.stack([seg[i : i + win] for i in range(0, 4096, 1024)]) * np.hanning(win)[:, None]
    mag = np.sqrt((np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(0))
    hop, m = win // 4, n - a
    out = np.zeros((m + win * 2, 2))
    w = np.sqrt(signal.get_window("hann", win))[:, None]
    for i in range(0, m + win, hop):
        ph = rng.uniform(0, 2 * np.pi, (len(mag), 1)) + rng.normal(0, 0.5, (len(mag), 2))
        out[i : i + win] += np.fft.irfft(mag * np.exp(1j * ph), axis=0) * w
    pad = out[hop * 2 : hop * 2 + m].astype(np.float32) * np.float32(1 / np.sqrt(2))
    r = col(np.clip(np.arange(m) / (p["attack"] * sr), 0, 1) ** 0.7)
    y = x.copy()
    y[a:] = x[a:] * (1 - r * (1 - p["keep_source"])) + pad * r * p["wet"]
    return soft_ceiling(y)


# --------------------------------------------------------------------------- harmonics


@fx("exciter", "Exciter", "creative", "Adds new sparkle above what was recorded", {
    "amount": P(0.4, 0, 1), "freq": P(3200.0, 1000, 10000, unit="Hz"), "even": P(0.5, 0, 1, "tube-like even harmonics against odd ones"),
}, presets={"air": {"freq": 6000, "amount": 0.45}, "dull_recording": {"amount": 0.7, "freq": 2400}, "subtle": {"amount": 0.2}}, tags="aural enhancer sparkle harmonics brilliance")  # fmt: skip
def exciter(x, sr, p, env):
    hi = pass_filter(x, sr, "highpass", p["freq"], 24)
    lv = np.repeat(db2lin(smooth_rms_db(hi, sr, 0.02)), HOP)[: len(x)]
    u = hi / col(np.maximum(lv * 3, 1e-4))
    e = p["even"]
    h = saturate(u, sr, lambda v: (1 - e) * np.tanh(2.5 * v) + e * (np.abs(v) * np.tanh(3 * v) + 0.6 * np.sqrt(v * v + 0.02)))
    h = pass_filter(h.astype(np.float32), sr, "highpass", p["freq"] * 1.25, 24) * col(lv * 3)
    return soft_ceiling(x + h * col(at(val(p, env, "amount"), np.arange(len(x))) * 0.9))


@fx("sub_enhancer", "Sub bass enhancer", "creative", "Synthesises an octave below, or harmonics so small speakers seem to have bass", {
    "amount": P(0.5, 0, 1), "mode": P("sub", options=["sub", "harmonics", "both"]), "freq": P(110.0, 50, 250, "upper edge of the bass it listens to", "Hz"),
}, presets={"deep": {}, "small_speakers": {"mode": "harmonics", "amount": 0.7, "freq": 140}, "cinema": {"mode": "both", "amount": 0.8}}, tags="subharmonic bass octave maxxbass subbass")  # fmt: skip
def sub_enhancer(x, sr, p, env):
    m = x.mean(1, keepdims=True)
    bass = zero_phase(m, np.stack([rbj("lowpass", p["freq"], sr), rbj("highpass", 32, sr)]))
    out = np.zeros_like(m)
    if p["mode"] in ("sub", "both"):
        b = bass[:, 0]
        up = np.concatenate([[False], (b[1:] >= 0) & (b[:-1] < 0)])
        flip = np.where(np.cumsum(up) % 2 == 0, 1.0, -1.0).astype(np.float32)  # octave divider: swap sign every cycle
        out[:, 0] += sosf(np.abs(b) * flip, np.stack([rbj("lowpass", p["freq"] * 0.62, sr), rbj("lowpass", p["freq"] * 0.8, sr), rbj("highpass", 22, sr)])) * 1.8
    if p["mode"] in ("harmonics", "both"):
        lv = np.repeat(db2lin(smooth_rms_db(bass, sr, 0.04)), HOP)[: len(x)]
        k = col(np.maximum(lv * 2.5, 1e-4))
        h = saturate(bass / k, sr, lambda u: np.tanh(2 * u) + 0.5 * np.abs(u), 2) * k
        out += sosf(h.astype(np.float32), np.stack([rbj("highpass", p["freq"] * 1.05, sr), rbj("lowpass", p["freq"] * 5, sr)])) * 1.3
    return soft_ceiling(x + out * col(val(p, env, "amount")) * 1.4)


NOTE = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}


def midi(name: str) -> int:
    """C4 -> 60. Accepts plain numbers too."""
    s = str(name).strip().upper().replace("♯", "#").replace("♭", "B")
    if s.lstrip("-").isdigit():
        return int(s)
    k = 2 if len(s) > 1 and s[1] in "#B" else 1
    if s[:k] not in NOTE or not (s[k:].lstrip("-").isdigit() or not s[k:]):
        raise UserError(f"{name!r} is not a note", "Write notes like C3, F#4 or Bb2, separated by commas.")
    return NOTE[s[:k]] + 12 * (int(s[k:] or 4) + 1)


def notes(v: str) -> list[int]:
    out = [midi(a) for a in str(v).replace(" ", ",").split(",") if a.strip()]
    if not out:
        raise UserError("No notes given", "Example: C3, Eb3, G3")
    return out


@fx("resonator", "Resonator", "creative", "Rings a chord of tuned strings with whatever passes through", {
    "notes": P("A2, E3, A3, C#4, E4", desc="comma-separated notes"), "decay": P(1.2, 0.05, 8, unit="s"), "damp": P(0.5, 0, 1), "wet": P(0.5, 0, 1),
}, presets={"major": {}, "minor": {"notes": "A2, E3, A3, C4, E4"}, "metal": {"notes": "C3, F#3, B3, F4", "decay": 0.6, "damp": 0.1}, "tambura": {"notes": "D2, A2, D3, D3", "decay": 4, "damp": 0.35}}, tags="comb tuned strings chord sympathetic")  # fmt: skip
def resonator(x, sr, p, env):
    n = int(min(p["decay"] * 1.2, 8) * sr)
    t = np.arange(n) / sr
    ir = np.zeros((n, 2))
    for j, k in enumerate(notes(p["notes"])):
        f0 = 440 * 2 ** ((k - 69) / 12)
        pan = 0.5 + 0.35 * (-1) ** j
        y = np.zeros(n)
        for h in range(1, max(2, min(40, int(9000 / f0)))):
            f = f0 * h * np.sqrt(1 + 0.0001 * h * h)
            y += np.exp(-6.9 * t / (p["decay"] / (1 + p["damp"] * 0.35 * (h - 1)))) * np.sin(2 * np.pi * f * t + h) / h**0.4
        ir += y[:, None] * np.array([np.sqrt(1 - pan), np.sqrt(pan)])
    ir /= np.sqrt((ir**2).sum(0).mean())
    wet = level_match(convolve(x, ir.astype(np.float32)), x)
    w = np.asarray(val(p, env, "wet"))
    return soft_ceiling(x * col(1 - 0.7 * w) + wet * col(w * 1.2))


# --------------------------------------------------------------------------- stereo


def decorrelate(m: np.ndarray, sr: int, seed: int = 0) -> np.ndarray:
    """Side signal for a mono source: the source through a short noise burst, so mono playback stays intact."""
    rng = np.random.default_rng(seed)
    n = int(0.024 * sr)
    h = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.007 * sr))
    h[: int(0.0012 * sr)] = 0
    h /= np.sqrt((h**2).sum())
    return pass_filter(signal.oaconvolve(m, h)[: len(m)].astype(np.float32), sr, "highpass", 250, 12)


@fx("stereo_widener", "Stereo widener", "creative", "Wider image; can also open up a mono recording", {
    "width": P(1.5, 0, 3, "1 leaves it alone, 0 is mono"), "from_mono": P(0.4, 0, 1, "invented width for mono sources"), "bass_mono": P(150.0, 0, 400, "keeps everything below in the centre", "Hz"),
}, presets={"wide": {}, "extra_wide": {"width": 2.2, "from_mono": 0.8}, "mono_to_stereo": {"width": 1.0, "from_mono": 0.8}, "narrow": {"width": 0.5, "from_mono": 0}}, tags="stereo expander width image mid side spread")  # fmt: skip
def stereo_widener(x, sr, p, env):
    m, s = x.mean(1), (x[:, 0] - x[:, 1]) / 2
    w = val(p, env, "width")
    s = s * np.asarray(w, np.float32) + decorrelate(m, sr) * np.float32(p["from_mono"] * 0.6)
    if p["bass_mono"] > 20:
        s = pass_filter(s, sr, "highpass", p["bass_mono"], 12)
    return soft_ceiling(np.stack([m + s, m - s], 1))


@fx("mono_maker", "Mono maker", "creative", "Folds everything, or only the bass, to the centre", {
    "below": P(0.0, 0, 20000, "0 makes the whole sound mono", "Hz"), "amount": P(1.0, 0, 1),
}, presets={"full_mono": {}, "mono_bass": {"below": 140}}, tags="mono bass centre sum")  # fmt: skip
def mono_maker(x, sr, p, env):
    m, s = x.mean(1, keepdims=True), (x[:, :1] - x[:, 1:]) / 2
    if p["below"] > 0:
        lo, hi = band_split(s, sr, [p["below"]])
        s = lo * (1 - p["amount"]) + hi
    else:
        s = s * (1 - p["amount"])
    return np.concatenate([m + s, m - s], 1)


@fx("haas", "Haas widener", "creative", "Delays one ear by a few milliseconds: instant width, or a sound that leans to one side", {
    "delay_ms": P(14.0, 1, 40, unit="ms"), "side": P("right", desc="which side arrives late", options=["left", "right"]), "level": P(0.85, 0, 1, "loudness of the late side"),
}, presets={"wide": {}, "lean_left": {"delay_ms": 6, "level": 0.6}, "lean_right": {"delay_ms": 6, "level": 0.6, "side": "left"}}, tags="precedence delay wide")  # fmt: skip
def haas(x, sr, p, env):
    out = x.copy()
    ch = 1 if p["side"] == "right" else 0
    m = x.mean(1)
    out[:, 1 - ch] = m
    out[:, ch] = read_at(m, np.arange(len(x)) - p["delay_ms"] / 1000 * sr) * np.float32(p["level"])
    return out


def binaural(m: np.ndarray, sr: int, azimuth: Any, distance: Any = 1.0) -> np.ndarray:
    """Place a mono sound around the head for headphones. Azimuth in radians: 0 ahead, +pi/2 right, pi behind."""
    n = len(m)
    az = at(azimuth, np.arange(n))
    s, c = np.sin(az), np.cos(az)
    out = np.empty((n, 2), np.float32)
    dist = at(distance, np.arange(n))
    for ch, side in enumerate((-1, 1)):
        lat = np.arcsin(np.clip(s * side, -1, 1))  # +pi/2 when the source faces this ear
        itd = 0.0875 / 343 * np.where(lat > 0, -np.sin(lat), np.abs(lat))  # Woodworth head model
        y = read_at(m, np.arange(n) - (itd + 0.0003) * sr)
        near = (np.sin(lat) + 1) / 2
        y = tvf(y, sr, 1500 + 200 * near, 0.6, "high_shelf", -16 * (1 - near) ** 1.3 + 2.5 * near)  # head shadow
        y = tvf(y, sr, 5200, 0.6, "high_shelf", np.minimum(c, 0) * 6)  # ears point forwards: behind is duller
        y = tvf(y, sr, 8200 - 1500 * np.clip(-c, 0, 1), 2.2, "peak", -3 - 5 * np.clip(-c, 0, 1))  # pinna notch
        y = tvf(y, sr, 2800, 1.1, "peak", 3 * np.clip(c, 0, 1))
        out[:, ch] = y * (0.62 + 0.38 * near)
    return out / col(np.maximum(dist, 0.3) ** 0.8)


@fx("rotate_8d", "8D audio", "creative", "The sound circles around your head (headphones)", {
    "speed": P(0.12, -2, 2, "turns per second, negative goes the other way", "Hz"), "width": P(1.0, 0, 1), "room": P(0.25, 0, 1, "a little space makes it real"), "start": P(0.0, 0, 360, "starting angle", "°"), "keep_bass": P(True, desc="leave the low end in the centre"),
}, presets={"slow_orbit": {}, "fast_orbit": {"speed": 0.45}, "dizzy": {"speed": 1.1, "room": 0.1}, "wide_hall_orbit": {"speed": 0.08, "room": 0.6}}, tags="8d binaural orbit headphones spatial surround 3d")  # fmt: skip
def rotate_8d(x, sr, p, env):
    m = x.mean(1, keepdims=True)
    az = 2 * np.pi * (phase(len(x), sr, val(p, env, "speed")) + p["start"] / 360)
    return _place(m, sr, az * 1.0, p, x)


def _place(m: np.ndarray, sr: int, az: np.ndarray, p: dict[str, Any], x: np.ndarray) -> np.ndarray:
    lo = np.zeros_like(m)
    if p["keep_bass"]:
        lo, m = band_split(m, sr, [130])
    y = binaural(m[:, 0], sr, az) * 1.25
    if p["width"] < 1:
        y = y * p["width"] + m * (1 - p["width"])
    if p["room"] > 0:
        y = y * np.float32(1 - 0.25 * p["room"]) + convolve(np.repeat(m, 2, 1), make_ir("living_room", sr, 1.3)) * np.float32(p["room"] * 0.45)
    return soft_ceiling(y + lo)


@fx("binaural_pan", "Binaural position", "creative", "Puts a sound anywhere around the listener on headphones", {
    "azimuth": P(60.0, -720, 720, "0 ahead, 90 right, 180 behind; keyframe it to move", "°"), "distance": P(1.0, 0.3, 8), "room": P(0.2, 0, 1), "width": P(1.0, 0, 1), "keep_bass": P(False),
}, presets={"left_ear": {"azimuth": -90, "distance": 0.5, "room": 0.05}, "right_ear": {"azimuth": 90, "distance": 0.5, "room": 0.05}, "behind": {"azimuth": 180}, "front_left": {"azimuth": -35}}, tags="hrtf 3d spatial panner asmr")  # fmt: skip
def binaural_pan(x, sr, p, env):
    az = np.deg2rad(at(val(p, env, "azimuth"), np.arange(len(x))))
    d = at(val(p, env, "distance"), np.arange(len(x)))
    return _place(x.mean(1, keepdims=True) / col(np.maximum(d, 0.3) ** 0.8), sr, az, p, x)


CHANNEL_MODES = ["swap", "left_to_both", "right_to_both", "mono", "invert", "invert_left", "invert_right", "mid", "side"]


@fx("channels", "Channel tools", "creative", "Swap, copy, sum or invert channels", {"mode": P("swap", options=CHANNEL_MODES)}, presets={m: {"mode": m} for m in CHANNEL_MODES}, tags="fill left right swap invert mono mid side phase")  # fmt: skip
def channels(x, sr, p, env):
    a, b = x[:, 0], x[:, 1]
    k = p["mode"]
    pair = {
        "swap": (b, a), "left_to_both": (a, a), "right_to_both": (b, b), "mono": ((a + b) / 2,) * 2, "invert": (-a, -b), "invert_left": (-a, b),
        "invert_right": (a, -b), "mid": ((a + b) / 2,) * 2, "side": ((a - b) / 2, (b - a) / 2),
    }[k]  # fmt: skip
    return np.stack(pair, 1)


@fx("dropouts", "Dropouts and static", "creative", "A failing cable or bad reception: cuts, crackles and static bursts", {
    "amount": P(0.5, 0, 1), "static": P(0.5, 0, 1), "seed": P(1.0, 0, 9999),
}, presets={"bad_cable": {"static": 0.25}, "bad_reception": {"amount": 0.7, "static": 0.9}, "mic_malfunction": {"amount": 0.8, "static": 0.6}, "low_battery": {"amount": 0.6, "static": 0.1}}, tags="interference static broken microphone reception")  # fmt: skip
def dropouts(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(int(p["seed"]))
    m = n // 240 + 2
    walk = ndimage.gaussian_filter1d(rng.standard_normal(m), 7) * 6 + ndimage.gaussian_filter1d(rng.standard_normal(m), 1.2) * 1.2
    thr = np.quantile(walk, np.clip(p["amount"] * 0.42, 0, 0.9))
    g = np.clip((walk - thr) * 4 + 0.5, 0, 1)
    gn = np.interp(np.arange(n) / 240, np.arange(m), g)
    nz = np.repeat(rng.standard_normal((n, 1)).astype(np.float32), 2, 1)
    nz = sosf(nz * (1 + 4 * (rng.random((n, 1)) > 0.996)).astype(np.float32), np.stack([rbj("highpass", 700, sr), rbj("peak", 2600, sr, 0.8, 6)]))
    ref = max(float(np.sqrt((x**2).mean())), 0.01)
    burst = np.interp(np.arange(n) / 240, np.arange(m), np.abs(np.gradient(g)) * 2.2 + (1 - g) * 0.3)
    return soft_ceiling(x * col(gn) + nz * col(burst * ref * p["static"] * 1.6))


@fx("sweep_noise", "Noise riser layer", "creative", "Adds a noise sweep that grows with the clip, to push into the next cut", {
    "level_db": P(-14.0, -48, 0, "at its loudest", "dB"), "from_hz": P(300.0, 50, 8000, unit="Hz"), "to_hz": P(9000.0, 200, 18000, unit="Hz"), "direction": P("up", options=["up", "down"]),
}, presets={"build": {}, "fall": {"direction": "down"}, "wind_up": {"from_hz": 150, "to_hz": 2500}}, tags="riser build tension whoosh")  # fmt: skip
def sweep_noise(x, sr, p, env):
    n = len(x)
    u = np.arange(n) / max(1, n - 1)
    if p["direction"] == "down":
        u = 1 - u
    fc = p["from_hz"] * (p["to_hz"] / p["from_hz"]) ** u
    nz = np.random.default_rng(6).standard_normal((n, 2)).astype(np.float32)
    nz = tvf(tvf(nz, sr, fc, 0.9, "bandpass"), sr, fc * 1.6, 0.8, "lowpass")
    nz /= max(float(np.abs(nz).max(initial=0)), 1e-6)
    return soft_ceiling(x + nz * col(db2lin(p["level_db"]) * u**2.2))


@fx("duck_breathing", "Breathing room", "creative", "Reverb swells up in the pauses and vanishes under the words", {
    "wet": P(0.6, 0, 1.5), "space": P("concert_hall", options=["living_room", "chamber", "plate", "concert_hall", "church", "ice_cave"]), "speed": P(0.4, 0.05, 2, "seconds to swell", "s"),
}, presets={"cinema": {}, "ethereal": {"space": "ice_cave", "wet": 0.9, "speed": 0.7}}, tags="ducked reverb swell ambience")  # fmt: skip
def duck_breathing(x, sr, p, env):
    wet = convolve(x, make_ir(p["space"], sr))
    lv = smooth_rms_db(x, sr, 0.05)
    k = np.clip((lv - (np.percentile(lv, 90) - 22)) / 14, 0, 1)
    return soft_ceiling(x + apply_gain_db(wet, ballistics(-24 * k, 0.03, p["speed"], sr)) * col(val(p, env, "wet")))



def spectral_blur(x: np.ndarray, sr: int, frames: int) -> np.ndarray:
    rng = np.random.default_rng(1)

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        mag = ndimage.uniform_filter1d(np.abs(sp), frames, axis=0, mode="nearest")
        return (mag * np.exp(2j * np.pi * rng.random(sp.shape[:2]))[:, :, None]).astype(np.complex64)

    return stft_map(x, fn, 4096, 1024)


@fx("spectral_blur", "Spectral blur", "creative", "Smears words into a soft wash of tone", {
    "blur": P(0.5, 0, 1), "wet": P(0.8, 0, 1),
}, presets={"dream": {}, "total_wash": {"blur": 1.0, "wet": 1.0}, "hint": {"blur": 0.3, "wet": 0.35}}, tags="smear dream ambient wash paulstretch")  # fmt: skip
def spectral_blur_fx(x, sr, p, env):
    y = level_match(spectral_blur(x, sr, 1 + int(60 * p["blur"] ** 1.5)), x)
    w = np.asarray(val(p, env, "wet"))
    return soft_ceiling(x * col(1 - w) + y * col(w))
