"""Spaces and echoes. Reverbs are convolutions with impulse responses synthesised here, so there is nothing to download."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal
from scipy.fft import next_fast_len

from ..core.errors import UserError
from .fx_dynamics import apply_gain_db, ballistics, beats, level_match, read_at, saturate, smooth_rms_db, soft_ceiling, wobble
from .fx_eq import at, col, db2lin, fir_curve, parse_list, pass_filter, rbj, sosf, stft_map, val
from .registry import P, fx

C = 343.0  # speed of sound

# --------------------------------------------------------------------------- impulse responses


def convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    return signal.oaconvolve(x, ir, axes=0)[: len(x)].astype(np.float32)


def noise_tail(rng: np.random.Generator, sr: int, seconds: float, t60: dict[Any, float], width: float = 1.0) -> np.ndarray:
    """Diffuse stereo decay whose reverberation time depends on frequency, as in a real room."""
    n = int(seconds * sr)
    x = rng.standard_normal((n, 2)).astype(np.float32)
    mid = x.mean(1, keepdims=True) * np.sqrt(2)
    low = sosf(x, rbj("lowpass", 180, sr))
    x = (x - low) * width + mid * (1 - width) + low.mean(1, keepdims=True) * np.sqrt(2)  # lows arrive in phase at both ears
    win, hop = 1024, 256
    f = np.fft.rfftfreq(win, 1 / sr)
    k = np.array(sorted(t60))
    rt = np.interp(np.log(np.maximum(f, 20)), np.log(k), [t60[a] for a in k])

    def shape(sp: np.ndarray, i0: int) -> np.ndarray:
        t = np.maximum(0, (np.arange(i0, i0 + len(sp)) * hop + hop - win / 2) / sr)
        return sp * np.exp(-6.908 * t[:, None] / rt)[:, :, None].astype(np.float32)

    return stft_map(x, shape, win, hop)


def shoebox(sr: int, dims: tuple[float, float, float], src: tuple[float, float, float], mic: tuple[float, float, float], absorb: float, tmax: float, spread: float = 0.35) -> np.ndarray:
    """Early reflections of a rectangular room by mirror images, for two spaced ears. Direct sound left out."""
    lx, ly, lz = dims
    m = [int(np.ceil(tmax * C / d)) // 2 + 1 for d in dims]
    m = [min(a, 14) for a in m]
    g = [np.arange(-a, a + 1) for a in m]
    nx, ny, nz, u, v, w = np.meshgrid(*g, [0, 1], [0, 1], [0, 1], indexing="ij")
    px = (1 - 2 * u) * src[0] + 2 * nx * lx
    py = (1 - 2 * v) * src[1] + 2 * ny * ly
    pz = (1 - 2 * w) * src[2] + 2 * nz * lz
    order = (np.abs(2 * nx - u) + np.abs(2 * ny - v) + np.abs(2 * nz - w)).ravel()
    n = int(tmax * sr)
    out = np.zeros((n + 2, 2))
    refl = np.sqrt(1 - absorb)
    direct = np.sqrt(sum((a - b) ** 2 for a, b in zip(src, mic)))
    parts = [np.zeros((n + 2, 2)) for _ in range(4)]
    for ch, side in enumerate((-1, 1)):
        ear = (mic[0] + side * spread / 2, mic[1], mic[2])
        dx, dy, dz = px - ear[0], py - ear[1], pz - ear[2]
        d = np.sqrt(dx**2 + dy**2 + dz**2).ravel()
        t = (d - direct) / C * sr
        face = 0.75 + 0.25 * side * (dx.ravel() / np.maximum(d, 0.1))  # each ear favours its own side
        a = refl**order / np.maximum(d, 0.3) * face
        for grp in range(4):  # deeper bounces lose more treble
            s = (order > 0) & (t > 1) & (t < n - 1) & (np.minimum((order - 1) // 2, 3) == grp)
            i = t[s].astype(int)
            fr = t[s] - i
            sg = np.where(order[s] % 2, -1.0, 1.0) if grp else 1.0
            np.add.at(parts[grp][:, ch], i, a[s] * (1 - fr) * sg)
            np.add.at(parts[grp][:, ch], i + 1, a[s] * fr * sg)
    for grp, fc in enumerate((9000, 6500, 4500, 3000)):
        out += sosf(parts[grp].astype(np.float32), rbj("lowpass", fc, sr, 0.6))
    return out[:n].astype(np.float32)


def disperse(x: np.ndarray, sr: int, delay: Any) -> np.ndarray:
    """All-pass that delays every frequency by delay(f) seconds."""
    n = next_fast_len(len(x) * 2)
    f = np.fft.rfftfreq(n, 1 / sr)
    ph = -2 * np.pi * np.cumsum(delay(f)) * (f[1] - f[0])
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * np.exp(1j * ph).reshape(-1, *[1] * (x.ndim - 1)), n, axis=0)[: len(x)].astype(np.float32)


def hollow(rng: np.random.Generator, sr: int, seconds: float, modes: list[tuple[float, float, float]]) -> np.ndarray:
    """Ringing resonances of a box or a horn: (frequency, decay seconds, level)."""
    t = np.arange(int(seconds * sr)) / sr
    y = np.zeros(len(t))
    for f, d, a in modes:
        y += a * np.exp(-6.9 * t / d) * np.sin(2 * np.pi * f * t + rng.uniform(0, 0.4))
    return y.astype(np.float32)


# name: (family, seconds of decay, details)
SPACES: dict[str, tuple[str, float, dict[str, Any]]] = {
    # rooms
    "booth": ("room", 0.16, {"dims": (2.1, 1.8, 2.3), "absorb": 0.6, "bright": 0.5}),
    "bedroom": ("room", 0.35, {"dims": (4.1, 3.4, 2.5), "absorb": 0.42, "bright": 0.45}),
    "living_room": ("room", 0.5, {"dims": (6.2, 4.6, 2.7), "absorb": 0.32, "bright": 0.55}),
    "office": ("room", 0.6, {"dims": (8.1, 5.7, 2.8), "absorb": 0.28, "bright": 0.7}),
    "kitchen": ("room", 0.7, {"dims": (4.4, 3.7, 2.6), "absorb": 0.16, "bright": 0.95}),
    "bathroom": ("room", 0.9, {"dims": (3.1, 2.3, 2.5), "absorb": 0.07, "bright": 1.0}),
    "classroom": ("room", 0.8, {"dims": (10.3, 7.1, 3.1), "absorb": 0.2, "bright": 0.7}),
    "corridor": ("room", 1.3, {"dims": (24.0, 2.1, 2.7), "absorb": 0.12, "bright": 0.7}),
    "garage": ("room", 1.5, {"dims": (7.3, 6.1, 2.9), "absorb": 0.08, "bright": 0.6}),
    "stairwell": ("room", 2.4, {"dims": (4.1, 3.6, 16.0), "absorb": 0.05, "bright": 0.75}),
    "car": ("room", 0.11, {"dims": (2.3, 1.5, 1.2), "absorb": 0.5, "bright": 0.35}),
    # chambers and studios
    "drum_room": ("chamber", 0.6, {"dims": (8.3, 6.4, 4.2), "absorb": 0.24, "bright": 0.8}),
    "chamber": ("chamber", 1.4, {"dims": (7.4, 5.3, 3.9), "absorb": 0.12, "bright": 0.7}),
    "bright_chamber": ("chamber", 1.9, {"dims": (8.9, 6.2, 4.4), "absorb": 0.08, "bright": 1.0}),
    # halls
    "small_hall": ("hall", 1.5, {"dims": (18.0, 12.0, 8.0), "absorb": 0.22, "bright": 0.6}),
    "concert_hall": ("hall", 2.3, {"dims": (38.0, 23.0, 16.0), "absorb": 0.2, "bright": 0.55}),
    "auditorium": ("hall", 1.8, {"dims": (30.0, 26.0, 11.0), "absorb": 0.28, "bright": 0.5}),
    "arena": ("hall", 3.6, {"dims": (75.0, 60.0, 24.0), "absorb": 0.25, "bright": 0.4}),
    "warehouse": ("hall", 3.2, {"dims": (48.0, 30.0, 10.0), "absorb": 0.1, "bright": 0.6}),
    "parking_garage": ("hall", 3.4, {"dims": (55.0, 34.0, 3.0), "absorb": 0.06, "bright": 0.6}),
    "gym": ("hall", 2.6, {"dims": (30.0, 18.0, 8.0), "absorb": 0.1, "bright": 0.75}),
    # churches and caves
    "chapel": ("church", 2.8, {"dims": (22.0, 11.0, 10.0), "absorb": 0.1, "bright": 0.55}),
    "church": ("church", 4.5, {"dims": (45.0, 20.0, 18.0), "absorb": 0.08, "bright": 0.45}),
    "cathedral": ("church", 7.5, {"dims": (90.0, 32.0, 30.0), "absorb": 0.06, "bright": 0.4}),
    "cave": ("church", 3.4, {"dims": (19.0, 14.0, 7.0), "absorb": 0.05, "bright": 0.5}),
    "ice_cave": ("church", 4.2, {"dims": (16.0, 9.0, 6.0), "absorb": 0.03, "bright": 1.0}),
    "tunnel": ("church", 4.0, {"dims": (120.0, 6.0, 5.0), "absorb": 0.05, "bright": 0.45}),
    # studio devices
    "plate": ("plate", 2.0, {"bright": 0.85}), "dark_plate": ("plate", 2.6, {"bright": 0.35}), "short_plate": ("plate", 0.9, {"bright": 1.0}),
    "spring": ("spring", 2.2, {"springs": 3}), "guitar_amp_spring": ("spring", 1.5, {"springs": 2}),
    # open air
    "forest": ("outdoor", 1.3, {"echoes": 26, "near": 6, "far": 90, "level": 0.5, "scatter": 0.5}),
    "street": ("outdoor", 1.4, {"echoes": 14, "near": 5, "far": 60, "level": 0.8, "scatter": 0.35}),
    "alley": ("outdoor", 1.1, {"echoes": 22, "near": 2.5, "far": 26, "level": 1.0, "scatter": 0.4}),
    "canyon": ("outdoor", 4.5, {"echoes": 7, "near": 90, "far": 520, "level": 0.9, "scatter": 0.5}),
    "mountains": ("outdoor", 6.0, {"echoes": 5, "near": 220, "far": 900, "level": 0.8, "scatter": 0.7}),
    "stadium": ("outdoor", 3.5, {"echoes": 9, "near": 60, "far": 260, "level": 0.9, "scatter": 0.6}),
    "field": ("outdoor", 0.4, {"echoes": 2, "near": 1.6, "far": 4, "level": 0.6, "scatter": 0.05}),
}  # fmt: skip


@lru_cache(maxsize=48)
def make_ir(space: str, sr: int = 48000, decay: float = 1.0, size: float = 1.0, bright: float = 0.0, width: float = 1.0) -> np.ndarray:
    """Impulse response of a space (wet only, unit energy). decay and size are multipliers, bright is -1..1."""
    kind, rt, d = SPACES[space]
    rng = np.random.default_rng(abs(hash_name(space)))
    rt = float(np.clip(rt * decay, 0.05, 14))
    br = float(np.clip(d.get("bright", 0.6) + bright * 0.5, 0.05, 1.3))
    if kind in ("room", "chamber", "hall", "church"):
        dims = tuple(a * size for a in d["dims"])
        vol = float(np.prod(dims))
        mix = float(np.clip(np.sqrt(vol) / 1000 * 1.6, 0.006, 0.11))  # when single echoes melt into a tail
        tmax = mix * 2.2
        far = {"room": 0.34, "chamber": 0.45, "hall": 0.4, "church": 0.45}[kind]
        mic = (dims[0] * 0.53, dims[1] * 0.46, min(1.6 * max(size, 0.5), dims[2] * 0.5))
        src = (dims[0] * (0.53 - far), dims[1] * 0.57, min(1.7, dims[2] * 0.55))
        early = shoebox(sr, dims, src, mic, d["absorb"], tmax)
        t60 = {60: rt * (1.0 if kind == "room" else 1.25), 250: rt * 1.1, 1000: rt, 4000: rt * (0.35 + 0.5 * br), 12000: rt * (0.1 + 0.42 * br), 20000: rt * 0.2 * br + 0.03}
        tail = noise_tail(rng, sr, min(rt * 1.25, 12) + mix, t60, width)
        m = int(mix * sr)
        up = np.clip(np.arange(len(tail)) / max(1, m), 0, 1) ** 1.5
        tail = tail * col(up)
        a, b = int(0.6 * m), int(1.5 * m)
        lv = np.sqrt((early[a:b] ** 2).mean()) / max(float(np.sqrt((tail[a:b] ** 2).mean())), 1e-9)
        tail *= np.float32(lv * {"room": 1.0, "chamber": 1.5, "hall": 1.2, "church": 1.6}[kind])
        early *= col(np.clip(2 - np.arange(len(early)) / max(1, m), 0, 1))
        n = max(len(early), len(tail))
        ir = np.zeros((n, 2), np.float32)
        ir[: len(early)] += early
        ir[: len(tail)] += tail
        if space in ("cave", "ice_cave", "bathroom", "stairwell"):  # few hard walls ring at their own notes
            for f in (110, 163, 238, 331) if space == "cave" else (290, 415, 610, 870):
                ir = ir + sosf(ir, rbj("bandpass", f / size, sr, 14)) * 1.1
        ir = sosf(ir, np.stack([rbj("highpass", 55 if kind != "church" else 40, sr), rbj("high_shelf", 5000, sr, 0.6, (br - 0.7) * 9)]))
    elif kind == "plate":
        n = int(min(rt * 1.2, 12) * sr)
        tail = noise_tail(rng, sr, n / sr, {60: rt * 0.75, 400: rt * 1.1, 2000: rt, 8000: rt * (0.3 + 0.45 * br), 18000: rt * 0.35 * br + 0.05}, width)
        ir = disperse(tail, sr, lambda f: np.minimum(0.0026 * np.sqrt(1000 / np.maximum(f, 40)), 0.02))  # bending waves: highs first
        ir = sosf(ir, np.stack([rbj("highpass", 130, sr), rbj("peak", 3500, sr, 0.6, 2.5), rbj("high_shelf", 7000, sr, 0.6, (br - 0.8) * 10)]))
    elif kind == "spring":
        n = int(min(rt * 1.2, 8) * sr)
        nf = next_fast_len(n * 2)
        f = np.fft.rfftfreq(nf, 1 / sr)
        ir = np.zeros((n, 2), np.float32)
        for s in range(d["springs"]):
            td, fc = (0.0331, 0.0402, 0.0467)[s] * size, (4300, 3800, 4700)[s]
            u = np.minimum(f / fc, 1.0)
            tau = td * (1 + 0.9 * u**2 + 1.1 * u**8)  # near the cutoff every pass smears into a chirp
            phase = -2 * np.pi * np.cumsum(tau) * (f[1] - f[0])
            loss = 10 ** (-3 * 2 * td / rt) * np.exp(-0.05 * (f / 1500) ** 2)
            one = loss * np.exp(1j * phase * 2)
            h = np.exp(1j * phase) * (1 - one**60) / (1 - one * 0.999)
            h = h * (f < fc * 1.02) * np.clip(f / 120, 0, 1)
            y = np.fft.irfft(h, nf)[:n]
            pan = (0.5, 0.15, 0.85)[s]
            ir[:, 0] += y * np.sqrt(1 - pan)
            ir[:, 1] += y * np.sqrt(pan)
        ir = sosf(ir, np.stack([rbj("lowpass", 5200, sr), rbj("peak", 1800, sr, 0.8, 3 + 4 * bright)]))
    else:  # outdoor
        n = int(min(rt + 0.4, 12) * sr)
        ir = np.zeros((n, 2), np.float32)
        k = d["echoes"]
        dist = np.sort(np.exp(rng.uniform(np.log(d["near"]), np.log(d["far"]), k))) * size
        for i, r in enumerate(dist):
            p0 = int(2 * r / C * sr)
            smear = int((0.0015 + 0.00035 * r + 0.02 * d["scatter"] * min(r / 200, 1)) * sr) + 8
            if p0 + smear >= n:
                continue
            e = rng.standard_normal((smear, 2)).astype(np.float32) * np.hanning(smear)[:, None] / np.sqrt(smear)
            e[0] += 0.5
            e = sosf(e, rbj("lowpass", max(700, 14000 * np.exp(-r / 160)), sr, 0.6))
            pan = 0.5 + 0.45 * width * (-1) ** i * rng.uniform(0.3, 1)
            ir[p0 : p0 + smear] += e * np.array([np.sqrt(1 - pan), np.sqrt(pan)], np.float32) * np.float32(d["level"] * (d["near"] * size / r) ** 0.75)
        haze = noise_tail(rng, sr, n / sr, {100: rt, 1000: rt * 0.8, 5000: rt * 0.35, 16000: rt * 0.12}, width)
        haze *= col(np.clip(np.arange(n) / (2 * dist[0] / C * sr + 1), 0, 1))
        ir += haze * np.float32(d["scatter"] * 0.028 / (1 + d["near"] / 70))
        ir = sosf(ir, np.stack([rbj("highpass", 140, sr), rbj("high_shelf", 5000, sr, 0.6, bright * 6)]))
    fade = min(len(ir) // 5, int(0.3 * sr))
    ir[-fade:] *= col(np.linspace(1, 0, fade) ** 2)
    ir = ir / np.sqrt((ir**2).sum(0).mean() + 1e-12)
    return ir.astype(np.float32)


def hash_name(s: str) -> int:
    h = 2166136261
    for ch in s.encode():
        h = (h ^ ch) * 16777619 & 0xFFFFFFFF
    return h


def wet_dry(x: np.ndarray, wet: np.ndarray, sr: int, p: dict[str, Any], env: Any) -> np.ndarray:
    """Predelay, width, ducking under the source and the mix."""
    n = len(x)
    d = int(p.get("predelay_ms", 0) / 1000 * sr)
    if d:
        wet = np.pad(wet, ((min(d, n), 0), (0, 0)))[:n]
    if p.get("low_cut", 0) > 25:
        wet = pass_filter(wet, sr, "highpass", p["low_cut"], 12)
    duck = p.get("duck", 0)
    if duck > 0:
        lv = smooth_rms_db(x, sr, 0.03)
        k = np.clip((lv - (np.percentile(lv, 90) - 24)) / 18, 0, 1)
        wet = apply_gain_db(wet, ballistics(-k * duck * 20, 0.02, 0.28, sr))
    return soft_ceiling(x * col(val(p, env, "dry")) + wet * col(val(p, env, "wet")))


def _reverb_params(space: str, options: list[str], wet: float) -> dict[str, dict[str, Any]]:
    return {
        "space": P(space, options=options), "wet": P(wet, 0, 1.5, "reverb level"), "dry": P(0.9, 0, 1, "source level"),
        "decay": P(1.0, 0.2, 3, "length multiplier"), "size": P(1.0, 0.4, 2.5, "distance between echoes"), "brightness": P(0.0, -1, 1),
        "predelay_ms": P(0.0, 0, 250, "gap before the reverb, keeps words clear", "ms"), "width": P(1.0, 0, 1), "low_cut": P(100.0, 20, 800, unit="Hz"), "duck": P(0.0, 0, 1, "reverb steps back while the source plays"),
    }  # fmt: skip


def _family(fid: str, name: str, desc: str, kinds: tuple[str, ...], default: str, wet: float, tags: str, extra: dict[str, dict[str, Any]] | None = None) -> None:
    options = [k for k, v in SPACES.items() if v[0] in kinds]
    presets = {k: {"space": k} for k in options} | (extra or {})

    @fx(fid, name, "space", desc, _reverb_params(default, options, wet), presets=presets, tags=tags)
    def _run(x, sr, p, env):
        q = lambda v: round(float(v), 2)
        ir = make_ir(p["space"], sr, q(p["decay"]), q(p["size"]), q(p["brightness"]), q(p["width"]))
        return wet_dry(x, convolve(x, ir), sr, p, env)


_family("reverb_room", "Room reverb", "Small real rooms: bedroom, office, kitchen, bathroom, corridor, car", ("room",), "living_room", 0.35, "small room ambience convolution", {"voice_glue": {"space": "booth", "wet": 0.2}, "tile_shower": {"space": "bathroom", "wet": 0.6, "decay": 1.3}})
_family("reverb_chamber", "Chamber reverb", "Dense studio echo chambers and live rooms", ("chamber",), "chamber", 0.3, "echo chamber studio live room", {"vocal": {"space": "chamber", "wet": 0.22, "predelay_ms": 25, "duck": 0.3}})
_family("reverb_hall", "Hall reverb", "Concert hall, auditorium, arena, warehouse, parking garage", ("hall",), "concert_hall", 0.32, "concert hall big house auditorium", {"vocal_hall": {"space": "small_hall", "wet": 0.22, "predelay_ms": 40, "duck": 0.4, "low_cut": 200}, "epic": {"space": "arena", "wet": 0.5, "decay": 1.4}})
_family("reverb_plate", "Plate reverb", "Smooth, bright metal plate, the classic vocal reverb", ("plate",), "plate", 0.28, "emt 140 vocal plate", {"pop_vocal": {"space": "plate", "predelay_ms": 30, "wet": 0.2, "low_cut": 250}})
_family("reverb_spring", "Spring reverb", "Boingy guitar-amp spring tank", ("spring",), "spring", 0.35, "surf guitar amp tank dub", {"surf": {"space": "guitar_amp_spring", "wet": 0.6}, "dub": {"space": "spring", "wet": 0.7, "decay": 1.5}})
_family("reverb_church", "Church, cave and tunnel reverb", "Very long spaces: chapel, church, cathedral, cave, tunnel", ("church",), "church", 0.4, "cathedral cave tunnel gothic monk", {"distant_choir": {"space": "cathedral", "wet": 0.8, "dry": 0.35, "brightness": -0.4}})
_family("reverb_outdoor", "Outdoor echo", "Open air: forest, street, alley, canyon, mountains, stadium", ("outdoor",), "street", 0.45, "outside canyon mountain stadium street field", {"far_shout": {"space": "canyon", "wet": 0.8, "dry": 0.6}})


@fx("convolution", "Convolution reverb", "space", "Any built-in space, or your own impulse response file", {
    **_reverb_params("concert_hall", list(SPACES), 0.35), "ir_path": P("", desc="path of an impulse response WAV; replaces the built-in space"),
}, presets={"concert": {}, "small_studio": {"space": "drum_room", "wet": 0.25}, "sound_stage": {"space": "warehouse", "wet": 0.25, "duck": 0.4}}, tags="impulse response ir space sampler")  # fmt: skip
def convolution(x, sr, p, env):
    if p["ir_path"]:
        ir = load_ir(str(Path(p["ir_path"]).expanduser()), sr)
        if abs(p["decay"] - 1) > 0.01:
            ir = ir * col(np.exp(-3 * np.arange(len(ir)) / len(ir) * (1 / p["decay"] - 1)))
            ir = ir / np.sqrt((ir**2).sum(0).mean() + 1e-12)
    else:
        ir = make_ir(p["space"], sr, round(p["decay"], 2), round(p["size"], 2), round(p["brightness"], 2), round(p["width"], 2))
    return wet_dry(x, convolve(x, ir), sr, p, env)


@lru_cache(maxsize=8)
def load_ir(path: str, sr: int) -> np.ndarray:
    import soundfile as sf

    if not Path(path).is_file():
        raise UserError(f"Impulse response not found: {path}", "Give the full path of a WAV, AIFF or FLAC file.")
    try:
        ir, r = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as e:
        raise UserError(f"Cannot read impulse response {path}: {e}") from None
    ir = np.repeat(ir[:, :1], 2, 1) if ir.shape[1] == 1 else ir[:, :2]
    if r != sr:
        g = np.gcd(r, sr)
        ir = signal.resample_poly(ir, sr // g, r // g, axis=0)
    ir = ir[: 15 * sr]
    return (ir / np.sqrt((ir**2).sum(0).mean() + 1e-12)).astype(np.float32)


# device: (low Hz, high Hz, slope dB/oct feel, resonances [(Hz, s, level)], drive)
BOXES: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float, float]], float]] = {
    "phone_speaker": ([(200, -50), (550, -12), (900, 0), (2600, 5), (4500, 2), (9000, -6), (15000, -26)], [(930, 0.012, 0.1), (2650, 0.007, 0.12)], 0.35),
    "earbuds_leak": ([(300, -46), (1200, -16), (3000, 2), (6000, 4), (12000, -4), (18000, -20)], [(3400, 0.005, 0.12)], 0.1),
    "laptop": ([(120, -44), (320, -10), (700, 0), (2200, 2), (6000, 1), (15000, -10)], [(410, 0.02, 0.08), (1300, 0.009, 0.07)], 0.2),
    "tv": ([(70, -36), (160, -6), (400, 1), (1500, 0), (5000, 0), (12000, -7), (17000, -18)], [(210, 0.03, 0.06), (560, 0.02, 0.05)], 0.1),
    "tube_tv": ([(120, -34), (250, -4), (800, 3), (2500, 1), (5000, -5), (8500, -24), (12000, -50)], [(240, 0.035, 0.09), (720, 0.02, 0.08)], 0.4),
    "transistor_radio": ([(200, -46), (420, -8), (1100, 4), (2400, 5), (4200, -4), (6500, -30)], [(640, 0.02, 0.14), (1500, 0.012, 0.12)], 0.5),
    "guitar_cab": ([(60, -26), (110, 1), (400, -2), (1200, 0), (2800, 5), (4800, -4), (6500, -26), (10000, -50)], [(115, 0.05, 0.06), (420, 0.02, 0.05)], 0.3),
    "pa_horn": ([(250, -48), (500, -8), (1000, 3), (2200, 6), (4500, 0), (7000, -20)], [(780, 0.022, 0.18), (1650, 0.014, 0.16), (2900, 0.008, 0.1)], 0.6),
    "toy": ([(500, -46), (900, -6), (1800, 6), (3200, 3), (5200, -12), (8000, -40)], [(1150, 0.016, 0.22), (2450, 0.01, 0.18)], 0.7),
    "tin_can": ([(180, -30), (450, 0), (1000, 4), (3000, 0), (6000, -10), (10000, -28)], [(520, 0.035, 0.22), (1240, 0.028, 0.2), (2100, 0.02, 0.15)], 0.2),
    "cardboard_box": ([(80, -24), (180, 3), (420, 4), (1000, -3), (3000, -12), (8000, -28)], [(190, 0.035, 0.12), (330, 0.025, 0.1)], 0.0),
    "car_stereo": ([(35, -12), (70, 5), (130, 3), (500, -3), (2000, 0), (6000, 1), (14000, -6)], [(82, 0.07, 0.05), (150, 0.05, 0.04)], 0.1),
}  # fmt: skip


@fx("speaker_box", "Small speaker", "space", "Plays the sound through a phone, TV, transistor radio, PA horn, toy, tin can…", {
    "device": P("phone_speaker", options=list(BOXES)), "drive": P(0.5, 0, 1, "how hard the little speaker works"), "amount": P(1.0, 0, 1),
}, presets={k: {"device": k} for k in BOXES}, tags="phone speaker laptop tv radio cabinet worldize futz")  # fmt: skip
def speaker_box(x, sr, p, env):
    curve, modes, drive = BOXES[p["device"]]
    rng = np.random.default_rng(hash_name(p["device"]))
    h = fir_curve([a for a, _ in curve], [g for _, g in curve], sr, 2049)
    m = x.mean(1, keepdims=True)
    ring = hollow(rng, sr, 0.06, modes)
    body = np.zeros(len(h) // 2 + len(ring), np.float32)
    body[: len(h)] += h[: len(body)]
    k = len(h) // 2
    body[k : k + len(ring)] += ring * float(np.abs(h).max()) * 0.5
    y = signal.oaconvolve(np.pad(m, ((0, k), (0, 0))), body[:, None], axes=0)[k : k + len(x)].astype(np.float32)
    d = drive * p["drive"] * 2
    if d > 0.02:
        g = 1 + d * 5
        pk = max(float(np.percentile(np.abs(y), 99.9)), 1e-4)
        y = saturate(y / pk, sr, lambda u: np.tanh(u * g) / np.tanh(g), 2) * np.float32(pk)
    y = level_match(np.repeat(y, 2, 1), x)
    return soft_ceiling(x * (1 - p["amount"]) + y * p["amount"])


# --------------------------------------------------------------------------- echoes

DIVISIONS = ["off", "1/1", "1/2", "1/2D", "1/2T", "1/4", "1/4D", "1/4T", "1/8", "1/8D", "1/8T", "1/16", "1/16T", "1/32"]
_TIME = {"time_ms": P(320.0, 1, 3000, unit="ms"), "sync": P("off", desc="lock the time to a note length at bpm", options=DIVISIONS), "bpm": P(120.0, 40, 220)}


def delay_time(p: dict[str, Any], name: str = "time_ms") -> float:
    return p[name] / 1000 if p.get("sync", "off") == "off" else 60 / p["bpm"] * beats(p["sync"])


def echo_ir(sr: int, taps: list[tuple[float, float, float, int]], low_cut: float, high_cut: float) -> np.ndarray:
    """Stereo impulse response from (seconds, level, pan 0..1, number of filter passes)."""
    n = int(max(t for t, *_ in taps) * sr) + 2400
    lanes: dict[int, np.ndarray] = {}
    for t, g, pan, k in taps:
        lane = lanes.setdefault(k, np.zeros((n, 2), np.float32))
        i = int(t * sr)
        lane[i, 0] += g * np.sqrt(1 - pan) * 1.4142
        lane[i, 1] += g * np.sqrt(pan) * 1.4142
    out, acc = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
    sos = np.stack([rbj("highpass", low_cut, sr, 0.6), rbj("lowpass", high_cut, sr, 0.6)])
    for k in range(max(lanes), -1, -1):  # Horner scheme: every lane ends up filtered k times
        if k in lanes:
            acc += lanes[k]
        if k:
            acc = sosf(acc, sos)
    return out + acc


def _repeats(fb: float, floor: float = 0.001) -> int:
    return 1 if fb < 0.01 else int(min(60, np.ceil(np.log(floor) / np.log(min(fb, 0.95)))))


@fx("delay", "Delay", "space", "Clean echo with darkening repeats, free or synced to the beat", {
    **_TIME, "feedback": P(0.35, 0, 0.95), "wet": P(0.35, 0, 1), "low_cut": P(150.0, 20, 2000, unit="Hz"), "high_cut": P(6500.0, 500, 20000, unit="Hz"), "dry": P(1.0, 0, 1),
}, presets={"echo": {}, "slapback": {"time_ms": 105, "feedback": 0.08, "wet": 0.4}, "quarter": {"sync": "1/4"}, "dotted_eighth": {"sync": "1/8D", "feedback": 0.42}, "long_throw": {"time_ms": 600, "feedback": 0.6, "wet": 0.45, "high_cut": 3500}, "super_echo": {"time_ms": 420, "feedback": 0.78, "wet": 0.6}}, tags="echo slapback repeat")  # fmt: skip
def delay(x, sr, p, env):
    t = delay_time(p)
    ir = echo_ir(sr, [((k + 1) * t, p["feedback"] ** k, 0.5, k + 1) for k in range(_repeats(p["feedback"]))], p["low_cut"], p["high_cut"])
    return soft_ceiling(x * p["dry"] + convolve(x, ir) * col(val(p, env, "wet")))


@fx("ping_pong", "Ping-pong delay", "space", "Echoes bounce from left to right", {
    **_TIME, "feedback": P(0.5, 0, 0.95), "wet": P(0.4, 0, 1), "width": P(1.0, 0, 1), "low_cut": P(200.0, 20, 2000, unit="Hz"), "high_cut": P(7000.0, 500, 20000, unit="Hz"),
}, presets={"wide": {}, "eighth": {"sync": "1/8"}, "dreamy": {"time_ms": 480, "feedback": 0.68, "high_cut": 3800}, "quick": {"time_ms": 140, "feedback": 0.4}}, tags="stereo echo bounce")  # fmt: skip
def ping_pong(x, sr, p, env):
    t = delay_time(p)
    taps = [((k + 1) * t, p["feedback"] ** k, 0.5 + 0.5 * p["width"] * (1 if k % 2 else -1), k + 1) for k in range(_repeats(p["feedback"]))]
    ir = echo_ir(sr, taps, p["low_cut"], p["high_cut"])
    m = np.repeat(x.mean(1, keepdims=True), 2, 1)
    return soft_ceiling(x + convolve(m, ir) * col(val(p, env, "wet")))


@fx("tape_echo", "Tape echo", "space", "Each repeat goes through tape again: darker, dirtier, wobbly", {
    **_TIME, "feedback": P(0.5, 0, 1), "wet": P(0.4, 0, 1), "wow": P(0.4, 0, 1), "drive": P(0.4, 0, 1), "age": P(0.5, 0, 1, "older loses more highs and lows"),
}, presets={"space_echo": {}, "dub": {"time_ms": 380, "feedback": 0.82, "wet": 0.55, "age": 0.7, "drive": 0.6}, "vocal_slap": {"time_ms": 120, "feedback": 0.15, "wet": 0.35, "age": 0.3}, "haunted": {"time_ms": 700, "feedback": 0.7, "wow": 1.0, "age": 0.9}}, tags="analog delay roland space echo dub vintage")  # fmt: skip
def tape_echo(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(3)
    e = env("time_ms")  # a moving time bends the pitch, like grabbing the motor
    d = delay_time(p) * sr if e is None or p["sync"] != "off" else np.maximum(e, 1) / 1000 * sr
    hi, lo = 9000 * 0.28 ** p["age"], 60 + 260 * p["age"]
    sos = np.stack([rbj("highpass", lo, sr, 0.6), rbj("lowpass", hi, sr, 0.7), rbj("peak", 1200, sr, 0.7, 1.5)])
    out, w, g = np.zeros_like(x), x, 1.0
    top = float(np.abs(x).max()) or 1.0
    for _ in range(min(24, _repeats(p["feedback"], 0.01))):
        w = read_at(w, np.arange(n) - d)
        if np.abs(w).max(initial=0) < 1e-4:
            break
        if p["wow"] > 0:
            w = wobble(w, sr, p["wow"] * 0.9, rng)
        w = sosf(w, sos)
        k = 1 + 4 * p["drive"]
        w = saturate(w / top, sr, lambda u, k=k: np.tanh(u * k) / k**0.8, 2) * np.float32(top)
        out += w * np.float32(g)
        w = w * np.float32(p["feedback"])
    return soft_ceiling(x + out * col(val(p, env, "wet")))


TAPS_EXAMPLE = '[{"ms": 120, "level": 0.8, "pan": -0.7}, {"ms": 310, "level": 0.5, "pan": 0.7}]'


@fx("multitap", "Multitap delay", "space", "Your own pattern of echoes with level and pan", {
    "taps": P(TAPS_EXAMPLE, desc=f"JSON list of {{ms, level, pan}}, e.g. {TAPS_EXAMPLE}"), "wet": P(0.5, 0, 1), "low_cut": P(150.0, 20, 2000, unit="Hz"), "high_cut": P(8000.0, 500, 20000, unit="Hz"),
}, presets={
    "gallop": {"taps": [{"ms": 125, "level": 0.8, "pan": -0.6}, {"ms": 250, "level": 0.6, "pan": 0.6}, {"ms": 500, "level": 0.45, "pan": -0.3}, {"ms": 625, "level": 0.3, "pan": 0.3}]},
    "swarm": {"taps": [{"ms": 37, "level": 0.6, "pan": -0.9}, {"ms": 61, "level": 0.6, "pan": 0.9}, {"ms": 97, "level": 0.5, "pan": -0.5}, {"ms": 139, "level": 0.45, "pan": 0.5}, {"ms": 191, "level": 0.35, "pan": 0}]},
    "crescendo": {"taps": [{"ms": 200, "level": 0.2, "pan": -0.8}, {"ms": 400, "level": 0.35, "pan": 0.8}, {"ms": 600, "level": 0.55, "pan": -0.4}, {"ms": 800, "level": 0.8, "pan": 0.4}]},
}, tags="delay designer pattern echo")  # fmt: skip
def multitap(x, sr, p, env):
    taps = []
    for t in parse_taps(p["taps"]):
        taps.append((min(max(float(t["ms"]), 0) / 1000, 10), float(t.get("level", 0.6)), float(np.clip(t.get("pan", 0), -1, 1)) / 2 + 0.5, 1))
    return soft_ceiling(x + convolve(x, echo_ir(sr, taps, p["low_cut"], p["high_cut"])) * col(val(p, env, "wet")))


def parse_taps(v: Any) -> list[dict[str, Any]]:
    taps = parse_list(v, "multitap.taps", TAPS_EXAMPLE)
    if not taps or any(not isinstance(t, dict) or "ms" not in t for t in taps):
        raise UserError("multitap.taps needs a list of taps, each with ms", f"Example: {TAPS_EXAMPLE}")
    return taps


@fx("doubler", "Doubler", "space", "Fakes extra takes of the same performance, left and right", {
    "amount": P(0.55, 0, 1), "voices": P(2.0, 1, 6), "detune": P(9.0, 0, 40, "cents of drift", "ct"), "delay_ms": P(22.0, 5, 60, unit="ms"), "width": P(1.0, 0, 1),
}, presets={"vocal": {}, "thick": {"voices": 4, "amount": 0.7}, "crowd_of_me": {"voices": 6, "detune": 25, "delay_ms": 45, "amount": 0.9}, "subtle": {"amount": 0.3, "detune": 5}}, tags="adt double tracking thicken voices")  # fmt: skip
def doubler(x, sr, p, env):
    n = len(x)
    rng = np.random.default_rng(11)
    m = x.mean(1)
    out = np.zeros_like(x)
    k = max(1, round(p["voices"]))
    for v in range(k):
        # Slow random delay movement: its slope is the detune.
        knots = max(4, int(n / sr * 2.2) + 4)
        d = np.interp(np.linspace(0, knots - 3, n), np.arange(knots), ndimage.gaussian_filter1d(rng.standard_normal(knots), 0.7))
        slope = np.abs(np.gradient(d)).mean() if n > 2 else 0
        d = d / max(slope, 1e-9) * (2 ** (p["detune"] / 1200) - 1) if slope > 1e-12 else d * 0
        base = p["delay_ms"] / 1000 * sr * (0.7 + 0.6 * (v + 0.5) / k)
        d = np.maximum(base + np.clip(d - d.mean(), -base * 0.8, base), 8)
        y = read_at(m, np.arange(n) - d)
        y = sosf(y, rbj("high_shelf", 6000, sr, 0.7, -2.0 - v * 0.5))
        pan = 0.5 + 0.5 * p["width"] * (1 if v % 2 else -1) * (1 - 0.5 * (v // 2) / max(1, k / 2))
        out += y[:, None] * np.array([np.sqrt(1 - pan), np.sqrt(pan)], np.float32)
    return soft_ceiling(x + out * col(val(p, env, "amount")) * np.float32(1.2 / np.sqrt(k)))


@fx("gated_reverb", "Gated reverb", "space", "Big reverb cut off abruptly, the 80s drum sound", {
    "wet": P(0.7, 0, 1.5), "length_ms": P(260.0, 60, 1200, unit="ms"), "brightness": P(0.3, -1, 1), "predelay_ms": P(5.0, 0, 100, unit="ms"),
}, presets={"80s_drums": {}, "short": {"length_ms": 140}, "voice_slam": {"length_ms": 420, "wet": 0.5, "predelay_ms": 30}}, tags="80s drum non linear")  # fmt: skip
def gated_reverb(x, sr, p, env):
    ir = make_ir("bright_chamber", sr, 2.0, 1.4, round(p["brightness"], 2), 1.0).copy()
    n = int(p["length_ms"] / 1000 * sr)
    ir = ir[: n + int(0.02 * sr)]
    t = np.arange(len(ir))
    ir *= col(np.exp(t / sr * 1.8) * np.clip((len(ir) - t) / (0.02 * sr), 0, 1))
    ir /= np.sqrt((ir**2).sum(0).mean())
    return wet_dry(x, convolve(x, ir), sr, p | {"dry": 1.0}, env)


@fx("shimmer", "Shimmer reverb", "space", "Reverb with an octave-up halo", {
    "wet": P(0.4, 0, 1.5), "dry": P(0.9, 0, 1), "shimmer": P(0.6, 0, 1, "share of the octave"), "interval": P(12.0, -12, 24, unit="st"), "decay": P(1.0, 0.3, 3), "predelay_ms": P(30.0, 0, 250, unit="ms"),
}, presets={"heaven": {}, "ethereal": {"wet": 0.8, "dry": 0.5, "decay": 1.8}, "dark_mirror": {"interval": -12, "wet": 0.6}, "fifth": {"interval": 7}}, tags="ambient angelic octave ethereal")  # fmt: skip
def shimmer(x, sr, p, env):
    from .fx_voice import shift

    ir = make_ir("concert_hall", sr, round(1.7 * p["decay"], 2), 1.0, 0.3, 1.0)
    base = convolve(x, ir)
    up = convolve(shift(base, sr, p["interval"], formants=False), ir)
    a, b = np.sqrt((base**2).mean()) + 1e-9, np.sqrt((up**2).mean()) + 1e-9
    k = p["shimmer"]
    return wet_dry(x, base * np.float32(np.sqrt(1 - k * 0.8)) + up * np.float32(k * a / b), sr, p, env)


@fx("distance", "Distance", "space", "Moves a sound away: quieter, duller, more room than source", {
    "distance": P(0.5, 0, 1, "keyframe it to walk away"), "space": P("street", options=[k for k, v in SPACES.items() if v[0] != "spring"]), "level_drop": P(0.6, 0, 1, "how much the level falls"),
}, presets={"across_the_room": {"distance": 0.4, "space": "living_room"}, "end_of_corridor": {"distance": 0.8, "space": "corridor"}, "far_outside": {"distance": 0.85, "space": "field"}, "across_the_valley": {"distance": 0.9, "space": "canyon"}}, tags="far away proximity perspective mic")  # fmt: skip
def distance(x, sr, p, env):
    n = len(x)
    d = np.clip(at(val(p, env, "distance"), np.arange(n)), 0, 1)
    wet = convolve(x, make_ir(p["space"], sr))
    moving = np.ptp(d) > 1e-6
    fc = 18000 * (0.075 ** d)
    y = pass_filter(x, sr, "lowpass", fc if moving else float(fc[0]), 12)
    y = sosf(y, rbj("low_shelf", 180, sr, 0.7, float(-7 * d.mean())))
    drop = db2lin(-26 * d * p["level_drop"])
    return soft_ceiling(y * col(drop * np.cos(d * 1.25)) + pass_filter(wet, sr, "lowpass", 7000, 12) * col(drop**0.6 * np.sin(d * 1.35) * 0.8))
