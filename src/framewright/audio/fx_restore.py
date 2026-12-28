"""Repair: noise, reverb, clicks, clipping, hum, pops, rumble, breaths and phase."""

from __future__ import annotations

import numpy as np
from scipy import linalg, ndimage, signal, special

from .fx_dynamics import HOP, apply_gain_db, ballistics, band_split, smooth_rms_db, soft_ceiling
from .fx_eq import col, db2lin, pass_filter, rbj, sosf, stft_map
from .registry import P, fx

WIN, STEP = 2048, 512
CHUNK = 3000  # about 32 s of frames at a time


def noise_floor(pw: np.ndarray, sr: int) -> np.ndarray:
    """Minimum statistics: the quietest smoothed power each bin reached in the last and next second or so."""
    t = STEP / sr
    sm = ndimage.uniform_filter1d(pw, max(3, int(0.14 / t)), axis=0, mode="nearest")
    sm = ndimage.uniform_filter1d(sm, 3, axis=1, mode="nearest")
    span = max(5, int(1.8 / t))
    lo = ndimage.minimum_filter1d(sm, span, axis=0, mode="nearest")
    lo = ndimage.uniform_filter1d(lo, span, axis=0, mode="nearest")
    return lo * 1.6  # minima sit below the mean noise power


def lsa_gain(pw: np.ndarray, noise: np.ndarray, state: dict[str, np.ndarray], xi_min: float = 0.0032, smooth: float = 0.97) -> np.ndarray:
    """Log-spectral amplitude estimator (Ephraim-Malah) with decision-directed SNR: no musical noise."""
    post = np.minimum(pw / np.maximum(noise, 1e-16), 1e4).astype(np.float32)
    g = np.empty_like(post)
    prev = state.get("clean", np.maximum(post[0] - 1, 0))
    for i in range(len(post)):
        r = post[i]
        xi = np.maximum(smooth * prev + (1 - smooth) * np.maximum(r - 1, 0), xi_min)
        k = xi / (1 + xi)
        v = np.maximum(k * r, 1e-3)
        gi = np.minimum(k * np.exp(0.5 * special.exp1(v)), 1.0)
        g[i] = gi
        prev = gi * gi * r
    state["clean"] = prev
    return g


def noise_reduction(x: np.ndarray, sr: int, reduction_db: float, sensitivity: float, learn: tuple[float, float] | None = None, tone: float = 0.0) -> np.ndarray:
    state: dict[str, np.ndarray] = {}
    f = np.fft.rfftfreq(WIN, 1 / sr)
    print_ = None
    if learn:
        a, b = int(learn[0] * sr), int(learn[1] * sr)
        seg = x[max(0, a) : max(b, a + WIN)]
        if len(seg) >= WIN:
            w = np.sqrt(signal.get_window("hann", WIN))
            fr = np.lib.stride_tricks.sliding_window_view(seg, WIN, axis=0)[:: STEP // 2]
            print_ = (np.abs(np.fft.rfft(fr * w, axis=2)) ** 2).mean((0, 1)).astype(np.float32)
            print_ = ndimage.uniform_filter1d(print_, 3)
    over = db2lin(20 * (sensitivity - 0.5)) * 1.15  # in power
    # Tilt of the floor: hiss-only settings leave the lows alone.
    floor_db = -reduction_db * np.clip(1 + tone * np.log2(np.maximum(f, 40) / 1500) / 3, 0, 1.3)
    floor = db2lin(floor_db).astype(np.float32)
    xi_min = float(np.clip(2.5 * 10 ** (-reduction_db / 10), 0.0005, 0.02))

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        pw = (np.abs(sp) ** 2).mean(2)
        nz = print_[None] if print_ is not None else noise_floor(pw, sr)
        g = lsa_gain(pw, np.broadcast_to(nz * over, pw.shape), state, xi_min)
        g = ndimage.uniform_filter1d(g, 3, axis=1, mode="nearest")
        g = np.maximum(g, floor)
        return sp * g[:, :, None].astype(np.float32)

    return stft_map(x, fn, WIN, STEP, CHUNK)


@fx("denoise", "Denoise", "restore", "Removes steady background noise and keeps the voice natural", {
    "amount": P(0.7, 0, 1, "0 keeps 6 dB of cleaning, 1 takes up to 36 dB"), "sensitivity": P(0.5, 0, 1, "how much counts as noise"), "profile": P("auto", desc="auto tracks the noise all the time; learn takes it from noise_start..noise_end", options=["auto", "learn"]),
    "noise_start": P(0.0, 0, 36000, "seconds from the start of the clip", "s"), "noise_end": P(0.5, 0, 36000, unit="s"), "focus": P(0.0, -1, 1, "1 works on hiss only, -1 on rumble only"),
}, presets={"light": {"amount": 0.35, "sensitivity": 0.45}, "strong": {"amount": 1.0, "sensitivity": 0.65}, "hiss": {"focus": 1.0, "amount": 0.7}, "fan_and_ac": {"amount": 0.8, "focus": -0.25}, "learned": {"profile": "learn", "amount": 0.8}}, tags="noise reduction background hiss fan adaptive")  # fmt: skip
def denoise(x, sr, p, env):
    learn = (p["noise_start"], p["noise_end"]) if p["profile"] == "learn" else None
    return noise_reduction(x, sr, 6 + 30 * p["amount"], p["sensitivity"], learn, p["focus"])


@fx("spectral_gate", "Spectral gate", "restore", "Harder noise gate per frequency; also a creative watery effect", {
    "threshold_db": P(6.0, -10, 40, "above the measured noise", "dB"), "reduction_db": P(40.0, 3, 80, unit="dB"), "smooth": P(0.5, 0, 1),
}, presets={"clean": {}, "watery": {"threshold_db": 26, "reduction_db": 80, "smooth": 0.05}, "only_loud_partials": {"threshold_db": 32, "reduction_db": 60}}, tags="gate per band fft")  # fmt: skip
def spectral_gate(x, sr, p, env):
    fl = np.float32(db2lin(-p["reduction_db"]))
    st, sf = 1 + int(8 * p["smooth"]), 1 + 2 * int(3 * p["smooth"])

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        pw = (np.abs(sp) ** 2).mean(2)
        r = 10 * np.log10(np.maximum(pw, 1e-14) / np.maximum(noise_floor(pw, sr), 1e-14)) - p["threshold_db"]
        g = np.clip(r / 6 + 0.5, 0, 1).astype(np.float32)
        g = ndimage.uniform_filter(ndimage.maximum_filter1d(g, st, axis=0), (st, sf), mode="nearest")
        return sp * (fl + (1 - fl) * g)[:, :, None]

    return stft_map(x, fn, WIN, STEP, CHUNK)


@fx("dereverb", "De-reverb", "restore", "Dries out a roomy recording by turning down the ringing after each sound", {
    "amount": P(0.6, 0, 1), "room": P(0.6, 0.15, 3, "reverberation time of the recording", "s"), "keep_early_ms": P(45.0, 16, 120, "what counts as direct sound", "ms"),
}, presets={"small_room": {"room": 0.4}, "large_room": {"room": 1.1, "amount": 0.7}, "church": {"room": 2.4, "amount": 0.8}, "light": {"amount": 0.35}}, tags="dereverb room echo dry")  # fmt: skip
def dereverb(x, sr, p, env):
    win, hop = 1536, 384
    lag = max(1, round(p["keep_early_ms"] / 1000 * sr / hop))
    f = np.fft.rfftfreq(win, 1 / sr)
    rt = p["room"] * np.interp(f, [0, 200, 1000, 4000, 12000], [1.2, 1.15, 1.0, 0.75, 0.4])
    step = np.exp(-2 * 6.908 * hop / sr / rt).astype(np.float32)  # power decay per frame
    k = (step**lag) * (0.5 + 1.3 * p["amount"])
    fl = np.float32(db2lin(-4 - 20 * p["amount"]))
    st: dict[str, np.ndarray] = {}

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        pw = (np.abs(sp) ** 2).mean(2)
        # Energy model of the room: a leaky sum of what sounded before.
        late = np.empty_like(pw)
        hist = np.concatenate([st.get("hist", np.zeros((lag, pw.shape[1]), np.float32)), pw])
        cur = st.get("cur", np.zeros(pw.shape[1], np.float32))
        up = np.float32(0.55)
        for i in range(len(pw)):
            new = hist[i]
            cur = np.where(new > cur, cur + (new - cur) * up, np.maximum(cur * step, new))
            late[i] = cur
        st["hist"], st["cur"] = hist[len(pw) :], cur
        g = np.sqrt(np.clip(1 - k * late / np.maximum(pw, 1e-14), 0, 1))
        g = ndimage.uniform_filter(np.maximum(g, fl), (2, 3), mode="nearest")
        return sp * g[:, :, None].astype(np.float32)

    return stft_map(x, fn, win, hop, CHUNK)


# --------------------------------------------------------------------------- clicks and clipping


def ar_model(ctx: np.ndarray, order: int) -> np.ndarray:
    """Linear prediction coefficients [1, a1..ap] by autocorrelation."""
    w = ctx * np.hanning(len(ctx))
    r = signal.fftconvolve(w, w[::-1])[len(w) - 1 : len(w) + order].copy()
    r[0] = r[0] * (1 + 1e-6) + 1e-12
    return np.concatenate([[1.0], linalg.solve_toeplitz(r[:-1], -r[1:])])


def ar_fill(y: np.ndarray, a: int, b: int, order: int = 36, ctx: int = 700) -> np.ndarray | None:
    """Best guess for samples a..b from what surrounds them (least-squares autoregressive interpolation)."""
    lo, hi = a - ctx, b + ctx
    if lo < 0 or hi > len(y) or b - a > 400:
        return None
    seg = y[lo:hi].astype(np.float64)
    m = b - a
    known = seg.copy()
    known[ctx : ctx + m] = np.interp(np.arange(ctx, ctx + m), [ctx - 1, ctx + m], [seg[ctx - 1], seg[ctx + m]])
    if np.abs(known).max() < 1e-5:  # nothing around it but silence
        return known[ctx : ctx + m].astype(np.float32)
    try:
        h = ar_model(known, order)
        # Residual over the rows that touch the gap; solve for the unknown samples.
        s = seg[ctx - order : ctx + m + order].copy()
        s[order : order + m] = 0
        rows = m + order
        e = np.convolve(s, h)[order : order + rows]
        first = np.zeros(rows)
        first[: order + 1] = h
        bmat = linalg.toeplitz(first, np.zeros(m))
        sol = linalg.solve(bmat.T @ bmat + 1e-10 * np.eye(m), -bmat.T @ e, assume_a="pos")
    except (linalg.LinAlgError, ValueError):
        return None
    return sol.astype(np.float32) if np.isfinite(sol).all() else None


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


@fx("declick", "De-click", "restore", "Finds clicks, pops and crackle and redraws the waveform across them", {
    "sensitivity": P(0.5, 0, 1), "max_ms": P(2.5, 0.2, 8, "longest click to repair", "ms"),
}, presets={"clicks": {}, "vinyl_crackle": {"sensitivity": 0.8, "max_ms": 3}, "mouth_clicks": {"sensitivity": 0.65, "max_ms": 4}, "digital_errors": {"sensitivity": 0.4, "max_ms": 6}}, tags="click pop crackle vinyl eliminator")  # fmt: skip
def declick(x, sr, p, env):
    out = x.copy()
    thr = 12 * 0.3 ** p["sensitivity"]
    near, far = max(2, int(0.0007 * sr)), int(0.02 * sr)
    grow = max(2, int(0.00012 * sr))
    sides = [0] if np.array_equal(x[:, 0], x[:, 1]) else [0, 1]
    for ch in sides:
        y = out[:, ch]
        # Clicks are what a smooth predictor cannot explain: compare its error with the error around it.
        e = np.abs(np.convolve(y, [1, -3.2, 4.2, -2.6, 0.6], "same"))
        peak = ndimage.maximum_filter1d(e, 2 * near + 1)
        avg = ndimage.uniform_filter1d(e, far)
        shift = near * 2
        left = ndimage.maximum_filter1d(np.pad(avg * 0 + e, (shift + far // 4, 0))[: len(e)], far // 2 | 1)
        right = ndimage.maximum_filter1d(np.pad(e, (0, shift + far // 4))[shift + far // 4 :], far // 2 | 1)
        around = np.minimum(np.maximum(left, avg * 1.5), np.maximum(right, avg * 1.5)) + 2e-4
        hit = (e >= peak * 0.2) & (peak > around * thr * 0.45) & (e > avg * thr * 0.8)
        hit = ndimage.binary_closing(hit, iterations=grow * 2)
        hit = ndimage.binary_dilation(hit, iterations=grow)
        for a, b in runs(hit)[: 400 * (1 + len(x) // sr)]:
            if b - a <= p["max_ms"] / 1000 * sr:
                fix = ar_fill(y, a, b)
                if fix is not None:
                    y[a:b] = fix
        out[:, ch] = y
    if len(sides) == 1:
        out[:, 1] = out[:, 0]
    return out


@fx("declip", "De-clip", "restore", "Rebuilds the tops of waves that were recorded too loud", {
    "threshold": P(0.0, 0, 1, "level where clipping starts; 0 finds it"), "headroom_db": P(-1.0, -24, 0, "peak of the result", "dB"),
}, presets={"auto": {}, "heavy": {"threshold": 0.0, "headroom_db": -3}}, tags="clipping distortion overload repair")  # fmt: skip
def declip(x, sr, p, env):
    out = x.copy()
    for ch in (0, 1):
        y = out[:, ch]
        top = float(np.abs(y).max(initial=0))
        if top < 0.02:
            continue
        lim = p["threshold"] or clip_level(y)
        if not lim or lim >= top + 1e-6:
            continue
        for sgn in (1, -1):
            for a, b in runs(y * sgn >= lim * 0.985):
                if b - a < 2 or b - a > 300:
                    continue
                m = b - a
                fix = ar_fill(y, a, b, 40, 600)
                # A plain arc through the shoulders keeps weak predictions honest.
                t = (np.arange(m) + 1) / (m + 1)
                l0, r0 = (y[a - 1] - y[a - 2]) * sgn if a > 1 else 0, (y[b] - y[b + 1]) * sgn if b + 1 < len(y) else 0
                arc = lim + max(0.0, float(l0 + r0) / 2) * (m + 1) * t * (1 - t) * 0.9
                v = arc if fix is None else np.clip(fix * sgn, arc * 0.35 + lim * 0.65, lim * 3)
                y[a:b] = np.maximum(v, lim) * sgn
        out[:, ch] = y
    pk = float(np.abs(out).max(initial=0))
    ceil = float(db2lin(p["headroom_db"]))
    return out * np.float32(ceil / pk) if pk > ceil else out


def clip_level(y: np.ndarray) -> float:
    """Level at which the wave has flat tops, or 0 when it does not look clipped."""
    top = float(np.abs(y).max())
    near = np.abs(y) > top * 0.985
    flat = near & np.concatenate([near[1:], [False]]) & (np.abs(np.diff(y, append=y[-1])) < top * 0.004)
    return top * 0.985 if flat.sum() >= 4 else 0.0


@fx("dehum", "De-hum (auto)", "restore", "Finds the mains hum pitch by itself and removes only the harmonics that are there", {
    "amount": P(1.0, 0, 1), "freq": P(0.0, 0, 400, "0 detects it around 50/60 Hz", "Hz"), "max_harmonics": P(16.0, 1, 40),
}, presets={"auto": {}, "buzz": {"max_harmonics": 40, "amount": 1.0}, "gentle": {"amount": 0.5, "max_harmonics": 6}}, tags="hum buzz mains ground loop")  # fmt: skip
def dehum(x, sr, p, env):
    if len(x) < sr // 4:
        return x
    low = signal.resample_poly(x[: 60 * sr].mean(1), 1, 10).astype(np.float64)
    rate, f0, top = sr / 10, p["freq"], int(p["max_harmonics"])
    if f0 <= 0:
        rough = signal.resample_poly(low[: int(20 * rate)], 1, 4)
        cand = np.concatenate([np.arange(48.5, 51.5, 0.08), np.arange(58.5, 61.5, 0.08)])
        f0 = float(cand[int(np.argmax([sum(max(0.0, steadiness(rough, rate / 4, f * k) - 0.2) for k in range(1, 9)) for f in cand]))])
        f0 = lock_on(low, rate, f0, [k for k in range(1, 13) if steadiness(low, rate, f0 * k) > 0.35])
    level = {k: steadiness(low, rate, f0 * k) for k in range(1, top + 1) if f0 * k < rate * 0.45}
    sure = [k for k, v in level.items() if v > 0.42]
    if not sure:
        return x
    there = [k for k, v in level.items() if v > (0.24 if len(sure) > 1 else 0.42)]  # once it is clearly hum, take the weaker ones too
    # Subtract instead of notching: the hum is a steady tone, so the running median of its phasor ignores the voice
    # passing over it, and nothing rings after words.
    t = np.arange(len(x)) / sr
    blk = max(8, round(sr / f0))
    m = max(1, len(x) // blk)
    out = x.copy()
    for k in there:
        c = np.exp(-2j * np.pi * f0 * k * t)
        z = (x[: m * blk] * c[: m * blk, None]).reshape(m, blk, 2).mean(1)
        cap = 1.4 * np.percentile(np.abs(z), 25, axis=0)  # hum is there in the quiet moments too, so it cannot be louder than they are
        span = min(m, round(1.6 * f0)) | 1
        z = ndimage.median_filter(z.real, (span, 1), mode="nearest") + 1j * ndimage.median_filter(z.imag, (span, 1), mode="nearest")
        z = ndimage.uniform_filter1d(z, max(1, span // 3), axis=0, mode="nearest")
        z *= np.minimum(1, cap / np.maximum(np.abs(z), 1e-12))
        pos, grid = (np.arange(len(x)) - blk / 2) / blk, np.arange(m)
        for ch in (0, 1):
            out[:, ch] -= (2 * p["amount"] * (np.interp(pos, grid, z[:, ch]) * np.conj(c)).real).astype(np.float32)
    return out


def phasor(m: np.ndarray, rate: float, f: float, blk: int) -> np.ndarray:
    """Phase of one frequency block by block. Loud moments (words) count nothing, the rest about one each."""
    n = len(m) // blk * blk
    z = (m[:n] * np.exp(-2j * np.pi * f / rate * np.arange(n))).reshape(-1, blk).mean(1)
    a = np.abs(z)
    usual = np.median(a)
    quiet = a <= usual
    return np.where(quiet, z / np.maximum(a, 0.4 * np.median(a[quiet]) + 1e-9), 0)


def steadiness(m: np.ndarray, rate: float, f: float) -> float:
    """1 for a tone that never moves, near 0 for speech, music or noise. Judged over stretches of up to four seconds."""
    z = phasor(m, rate, f, max(4, round(rate / 50)))
    if len(z) <= 8:
        return 0.0
    k = max(1, round(len(z) / 200))
    return float(np.mean([abs(s.sum()) / max(4, np.count_nonzero(s)) for s in np.array_split(z, k)]))


def lock_on(m: np.ndarray, rate: float, f0: float, harmonics: list[int]) -> float:
    """Sharpen a mains frequency by watching how the phase of its harmonics drifts, first over short, then longer spans."""
    blk = max(4, round(rate / f0))
    for lag in (1, 3, 9, 27, 81):
        if len(m) // blk < lag * 3 or not harmonics:
            break
        num = den = 0.0
        for k in harmonics:
            z = phasor(m, rate, f0 * k, blk)
            c = np.sum(z[lag:] * np.conj(z[:-lag]))
            num += np.abs(c) * k * np.angle(c) / (2 * np.pi * lag * blk / rate)
            den += np.abs(c) * k * k
        f0 += float(np.clip(num / max(den, 1e-9), -0.5, 0.5))
    return f0


@fx("remove_rumble", "Rumble remover", "restore", "Cuts handling noise, wind and traffic below the voice", {
    "cutoff": P(75.0, 20, 250, unit="Hz"), "wind": P(0.3, 0, 1, "also ducks gusts above the cutoff"),
}, presets={"handling": {}, "wind": {"cutoff": 110, "wind": 0.9}, "traffic": {"cutoff": 90, "wind": 0.5}, "music_safe": {"cutoff": 30, "wind": 0}}, tags="wind rumble low cut handling traffic")  # fmt: skip
def remove_rumble(x, sr, p, env):
    y = pass_filter(x, sr, "highpass", p["cutoff"], 48)
    if p["wind"] <= 0:
        return y
    lo, hi = band_split(y, sr, [p["cutoff"] * 2.8])
    a, b = smooth_rms_db(lo, sr, 0.06), smooth_rms_db(hi, sr, 0.06)
    over = a - np.maximum(b, np.percentile(b, 60) - 14) - 3
    g = -np.clip(over * p["wind"], 0, 30 * p["wind"])
    return hi + apply_gain_db(lo, ballistics(g, 0.02, 0.15, sr))


@fx("deplosive", "Plosive remover", "restore", "Softens the thump of P and B on a close microphone", {
    "amount": P(0.7, 0, 1), "sensitivity": P(0.5, 0, 1), "freq": P(160.0, 80, 300, "everything below may be ducked", "Hz"),
}, presets={"normal": {}, "strong": {"amount": 1.0, "sensitivity": 0.75, "freq": 200}}, tags="pop p-pop plosives thump")  # fmt: skip
def deplosive(x, sr, p, env):
    lo, hi = band_split(x, sr, [p["freq"]])
    a, b = smooth_rms_db(lo, sr, 0.018), smooth_rms_db(hi, sr, 0.05)
    usual = np.percentile(a[a > a.max() - 45], 70)  # how much bass this voice normally has
    margin = 9 - 10 * p["sensitivity"]
    over = np.minimum(a - usual - margin, a - b - margin + 3)
    g = -np.clip(over * 1.4, 0, 30) * p["amount"]
    g = ndimage.minimum_filter1d(g, int(0.012 * sr / HOP) | 1)
    return hi + apply_gain_db(lo, ballistics(g, 0.004, 0.05, sr))


@fx("breath_control", "Breath reducer", "restore", "Turns breaths down without touching the words", {
    "reduction_db": P(14.0, 0, 40, unit="dB"), "sensitivity": P(0.5, 0, 1),
}, presets={"natural": {"reduction_db": 9}, "strong": {"reduction_db": 24, "sensitivity": 0.65}}, tags="breaths debreath inhale")  # fmt: skip
def breath_control(x, sr, p, env):
    g = -breath_mask(x, sr, p["sensitivity"]) * p["reduction_db"]
    pos = (np.arange(len(x)) - 240) / 480
    return x * col(db2lin(np.interp(pos, np.arange(len(g)), g)))


def breath_mask(x: np.ndarray, sr: int, sens: float) -> np.ndarray:
    """0..1 per 10 ms: noisy, quiet stretches of 80 to 900 ms that sit between words."""
    hop, win = 480, 1024
    m = np.pad(x.mean(1), (win // 2, win))
    fr = np.lib.stride_tricks.sliding_window_view(m, win)[::hop]
    f = np.fft.rfftfreq(win, 1 / sr)
    lv, flat, voiced, hiss = (np.empty(len(fr)) for _ in range(4))
    band = (f > 350) & (f < 6000)
    for i in range(0, len(fr), 2048):
        s = np.abs(np.fft.rfft(fr[i : i + 2048] * np.hanning(win), axis=1)) ** 2 + 1e-9
        lv[i : i + 2048] = 10 * np.log10(s[:, (f > 100) & (f < 9000)].mean(1))
        flat[i : i + 2048] = 10 * np.log10(np.exp(np.log(s[:, band]).mean(1)) / s[:, band].mean(1))
        voiced[i : i + 2048] = 10 * np.log10(s[:, (f > 80) & (f < 400)].mean(1) / s[:, (f > 900) & (f < 6000)].mean(1))
        hiss[i : i + 2048] = 10 * np.log10(s[:, (f > 4500) & (f < 10000)].mean(1) / s[:, (f > 500) & (f < 3000)].mean(1))  # S and F, not breath
    loud, quiet = np.percentile(lv, 90), np.percentile(lv, 4)
    lv = ndimage.uniform_filter1d(lv, 3)
    cond = (lv < loud - 11) & (lv > max(quiet + 4 - 3 * sens, loud - 48)) & (ndimage.uniform_filter1d(flat, 3) > -9.5 - 4 * sens) & (ndimage.uniform_filter1d(voiced, 3) < 9 + 6 * sens) & (ndimage.uniform_filter1d(hiss, 3) < 1 + 4 * sens)
    cond = ndimage.binary_closing(cond, iterations=2)
    keep = np.zeros(len(cond))
    for a, b in runs(cond):
        if 8 <= b - a <= 90:
            keep[a:b] = 1
    return ndimage.uniform_filter1d(ndimage.maximum_filter1d(keep, 3), 4)


@fx("deess_spectral", "Spectral de-esser", "restore", "Shaves only the exact frequencies of a harsh S, frame by frame", {
    "amount": P(0.6, 0, 1), "low": P(4000.0, 1500, 9000, unit="Hz"), "high": P(12000.0, 6000, 20000, unit="Hz"),
}, presets={"sibilance": {}, "harsh_mids": {"low": 2000, "high": 6000, "amount": 0.5}, "whistle": {"low": 5500, "high": 9500, "amount": 0.9}}, tags="soothe resonance harsh sibilance")  # fmt: skip
def deess_spectral(x, sr, p, env):
    f = np.fft.rfftfreq(1024, 1 / sr)
    w = np.clip(np.minimum((f - p["low"] * 0.85) / (p["low"] * 0.15), (p["high"] * 1.15 - f) / (p["high"] * 0.15)), 0, 1)

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        lg = 10 * np.log10((np.abs(sp) ** 2).mean(2) + 1e-10)
        body = lg[:, (f > 200) & (f < 3000)].max(1, keepdims=True)
        tilt = -12 - 4.5 * np.log2(np.maximum(f, 1000) / 1000)  # where a relaxed voice sits
        soft = ndimage.uniform_filter1d(lg, 5, axis=1)
        over = np.maximum(soft - np.maximum(ndimage.maximum_filter1d(body, 25, axis=0) + tilt, -38), 0)
        g = db2lin(-np.minimum(over * p["amount"] * 1.1, 26) * w)
        return sp * ndimage.uniform_filter(g, (2, 3), mode="nearest")[:, :, None].astype(np.float32)

    return stft_map(x, fn, 1024, 256, 2000)


@fx("phase_fix", "Phase repair", "restore", "Fixes a channel that is upside down or late, which makes sound hollow in mono", {
    "mode": P("auto", options=["auto", "invert_right", "align_only"]), "max_ms": P(2.0, 0, 20, "largest delay to look for", "ms"),
}, presets={"auto": {}, "two_mics": {"max_ms": 12}}, tags="phase correction polarity invert align")  # fmt: skip
def phase_fix(x, sr, p, env):
    out = x.copy()
    if p["mode"] == "invert_right":
        out[:, 1] *= -1
        return out
    n = min(len(x), 30 * sr)
    a, b = (x[:n] - x[:n].mean(0)).T.astype(np.float64)
    if a.std() < 1e-5 or b.std() < 1e-5:
        return out
    c = signal.fftconvolve(a, b[::-1], "full") / (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-12)
    k = int(p["max_ms"] / 1000 * sr)
    mid = n - 1
    win = c[mid - k : mid + k + 1]
    i = int(np.argmax(np.abs(win)) if p["mode"] == "auto" else np.argmax(win))
    if abs(win[i]) < 0.35:
        return out
    lag = i - k
    r = out[:, 1] * (-1 if win[i] < 0 else 1)
    out[:, 1] = np.roll(r, lag)
    if lag > 0:
        out[:lag, 1] = 0
    elif lag < 0:
        out[lag:, 1] = 0
    return out


@fx("vocal_remover", "Vocal remover", "restore", "Removes or keeps what sits in the centre of a stereo mix (quick karaoke; not an AI splitter)", {
    "mode": P("remove", options=["remove", "keep"]), "strength": P(0.8, 0, 1), "keep_bass": P(140.0, 0, 400, "everything below stays", "Hz"),
}, presets={"karaoke": {}, "center_only": {"mode": "keep"}}, tags="karaoke center extract instrumental acapella")  # fmt: skip
def vocal_remover(x, sr, p, env):
    f = np.fft.rfftfreq(4096, 1 / sr)
    guard = np.clip((f - p["keep_bass"] * 0.8) / max(p["keep_bass"] * 0.4, 1), 0, 1) if p["keep_bass"] > 0 else np.ones(len(f))

    def fn(sp: np.ndarray, _i: int) -> np.ndarray:
        a, b = sp[:, :, 0], sp[:, :, 1]
        m, s = (a + b) / 2, (a - b) / 2
        same = np.clip(1 - (np.abs(s) / (np.abs(m) + 1e-9)) ** 0.8 * 1.6, 0, 1) * p["strength"]
        c = m * ndimage.uniform_filter(same.astype(np.float32), (3, 3), mode="nearest") * guard
        if p["mode"] == "keep":
            return np.stack([c, c], 2).astype(np.complex64)
        return np.stack([a - c, b - c], 2).astype(np.complex64)

    return stft_map(x, fn, 4096, 1024)


@fx("clean_silence", "Clean pauses", "restore", "Fades room noise down between phrases instead of cutting it dead", {
    "reduction_db": P(18.0, 3, 80, unit="dB"), "sensitivity": P(0.5, 0, 1), "fade_ms": P(180.0, 20, 1000, unit="ms"),
}, presets={"natural": {"reduction_db": 12}, "studio": {"reduction_db": 40, "fade_ms": 120}}, tags="silence gate pauses autogate")  # fmt: skip
def clean_silence(x, sr, p, env):
    lv = smooth_rms_db(pass_filter(x, sr, "highpass", 120, 12), sr, 0.04)
    floor, loud = np.percentile(lv, 5), np.percentile(lv, 92)
    thr = np.clip(floor + (loud - floor) * (0.3 + 0.35 * (p["sensitivity"] - 0.5) * 2 * 0.5), loud - 45, loud - 8)
    talk = ndimage.maximum_filter1d((lv > thr).astype(np.uint8), max(3, int(0.16 * sr / HOP)))
    g = np.where(talk > 0, 0.0, -p["reduction_db"])
    g = ndimage.uniform_filter1d(g, max(3, int(p["fade_ms"] / 1000 * sr / HOP)), mode="nearest")
    return apply_gain_db(x, g)


@fx("dc_remove", "DC offset remover", "restore", "Centres a waveform that sits off zero", {"cutoff": P(8.0, 1, 30, unit="Hz")}, tags="dc offset centre")
def dc_remove(x, sr, p, env):
    m = x[: 10 * sr].mean(0, keepdims=True)
    return soft_ceiling(sosf(x - m, rbj("highpass", p["cutoff"], sr)))


