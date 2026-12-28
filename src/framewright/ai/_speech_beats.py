"""Beats, bars, onsets, sections and key of a piece of music.

The beat network is "Beat This!" (small, MIT, https://github.com/CPJKU/beat_this) run on MLX from its original checkpoint.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import _speech_models as models

SR22 = 22050
HOP = 441  # 50 frames per second
FPS = SR22 / HOP


def mel_bank(sr: int, n_fft: int, n_mels: int, lo: float, hi: float) -> np.ndarray:
    """Triangles on the Slaney mel scale, unit height."""
    to = lambda f: np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))
    back = lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    f = np.linspace(0, sr // 2, n_fft // 2 + 1)
    p = back(np.linspace(to(np.array(lo)), to(np.array(hi)), n_mels + 2))
    up = (f[:, None] - p[None, :-2]) / (p[1:-1] - p[:-2])
    down = (p[None, 2:] - f[:, None]) / (p[2:] - p[1:-1])
    return np.maximum(0, np.minimum(up, down)).astype(np.float32)


def spectrum(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Magnitude [frames, bins], centred frames."""
    y = np.pad(x, n_fft // 2, mode="reflect" if len(x) > n_fft else "constant")
    n = 1 + (len(y) - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    out = np.empty((n, n_fft // 2 + 1), np.float32)
    view = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    for i in range(0, n, 2000):
        out[i : i + 2000] = np.abs(np.fft.rfft(view[i : i + 2000] * win, axis=1))
    return out


# ---- the network


def _load(path: Path) -> dict[str, np.ndarray]:
    """Tensors of a PyTorch checkpoint, read without PyTorch and without running anything in it."""
    import collections
    import pickle
    import zipfile

    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.endswith("data.pkl"))
    root = name[: -len("data.pkl")]
    kinds = {"FloatStorage": np.float32, "HalfStorage": np.float16, "LongStorage": np.int64, "DoubleStorage": np.float64}

    class Skip:
        def __init__(self, *a: Any, **k: Any) -> None: ...
        def __setstate__(self, s: Any) -> None: ...

    class Kind:
        def __init__(self, n: str) -> None:
            self.n = n

    def tensor(storage: tuple[str, str], offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_: Any) -> np.ndarray:
        flat = np.frombuffer(z.read(f"{root}data/{storage[1]}"), kinds[storage[0]])
        step = [s * flat.itemsize for s in stride]
        return np.lib.stride_tricks.as_strided(flat[offset:], size, step).copy() if size else flat[offset : offset + 1].copy()

    class Reader(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return tensor
            if module == "torch" and name in kinds:
                return Kind(name)
            return Skip

        def persistent_load(self, pid: Any) -> tuple[str, str]:
            return pid[1].n, pid[2]

    sd = Reader(z.open(name)).load()["state_dict"]
    return {k.removeprefix("model."): v for k, v in sd.items() if isinstance(v, np.ndarray)}


class BeatNet:
    def __init__(self, path: Path) -> None:
        import mlx.core as mx

        self.w = {k: mx.array(v.transpose(0, 2, 3, 1) if v.ndim == 4 else v) for k, v in _load(path).items()}
        self.mel = mel_bank(SR22, 1024, 128, 30, 11000)

    def features(self, x: np.ndarray) -> np.ndarray:
        return np.log1p(1000 * (spectrum(x, 1024, HOP) / 32.0) @ self.mel)  # 32 = sqrt(n_fft)

    def attention(self, x: Any, k: str) -> Any:
        import mlx.core as mx

        w = self.w
        x = self.norm(x, k + ".norm")
        b, n, _ = x.shape
        q, key, v = mx.split((x @ w[k + ".to_qkv.weight"].T).reshape(b, n, 3, -1, 32).transpose(2, 0, 3, 1, 4), 3)
        rope = lambda a: mx.fast.rope(a, 32, traditional=True, base=10000.0, scale=1.0, offset=0)
        out = mx.fast.scaled_dot_product_attention(rope(q[0]), rope(key[0]), v[0], scale=32**-0.5)
        gate = mx.sigmoid(x @ w[k + ".to_gates.weight"].T + w[k + ".to_gates.bias"])
        out = out * gate.transpose(0, 2, 1)[..., None]
        return out.transpose(0, 2, 1, 3).reshape(b, n, -1) @ w[k + ".to_out.0.weight"].T

    def norm(self, x: Any, k: str) -> Any:
        import mlx.core as mx

        return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12) * (x.shape[-1] ** 0.5) * self.w[k + ".gamma"]

    def feed(self, x: Any, k: str) -> Any:
        from mlx import nn

        w = self.w
        h = nn.gelu(self.norm(x, k + ".net.0") @ w[k + ".net.1.weight"].T + w[k + ".net.1.bias"])
        return h @ w[k + ".net.4.weight"].T + w[k + ".net.4.bias"]

    def batch_norm(self, x: Any, k: str) -> Any:
        w = self.w
        return (x - w[k + ".running_mean"]) / (w[k + ".running_var"] + 1e-5) ** 0.5 * w[k + ".weight"] + w[k + ".bias"]

    def forward(self, spec: Any) -> Any:
        import mlx.core as mx
        from mlx import nn

        w = self.w
        x = self.batch_norm(spec, "frontend.stem.bn1d")[None].transpose(0, 2, 1)[..., None]  # 1, freq, time, 1
        x = mx.conv2d(x, w["frontend.stem.conv2d.weight"], stride=(4, 1), padding=(0, 1))
        x = nn.gelu(self.batch_norm(x, "frontend.stem.bn2d"))
        for i in range(3):
            k = f"frontend.blocks.{i}"
            _, _f, _t, _c = x.shape
            y = x[0].transpose(1, 0, 2)  # time, freq, c
            y = y + self.attention(y, k + ".partial.attnF")
            y = y + self.feed(y, k + ".partial.ffF")
            y = y.transpose(1, 0, 2)
            y = y + self.attention(y, k + ".partial.attnT")
            y = y + self.feed(y, k + ".partial.ffT")
            x = mx.conv2d(y[None], w[k + ".conv2d.weight"], stride=(2, 1), padding=(0, 1))
            x = nn.gelu(self.batch_norm(x, k + ".norm"))
        x = x.transpose(0, 2, 3, 1).reshape(1, x.shape[2], -1)
        x = x @ w["frontend.linear.weight"].T + w["frontend.linear.bias"]
        for i in range(6):
            x = x + self.attention(x, f"transformer_blocks.layers.{i}.0")
            x = x + self.feed(x, f"transformer_blocks.layers.{i}.1")
        x = self.norm(x, "transformer_blocks.norm")
        x = x @ w["task_heads.beat_downbeat_lin.weight"].T + w["task_heads.beat_downbeat_lin.bias"]
        return mx.stack([x[0, :, 0] + x[0, :, 1], x[0, :, 1]])

    def logits(self, x: np.ndarray, progress: Callable[[float], None]) -> tuple[np.ndarray, np.ndarray]:
        import mlx.core as mx

        s = self.features(x)
        size, edge = 1500, 6
        out = np.full((2, len(s)), -1000.0, np.float32)
        starts = list(range(-edge, max(1, len(s) - edge), size - 2 * edge))
        if len(s) > size - 2 * edge:
            starts[-1] = len(s) - (size - edge)
        for n, a in enumerate(reversed(starts)):  # earlier pieces win where two overlap
            part = s[max(a, 0) : min(a + size, len(s))]
            part = np.pad(part, ((max(0, -a), max(0, min(edge, a + size - len(s)))), (0, 0)))
            r = self.forward(mx.array(part))
            mx.eval(r)
            p = np.array(r)[:, edge:-edge]
            i = a + edge
            out[:, i : i + p.shape[1]] = p[:, : len(s) - i]
            progress((n + 1) / len(starts))
        return out[0], out[1]


def net() -> BeatNet:
    models.need("mlx.core", "mlx")
    return models.warm("beat-this", lambda: BeatNet(models.folder("beat-this") / "small0.ckpt"))


# ---- from activations to a grid


def _peaks(v: np.ndarray, thr: float, width: int = 3) -> np.ndarray:
    from scipy.ndimage import maximum_filter1d

    return np.flatnonzero((v == maximum_filter1d(v, 2 * width + 1, mode="nearest")) & (v > thr))


def _parabola(v: np.ndarray, i: int) -> float:
    if 0 < i < len(v) - 1:
        a, b, c = float(v[i - 1]), float(v[i]), float(v[i + 1])
        d = a - 2 * b + c
        if d < 0:
            return i + float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    return float(i)


def track(act: np.ndarray, period: float, tight: float = 100.0) -> np.ndarray:
    """Beat path through an activation curve (dynamic programming, Ellis 2007)."""
    n = len(act)
    s = act / (act.std() + 1e-9)
    lo, hi = max(1, round(period * 0.5)), round(period * 2) + 1
    lag = np.arange(-hi, -lo + 1)
    cost = -tight * np.log(-lag / period) ** 2
    score, back = s.copy(), np.full(n, -1)
    for i in range(n):
        j = i + lag
        ok = j >= 0
        if not ok.any():
            continue
        v = score[j[ok]] + cost[ok]
        k = int(np.argmax(v))
        if v[k] > 0:
            score[i] = s[i] + v[k]
            back[i] = j[ok][k]
    i = int(np.argmax(score[max(0, n - hi) :])) + max(0, n - hi)
    path = []
    while i >= 0:
        path.append(i)
        i = int(back[i])
    return np.array(path[::-1])


def onset_curve(x: np.ndarray, sr: int = SR22, hop: int = 128) -> tuple[np.ndarray, float]:
    """Spectral flux on a log-mel picture; (curve, frames per second)."""
    from scipy.ndimage import maximum_filter1d

    m = np.log1p(100 * (spectrum(x, 1024, hop) / 32.0) @ mel_bank(sr, 1024, 80, 30, 11000))
    ref = maximum_filter1d(m, 3, axis=1)
    lag = 3
    d = np.maximum(0, m[lag:] - ref[:-lag]).mean(1)
    return np.concatenate([np.zeros(lag), d]).astype(np.float32), sr / hop


EARLY = 0.005  # the flux peaks when the attack enters the window, this much before the sound (measured)


def onsets(curve: np.ndarray, fps: float) -> list[tuple[float, float]]:
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    if curve.max() <= 1e-6:
        return []
    c = curve / (np.percentile(curve, 99.5) + 1e-9)
    mean = uniform_filter1d(c, int(fps * 0.2) | 1)
    top = maximum_filter1d(c, int(fps * 0.06) | 1)
    out: list[tuple[float, float]] = []
    for i in np.flatnonzero((c == top) & (c > mean + 0.07) & (c > 0.08)):
        t = _parabola(c, int(i)) / fps + EARLY
        if out and t - out[-1][0] < 0.04:
            continue
        out.append((t, float(min(1.0, c[i]))))
    return out


def grid(beat: np.ndarray, down: np.ndarray, curve: np.ndarray, cfps: float, total: float) -> dict[str, Any]:
    """Beats and downbeats in seconds from the network's activations."""
    raw = _peaks(beat, 0.0)
    if len(raw) < 4:
        return {"beats": [], "down": [], "bpm": 0.0}
    t = np.array([_parabola(beat, int(i)) / FPS for i in raw])
    live = np.flatnonzero(curve > 0.03 * (np.percentile(curve, 99) + 1e-9)) / cfps  # the network counts on into silence
    t = t[(t > live[0] - 0.1) & (t < live[-1] + 0.1)] if len(live) else t
    if len(t) < 4:
        return {"beats": [], "down": [], "bpm": 0.0}
    keep = np.concatenate([[True], np.diff(t) > 0.12])
    t = t[keep]
    ibi = np.diff(t)
    med = float(np.median(ibi))
    regular = ibi[(ibi > med * 0.8) & (ibi < med * 1.25)]
    # fill beats the network skipped, never more than a bar
    full = [t[0]]
    for a, b in itertools.pairwise(t):
        k = round((b - a) / med)
        if 2 <= k <= 4 and abs((b - a) / k - med) < 0.12 * med:
            full += [a + (b - a) * q / k for q in range(1, k)]
        full.append(b)
    t = np.array(full)
    # 20 ms frames are coarse: pull each beat to the attack beside it
    snapped, weight = t.copy(), np.full(len(t), 0.05)
    top = np.percentile(curve, 99) + 1e-9
    for n, v in enumerate(t):
        a, b = int((v - 0.045) * cfps), int((v + 0.045) * cfps) + 1
        if a < 1 or b >= len(curve):
            continue
        i = a + int(np.argmax(curve[a:b]))
        if curve[i] > 0.15 * top:
            snapped[n], weight[n] = _parabola(curve, i) / cfps + EARLY, float(min(1, curve[i] / top))
    # then smooth over the neighbours when the tempo is steady, which removes the jitter of single attacks
    steady = float(np.std(regular) / med) if len(regular) > 3 else 1.0
    if steady < 0.04 and len(t) >= 8:
        out = snapped.copy()
        for n in range(len(t)):
            i0, i1 = max(0, n - 8), min(len(t), n + 9)
            k = np.arange(i0, i1)
            seg, w = snapped[i0:i1], weight[i0:i1]
            if abs(np.diff(seg) - med).max() > 0.2 * med:
                continue
            c = np.polyfit(k, seg, 1, w=w)
            r = np.abs(seg - np.polyval(c, k))
            good = r < max(0.012, 2 * float(np.median(r)))
            if good.sum() >= 5:
                c = np.polyfit(k[good], seg[good], 1, w=w[good])
                if np.sqrt(np.mean((seg[good] - np.polyval(c, k[good])) ** 2)) < 0.012:
                    out[n] = np.polyval(c, n)
        t = out
    else:
        t = snapped
    t = np.clip(t, 0, total)
    d = np.array([_parabola(down, int(i)) / FPS for i in _peaks(down, 0.0)])
    di = sorted({int(np.argmin(np.abs(t - v))) for v in d if np.min(np.abs(t - v)) < 0.12})
    meter = 4
    if len(di) > 2:
        gaps = np.diff(di)
        vals, cnt = np.unique(gaps[(gaps >= 2) & (gaps <= 12)], return_counts=True)
        if len(vals):
            meter = int(vals[np.argmax(cnt)])
    # bar number inside gaps the network left open
    filled: list[int] = []
    for a, b in itertools.pairwise(di):
        filled.append(a)
        k = b - a
        if k > meter and k % meter == 0:
            filled += list(range(a + meter, b, meter))
    if di:
        filled += list(range(di[-1], len(t), meter))
        filled += list(range(di[0] - meter, -1, -meter))
    bpm = 60 / float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    if steady < 0.04 and len(t) >= 8:
        bpm = 60 / float(np.polyfit(np.arange(len(t)), t, 1)[0]) if np.abs(np.diff(t) - med).max() < 0.2 * med else 60 / float(np.mean(np.diff(t)[np.abs(np.diff(t) - med) < 0.2 * med]))
    return {"beats": t, "down": sorted(set(filled)), "bpm": bpm, "meter": meter, "steady": steady}


# ---- key and structure

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def chroma(x: np.ndarray, hop: int = 4410) -> np.ndarray:
    """Pitch-class energy, five frames a second, tuned to the recording."""
    n_fft = 8192
    s = spectrum(x, n_fft, hop)
    f = np.fft.rfftfreq(n_fft, 1 / SR22)
    band = np.flatnonzero((f > 65) & (f < 2100))
    p = 69 + 12 * np.log2(f[band] / 440)
    mag = s[:, band]
    # only spectral peaks: noise and drums have no pitch
    left, right = s[:, band - 1], s[:, band + 1]
    pk = np.where((mag > left) & (mag > right), np.sqrt(mag), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 0.5 * (left - right) / (left - 2 * mag + right)
    fine = 69 + 12 * np.log2((f[band] + np.clip(np.nan_to_num(dev), -0.5, 0.5) * (f[1] - f[0])) / 440)
    phase = np.angle((pk * np.exp(2j * np.pi * fine)).sum()) / (2 * np.pi) if pk.sum() else 0.0
    pc = np.mod(np.round(fine - phase).astype(int), 12)
    out = np.zeros((len(s), 12), np.float32)
    weight = pk * np.exp(-0.5 * ((p - 60) / 14) ** 2)
    for c in range(12):
        out[:, c] = np.where(pc == c, weight, 0).sum(1)
    return out


def key_of(ch: np.ndarray) -> dict[str, Any]:
    v = (ch / (ch.sum(1, keepdims=True) + 1e-6)).mean(0)
    if v.max() <= 0 or float(v.std() / (v.mean() + 1e-9)) < 0.05:
        return {"key": None, "conf": 0.0}
    r = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for k in range(12):
            r.append((float(np.corrcoef(np.roll(prof, k), v)[0, 1]), f"{NOTES[k]} {mode}"))
    r.sort(reverse=True)
    return {"key": r[0][1], "conf": round(float(np.clip((r[0][0] - r[1][0]) * 5 + max(0.0, r[0][0] - 0.5), 0, 1)), 2), "or": r[1][1]}


def sections(x: np.ndarray, ch: np.ndarray, bars: np.ndarray, total: float) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """Parts of the piece (same letter = similar sound) and a loudness curve, two points a second."""
    from scipy.ndimage import gaussian_filter1d

    hop = SR22 // 2
    n = max(1, len(x) // hop)
    pw = np.array([float((x[i * hop : (i + 1) * hop] ** 2).mean()) for i in range(n)])
    db = 10 * np.log10(pw + 1e-9)
    ref = np.percentile(db, 97)
    energy = np.clip((db - ref + 30) / 30, 0, 1)
    curve = [[round((i + 0.5) / 2, 2), round(float(e), 3)] for i, e in enumerate(gaussian_filter1d(energy, 1.0))]
    if total < 16 or n < 24:
        return [{"t0": 0.0, "t1": round(total, 3), "label": "A", "energy": round(float(energy.mean()), 2)}], curve
    # arrangement = how much sound there is in each of 14 bands; averaging power over seconds hides single notes and hits
    power = np.concatenate([[np.zeros(14)], np.cumsum(spectrum(x, 2048, SR22 // 10) ** 2 @ mel_bank(SR22, 2048, 14, 30, 11000), 0)])
    notes = np.concatenate([[np.zeros(12)], np.cumsum(ch, 0)])
    floor = float(np.percentile(np.diff(power, axis=0).mean(1), 95)) * 1e-5 + 1e-12

    def look(a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        i, j = int(np.clip(a * 10, 0, len(power) - 2)), int(np.clip(b * 10, 1, len(power) - 1))
        k, m = int(np.clip(a * 5, 0, len(notes) - 2)), int(np.clip(b * 5, 1, len(notes) - 1))
        c = notes[max(m, k + 1)] - notes[k]
        return 10 * np.log10((power[max(j, i + 1)] - power[i]) / max(1, j - i) + floor), c / (c.sum() + 1e-6)

    def differ(p: tuple[np.ndarray, np.ndarray], q: tuple[np.ndarray, np.ndarray], harmony: float = 5.0) -> float:
        return float(np.sqrt((np.clip(p[0] - q[0], -20, 20) ** 2).mean()) + harmony * np.abs(p[1] - q[1]).sum() / 2)

    spots = bars[(bars > 3) & (bars < total - 3)] if len(bars) > 7 else np.arange(3, total - 3, 0.5)
    bar = float(np.median(np.diff(bars))) if len(bars) > 7 else 2.0
    reach = float(np.clip(np.ceil(4 / bar) * bar, 3, 8))  # whole bars, so the same chords and hits are on both sides
    # wide windows say that something changed, the bars right at the line say where
    nov = np.array([0.5 * differ(look(max(0, t - reach), t - 0.05), look(t + 0.05, t + reach)) + 0.5 * differ(look(max(0, t - bar), t - 0.05), look(t + 0.05, t + bar), 0) for t in spots])
    cuts = [0.0]
    if len(nov) > 2:
        line = max(3.0, float(nov.mean() + 0.8 * nov.std()))
        for i in sorted(np.flatnonzero(nov > line), key=lambda i: -nov[i]):
            t = float(spots[i])
            if all(abs(t - c) >= 6 for c in cuts[1:]) and t >= 4 and total - t >= 4:
                cuts.append(t)
    cuts = [*sorted(cuts), total]
    part = [look(a, b) for a, b in itertools.pairwise(cuts)]
    names: list[int] = []
    for i, q in enumerate(part):
        near = [(differ(q, part[j]), names[j]) for j in range(i)]
        best = min(near) if near else (9e9, 0)
        names.append(best[1] if best[0] < 3.5 else max(names, default=-1) + 1)
    out: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(itertools.pairwise(cuts)):
        e = float(energy[int(a * 2) : max(int(a * 2) + 1, int(b * 2))].mean())
        s: dict[str, Any] = {"t0": round(a, 3), "t1": round(b, 3), "label": chr(65 + names[i] % 26), "energy": round(e, 2)}
        if out and e - out[-1]["energy"] > 0.12:
            s["note"] = "energy jumps up here"
        elif out and out[-1]["energy"] - e > 0.12:
            s["note"] = "breakdown"
        out.append(s)
    return out, curve
