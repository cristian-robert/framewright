"""Who is talking, and a camera path that keeps the subject inside a new frame shape."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.model import Asset


def voice(asset: Asset, step: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Speech-band level in dB every ``step`` seconds, and whether someone is speaking then."""
    from scipy.signal import butter, sosfilt

    from ..audio.source import SR, as_float, load

    x = load(asset)
    hop = int(SR * step)
    if len(x) < hop * 10:
        return np.zeros(0), np.zeros(0, bool)
    sos = butter(2, [250, 3400], "bandpass", fs=SR, output="sos")
    out = []
    for i in range(0, len(x), SR * 300):
        y = sosfilt(sos, as_float(x[i : i + SR * 300]).mean(1))
        n = len(y) // hop
        out.append(10 * np.log10((y[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10))
    lv = np.concatenate(out)
    lo, hi = np.percentile(lv, 10), np.percentile(lv, 95)
    on = lv > max(lo + 0.45 * (hi - lo), hi - 24, -62)
    # bridge the short gaps between words
    k = np.convolve(on, np.ones(round(0.3 / step)), "same") > 0.25 * round(0.3 / step)
    return lv, k


@dataclass
class Line:
    """A stretch of speech by one voice."""

    t0: float
    t1: float
    voice: str | None = None
    p: dict[str, float] = field(default_factory=dict)  # what the mouths alone say; "" = nobody on screen
    q: dict[str, float] = field(default_factory=dict)  # together with what is known about the voice
    turned: float = 0.0  # share of the time that the best face is in profile

    @property
    def dur(self) -> float:
        return self.t1 - self.t0


STILL = 0.095  # mouth motion between that of a resting and of a talking face
OFF = 0.5  # weight of "nobody in the picture is talking" against a face at that level
GUESS = 0.8  # without words there is no proof that the sound is speech at all
DOUBT = 1.5  # lines' worth of doubt before a voice is tied to a face


def spoken(words: list[dict[str, Any]], cuts: list[float]) -> list[Line]:
    """Transcript words as lines: a line ends at a sentence, a pause, a change of voice or a cut."""
    out: list[Line] = []
    end = True
    for w in words:
        a, b, v = float(w["t0"]), float(w["t1"]), w.get("speaker")
        last = out[-1] if out else None
        if last is None or end or v != last.voice or a - last.t1 > 0.45 or b - last.t0 > 6 or any(last.t0 < c <= a + 0.02 for c in cuts):
            out.append(Line(a, b, v))
        else:
            last.t1 = max(last.t1, b)
        end = w["text"].rstrip("\"')").endswith((".", "?", "!"))
    whole: list[Line] = []
    for q in out:  # a cut in the middle of a word or line
        a = q.t0
        for c in [c for c in cuts if q.t0 + 0.1 < c < q.t1 - 0.1]:
            whole.append(Line(a, c, q.voice))
            a = c
        whole.append(Line(a, q.t1, q.voice))
    return whole


def voiced(asset: Asset, times: np.ndarray, cuts: list[float]) -> list[Line]:
    """Stretches of up to a second in which the sound is speech, when there is no transcript."""
    _, on = voice(asset)
    if not len(on):
        on = np.ones(int(asset.duration / 0.02) + 1, bool)
    out: list[Line] = []
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        edges = [i * 0.02, *[c for c in cuts if i * 0.02 < c < j * 0.02], j * 0.02]
        for a, b in zip(edges, edges[1:]):
            n = max(1, round((b - a) / 0.9))
            out += [Line(a + (b - a) * k / n, a + (b - a) * (k + 1) / n) for k in range(n) if b - a > 0.15]
        i = j
    return [q for q in out if len(times) and q.t0 < times[-1] + 0.2]


def mouths(side: dict[str, Any], line: Line) -> None:
    """Which visible mouth moves like a talking one during a line."""
    times = np.array(side["times"])
    want = max(1, int(((times >= line.t0 - 0.05) & (times <= line.t1 + 0.05)).sum()))
    sure = 3.0 * min(1.0, line.dur / 1.6) ** 0.7  # a short line proves less
    raw = {"": OFF}
    turned = {}
    for f in side["faces"]:
        s = [q for q in f["samples"] if line.t0 - 0.05 <= q["t"] <= line.t1 + 0.05]
        if len(s) < max(1, 0.4 * want):
            continue
        lips = [q["lips_move"] for q in s if q.get("lips_move") is not None]
        outline = float(np.mean([q["talk"] for q in s])) + 0.02
        pixels = float(np.mean(lips)) + 0.03 if lips else outline
        # both signs have to agree: pixels alone also change when something passes in front of the mouth
        m = 2 * outline * pixels / (outline + pixels)
        raw[f["id"]] = float((m / STILL) ** sure)
        turned[f["id"]] = float(np.mean([abs(q["yaw"]) > 0.85 for q in s]))
    total = sum(raw.values())
    line.p = {k: v / total for k, v in raw.items()}
    best = max(turned, key=lambda k: line.p[k], default="")
    line.turned = turned.get(best, 0.0)


def speakers(side: dict[str, Any], asset: Asset, transcript: dict[str, Any] | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Who speaks when: [{start, end, face, confidence, voice}] and how each voice was matched to a face.

    Every line is judged by the mouths on screen during that line. The voice labels of the transcript help through all the
    other lines of the same voice, so they decide where mouths cannot be read, and a wrong label is outvoted where they can.
    """
    if not side["faces"]:
        return [], {}
    cuts = [float(c) for c in side.get("cuts") or []]
    words = (transcript or {}).get("words") or []
    lines = spoken(words, cuts) if words else voiced(asset, np.array(side["times"]), cuts)
    for q in lines:
        mouths(side, q)
    ids = [f["id"] for f in side["faces"]]
    names = sorted({q.voice for q in lines if q.voice})

    def tally(v: str, skip: Line | None = None) -> tuple[dict[str, float], float]:
        """Lines' worth of evidence that a voice belongs to each face; long lines count more, but no line counts for much."""
        got = dict.fromkeys(ids, 0.0)
        n = 0.0
        for q in lines:
            if q.voice == v and q is not skip and len(q.p) > 1:
                w = min(2.0, q.dur) ** 0.5
                n += w * (1 - q.p[""])
                for k, x in q.p.items():
                    if k:
                        got[k] += w * x
        return got, n

    if names:
        for q in lines:
            if not q.voice or len(q.p) < 2:
                q.q = q.p
                continue
            got, _ = tally(q.voice, q)
            away = sum(x for k, x in got.items() if k not in q.p)  # the voice's own face is not in the picture
            out = {k: x * (DOUBT + (got[k] if k else away)) for k, x in q.p.items()}
            total = sum(out.values())
            q.q = {k: x / total for k, x in out.items()}
    elif words:
        for q in lines:
            q.q = q.p
    else:
        follow_on(lines, cuts)

    res: list[dict[str, Any]] = []
    for q in lines:
        k = max(q.q, key=lambda x: q.q[x])
        c = q.q[k] if words else GUESS * (q.q[k] + q.p[k]) / 2
        c = min(0.95, c) * (1 - 0.15 * q.turned if k else 1.0)
        last = res[-1] if res else None
        if last and last["face"] == (k or None) and last.get("voice") == q.voice and q.t0 - last["end"] < 0.7 and not any(last["start"] < x <= q.t0 + 0.02 for x in cuts):
            last["_c"].append((q.dur, c))
            last["end"] = q.t1
        else:
            res.append({"start": q.t0, "end": q.t1, "face": k or None, "voice": q.voice, "_c": [(q.dur, c)]})
    for r in res:
        cs = np.array(r.pop("_c"))
        r["confidence"] = round(float((cs[:, 0] * cs[:, 1]).sum() / max(1e-6, cs[:, 0].sum())), 2)
        r["start"], r["end"] = round(r["start"], 3), round(min(r["end"], asset.duration), 3)
        if r["voice"] is None:
            del r["voice"]
    voices = match_voices({v: tally(v) for v in names})
    return res, voices


def match_voices(told: dict[str, tuple[dict[str, float], float]]) -> dict[str, Any]:
    """The face of each voice, surest first. When two voices point at one face, the less sure one takes its next best, if that is nearly as good."""
    share = {v: {k: x / (n + DOUBT * 0.5) for k, x in got.items()} for v, (got, n) in told.items() if n > 0}
    out: dict[str, Any] = {}
    for v in sorted(share, key=lambda v: -max(share[v].values())):
        taken = {q["face"] for q in out.values()}
        order = sorted(share[v], key=lambda k: -share[v][k])
        k = order[0]
        if k in taken and len(order) > 1 and share[v][order[1]] > 0.6 * share[v][k]:
            k = order[1]
        if share[v][k] > 0.25:
            out[v] = {"face": k, "match": round(share[v][k], 2)}
    return dict(sorted(out.items()))


def follow_on(lines: list[Line], cuts: list[float]) -> None:
    """Without a transcript: the same person often goes on talking, so neighbouring stretches support each other a little."""
    if not lines:
        return
    keys = sorted({k for q in lines for k in q.p})
    e = np.array([[q.p.get(k, 0.0) for k in keys] for q in lines])
    here = e > 0

    def change(i: int) -> float:
        a, b = lines[i], lines[i + 1]
        return 0.9 if any(a.t0 < c <= b.t0 + 0.02 for c in cuts) else min(0.9, 0.4 + 0.6 * max(0.0, b.t0 - a.t1))

    def step(v: np.ndarray, c: float, seen: np.ndarray) -> np.ndarray:
        return v * seen * (1 - c) + v.sum() * c * seen / seen.sum()  # a new speaker is one of those in view, or nobody

    fwd, bwd = e.copy(), here.astype(float)
    for i in range(1, len(lines)):
        x = step(fwd[i - 1], change(i - 1), here[i]) * e[i]
        fwd[i] = x / x.sum()
    for i in range(len(lines) - 2, -1, -1):
        x = step(bwd[i + 1] * e[i + 1], change(i), here[i])
        bwd[i] = x / x.sum()
    post = fwd * bwd
    post /= post.sum(1, keepdims=True)
    for q, row in zip(lines, post):
        q.q = {k: float(x) for k, x in zip(keys, row) if k in q.p}


# --------------------------------------------------------------------------- camera path


def _ease(u: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))  # in_out_sine, which the reframe op puts between keys


def plan(t: np.ndarray, x: np.ndarray, w: np.ndarray, tol: float, vmax: float, calm: float) -> list[tuple[float, float]]:
    """Few keys (time, position) whose eased moves keep |camera - x| within ``tol``, resting whenever that is possible."""
    lo, hi = float(np.quantile(x, 0.02)), float(np.quantile(x, 0.98))
    if hi - lo <= 2 * tol or len(t) < 4:
        # the middle of the range the subject uses
        return [(float(t[0]), (lo + hi) / 2 if hi - lo <= 2 * tol else float(np.average(x, weights=w)))]
    length = float(t[-1] - t[0])
    step = max(0.3, length / 160)
    nodes = np.arange(0, length + step * 0.5, step) + t[0]
    nodes[-1] = t[-1]
    m = len(nodes)
    k = int(np.clip(round((hi - lo) / (tol * 0.5)), 8, 28)) + 1
    vals = np.linspace(lo, hi, k)
    best = np.full((m, k), np.inf)
    frm = np.zeros((m, k, 2), int)
    best[0] = 0.0
    dv = np.abs(vals[None] - vals[:, None])  # a -> b
    reach = max(2, round(12 / step))
    dt = float(np.median(np.diff(t)))
    for j in range(1, m):
        for i in range(max(0, j - reach), j):
            span = nodes[j] - nodes[i]
            s = (t >= nodes[i] - 1e-9) & (t < nodes[j] - 1e-9 if j < m - 1 else t <= nodes[j])
            e = _ease((t[s] - nodes[i]) / span)
            cam = vals[:, None, None] * (1 - e) + vals[None, :, None] * e
            over = np.maximum(0, np.abs(cam - x[s]) - tol) / tol
            c = (np.minimum(over, 4) ** 2 * w[s]).sum(-1) * dt * 6
            fast = dv * np.pi / 2 / span
            c = c + np.where(dv > 0, 0.55 * calm + dv / tol * 0.12 * calm + np.maximum(0, fast / vmax - 1) ** 2 * 6 + np.maximum(0, 0.7 - span) * 4, 0.12 * calm)
            tot = best[i][:, None] + c
            a = tot.argmin(0)
            v = tot[a, np.arange(k)]
            up = v < best[j]
            best[j][up] = v[up]
            frm[j][up] = np.stack([np.full(k, i), a], 1)[up]
    b = int(best[-1].argmin())
    j = m - 1
    keys = [(float(nodes[j]), float(vals[b]))]
    while j > 0:
        i, a = frm[j, b]
        keys.append((float(nodes[i]), float(vals[a])))
        j, b = int(i), int(a)
    keys.reverse()
    # drop keys inside a rest
    out = [q for n, q in enumerate(keys) if n in (0, len(keys) - 1) or not (keys[n - 1][1] == q[1] == keys[n + 1][1])]
    if len(out) > 1 and out[-1][1] == out[-2][1]:
        out.pop()
    return out


def camera(t: np.ndarray, keys: list[list[Any]]) -> np.ndarray:
    """Position at times ``t`` for keys [time, x, y, zoom, 'cut'?] as the editor plays them."""
    kt = np.array([q[0] for q in keys])
    v = np.array([q[1:4] for q in keys], float)
    i = np.clip(np.searchsorted(kt, t + 1e-6, side="right") - 1, 0, len(keys) - 1)
    n = np.minimum(i + 1, len(keys) - 1)
    u = np.where(kt[n] > kt[i], (t - kt[i]) / np.maximum(kt[n] - kt[i], 1e-9), 0)
    e = _ease(u)
    hold = np.array([len(q) > 4 and q[4] == "cut" for q in keys])
    e = np.where(hold[i], 0, e)
    return v[i] + (v[n] - v[i]) * e[:, None]
