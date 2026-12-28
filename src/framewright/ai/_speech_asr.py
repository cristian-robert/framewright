"""Speech recognition: voice activity, chunking at pauses, two engines, word edges snapped to the sound."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ..audio.source import SR, as_float, load
from ..core.errors import UserError
from ..core.model import Asset
from . import _speech_models as models

SR16 = 16000
HOP = 0.005  # seconds per level frame
Words = list[dict[str, Any]]
Spans = list[tuple[float, float]]

# languages parakeet-tdt-0.6b-v3 was trained on
# the turbo model is as good as the large one here; elsewhere large is clearly better (Romanian: 8.5 % word errors against 10.7 %)
TURBO = {"en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ja", "zh", "ko"}
PARAKEET = {"bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv", "uk"}


def mono16(asset: Asset, stream: int = 0) -> np.ndarray:
    """The file's sound as 16 kHz mono."""
    from scipy.signal import firwin, resample_poly

    x = load(asset, stream)
    if len(x) == 0:
        raise UserError(f"{asset.name} has no audio")
    probe = as_float(x[:: max(1, len(x) // 400_000)])
    side = np.abs(probe).mean(0)
    # a silent or phase-inverted channel would halve or cancel the voice
    one = int(np.argmax(side)) if side.min() < 0.05 * side.max() or np.abs(probe.mean(1)).mean() < 0.3 * side.max() else None
    taps = firwin(97, 7600, fs=SR)
    block, pad = SR * 60, 480
    out = []
    for i in range(0, len(x), block):
        a, b = max(0, i - pad), min(len(x), i + block + pad)
        s = as_float(x[a:b])
        m = s[:, one] if one is not None else s.mean(1)
        y = resample_poly(m, 1, 3, window=taps)
        out.append(y[(i - a) // 3 : (i - a) // 3 + math.ceil((min(len(x), i + block) - i) / 3)].astype(np.float32))
    return np.concatenate(out)


def levels(x: np.ndarray, sr: int = SR16) -> np.ndarray:
    """Level in dBFS every 5 ms (15 ms window)."""
    h = int(sr * HOP)
    n = len(x) // h
    if n == 0:
        return np.full(1, -100.0, np.float32)
    p = np.concatenate([(x[i * h : min(n, i + 60000) * h].reshape(-1, h).astype(np.float64) ** 2).mean(1) for i in range(0, n, 60000)])
    q = np.pad(p, 1, mode="edge")
    return (10 * np.log10((q[:-2] + q[1:-1] + q[2:]) / 3 + 1e-10)).astype(np.float32)


def quiet_line(lv: np.ndarray) -> np.ndarray:
    """Per-frame level under which the sound counts as a gap between words; follows the room and the speaker."""
    step = int(1 / HOP)
    k = max(1, math.ceil(len(lv) / step))
    lo, hi = np.empty(k), np.empty(k)
    for i in range(k):
        w = lv[max(0, (i - 6) * step) : (i + 7) * step]
        lo[i], hi[i] = np.percentile(w, 8), np.percentile(w, 92)
    thr = np.clip(lo + 0.3 * (hi - lo), np.maximum(hi - 34, -72), np.maximum(hi - 10, -70))
    return np.interp(np.arange(len(lv)), np.arange(k) * step + step / 2, thr)


# ---- voice activity


def speech_spans(x: np.ndarray, threshold: float = 0.35, min_silence: float = 0.25, min_speech: float = 0.08, progress: Callable[[float], None] | None = None) -> Spans:
    so = models.need("sherpa_onnx", "sherpa-onnx")
    path = models.folder("silero-vad") / "silero_vad.onnx"
    cfg = so.VadModelConfig(silero_vad=so.SileroVadModelConfig(str(path), threshold, min_silence, min_speech, 512, 3600.0), sample_rate=SR16)
    vad = so.VoiceActivityDetector(cfg, 3700)
    out: Spans = []

    def drain() -> None:
        while not vad.empty():
            s = vad.front
            out.append((s.start / SR16, (s.start + len(s.samples)) / SR16))
            vad.pop()

    # one window at a time: a larger block makes the detector lose where speech began
    for i in range(0, len(x), 512):
        vad.accept_waveform(x[i : i + 512])
        if i % (512 * 1000) == 0:
            drain()
            if progress:
                progress(i / len(x))
    vad.flush()
    drain()
    return out


def merge(spans: Spans, gap: float) -> Spans:
    out: Spans = []
    for a, b in spans:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def chunks(spans: Spans, lv: np.ndarray, total: float, longest: float, bridge: float = 1.5, pad: float = 0.25) -> Spans:
    """Pieces for the recognizer: whole phrases, never cut inside a word when a pause exists."""
    pieces: Spans = []
    for a, b in spans:
        while b - a > longest - 2 * pad:
            # no pause for a long time: cut at the quietest point of the last third
            i, j = int((a + longest * 0.6) / HOP), int((a + longest - 2 * pad) / HOP)
            soft = np.convolve(lv[i:j], np.ones(9) / 9, "same")
            c = (i + int(np.argmin(soft))) * HOP
            pieces.append((a, c))
            a = c
        pieces.append((a, b))
    out: Spans = []
    for a, b in pieces:
        if out and a - out[-1][1] <= bridge and b - out[-1][0] <= longest - 2 * pad:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    padded: Spans = []
    for i, (a, b) in enumerate(out):
        lo = out[i - 1][1] if i else 0.0
        hi = out[i + 1][0] if i + 1 < len(out) else total
        padded.append((max(a - pad, (a + lo) / 2 if i else 0.0, 0.0), min(b + pad, (b + hi) / 2 if i + 1 < len(out) else total, total)))
    return padded


# ---- engines


def _parakeet() -> Any:
    def make() -> Any:
        models.need("parakeet_mlx", "parakeet-mlx")
        import mlx.core as mx
        from parakeet_mlx import from_pretrained

        m = from_pretrained(str(models.folder("parakeet-v3")), dtype=mx.bfloat16)
        mx.eval(m.parameters())  # jobs run on other threads, and MLX cannot finish another thread's lazy work
        return m

    return models.warm("parakeet-v3", make)


def parakeet_words(x: np.ndarray, vocabulary: list[str]) -> Words:
    import mlx.core as mx

    m = _parakeet()
    from parakeet_mlx import Beam, DecodingConfig
    from parakeet_mlx.audio import get_logmel

    cfg = DecodingConfig()
    if vocabulary:
        from parakeet_mlx.boost import lift
        from parakeet_mlx.boost import words as boost_words

        cfg = DecodingConfig(decoding=Beam(beam_size=4, booster=lift(boost_words({w: 4.0 for w in vocabulary}), m.vocabulary)))
    mel = get_logmel(mx.array(x), m.preprocessor_config).astype(mx.bfloat16)
    res = m.generate(mel, decoding_config=cfg)[0]
    out: Words = []
    for t in res.tokens:
        if t.text.startswith((" ", "▁")) or not out:
            if t.text.strip(" ▁"):
                out.append({"t0": t.start, "t1": t.end, "text": t.text.strip(" ▁"), "conf": [t.confidence]})
            elif not out or out[-1]["text"]:
                out.append({"t0": t.start, "t1": t.end, "text": "", "conf": [t.confidence]})
        else:
            w = out[-1]
            w["text"] += t.text
            if re.search(r"\w", t.text):
                w["t1"] = t.end
                w["conf"].append(t.confidence)
    for w in out:
        w["conf"] = float(np.exp(np.mean(np.log(np.array(w["conf"]) + 1e-6))))
    return [w for w in out if w["text"].strip()]


def _whisper(name: str) -> str:
    """Loads through mlx-whisper's own one-model holder; returns the key it uses."""
    models.need("mlx_whisper", "mlx-whisper")
    path = str(models.folder(name))

    def make() -> Any:
        import mlx.core as mx

        _holder().model = None
        return _holder().get_model(path, mx.float16)

    m = models.warm(name, make)
    _holder().model, _holder().model_path = m, path
    return path


def _holder() -> Any:
    import importlib

    return importlib.import_module("mlx_whisper.transcribe").ModelHolder


def detect_language(x: np.ndarray, pieces: Spans, name: str) -> tuple[str, float]:
    import mlx.core as mx

    _whisper(name)
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim

    m = _holder().model
    total: dict[str, float] = {}
    best = sorted(pieces, key=lambda s: s[0] - s[1])[:3]
    for a, b in best:
        mel = log_mel_spectrogram(x[int(a * SR16) : int(b * SR16)], n_mels=m.dims.n_mels, padding=N_SAMPLES)
        _, probs = m.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16))
        for k, v in probs.items():
            total[k] = total.get(k, 0.0) + float(v) / len(best)
    lang = max(total, key=lambda k: total[k])
    return lang, total[lang]


def whisper_words(x: np.ndarray, name: str, lang: str, vocabulary: list[str], prompt: str) -> Words:
    path = _whisper(name)
    import mlx_whisper

    hint = " ".join(s for s in (prompt.strip(), (", ".join(vocabulary) + ".") if vocabulary else "") if s)
    r = mlx_whisper.transcribe(
        x, path_or_hf_repo=path, language=lang, word_timestamps=True, condition_on_previous_text=False, initial_prompt=hint or None,
        hallucination_silence_threshold=2.0, temperature=(0.0, 0.2, 0.4, 0.6),
    )  # fmt: skip
    out: Words = []
    for s in r["segments"]:
        # looping output compresses far better than speech
        if s["compression_ratio"] > 2.8 or (s["no_speech_prob"] > 0.7 and s["avg_logprob"] < -0.7):
            continue
        for w in s.get("words", []):
            t = w["word"]
            if out and t and not t[0].isspace() and out[-1]["seg"] == s["id"] and lang not in ("zh", "ja", "th", "lo", "my", "yue"):
                out[-1]["text"] += t.strip()
                out[-1]["t1"] = w["end"]
            elif t.strip():
                out.append({"t0": float(w["start"]), "t1": float(w["end"]), "text": t.strip(), "conf": float(w["probability"]), "seg": s["id"]})
    for w in out:
        w.pop("seg")
    return out


# ---- cleaning

BOGUS = re.compile(
    r"(thank(s| you)( so much| very much)?( for (watching|listening))?|please subscribe.*|subscribe to .*|(like and )?subscribe|you|bye( bye)?|"
    r"subtitles? (by|made by|provided by).*|transcri(bed|ption) by.*|.*amara\.org.*|sous-?titr.*|untertitel.*|.*zdf.*|"
    r"sottotitoli.*|subt[ií]tulos.*|legendas?.*|merci d'avoir regardé.*|gracias por ver.*|obrigado por assistir.*|grazie per (la visione|aver guardato).*|"
    r"danke fürs zuschauen.*|vielen dank fürs zuschauen.*|(vă )?mulțumi(m|esc|t)( frumos| mult)?( pentru (vizionare|urmărire|că ați urmărit).*)?|.*nu uitați să.*(like|abonați|subscribe).*|"
    r"subtitrarea? .*|titrarea? .*|♪+|\[?music\]?|\[?muzic[aă]\]?|\.+)",
    re.IGNORECASE,
)


def _bare(text: str) -> str:
    return re.sub(r"[^\w\s'.♪\-ăâîșțéíñçüöä]", "", text.lower()).strip(" .-")


def drop_invented(words: Words, spans: Spans) -> Words:
    """Remove text the recognizer made up over silence, noise or music."""
    if not words:
        return words
    near = [(a - 0.3, b + 0.3) for a, b in spans]

    def heard(w: dict[str, Any]) -> float:
        return sum(max(0.0, min(w["t1"], b) - max(w["t0"], a)) for a, b in near) / max(w["t1"] - w["t0"], 1e-3)

    words = [w for w in words if heard(w) > 0.3 or (w["t1"] - w["t0"] < 0.02 and any(a <= w["t0"] <= b for a, b in near))]
    groups: list[Words] = []
    for w in words:
        if groups and w["t0"] - groups[-1][-1]["t1"] < 0.8 and groups[-1][-1]["text"][-1:] not in ".?!…":
            groups[-1].append(w)
        else:
            groups.append([w])
    out: Words = []
    for g in groups:
        text = _bare(" ".join(w["text"] for w in g))
        conf = float(np.mean([w["conf"] for w in g]))
        speech = sum(max(0.0, min(g[-1]["t1"], b) - max(g[0]["t0"], a)) for a, b in spans)
        rate = sum(len(w["text"]) for w in g) / max(speech, 0.05)
        if BOGUS.fullmatch(text) and (conf < 0.6 or speech < 0.25 or rate > 40):
            continue
        lonely = all(b < g[0]["t0"] - 2 or a > g[-1]["t1"] + 2 for a, b in spans if min(b, g[-1]["t1"] + 0.3) <= max(a, g[0]["t0"] - 0.3))
        if len(g) <= 2 and lonely and speech < 0.35 and conf < 0.8:  # a click or a note taken for "oh"
            continue
        if rate > 60 and len(g) > 2:  # far more letters than a mouth can say in that time
            continue
        out += g
    # the same words over and over
    i = 0
    while i < len(out):
        for n in range(1, 7):
            k = 1
            key = [_bare(w["text"]) for w in out[i : i + n]]
            while len(key) == n and [_bare(w["text"]) for w in out[i + k * n : i + (k + 1) * n]] == key:
                k += 1
            if k >= 6:
                del out[i + n : i + k * n]
                break
        i += 1
    return out


# ---- word edges


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(d[::2].tolist(), d[1::2].tolist()))


# start of a word as each engine reports it, minus where it really starts (seconds; measured on synthetic speech with known marks)
PARAKEET_LATE, WHISPER_LATE = 0.02, -0.035


def refine(words: Words, lv: np.ndarray, thr: np.ndarray) -> Words:
    """Move word edges to where the sound actually starts and stops, so a cut between words is clean."""
    if not words:
        return words
    n = len(lv)
    quiet = lv < thr
    F = lambda t: int(np.clip(round(t / HOP), 0, n - 1))
    ws = [dict(w) for w in words]
    mid: list[int] = []
    for w in ws:
        a, b = F(w["t0"]), max(F(w["t1"]), F(w["t0"]) + 4)
        loud = _runs(~quiet[a:b])
        if loud:
            # recognizers stretch a word over the pause beside it: keep the part that is spoken
            parts: list[list[int]] = [list(loud[0])]
            for p, q in loud[1:]:
                if (p - parts[-1][1]) * HOP < 0.2:
                    parts[-1][1] = q
                else:
                    parts.append([p, q])
            p, q = max(parts, key=lambda r: (r[1] - r[0]))
            if len(parts) > 1:
                w["t0"], w["t1"] = (a + p) * HOP, (a + q) * HOP
            e = np.power(10.0, lv[a + p : a + q] / 20)
            mid.append(a + p + round(float((e * np.arange(q - p)).sum() / e.sum())))
        else:
            mid.append((a + b) // 2)
    for i in range(1, len(mid)):
        mid[i] = max(mid[i], mid[i - 1] + 1)
    soft = np.convolve(np.pad(lv, 2, mode="edge"), np.ones(5) / 5, "valid")
    ends, starts = [0.0] * len(ws), [0.0] * len(ws)
    reach = lambda g: min(0.3, 0.04 + 0.3 * (g[1] - g[0]) * HOP) / HOP
    for i in range(-1, len(ws)):
        L = mid[i] if i >= 0 else max(0, mid[0] - int(1.5 / HOP))
        R = mid[i + 1] if i + 1 < len(ws) else min(n, mid[-1] + int(1.5 / HOP))
        pe = F(ws[i]["t1"]) if i >= 0 else L
        ps = F(ws[i + 1]["t0"]) if i + 1 < len(ws) else R
        gaps = [(L + a, L + b) for a, b in _runs(quiet[L:R]) if (b - a) * HOP >= 0.025]
        # a short dip far from the expected edge is the closure of a p, t or k inside a word
        cost = lambda x, want, g: abs(x - want) * HOP + max(0.0, 0.12 - (g[1] - g[0]) * HOP)
        if ps - pe > 0.4 / HOP:
            # a real pause: each side finds its own edge and nothing in between matters
            left = [g for g in gaps if abs(g[0] - pe) <= reach(g)]
            right = [g for g in gaps if abs(g[1] - ps) <= reach(g)]
            if i >= 0:
                g0 = min(left, key=lambda g: cost(g[0], pe, g)) if left else (pe, pe)
                ends[i] = (g0[0] + min(6, (g0[1] - g0[0]) // 3)) * HOP
            if i + 1 < len(ws):
                g1 = min(right, key=lambda g: cost(g[1], ps, g)) if right else (ps, ps)
                starts[i + 1] = (g1[1] - min(4, (g1[1] - g1[0]) // 3)) * HOP
            continue
        near = [g for g in gaps if g[0] <= max(pe, ps) + reach(g) and g[1] >= min(pe, ps) - reach(g)]
        if near:
            if i < 0:
                g1 = g0 = min(near, key=lambda g: cost(g[1], ps, g))
            elif i + 1 == len(ws):
                g0 = g1 = min(near, key=lambda g: cost(g[0], pe, g))
            else:
                g0 = min(near, key=lambda g: cost(g[0], pe, g) + 0.5 * cost(g[1], ps, g))
                g1 = min([g for g in near if g[0] >= g0[0]], key=lambda g: cost(g[1], ps, g))
            if i >= 0:
                ends[i] = (g0[0] + min(6, (g0[1] - g0[0]) // 3)) * HOP
            if i + 1 < len(ws):
                starts[i + 1] = (g1[1] - min(4, (g1[1] - g1[0]) // 3)) * HOP
        else:
            want = (pe + ps) // 2 if 0 <= i < len(ws) - 1 else (ps if i < 0 else pe)
            lo, hi = max(L, want - int(0.06 / HOP)), min(R, want + int(0.06 / HOP) + 1)
            c = want
            if hi > lo:
                k = np.arange(lo, hi)
                c = int(k[np.argmin(soft[lo:hi] + 120 * np.abs(k - want) * HOP)])
            if i >= 0:
                ends[i] = c * HOP
            if i + 1 < len(ws):
                starts[i + 1] = c * HOP
    # a long word squeezed against a stretched neighbour: share their time by length instead
    for i in range(len(ws) - 1):
        if starts[i + 1] - ends[i] > 0.02:
            continue
        a, c, b = starts[i], ends[i], ends[i + 1]
        p, q = len(ws[i]["text"]) + 1, len(ws[i + 1]["text"]) + 1
        want = a + (b - a) * p / (p + q)
        if min((c - a) / p, (b - c) / q) < 0.022 and max((c - a) / p, (b - c) / q) > 0.07 and b - a > 0.1:
            lo, hi = F(want - 0.06), F(want + 0.06) + 1
            ends[i] = starts[i + 1] = (lo + int(np.argmin(soft[lo:hi]))) * HOP
    _reach(starts, ends, _runs(~quiet), lv, 0.11, 0.6)
    t = 0.0
    for i, w in enumerate(ws):
        w["t0"] = max(t, starts[i])
        w["t1"] = max(w["t0"] + 0.02, ends[i])
        t = w["t1"]
    return ws


def _reach(starts: list[float], ends: list[float], loud: list[tuple[int, int]], lv: np.ndarray, dip: float, most: float) -> None:
    """Words take in the sound right behind them. A p, t or k closes the mouth for up to 0.1 s, and what follows that dip is still the word."""
    k = 0
    for i in range(len(starts)):
        limit = ends[i] + most
        a, b = int(starts[i] / HOP), max(int(starts[i] / HOP) + 1, int(ends[i] / HOP))
        floor = float(lv[a:b].max(initial=-100)) - 22  # a breath or a click is much weaker than the word before it
        after = starts[i + 1] if i + 1 < len(starts) else len(lv) * HOP
        while k and loud[k - 1][1] * HOP > ends[i]:
            k -= 1
        while k < len(loud) and loud[k][1] * HOP <= ends[i] + 1e-6:
            k += 1
        while k < len(loud):
            p, q = loud[k][0] * HOP, loud[k][1] * HOP
            if p - ends[i] > dip or p >= after - 1e-6 or q > limit or lv[loud[k][0] : loud[k][1]].max() < floor:
                break
            if q > after + 1e-6 or (i + 1 < len(starts) and after - q < p - ends[i]):
                if i + 1 < len(starts):
                    starts[i + 1] = max(ends[i], min(after, p))  # nearer to the next word: it begins there
                break
            ends[i] = q
            k += 1


def cover(words: Words, lv: np.ndarray, thr: np.ndarray, t0: float, t1: float) -> Words:
    """In a line whose text is known, every sound between t0 and t1 belongs to a word: nothing may stick out at the ends or between two words."""
    if not words:
        return words
    a, b = max(0, int(t0 / HOP)), min(len(lv), math.ceil(t1 / HOP))
    loud = [(a + p, a + q) for p, q in _runs(lv[a:b] >= thr[a:b]) if q - p >= 2]
    if not loud:
        return words
    ws = [dict(w) for w in words]
    ws[0]["t0"] = min(ws[0]["t0"], loud[0][0] * HOP)
    ws[-1]["t1"] = max(ws[-1]["t1"], loud[-1][1] * HOP)
    for p, q in loud:
        s, e = p * HOP, q * HOP
        i = max((k for k, w in enumerate(ws) if w["t0"] <= s + 1e-6), default=0)
        if i + 1 == len(ws) or e <= ws[i]["t1"]:
            continue
        s = max(s, ws[i]["t1"])
        n = ws[i + 1]
        if s >= n["t0"]:
            continue
        if e >= n["t0"] - 1e-6 and s > ws[i]["t1"] + 0.03:
            n["t0"] = s
        elif e >= n["t0"] - 1e-6:  # one stretch of sound from word to word: meet at its quietest point
            lo, hi = int(s / HOP), max(int(s / HOP) + 1, int(n["t0"] / HOP) + 1)
            c = (lo + int(np.argmin(lv[lo:hi]))) * HOP
            ws[i]["t1"], n["t0"] = max(ws[i]["t1"], c), min(n["t0"], max(ws[i]["t1"], c))
        elif s - ws[i]["t1"] <= n["t0"] - e:
            ws[i]["t1"] = e
        else:
            n["t0"] = s
    for i, w in enumerate(ws):  # the fading end of a word before a pause is still the word
        stop = int(ws[i + 1]["t0"] / HOP) if i + 1 < len(ws) else b
        k = min(math.ceil(w["t1"] / HOP - 1e-6), len(lv))
        while k < stop and lv[k] >= thr[k] - 8:
            k += 1
        w["t1"] = max(w["t1"], k * HOP)
    for w, n in itertools.pairwise(ws):
        w["t1"] = min(w["t1"], max(n["t0"], w["t0"] + 0.02))
    return ws


# ---- vocabulary and segments


def take_names(base: Words, hinted: Words, vocabulary: list[str]) -> Words:
    """Listed names from a pass that was told about them, but only in place of words that sound alike.

    A recognizer that is pushed towards a name also writes it over noise and mumbling, so its text is never used directly:
    it can only respell what the unbiased passes heard at that moment. The confidence of the hinted words is no help: it is
    computed without the hint, so it is near zero for exactly the names that were heard right.
    """
    from ._speech_text import plain, sound, sounds_like

    out = [dict(w) for w in base]
    heard = [plain(w["text"]) for w in hinted]
    for v in vocabulary:
        parts = [plain(q) for q in v.split()]
        n = len(parts)
        for i in range(len(heard) - n + 1):
            if heard[i : i + n] != parts:
                continue
            a, b = hinted[i]["t0"] - 0.15, hinted[i + n - 1]["t1"] + 0.15
            best: tuple[float, int, int] | None = None
            for p in range(len(out)):
                for q in range(p + 1, min(len(out), p + n + 2) + 1):
                    seg = out[p:q]
                    if seg[-1]["t1"] < a or seg[0]["t0"] > b or seg[0]["t0"] < a - 0.4 or seg[-1]["t1"] > b + 0.4:
                        continue
                    r = sounds_like(" ".join(w["text"] for w in seg), v)
                    if best is None or r > best[0]:
                        best = (r, p, q)
            if best is None:
                continue
            r, p, q = best
            sure = float(np.mean([w["conf"] for w in out[p:q]]))
            # short names resemble many words (them, time: Thom) and words both unbiased engines agree on are probably right
            size = len(sound(v))
            if r < (0.8 if size < 5 else (0.72 if size >= 8 else 0.8) if sure > 0.85 else 0.62):
                continue
            out[p:q] = _named(out[p:q], v)
    return out


def _named(seg: Words, name: str) -> Words:
    """The words of ``seg`` respelled as ``name``, keeping time and punctuation."""
    parts = name.split()
    head, tail = re.match(r"[^\w]*", seg[0]["text"]), re.search(r"[^\w]*$", seg[-1]["text"])
    lead, end = head.group() if head else "", tail.group() if tail else ""
    conf = float(np.mean([w["conf"] for w in seg]))
    if len(parts) == len(seg):
        out = [{**w, "text": q} for w, q in zip(seg, parts)]
    else:
        from ._speech_text import spread

        times = spread(name, seg[0]["t0"], seg[-1]["t1"])
        out = [{**seg[0], "t0": t["t0"], "t1": t["t1"], "text": t["text"], "conf": conf} for t in times]
    out[0]["text"] = lead + out[0]["text"]
    out[-1]["text"] += end
    return out


def fix_names(words: Words, vocabulary: list[str]) -> Words:
    """Join and respell words that are a listed name written another way (frame wright -> Framewright)."""
    from difflib import SequenceMatcher

    from ._speech_text import plain

    table = [(v, plain(v).replace(" ", "")) for v in vocabulary if len(plain(v)) >= 4]
    i = 0
    out = list(words)
    while i < len(out):
        best: tuple[float, int, str] | None = None
        for v, key in table:
            for n in range(1, min(len(v.split()) + 2, 5)):
                got = [plain(w["text"]) for w in out[i : i + n]]
                if len(got) < n:
                    break
                r = SequenceMatcher(None, "".join(got), key).ratio()
                # "to Kubernetes" is close to the name only because the name is in it
                if n > 1 and max(SequenceMatcher(None, "".join(q), key).ratio() for q in (got[1:], got[:-1])) >= r:
                    continue
                if r >= (0.82 if len(key) >= 9 else 0.86 if len(key) >= 6 else 0.99) and (best is None or r > best[0]):
                    best = (r, n, v)
        if best:
            _, n, v = best
            seg = out[i : i + n]
            tail = re.search(r"[^\w]*$", seg[-1]["text"])
            head = re.match(r"[^\w]*", seg[0]["text"])
            parts = v.split()
            lead, end = head.group() if head else "", tail.group() if tail else ""
            if len(parts) == n:
                for w, p in zip(seg, parts):
                    w["text"] = p
                seg[0]["text"], seg[-1]["text"] = lead + seg[0]["text"], seg[-1]["text"] + end
                i += n
                continue
            if len(parts) == 1:
                out[i : i + n] = [{**seg[0], "t1": seg[-1]["t1"], "text": lead + v + end}]
        i += 1
    return out


def segments(words: Words, gap: float = 0.7, longest: float = 12.0) -> list[dict[str, Any]]:
    out: list[Words] = []
    for w in words:
        if out:
            c = out[-1]
            done = c[-1]["text"].rstrip("\"'”’)»")[-1:] in ".?!…。？！" and (w["t0"] - c[-1]["t1"] > 0.25 or len(c) >= 3)
            size = w["t1"] - c[0]["t0"]
            soft = size > longest * 0.6 and (c[-1]["text"][-1:] in ",;:" or w["t0"] - c[-1]["t1"] > 0.25)
            if not (done or soft or w["t0"] - c[-1]["t1"] > gap or size > longest or w.get("speaker") != c[-1].get("speaker")):
                c.append(w)
                continue
        out.append([w])
    r = []
    for c in out:
        s = {"t0": c[0]["t0"], "t1": c[-1]["t1"], "text": " ".join(w["text"] for w in c)}
        if c[0].get("speaker"):
            s["speaker"] = c[0]["speaker"]
        r.append(s)
    return r


def pack(words: Words, lang: str, model: str, **extra: Any) -> dict[str, Any]:
    ws = []
    for w in words:
        d: dict[str, Any] = {"t0": round(w["t0"], 3), "t1": round(w["t1"], 3), "text": w["text"], "conf": round(float(w.get("conf", 1.0)), 3)}
        if w.get("speaker"):
            d["speaker"] = w["speaker"]
        ws.append(d)
    segs = segments(ws)
    return {"lang": lang, "model": model, "words": ws, "segments": segs, "text": " ".join(s["text"] for s in segs), **extra}


# ---- two engines, one wording

# Whisper writes clean text unless its prompt shows it hesitations; an editor needs to see them.
SPOKEN = {
    "en": "Um, so, uh, I- I mean, like, you know, the the thing is, er, hmm, it's... it's good.",
    "ro": "Ăăă, deci, ăă, eu- eu voiam să zic, gen, că că... îîî, știi, adică, hmm, da.",
    "es": "Eh, bueno, em, yo- yo quería decir, o sea, que que... este, mmm, ¿sabes?, sí.",
    "fr": "Euh, donc, ben, je- je voulais dire, enfin, que que... heu, tu vois, hum, oui.",
    "de": "Äh, also, ähm, ich- ich wollte sagen, halt, dass dass... hm, weißt du, ja.",
    "it": "Ehm, allora, eh, io- io volevo dire, cioè, che che... mmm, sai, tipo, sì.",
    "pt": "É, então, hum, eu- eu queria dizer, tipo, que que... ahn, sabe, né, sim.",
}


def fuse(base: Words, other: Words, lang: str) -> Words:
    """Whisper's wording with what only the literal engine kept: hesitations, repeated words, missed sentences."""
    from difflib import SequenceMatcher

    from ._speech_text import is_filler, plain

    shift = lambda ws, late: [{**w, "t0": w["t0"] - late, "t1": w["t1"] - late} for w in ws]
    if not other:
        return shift(base, WHISPER_LATE)
    if not base:
        return shift([w for w in other if w["conf"] > 0.5], PARAKEET_LATE)
    a, b = [plain(w["text"]) for w in base], [plain(w["text"]) for w in other]
    out: Words = []

    def told(j0: int, j1: int, free: tuple[float, float]) -> Words:
        """Which words of other[j0:j1] belong in the text although the base has none there."""
        keep = []
        for j in range(j0, j1):
            again = any(b[j : j + n] == b[j + n : j + 2 * n] or b[j - n : j] == b[j : j + n] or any(b[k : k + n] == b[k + n : k + 2 * n] for k in range(max(0, j - n + 1), j + 1)) for n in (1, 2, 3) if b[j] and j >= 0)
            stub = j + 1 < len(b) and 0 < len(b[j]) <= 2 and b[j + 1].startswith(b[j]) and b[j] != b[j + 1]
            # a repeat the engine itself does not believe in is a decoding loop, not a stutter
            if (is_filler(other[j]["text"], lang) and other[j]["conf"] > 0.3) or (again and other[j]["conf"] > 0.5):
                keep.append(other[j])
            elif stub and other[j]["conf"] > 0.5 and b[j] not in ("a", "i", "o", "e", "y"):
                keep.append({**other[j], "text": other[j]["text"].rstrip(".,-") + "-"})
        missed = j1 - j0 >= 3 and free[1] - free[0] > 0.7 * (other[j1 - 1]["t1"] - other[j0]["t0"])
        if missed and len(keep) < j1 - j0 and float(np.mean([w["conf"] for w in other[j0:j1]])) > 0.75:
            return other[j0:j1]
        return keep

    for op, i0, i1, j0, j1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for w, k in zip(base[i0:i1], other[j0:j1]):
                # two independent clocks are better than one, unless one of them is lost
                t0, t1 = w["t0"] - WHISPER_LATE, w["t1"] - WHISPER_LATE
                k0, k1 = k["t0"] - PARAKEET_LATE, k["t1"] - PARAKEET_LATE
                far = abs(t0 - k0) > 0.35
                out.append({**w, "t0": k0 if far else (t0 + k0) / 2, "t1": k1 if far else max((t1 + k1) / 2, (t0 + k0) / 2 + 0.02), "conf": max(w["conf"], min(0.98, k["conf"])) if w["conf"] > 0.4 else (w["conf"] + k["conf"]) / 2})
        else:
            mine = shift(base[i0:i1], WHISPER_LATE)
            lo = out[-1]["t1"] if out else 0.0
            hi = other[j1]["t0"] if j1 < len(other) else (base[i1]["t0"] if i1 < len(base) else 1e9)
            free = (lo, min(hi, mine[0]["t0"])) if mine else (lo, hi)
            seen = {plain(w["text"]) for w in mine}
            extra = [{**w, "extra": True} for w in shift(told(j0, j1, free), PARAKEET_LATE) if plain(w["text"]) not in seen]
            if not extra and len(mine) == j1 - j0:
                # same number of words, heard differently: the surer engine wins
                for k, w in enumerate(other[j0:j1]):
                    if mine[k]["conf"] < 0.4 and w["conf"] > 0.85 and w["conf"] > mine[k]["conf"] + 0.4:
                        mine[k] = {**mine[k], "text": w["text"], "conf": w["conf"] * 0.8}
            out += sorted(mine + extra, key=lambda w: w["t0"])
    return _case(out, lang)


def _case(words: Words, lang: str) -> Words:
    """Capitals around inserted words: "And And that" -> "And and that", "Um You could" -> "Um, you could"."""
    from ._speech_text import COMMON, is_filler

    small = set(COMMON.get(lang, "").split()) - {"i"}
    begin = True
    for i, w in enumerate(words):
        new = w.pop("extra", False)
        low = w["text"][:1].lower() + w["text"][1:]
        bare = low.strip(".,!?…;:\"'-").lower()
        if not begin and w["text"][:1].isupper() and (new or words[i - 1].get("was_new")) and (bare in small or is_filler(w["text"], lang)):
            w["text"] = low
        if begin and new:
            w["text"] = w["text"][:1].upper() + w["text"][1:]
        if new and is_filler(w["text"], lang) and w["text"][-1:].isalpha() and i + 1 < len(words):
            w["text"] += ","
        w["was_new"] = new
        begin = w["text"].rstrip("\"'”")[-1:] in ".?!"
    for w in words:
        w.pop("was_new", None)
    return words


def transcribe(asset: Asset, model: str, language: str | None, vocabulary: list[str], prompt: str, progress: Callable[[float, str], None]) -> dict[str, Any]:
    progress(0.0, "reading the sound")
    x = mono16(asset)
    total = len(x) / SR16
    return recognize(x, total, model, language, vocabulary, prompt, progress)


def recognize(x: np.ndarray, total: float, model: str = "auto", language: str | None = None, vocabulary: list[str] | None = None, prompt: str = "", progress: Callable[[float, str], None] = lambda f, m: None) -> dict[str, Any]:
    from ._speech_text import guess_language

    vocabulary = vocabulary or []
    lv = levels(x)
    spans = speech_spans(x, progress=lambda f: progress(0.01 + 0.04 * f, "finding speech"))
    if not spans:
        return pack([], language or "", model, note="no speech found")
    main = "whisper-large" if model == "large" or (model == "auto" and language and language.split("-")[0].lower() not in TURBO) else "whisper-turbo"
    sure = 1.0
    use_whisper = model != "parakeet"
    lang = language.split("-")[0].lower() if language else None
    pieces = chunks(spans, lv, total, 28.0 if use_whisper else 60.0)
    get = lambda n: models.folder(n, lambda f, m: progress(0.05, m))
    if use_whisper:
        # both models can tell the language: use the one in memory, so a series of clips does not reload them each time
        first_model = "whisper-large" if lang is None and model == "auto" and models.is_warm("whisper-large") else main
        get(first_model)
        progress(0.06, "loading the speech model")
        if lang is None:
            lang, sure = detect_language(x, pieces, first_model)
        from mlx_whisper.tokenizer import LANGUAGES

        if lang not in LANGUAGES:
            raise UserError(f"Unknown language {language!r}", "Use a two-letter code such as en, ro, es, fr, de, it, pt; leave it empty to detect it.")
        if model == "auto" and lang not in TURBO and main == "whisper-turbo":
            main = "whisper-large"
            progress(0.07, f"loading the larger model for {LANGUAGES[lang].title()}")
        get(main)
    second = model in ("auto", "large") and lang in PARAKEET
    if not use_whisper and lang and lang not in PARAKEET:
        raise UserError(f"The parakeet model does not know {lang!r}", "Use model='auto' or 'turbo'.")
    if second or not use_whisper:
        get("parakeet-v3")
    said: list[Words] = []
    length = sum(b - a for a, b in pieces)
    done = 0.0
    for a, b in pieces:
        y = x[int(a * SR16) : int(b * SR16)]
        first = whisper_words(y, main, lang or "en", [], prompt or SPOKEN.get(lang or "", "")) if use_whisper else []
        literal = parakeet_words(y, []) if second or not use_whisper else []
        inside = [(max(0.0, p - a), min(b, q) - a) for p, q in spans if q > a and p < b]
        if second:
            first = drop_unheard(drop_invented(first, inside), literal, inside)
            ws = fuse(first, literal, lang or "en")
        else:
            late = WHISPER_LATE if use_whisper else PARAKEET_LATE
            ws = [{**w, "t0": w["t0"] - late, "t1": w["t1"] - late} for w in (first or literal)]
        ws = drop_invented(ws, inside)
        if vocabulary and ws:
            # Whisper takes a list of names well; Parakeet's booster is weaker and writes names over noise, so it is only used alone
            late = WHISPER_LATE if use_whisper else PARAKEET_LATE
            hinted = whisper_words(y, main, lang or "en", vocabulary, "") if use_whisper else parakeet_words(y, vocabulary)
            ws = take_names(ws, [{**w, "t0": w["t0"] - late, "t1": w["t1"] - late} for w in hinted], vocabulary)
        said.append([{**w, "t0": min(max(0.0, w["t0"]), b - a) + a, "t1": min(max(0.0, w["t1"]), b - a) + a} for w in ws])
        done += b - a
        progress(0.08 + 0.88 * done / length, f"transcribed {b:.0f} of {total:.0f} s")
    words = [w for part in said for w in part]
    if lang is None:
        lang, sure = guess_language(" ".join(w["text"] for w in words))
    words = refine(words, lv, quiet_line(lv))
    if vocabulary:
        words = fix_names(words, vocabulary)
    name = {"whisper-turbo": "whisper-large-v3-turbo", "whisper-large": "whisper-large-v3"}[main] if use_whisper else "parakeet-tdt-0.6b-v3"
    progress(1.0, "done")
    return pack(words, lang, name + (" + parakeet-tdt-0.6b-v3" if second else ""), lang_conf=round(sure, 2))


def drop_unheard(words: Words, literal: Words, spans: Spans) -> Words:
    """Whisper invents short polite phrases; the transducer engine does not. Text only Whisper hears must be believable."""
    out: Words = []
    i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and words[j]["t0"] - words[j - 1]["t1"] < 0.6 and words[j - 1]["text"][-1:] not in ".?!":
            j += 1
        g = words[i:j]
        near = any(k["t1"] > g[0]["t0"] - 0.5 and k["t0"] < g[-1]["t1"] + 0.5 for k in literal)
        conf = float(np.mean([w["conf"] for w in g]))
        if near or (conf > 0.6 and not BOGUS.fullmatch(_bare(" ".join(w["text"] for w in g)))):
            out += g
        i = j
    return out
