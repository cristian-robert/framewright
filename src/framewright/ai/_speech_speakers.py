"""Speaker turns: pyannote segmentation and WeSpeaker voice prints through sherpa-onnx."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from . import _speech_models as models

Turn = tuple[float, float, int]


def turns(x: np.ndarray, count: int | None, sensitivity: float, progress: Callable[[float, str], None]) -> list[Turn]:
    peak = float(np.abs(x).max(initial=0))
    if peak < 1e-4:
        return []
    x = (x * min(20.0, 0.5 / peak)).astype(np.float32)
    # split too much first, then join voices that match over longer stretches: short pieces alone make unreliable voice prints
    raw = _raw(x, 0.55, None, lambda f, m: progress(0.9 * f, m))
    if not raw:
        return []
    if count and len({t[2] for t in raw}) < count:
        raw = _raw(x, 0.5, count, lambda f, m: progress(0.9, m))
    return merge(x, raw, count, float(np.interp(sensitivity, [0, 0.5, 1], [0.3, 0.52, 0.72])))


def _raw(x: np.ndarray, threshold: float, count: int | None, progress: Callable[[float, str], None]) -> list[Turn]:
    so = models.need("sherpa_onnx", "sherpa-onnx")
    seg = models.folder("pyannote-seg", lambda f, m: progress(0.01, m)) / "model.onnx"
    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg)), num_threads=2),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=_embedder(), num_threads=2),
        clustering=so.FastClusteringConfig(num_clusters=count or -1, threshold=threshold),
        min_duration_on=0.2, min_duration_off=0.3,
    )  # fmt: skip
    sd = so.OfflineSpeakerDiarization(cfg)

    def tick(done: int, total: int) -> int:
        progress(0.05 + 0.9 * done / max(1, total), "telling the voices apart")
        return 0

    r = sd.process(x, callback=tick).sort_by_start_time()
    return [(float(s.start), float(s.end), int(s.speaker)) for s in r]


def _embedder() -> str:
    return str(models.folder("speaker-embed") / "wespeaker_en_voxceleb_resnet34_LM.onnx")


def voice_print(x: np.ndarray, ex: Any = None) -> np.ndarray:
    """What a voice sounds like as a vector of length 1, from 16 kHz sound."""
    so = models.need("sherpa_onnx", "sherpa-onnx")
    ex = ex or so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=_embedder(), num_threads=2))
    if len(x) < 16000:
        x = np.tile(x, int(np.ceil(16000 / max(1, len(x)))))
    s = ex.create_stream()
    s.accept_waveform(16000, (x * (0.5 / max(1e-3, float(np.abs(x).max(initial=0))))).astype(np.float32))
    s.input_finished()
    e = np.array(ex.compute(s))
    return e / (np.linalg.norm(e) + 1e-9)


def merge(x: np.ndarray, raw: list[Turn], count: int | None, alike: float) -> list[Turn]:
    so = models.need("sherpa_onnx", "sherpa-onnx")
    ex = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=_embedder(), num_threads=2))

    def alone(t: Turn) -> list[tuple[float, float]]:
        """Parts of a turn where nobody else speaks."""
        parts = [(t[0], t[1])]
        for o in raw:
            if o[2] != t[2] and o[1] > t[0] and o[0] < t[1]:
                parts = [q for a, b in parts for q in ((a, min(b, o[0])), (max(a, o[1]), b)) if q[1] - q[0] > 0.1]
        return parts

    def print_of(ids: set[int]) -> np.ndarray:
        """Average voice print over up to 30 s, longest turns first."""
        ts = sorted((p for t in raw if t[2] in ids for p in alone(t)), key=lambda p: p[0] - p[1]) or [(t[0], t[1]) for t in raw if t[2] in ids]
        buf, n = [], 0.0
        for a, b in ts:
            buf.append(x[int(a * 16000) : int(b * 16000)])
            n += b - a
            if n > 30:
                break
        return voice_print(np.concatenate(buf), ex)

    groups = [{i} for i in sorted({t[2] for t in raw})]
    long = lambda g: sum(t[1] - t[0] for t in raw if t[2] in g)
    prints = [print_of(g) for g in groups]
    while len(groups) > max(1, count or 1):
        best = (-1e9, 0, 0)
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                short = min(long(groups[i]), long(groups[j]))
                # a short voice sample scores lower against its own speaker, so ask less of it
                c = float(prints[i] @ prints[j]) + 0.1 * max(0.0, 1 - short / 5)
                if count:
                    # Ward's cost: a stray fragment is folded away before two people who both talk a lot are joined
                    p, q = long(groups[i]), long(groups[j])
                    c = -p * q / (p + q) * (1 - float(prints[i] @ prints[j]))
                best = max(best, (c, i, j))
        c, i, j = best
        tiny = min(long(groups[i]), long(groups[j])) < 1.2
        if not count and c < alike and not tiny:
            weak = [k for k, g in enumerate(groups) if long(g) < 1.2]
            if not weak:
                break
            i = weak[0]
            j = max((k for k in range(len(groups)) if k != i), key=lambda k: float(prints[i] @ prints[k]))
            i, j = min(i, j), max(i, j)
        groups[i] |= groups.pop(j)
        prints.pop(j)
        prints[i] = print_of(groups[i])
    who = {s: k for k, g in enumerate(groups) for s in g}
    out: list[Turn] = []
    for a, b, s in raw:
        k = who[s]
        prev = next((q for q in range(len(out) - 1, -1, -1) if out[q][2] == k), None)
        if prev is not None and a - out[prev][1] < 0.3 and prev == len(out) - 1:
            out[prev] = (out[prev][0], max(b, out[prev][1]), k)
        else:
            out.append((a, b, k))
    return out


def assign(words: list[dict[str, Any]], named: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Speaker of each word; single stray words follow the sentence they stand in."""
    for w in words:
        best, share = None, 0.0
        for t in named:
            o = min(w["t1"], t["t1"]) - max(w["t0"], t["t0"])
            if o > share:
                best, share = t["speaker"], o
        if best is None:
            m = (w["t0"] + w["t1"]) / 2
            t = min(named, key=lambda t: max(t["t0"] - m, m - t["t1"]))
            best = t["speaker"]
        w["speaker"] = best
    # sentences: cut at . ? ! or a real pause
    i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and words[j - 1]["text"].rstrip("\"'”")[-1:] not in ".?!…" and words[j]["t0"] - words[j - 1]["t1"] < 0.8:
            j += 1
        s = words[i:j]
        # inside one sentence a change of voice is real only when both sides are long enough
        runs: list[list[int]] = []
        for k, w in enumerate(s):
            if runs and s[runs[-1][0]]["speaker"] == w["speaker"]:
                runs[-1].append(k)
            else:
                runs.append([k])
        if len(runs) > 1:
            size = [s[r[-1]]["t1"] - s[r[0]]["t0"] for r in runs]
            big = max(range(len(runs)), key=lambda q: size[q])
            for q, r in enumerate(runs):
                if len(r) <= 2 and size[q] < 0.7 and size[q] < 0.5 * size[big]:
                    near = runs[q - 1] if q and (q == len(runs) - 1 or size[q - 1] >= size[q + 1]) else runs[q + 1]
                    for k in r:
                        s[k]["speaker"] = s[near[0]]["speaker"]
        i = j
    return words
