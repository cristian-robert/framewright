"""Music tools: compose a bed, and re-cut a track to a length on its own beats."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..audio.source import SR, as_float, load, write_wav
from ..core.errors import UserError
from ..core.model import Asset
from .registry import Job, NewAsset, P, Result, tool


@tool("music_compose", "none", "Compose a licence-free music bed of an exact length", {
    "style": P("lofi", desc="Id from catalog(kind='music_styles')"), "duration": P(30.0, 3, 1800, "Seconds"), "bpm": P(None, desc="Tempo; empty = the style's own"),
    "key": P(None, desc="For example 'C minor'"), "intensity": P(0.6, 0, 1), "seed": P(0, 0, 100000, "Another number gives another piece"),
}, returns="audio asset plus beats and sections", category="generate")  # fmt: skip
def music_compose(job: Job, asset: Asset | None, p: dict[str, Any]) -> Result:
    from ..audio.music import STYLES, compose

    if p["style"] not in STYLES:
        raise UserError(f"Unknown music style {p['style']!r}", f"Styles: {', '.join(STYLES)}")
    job.progress(0.05, "composing")
    x, meta = compose(p["style"], float(p["duration"]), bpm=p["bpm"], key=p["key"], intensity=float(p["intensity"]), seed=int(p["seed"]))
    f = write_wav(job.file(f"music-{p['style']}.wav"), x)
    return Result(data={k: v for k, v in meta.items() if k not in ("beats", "bars")} | {"beats": len(meta["beats"])}, assets=[NewAsset(f, f"Music {p['style']}", "music")], use="edit op music lays it under the video; its beats are known to beat_sync after media_tool beat_detect.")


@tool("remix_music", "audio,video", "Shorten or lengthen a song to an exact duration, cutting on matching beats so the joins are inaudible", {
    "duration": P(30.0, 3, 3600, "Target length in seconds"), "keep_intro": P(True), "keep_ending": P(True, desc="Finish on the song's real ending"), "crossfade": P(0.03, 0.005, 0.5),
}, returns="new audio asset of the asked length", category="audio")  # fmt: skip
def remix_music(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from .registry import check_params, get

    x = as_float(load(asset))
    total = len(x) / SR
    want = float(p["duration"])
    job.progress(0.05, "finding beats")
    bd = job.analysis.get("beat_detect")
    if not bd:
        t = get("beat_detect")
        bd = t.fn(job, asset, check_params(t, {})).sidecar
    beats = np.array([b for b in bd["beats"] if 0 <= b < total])
    if len(beats) < 16:
        raise UserError(f"{asset.name} has no steady beat to cut on")
    # one feature vector per beat: spectrum in 24 bands plus chroma, two beats of context
    job.progress(0.4, "comparing passages")
    mono = x.mean(1)
    nf = 4096
    fr = np.fft.rfftfreq(nf, 1 / SR)
    bands = np.geomspace(50, 12000, 25)
    sel = [(fr >= a) & (fr < b) for a, b in zip(bands, bands[1:])]
    pitch = np.round(12 * np.log2(np.maximum(fr, 1) / 440)).astype(int) % 12
    ok = (fr > 80) & (fr < 4000)
    F = []
    for a, b in zip(beats, [*beats[1:], min(total, beats[-1] + np.median(np.diff(beats)))]):
        acc = np.zeros(36)
        n = 0
        for q in np.linspace(a, max(a, b - nf / SR), 3):
            i = int(q * SR)
            seg = mono[i : i + nf]
            if len(seg) < nf:
                continue
            m = np.abs(np.fft.rfft(seg * np.hanning(nf)))
            ch = np.bincount(pitch[ok], m[ok] ** 2, 12)
            acc += np.concatenate([[np.log1p(m[s].mean()) for s in sel], 3 * np.sqrt(ch / (ch.sum() + 1e-9))])
            n += 1
        F.append(acc / max(1, n))
    F = np.array(F)
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    ctx = np.concatenate([np.roll(F, 1, 0), F, np.roll(F, -1, 0)], 1)
    D = np.sqrt(np.maximum(0, (ctx**2).sum(1)[:, None] + (ctx**2).sum(1)[None] - 2 * ctx @ ctx.T)) / np.sqrt(ctx.shape[1])
    n = len(beats)
    beat = float(np.median(np.diff(beats)))
    # a path over beats: go to the next one, or jump where the music sounds the same; bars must stay aligned (multiples of 4)
    steps = max(8, int(round((want - (beats[0] if p["keep_intro"] else 0) - (total - beats[-1] if p["keep_ending"] else 0)) / beat)))
    INF = 1e9
    cost = np.full(n, INF)
    if p["keep_intro"]:
        cost[0] = 0
    else:
        cost[: n // 2] = 0
    back = np.zeros((steps, n), np.int32)
    J = D.copy() + 1.2
    idx = np.arange(n)
    diff = idx[None] - idx[:, None]
    J[(diff - 1) % 4 != 0] = INF
    J[np.abs(diff - 1) < 8] = INF
    for s in range(steps):
        job.progress(0.5 + 0.35 * s / steps, "planning the cut") if s % 32 == 0 else None
        # J[i, j]: leave after beat i, enter at beat j
        jump = cost[:, None] + J
        bi = jump.argmin(0)
        bc = jump[bi, idx]
        cont = np.concatenate([[INF], cost[:-1]])
        use = cont <= bc
        back[s] = np.where(use, idx - 1, bi)
        cost = np.where(use, cont, bc)
    end = n - 1 if p["keep_ending"] else int(cost.argmin())
    if cost[end] >= INF:
        raise UserError(f"Cannot reach {want:.0f}s from {asset.name}", "Try keep_ending=false or a different length")
    path = [end]
    for s in range(steps - 1, -1, -1):
        path.append(int(back[s][path[-1]]))
    path = path[::-1]
    runs: list[list[int]] = [[path[0], path[0]]]
    for a, b in zip(path, path[1:]):
        if b == a + 1:
            runs[-1][1] = b
        else:
            runs.append([b, b])
    job.progress(0.9, "joining")
    xf = int(p["crossfade"] * SR)
    out = np.zeros((0, 2), np.float32)
    joins = []
    for r, (a, b) in enumerate(runs):
        t0 = 0.0 if r == 0 and p["keep_intro"] else beats[a]
        t1 = (total if p["keep_ending"] else min(total, beats[b] + beat)) if r == len(runs) - 1 else (beats[b + 1] if b + 1 < n else total)
        i0 = int(t0 * SR)
        seg = x[max(0, i0 - (xf if r else 0)) : int(t1 * SR)].copy()
        if r and len(out) > xf and len(seg) > xf:
            k = np.sin(np.linspace(0, np.pi / 2, xf, dtype=np.float32))[:, None]
            out[-xf:] = out[-xf:] * k[::-1] + seg[:xf] * k
            out = np.vstack([out, seg[xf:]])
            joins.append(round(len(out) / SR - (t1 - t0), 2))
        else:
            out = np.vstack([out, seg])
    # the grid rarely lands on the exact length: a tiny tempo change covers the rest
    got = len(out) / SR
    m = int(want * SR)
    if abs(got - want) > 0.01 and abs(got / want - 1) < 0.06:
        import pedalboard

        out = pedalboard.time_stretch(np.ascontiguousarray(out.T), SR, stretch_factor=got / want).T
    out = out[:m] if len(out) >= m else np.pad(out, ((0, m - len(out)), (0, 0)))
    if not p["keep_ending"]:
        f = int(min(2.0, want * 0.1) * SR)
        out[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None] ** 1.5
    path_out = write_wav(job.file(f"{asset.name.rsplit('.', 1)[0]}-{want:.0f}s.wav"), out)
    return Result(data={"duration": round(len(out) / SR, 3), "was": round(total, 2), "joins_at": joins, "worst_join": round(float(max((D[a[1], b[0] - 1] for a, b in zip(runs, runs[1:])), default=0.0)), 2)}, assets=[NewAsset(path_out, f"{asset.name} ({want:.0f}s)", "music")], use="edit op music, or op replace on the music clip")
