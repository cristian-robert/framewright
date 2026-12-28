"""Sound tools: beats, voice isolation, stems, one-step speech clean-up, sound events, synchronising recordings."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.engine import measure
from ..audio.source import SR, as_float, load
from ..core.errors import UserError
from ..core.model import Asset
from .registry import Job, NewAsset, P, Result, tool


def sound(asset: Asset) -> np.ndarray:
    x = load(asset)
    if len(x) == 0:
        raise UserError(f"{asset.name} has no audio")
    return x


def base(asset: Asset) -> str:
    return Path(asset.name or asset.path).stem[:60]


def resample(x: np.ndarray, up: int, down: int) -> np.ndarray:
    """Zero-delay resampling along the first axis, in blocks so long files stay small in memory."""
    from scipy.signal import resample_poly

    n = len(x)
    block, pad = down * 6000, down * 20
    if n <= block:
        return resample_poly(as_float(x), up, down, axis=0).astype(np.float32)
    out = []
    for i in range(0, n, block):
        a, b = max(0, i - pad), min(n, i + block + pad)
        y = resample_poly(as_float(x[a:b]), up, down, axis=0)
        k = (i - a) * up // down
        out.append(y[k : k + math.ceil((min(n, i + block) - i) * up / down)].astype(np.float32))
    return np.concatenate(out)


# ---- music


@tool("beat_detect", "video,audio", "Tempo, beats, bars, hits, musical sections and key", {
    "sections": P(True, desc="Also find the parts of the piece and its energy curve"),
    "sensitivity": P(0.5, 0, 1, "Higher reports weaker hits (onsets)"),
}, returns="bpm, meter, beats, downbeats, onsets with strength, sections, key", models=("beat-this",), category="music")  # fmt: skip
def beat_detect(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_beats as bt

    job.progress(0.02, "reading the sound")
    x = resample(sound(asset), 147, 320).mean(1)
    total = len(x) / bt.SR22
    if total < 2:
        raise UserError(f"{asset.name} is too short to find a beat ({total:.1f} s)")
    if float(np.abs(x).max()) < 1e-4:
        raise UserError(f"{asset.name} is silent")
    curve, cfps = bt.onset_curve(x)
    job.progress(0.15, "following the beat")
    beat, down = bt.net().logits(x, lambda f: job.progress(0.15 + 0.55 * f, "following the beat"))
    g = bt.grid(beat, down, curve, cfps, total)
    beats = np.asarray(g["beats"], float)
    strength = np.interp(beats, np.arange(len(curve)) / cfps, curve / (np.percentile(curve, 99) + 1e-9)) if len(beats) else beats
    bars = beats[g["down"]] if len(beats) else np.zeros(0)
    # how sure the network is on its own beats; speech and noise stay near or below zero
    sure = float(np.mean([1 / (1 + math.exp(-min(30.0, float(beat[max(0, round(t * bt.FPS) - 2) : round(t * bt.FPS) + 3].max())))) for t in beats])) if len(beats) else 0.0
    covered = float((np.diff(beats) < 1.6).sum() * np.median(np.diff(beats)) / total) if len(beats) > 3 else 0.0
    rhythmic = len(beats) >= 6 and sure > 0.6 and covered > 0.25
    hits = [[round(t, 3), round(s, 2)] for t, s in bt.onsets(curve, cfps) if s >= 0.45 * (1 - p["sensitivity"])]
    job.progress(0.75, "key and sections")
    ch = bt.chroma(x)
    key = bt.key_of(ch)
    side: dict[str, Any] = {
        "bpm": round(g["bpm"], 2), "meter": g.get("meter", 4), "steady": bool(g.get("steady", 1) < 0.04), "conf": round(sure, 2),
        "beats": [round(float(t), 3) for t in beats], "downbeats": [round(float(t), 3) for t in bars],
        "strength": [round(float(np.clip(s, 0, 1)), 2) for s in strength], "onsets": hits, "key": key,
    }  # fmt: skip
    data: dict[str, Any] = {"bpm": side["bpm"], "meter": side["meter"], "steady_tempo": side["steady"], "conf": side["conf"], "beat_count": len(beats), "first_downbeat": side["downbeats"][0] if len(bars) else None, "beats": side["beats"][:64], "downbeats": side["downbeats"][:64], "strongest_hits": sorted(t for t, _ in sorted(hits, key=lambda h: -h[1])[:16]), "onset_count": len(hits)}
    if key["conf"] >= 0.3:
        data["key"] = key
    if not rhythmic:
        data["note"] = "No steady beat here: use the onsets, or choose another track."
    if p["sections"]:
        side["sections"], side["energy"] = bt.sections(x, ch, bars if rhythmic else np.zeros(0), total)
        data["sections"] = side["sections"]
    return Result(data=data, sidecar=side, use="Cut on downbeats for calm edits and on beats for fast ones; put reveals at the start of a section marked 'energy jumps up here'. The full lists are in the stored analysis.")


# ---- voice


def _isolated(x: np.ndarray, job: Job, high_quality: bool, lo: float, hi: float) -> np.ndarray:
    """Isolated voice, sample-aligned with x."""
    import soundfile as sf

    from . import _speech_apple as apple

    src, dst = job.file("in.tmp.wav"), job.file("iso.tmp.wav")
    try:
        with sf.SoundFile(src, "w", SR, 2, subtype="FLOAT") as f:
            for i in range(0, len(x), SR * 60):
                f.write(as_float(x[i : i + SR * 60]))
        delay = apple.isolate(src, dst, high_quality, lambda f: job.progress(lo + (hi - lo) * f, "isolating the voice"))
        info = sf.info(dst)
        near = max(0, delay - 64)
        y, _ = sf.read(dst, dtype="float32", always_2d=True, start=near, frames=min(len(x) + 128, info.frames - near))
        y = y[_exact(y, x, delay - near) :][: len(x)]
    finally:
        Path(src).unlink(missing_ok=True)
        Path(dst).unlink(missing_ok=True)
    return np.pad(y, ((0, len(x) - len(y)), (0, 0))) if len(y) < len(x) else y


@tool("voice_isolate", "video,audio", "Remove background noise, music and room from a voice", {
    "amount": P(1.0, 0, 1, "0 keeps the original, 1 leaves only the voice; 0.8-0.9 keeps a little room"),
    "mode": P("high_quality", options=["high_quality", "voice"], desc="high_quality sounds more natural; voice cuts harder in very loud noise"),
}, returns="a new audio file, exactly as long as and aligned with the original", category="voice")  # fmt: skip
def voice_isolate(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ..audio.source import write_wav

    x = sound(asset)
    amount = float(np.clip(float(p["amount"]), 0, 1))
    y = _isolated(x, job, p["mode"] == "high_quality", 0.05, 0.9)
    before, after = _noise_floor(x), _noise_floor(y)
    if amount < 1:
        y = y * amount + as_float(x) * (1 - amount)
    path = write_wav(job.file(f"{base(asset)}_voice.wav"), y)
    lost = 10 * math.log10((float((y.astype(np.float64) ** 2).mean()) + 1e-12) / (float((as_float(x).astype(np.float64) ** 2).mean()) + 1e-12))
    data: dict[str, Any] = {"background_before_db": before, "background_after_db": after if amount == 1 else _noise_floor(y), "level_change_db": round(lost, 1)}
    if lost < -18:
        data["note"] = "Almost everything was removed: there may be no clear voice in this file."
    return Result(data=data, assets=[NewAsset(path, f"{asset.name} (voice)", role="voice")], use="edit op replace_audio(clip=..., asset=<new id>) swaps it in, aligned, and mutes the original.")


def _exact(y: np.ndarray, x: np.ndarray, guess: int) -> int:
    """The reported delay is one sample off in one of the two modes, so check it on the loudest ten seconds."""
    size = min(len(x), SR * 10)
    hop = max(1, (len(x) - size) // 50)
    at = max(range(0, len(x) - size + 1, hop), key=lambda i: float(np.abs(y[i : i + size : 16]).sum()))
    u, v = y[at : at + size + 128].mean(1), as_float(x[at : at + size]).mean(1)
    if np.abs(u).max(initial=0) < 1e-3:
        return guess
    s, sigma, _ = _lag(u, v, 0.0, (guess - 24, guess + 24))
    return round(s) if sigma > 0 and abs(s - guess) < 8 else guess


def _noise_floor(x: np.ndarray) -> float:
    """Typical level of the pauses, dBFS."""
    n = len(x) // 2400
    if n < 4:
        return -120.0
    lv = np.concatenate([(as_float(x[i * 2400 : min(n, i + 2000) * 2400]).mean(1).reshape(-1, 2400) ** 2).mean(1) for i in range(0, n, 2000)])
    return round(float(10 * np.log10(np.percentile(lv, 10) + 1e-12)), 1)


@tool("enhance_speech", "video,audio", "Studio sound in one step: noise and echo out, even tone and level, ready loudness", {
    "strength": P(0.8, 0, 1, "How far to go; 0.5 is gentle, 1 is a dry studio voice"),
    "loudness": P(-16.0, -30, -9, "Target loudness", "LUFS"),
    "isolate": P(True, desc="Remove background sound; turn off to keep ambience or music"),
}, returns="a new audio file aligned with the original, and what was done", category="voice")  # fmt: skip
def enhance_speech(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_studio as studio

    x = sound(asset)
    k = float(np.clip(float(p["strength"]), 0, 1))
    start = measure(as_float(x[: SR * 1800]))
    if start["rms_db"] < -75:
        raise UserError(f"{asset.name} is almost silent")
    if p["isolate"]:
        y = _isolated(x, job, True, 0.03, 0.55)
        wet = min(1.0, 0.45 + 0.6 * k)
        y = y * wet + as_float(x) * (1 - wet)
    else:
        y = as_float(x).copy()
    y, did = studio.master(y, k, float(p["loudness"]), lambda f, m: job.progress(0.55 + 0.43 * f, m))
    from ..audio.source import write_wav

    path = write_wav(job.file(f"{base(asset)}_studio.wav"), y)
    end = measure(y[: SR * 1800])
    return Result(
        data={"before": {k: start[k] for k in ("lufs", "true_peak_db", "lra")}, "after": {k: end[k] for k in ("lufs", "true_peak_db", "lra")}, "background_before_db": _noise_floor(x), "background_after_db": _noise_floor(y), "done": did},
        assets=[NewAsset(path, f"{asset.name} (studio)", role="voice")],
        use="edit op replace_audio(clip=..., asset=<new id>) swaps it in, aligned, and mutes the original.",
    )


# ---- stems

STEMS = ["vocals", "drums", "bass", "other", "music"]
ALIAS = {"karaoke": "music", "instrumental": "music", "music only": "music", "music_only": "music", "backing": "music", "voice": "vocals", "vocal": "vocals", "rest": "other", "all": "all"}


def _separator() -> Any:
    import os

    from . import _speech_models as models

    def make() -> Any:
        models.need("demucs_mlx", "demucs-mlx")
        os.environ["DEMUCS_MLX_CACHE_DIR"] = str(models.folder("htdemucs"))
        os.environ["DEMUCS_MLX_NO_DOWNLOAD"] = "1"
        from demucs_mlx import Separator

        return Separator("htdemucs", shifts=0, overlap=0.25, batch_size=2)

    return models.warm("htdemucs", make)


@tool("separate_stems", "video,audio", "Split music into vocals, drums, bass and other, or make a karaoke track", {
    "stems": P("vocals,music", desc="Comma separated: vocals, drums, bass, other, music (everything but the vocals; also called karaoke), or all"),
}, returns="one audio file per stem, aligned with the original", models=("htdemucs",), category="music")  # fmt: skip
def separate_stems(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import soundfile as sf

    from . import _speech_models as models

    raw = p["stems"] if isinstance(p["stems"], list) else str(p["stems"] or "vocals,music").split(",")
    want: list[str] = []
    for s in raw:
        s = str(s).strip().lower()
        s = ALIAS.get(s, s)
        for v in STEMS[:4] if s == "all" else [s] if s else []:
            if v not in STEMS:
                raise UserError(f"Unknown stem {v!r}", f"Choose from: {', '.join(STEMS)}, karaoke, all")
            if v not in want:
                want.append(v)
    x = sound(asset)
    models.folder("htdemucs", lambda f, m: job.progress(0.02, m))
    job.progress(0.05, "loading the separation model")
    sep = _separator()
    n = len(x)
    files = {s: sf.SoundFile(job.file(f"{base(asset)}_{s}.wav"), "w", SR, 2, subtype="FLOAT") for s in want}
    # work in pieces that overlap, cross-faded, so an hour of music does not need tens of GB
    piece, over = SR * 40, SR * 2
    ramp = np.linspace(0, 1, over, dtype=np.float32)[:, None]
    tail: dict[str, np.ndarray] = {}
    power = dict.fromkeys(want, 0.0)
    whole = 0.0
    try:
        i = 0
        while i < n:
            j = min(n, i + piece + over)
            last = j == n
            mix = as_float(x[i:j])
            if float(np.abs(mix).max()) < 1e-5:
                got = {s: np.zeros_like(mix) for s in STEMS[:4]}
            else:
                m = resample(mix, 147, 160)
                _, st = sep.separate_tensor(np.ascontiguousarray(m.T))
                got = {}
                for s, v in st.items():
                    y = resample(np.asarray(v, np.float32).T, 160, 147)[: len(mix)]
                    got[s] = np.pad(y, ((0, len(mix) - len(y)), (0, 0)))
            got["music"] = mix - got["vocals"]  # the exact rest, with everything above 20 kHz untouched
            for s in want:
                y = got[s].copy()
                if s in tail:
                    y[:over] = y[:over] * ramp + tail[s] * (1 - ramp)
                if not last:
                    tail[s] = y[piece:].copy()
                    y = y[:piece]
                power[s] += float((y.astype(np.float64) ** 2).sum())
                files[s].write(y)
            whole += float((mix[: piece if not last else None].astype(np.float64) ** 2).sum())
            job.progress(0.08 + 0.9 * j / n, f"separated {j / SR:.0f} of {n / SR:.0f} s")
            if last:
                break
            i += piece
    finally:
        for f in files.values():
            f.close()
    share = {s: round(10 * math.log10((v + 1e-9) / (whole + 1e-9)), 1) for s, v in power.items()}
    names = {"music": "music without vocals"}
    data: dict[str, Any] = {"stems": want, "level_vs_mix_db": share}
    if "vocals" in share and share["vocals"] < -30:
        data["note"] = "There are practically no vocals in this file."
    return Result(data=data, assets=[NewAsset(files[s].name, f"{asset.name} ({names.get(s, s)})", role="stem") for s in want], use="Each stem lines up with the original: same start and src_in. Lower or mute one stem to remix.")


# ---- sound events

GROUPS = {
    "speech": "speech narration conversation monologue whispering",
    "music": "music singing choir_singing rapping",
    "laughter": "laughter belly_laugh chuckle_chortle giggling baby_laughter snicker",
    "applause": "applause clapping",
    "cheering": "cheering crowd shout children_shouting booing battle_cry",
}
INSTRUMENTS = ["accordion", "acoustic_guitar", "bagpipes", "banjo", "bass_drum", "bass_guitar", "bassoon", "bowed_string_instrument", "brass_instrument", "cello", "clarinet", "cymbal", "double_bass", "drum", "drum_kit", "electric_guitar", "electric_piano", "electronic_organ", "flute", "french_horn", "glockenspiel", "gong", "guitar", "guitar_strum", "guitar_tapping", "hammond_organ", "harmonica", "harp", "harpsichord", "hi_hat", "keyboard_musical", "mallet_percussion", "mandolin", "marimba_xylophone", "oboe", "orchestra", "organ", "percussion", "piano", "plucked_string_instrument", "saxophone", "sitar", "snare_drum", "steel_guitar_slide_guitar", "steelpan", "synthesizer", "tabla", "tambourine", "theremin", "timpani", "trombone", "trumpet", "ukulele", "vibraphone", "violin_fiddle", "wind_instrument", "zither"]


@tool("classify_sounds", "video,audio", "What can be heard and when: speech, music, laughter, applause and 300 other sounds", {
    "min_conf": P(0.5, 0.1, 1, "Lowest confidence to report"),
    "window": P(1.0, 0.5, 10, "Seconds per decision; longer is surer, shorter is more exact"),
    "only": P(None, desc="Report only these sounds, comma separated, e.g. laughter, dog_bark"),
}, returns="time ranges per sound", category="analysis")  # fmt: skip
def classify_sounds(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import soundfile as sf

    from . import _speech_apple as apple

    x = sound(asset)
    only = {s.strip().lower().replace(" ", "_") for s in (p["only"] if isinstance(p["only"], list) else str(p["only"] or "").split(",")) if s.strip()}
    if only:
        known = set(apple.call(["labels"])["labels"]) | set(GROUPS)
        bad = sorted(only - known)
        if bad:
            near = sorted(k for k in known if any(w in k for b in bad for w in b.split("_") if len(w) > 2))
            raise UserError(f"Unknown sound: {', '.join(bad)}", f"Close: {', '.join(near[:15]) or 'none'}")
    window = float(np.clip(float(p["window"]), 0.5, 10))
    src = job.file("in.tmp.wav")
    rows: list[tuple[float, float, dict[str, float]]] = []

    def on(d: dict[str, Any]) -> None:
        if "scores" in d:
            rows.append((d["t0"], d["t1"], d["scores"]))
        elif "progress" in d:
            job.progress(0.1 + 0.85 * d["progress"], "listening")

    try:
        with sf.SoundFile(src, "w", 16000, 1, subtype="PCM_16") as f:
            for i in range(0, len(x), SR * 60):
                f.write(resample(x[i : i + SR * 60], 1, 3).mean(1))
        apple.call(["classify", src, "--window", str(window), "--overlap", "0.75", "--min", "0.1"], on=on)
    finally:
        Path(src).unlink(missing_ok=True)
    total = len(x) / SR
    # a moment belongs to several windows: average them, so ranges start and stop where the sound does
    step = window / 4
    n = max(1, math.ceil(total / step))
    names = sorted({k for _, _, s in rows for k in s})
    grid = {k: np.zeros(n) for k in names}
    count = np.zeros(n)
    for a, b, s in rows:
        i, j = round(a / step), min(n, round(b / step))
        count[i:j] += 1
        for k, v in s.items():
            grid[k][i:j] += v
    count = np.maximum(count, 1)
    for k in names:
        grid[k] /= count
    for g, members in GROUPS.items():
        have = [grid[m] for m in members.split() if m in grid]
        if have:
            grid[g] = np.max(have, 0)
    member = {m: g for g, ms in GROUPS.items() for m in ms.split() if m != g} | dict.fromkeys(INSTRUMENTS, "music")
    ranges: list[dict[str, Any]] = []
    low = float(p["min_conf"])
    for k, v in grid.items():
        if (only and k not in only) or (not only and k in member):
            continue
        i = 0
        while i < n:
            if v[i] < low:
                i += 1
                continue
            j = i
            while j < n and v[j] >= low * 0.75:
                j += 1
            ranges.append({"sound": k, "t0": round(i * step, 2), "t1": round(min(total, j * step), 2), "conf": round(float(v[i:j].max()), 2)})
            i = j
    ranges.sort(key=lambda r: (r["t0"], -r["conf"]))
    time: dict[str, float] = {}
    for r in ranges:
        time[r["sound"]] = round(time.get(r["sound"], 0) + r["t1"] - r["t0"], 2)
    rank = dict(sorted(time.items(), key=lambda t: -t[1]))
    played = sorted(((k, float((grid[k] >= low).sum() * step)) for k in INSTRUMENTS if k in grid), key=lambda t: -t[1])
    return Result(data={"seconds_per_sound": dict(list(rank.items())[:20]), "ranges": ranges[:80], "count": len(ranges), **({"instruments": [k for k, v in played[:6] if v >= 1]} if not only else {})}, sidecar={"ranges": ranges, "step": step, "curves": {k: [round(float(q), 2) for q in v] for k, v in grid.items() if v.max() >= low}}, use="Laughter and applause mark good reaction shots; music ranges tell where cuts will be heard.")


# ---- lining up two recordings


def _features(x: np.ndarray, progress: Callable[[float], None]) -> tuple[np.ndarray, float]:
    """Rises of the sound in eight bands, 200 a second: the same in two microphones even when tone and level differ."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import resample_poly

    from ._speech_beats import mel_bank, spectrum

    sr, hop = 16000, 80
    bank = mel_bank(sr, 512, 8, 150, 6500)
    out = []
    block = SR * 60
    for i in range(0, len(x), block):
        a, b = max(0, i - 4800), min(len(x), i + block + 4800)
        m = resample_poly(_mid(as_float(x[a:b])), 1, 3).astype(np.float32)
        f = np.log(spectrum(m, 512, hop) ** 2 @ bank + 1e-7)
        k = (i - a) // 240
        out.append(f[k : k + math.ceil((min(len(x), i + block) - i) / 240)])
        progress(min(1.0, b / len(x)))
    f = np.concatenate(out)
    d = np.maximum(0, np.diff(f, axis=0, prepend=f[:1]))
    d -= uniform_filter1d(d, 201, axis=0)
    return (d / (d.std(0) + 1e-6)).astype(np.float32), sr / hop


def _mid(x: np.ndarray) -> np.ndarray:
    m = x.mean(1)
    return m if np.abs(m).mean() > 0.3 * np.abs(x).mean() else x[:, 0]


def _lag(a: np.ndarray, b: np.ndarray, phat: float, span: tuple[int, int] | None = None) -> tuple[float, float, float]:
    """Shift s with a[t + s] = b[t]; (s, peak in standard deviations, peak over the next best)."""
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    n = 1 << math.ceil(math.log2(len(a) + len(b)))
    c = np.zeros(n)
    for q in range(a.shape[1]):
        X = np.fft.rfft(a[:, q], n) * np.conj(np.fft.rfft(b[:, q], n))
        if phat:
            m = np.abs(X)
            X = X / (m**phat + 1e-3 * m.max() ** phat + 1e-20)
        c += np.fft.irfft(X, n)
    c = np.concatenate([c[n - len(b) + 1 :], c[: len(a)]])  # shifts from -(len(b)-1) to len(a)-1
    zero = len(b) - 1
    if span:
        lo, hi = max(0, zero + span[0]), min(len(c), zero + span[1] + 1)
    else:
        lo, hi = 0, len(c)
        # very short overlaps make high peaks by chance
        over = np.minimum(np.arange(1, len(c) + 1), np.arange(len(c), 0, -1)).clip(max=min(len(a), len(b)))
        c = c * np.sqrt(np.minimum(1.0, over / (0.15 * min(len(a), len(b)))))
    w = c[lo:hi]
    i = int(np.argmax(w))
    peak = float(w[i])
    rest = np.concatenate([w[: max(0, i - 40)], w[i + 41 :]])
    noise = float(rest.std()) + 1e-12 if len(rest) else 1.0
    second = float(rest.max()) if len(rest) else 0.0
    s = float(i)
    if 0 < i < len(w) - 1:
        d = w[i - 1] - 2 * w[i] + w[i + 1]
        if d < 0:
            s += float(np.clip(0.5 * (w[i - 1] - w[i + 1]) / d, -0.5, 0.5))
    return s + lo - zero, peak / noise, peak / max(second, 1e-9)


@tool("sync_offset", "video,audio", "Line up another recording of the same moment (multicam, external microphone)", {
    "reference": P("", desc="The other recording: asset id or file path"),
    "max_offset": P(None, desc="Largest offset to consider, in seconds; empty = any"),
}, returns="offset in seconds, confidence, clock drift", category="analysis")  # fmt: skip
def sync_offset(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ..media.probe import probe

    if not p["reference"]:
        raise UserError("sync_offset needs the other recording", "Pass reference='/path/to/other/file'.")
    other = probe(p["reference"])
    x, y = sound(asset), sound(other)
    fx, rate = _features(x, lambda f: job.progress(0.3 * f, "listening to the first file"))
    fy, _ = _features(y, lambda f: job.progress(0.3 + 0.3 * f, "listening to the second file"))
    limit = None if p["max_offset"] in (None, "") else int(float(p["max_offset"]) * rate)
    shift, sigma, ratio = _lag(fx, fy, 0.0, (-limit, limit) if limit else None)
    coarse = shift / rate  # time in x where y starts
    job.progress(0.7, "fine alignment")
    # sample-exact shift in pieces spread over the common part; their trend is the clock drift
    a, b = max(0.0, coarse), min(len(x) / SR, coarse + len(y) / SR)
    common = b - a
    if common < 0.5:
        raise UserError("The two recordings do not seem to share any sound", "Check that both were running at the same time.")
    size = float(np.clip(common / 3, 1.0, 12.0))
    count = int(np.clip(common / size, 1, 40))
    pts: list[tuple[float, float, float]] = []
    reach = 0.02 + common * 150e-6 / 2  # half a clock drift of 150 ppm
    for q in range(count):
        t = a + (common - size) * (q / max(1, count - 1) if count > 1 else 0.5)
        i, j = int(t * SR), int((t - coarse) * SR)
        m = int(size * SR)
        u, v = _mid(as_float(x[i : i + m])), _mid(as_float(y[max(0, j) : max(0, j) + m]))
        k = min(len(u), len(v))
        if k < SR // 2 or np.abs(u).max() < 1e-4 or np.abs(v).max() < 1e-4:
            continue
        s, z, r = _lag(u[:k] - u[:k].mean(), v[:k] - v[:k].mean(), 0.7, (-int(reach * SR), int(reach * SR)))
        pts.append((t + size / 2, (i + s - max(0, j)) / SR, z * min(r, 3.0)))
        job.progress(0.7 + 0.28 * (q + 1) / count, "fine alignment")
    drift, offset, spread = 0.0, coarse, None
    good = [q for q in pts if q[2] > 12]
    if good:
        t, o, w = (np.array(v) for v in zip(*good))
        mid = float(np.median(o))
        near = np.abs(o - mid) < max(0.0015, 3 * float(np.median(np.abs(o - mid))))
        t, o, w = t[near], o[near], np.sqrt(w[near])
        if len(t) >= 4 and t.max() - t.min() > 30:
            c = np.polyfit(t, o, 1, w=w)
            r = o - np.polyval(c, t)
            if abs(c[0]) * (t.max() - t.min()) > 3 * float(np.median(np.abs(r))) + 1e-4:
                drift, offset = float(c[0]), float(np.polyval(c, a))
            else:
                offset = float(np.average(o, weights=w))
            spread = float(np.std(o - (np.polyval(c, t) if drift else offset)))
        else:
            offset = float(np.average(o, weights=w))
            spread = float(np.std(o)) if len(o) > 1 else None
    agree = len(good) / max(1, len(pts))
    conf = float(np.clip((sigma - 6) / 14, 0, 1) * 0.5 + np.clip((ratio - 1.05) / 0.8, 0, 1) * 0.3 + agree * 0.2)
    data: dict[str, Any] = {
        "offset": round(offset, 5), "conf": round(conf, 2), "overlap": [round(a, 2), round(b, 2)], "drift_ppm": round(drift * 1e6, 1), "exact": bool(good),
        "meaning": f"time 0 of {other.name} is at {offset:.3f} s of {asset.name}",
    }  # fmt: skip
    if spread is not None:
        data["spread_ms"] = round(spread * 1000, 2)
    if abs(drift) * common > 0.02:
        data["note"] = f"The clocks run apart by {abs(drift) * common * 1000:.0f} ms over the common part. Set the other clip's speed to {1 / (1 + drift):.6f} to stay in sync."
    if conf < 0.4:
        data["note"] = "Weak match: check it by ear. The recordings may not share the same moment, or one is very noisy."
    return Result(data=data, sidecar={**data, "points": [[round(q, 5) for q in r] for r in pts]}, use="Place the other file's clip at (this clip's start - src_in + offset). A negative offset means it started earlier: raise its src_in instead.")


