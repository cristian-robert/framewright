"""Music from a description, made on this Mac by ACE-Step 1.5.

Switched off until its use of memory has been validated. The one switch is ON below:
set FRAMEWRIGHT_MUSIC=1 to try it, and make "1" the default to turn it on for good. While it is off, nothing lists or offers it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ..audio.source import SR, write_wav
from ..core.errors import UserError
from ..core.model import Asset
from . import _music_ace as ace
from .registry import Job, NewAsset, P, Result, check_params, get, tool

ON = os.environ.get("FRAMEWRIGHT_MUSIC", "0") == "1"
METERS = {"4/4": 4, "3/4": 3, "2/4": 2, "6/8": 6}


def _levels(x: np.ndarray) -> dict[str, Any]:
    """Loudness, peaks, clipped samples and silence, measured on the finished sound."""
    from ..audio.engine import measure

    m = measure(x)
    hop = SR // 20
    lv = np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop, 2) ** 2).mean((1, 2)))
    quiet = lv < 10 ** (-55 / 20)
    run = longest = 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    return {"lufs": m["lufs"], "true_peak_db": m["true_peak_db"], "clipped_samples": int((np.abs(x) >= 0.999).sum()), "silence_seconds": round(float(quiet.sum()) / 20, 2), "longest_silence": round(longest / 20, 2)}


def ends_at(x: np.ndarray) -> float:
    """The second at which the music is over: after it nothing comes within 35 dB of its loud parts."""
    hop = SR // 20
    lv = 20 * np.log10(np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop, 2) ** 2).mean((1, 2))) + 1e-9)
    on = np.flatnonzero(lv > np.percentile(lv, 80) - 35)
    return float(on[-1] + 1) / 20 if len(on) else 0.0


def ending(take: Callable[[float], np.ndarray], seconds: float, tries: int) -> tuple[np.ndarray, str]:
    """A piece that ends when ``seconds`` are over. The model closes a piece 1 to 6 seconds before the end of the length it is given, so it is
    given a little more, and that is corrected by what came out. When no take ends in time, the best one that goes on is faded out."""
    room, best = seconds + 3, None
    for _ in range(tries):
        x = take(room)
        late = ends_at(x) - seconds
        closed = late <= 0.1 and ends_at(x) < room - 0.1  # still sounding when its own length is over is no ending
        cost = -late if closed else 0.8 + 0.02 * abs(late)  # a second of silence is worse than a fade
        if best is None or cost < best[0]:
            best = (cost, late, closed, x)
        if closed and late > -0.6:
            break
        room = max(seconds, room - late - 0.2) if closed or late > 0.1 else room + 2
    assert best is not None
    _, late, closed, x = best
    x = x[: round(seconds * SR)].copy()
    if closed:
        n = round(0.02 * SR)
        x[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
        return x, f"its own ending, {max(0.0, -late):.1f} s before the end" if late < -0.6 else "its own ending"
    n = round(min(2.5, 0.15 * seconds) * SR)
    x[-n:] *= (np.cos(np.linspace(0, np.pi, n, dtype=np.float32)) * 0.5 + 0.5)[:, None]
    return x, f"faded out over the last {n / SR:.1f} s, because the music went on"


def _tempo(job: Job, path: str) -> dict[str, Any]:
    """The beats a listener would tap, from the beat tracker."""
    from ..media.probe import probe

    t = get("beat_detect")
    r = t.fn(Job(out=job.out, is_cancelled=job.is_cancelled), probe(path), check_params(t, {"sections": False}))
    return {"bpm": r.data.get("bpm"), "beats": r.sidecar["beats"], "key": (r.data.get("key") or {}).get("key")}


_listed = tool("music_generate", "none", "Make a track from a description in words (style, instruments, mood), on this Mac, free for commercial use", {
    "prompt": P("", desc="What it should sound like, in English: genre, instruments, mood, energy. 'warm lo-fi hip hop, Rhodes piano, soft drums, relaxed'"),
    "duration": P(30.0, 5, 590, "Seconds; exact, and the music comes to its end there", "s"),
    "bpm": P(None, desc="Tempo, 40 to 220; empty = what suits the style. Set it when cuts should land on beats"),
    "key": P(None, desc="For example 'C major' or 'F# minor'; empty = free. A wish, not always kept"),
    "meter": P("4/4", options=list(METERS)),
    "seed": P(1, 0, 2**31 - 1, "Another number gives another piece from the same words"),
    "loop": P(False, desc="Make it run seamlessly from its end into its beginning; the length becomes whole bars. For op music(loop=true), websites, games"),
    "lyrics": P(None, desc="Words to sing, with [verse] and [chorus] lines; empty = instrumental"),
    "loudness": P(-16.0, -30, -9, "Target loudness; peaks stay under -1 dB", "LUFS"),
}, returns="audio asset with its measured loudness, peaks, silence and tempo", models=tuple(ace._music_models.FILES), category="generate")  # fmt: skip


def music_generate(job: Job, asset: Asset | None, p: dict[str, Any]) -> Result:
    del asset
    try:
        return _generate(job, p)
    finally:
        ace.release()


if ON:
    _listed(music_generate)


def _generate(job: Job, p: dict[str, Any]) -> Result:
    words = " ".join(str(p["prompt"]).split())
    if not words:
        raise UserError("music_generate needs a prompt", "Describe the style, for example prompt='uplifting indie pop, bright guitars, claps, optimistic'")
    bpm = round(float(p["bpm"])) if p["bpm"] else None
    if bpm is not None and not 40 <= bpm <= 220:
        raise UserError(f"bpm {bpm} is outside 40..220")
    key = str(p["key"]).strip() if p["key"] else None
    if key and not re.fullmatch(r"[A-Ga-g][#b♯♭]? ?(major|minor|maj|min|m)?", key):
        raise UserError(f"{key!r} is not a key", "For example 'C major', 'F# minor'")
    seconds, seed, loop, beats = float(p["duration"]), int(p["seed"]), bool(p["loop"]), METERS[p["meter"]]
    lyrics = str(p["lyrics"] or "").strip()
    language = "unknown"
    if lyrics:
        from ._speech_text import guess_language

        language = guess_language(re.sub(r"\[[^\]]*\]", " ", lyrics))[0]
        if loop:
            raise UserError("A loop cannot have lyrics", "Leave one of the two out")
    ace.fetch(lambda f, m: job.progress(0.05 * f, m))
    kw: dict[str, Any] = {"key": key, "meter": p["meter"], "lyrics": lyrics, "language": language}

    def tell(f: float, m: str) -> None:
        job.progress(0.05 + 0.85 * f, m)

    if loop and bpm is None:  # whole bars need a tempo: take the one the model chooses for these words
        x = ace.make(words, 24.0, seed, tell, **kw)
        bpm = round(_tempo(job, write_wav(job.file("try.wav"), x))["bpm"] or 100)
    bars = 0
    if loop and bpm:
        bar = beats * 60 / bpm * (0.5 if p["meter"] == "6/8" else 1)
        bars = max(round(seconds / bar), int(np.ceil(5 / bar)))
        seconds = round(bars * bar * ace.FPS) / ace.FPS  # the model works in steps of 1/25 s, and a loop has to end on one
    if loop:
        x, end = ace.make(words, seconds, seed, tell, bpm=bpm, loop=True, **kw), ""
    else:
        x, end = ending(lambda s: ace.make(words, min(600.0, s), seed, tell, bpm=bpm, **kw), seconds, 4 if seconds <= 120 else 2)
    m = _levels(x)
    if m["lufs"] < -45 or m["longest_silence"] > max(3.0, 0.3 * seconds):
        raise UserError("The model wrote almost nothing but silence for these words", "Try another seed, or describe instruments and rhythm more concretely")
    gain = min(float(p["loudness"]) - m["lufs"], -1.0 - m["true_peak_db"])
    x = x * 10 ** (gain / 20)
    m = _levels(x)
    f = write_wav(job.file("music.wav"), x)
    job.progress(0.95, "measuring the tempo")
    t = _tempo(job, f)
    data = {"seconds": round(len(x) / SR, 3), "bpm": t["bpm"], "key": t["key"], "beats": len(t["beats"]), **m, **({"ending": end} if end else {}), "seed": seed}
    if loop:
        data["loop"] = f"{bars} bars at {bpm} bpm; repeats without a gap"
    if bpm and t["bpm"] and min(abs(t["bpm"] * k / bpm - 1) for k in (0.5, 1, 2)) > 0.03:
        data["note"] = f"It was asked for {bpm} bpm and came out at {t['bpm']}; another seed may keep closer"
    return Result(data=data, assets=[NewAsset(f, f"Music: {words[:50]}", "music")], use="edit op music lays it under the video and ducks it; run beat_detect on it for beat_sync. Listen before you publish: only a person can judge whether it fits.")
