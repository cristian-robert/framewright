"""How a video moves: frozen stretches, speed of speech, first sound, first change. Measured on rendered frames, ten a second, the way the
targets were measured on 107 reference shorts, so the numbers can be compared."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..core import timeline as tl
from ..core.model import Project, Sequence, Word
from ..core.timecode import fmt
from ..media.small import lighten

RATE = 10
WIDTH = 240
STILL, CUT = 1.5, 28.0  # mean change of a 72x128 grey picture between two frames, 0..255
FAINT = 8.0  # when even the strongest hundredth of the picture changes less than this, a background is drifting and nothing happens
SHORT = 60.0
WATCH = 90.0  # longer videos are watched in windows

# Measured on 107 short vertical videos, 26 of them hits, against 20 that were rejected as slow
TARGETS = {"frozen_pct": 15, "longest_still_s": 0.8, "words_per_second": 2.2, "first_sound_s": 0.2, "first_change_s": 0.2}

Add = Callable[..., None]


@dataclass
class Strip:
    """Frames of a sequence, ten a second."""

    light: Project  # plays small copies: cheap to look at again
    t: np.ndarray
    gray: np.ndarray  # n, h, w, uint8
    joins: np.ndarray  # n - 1: whether the next frame is really the next one
    moves: np.ndarray  # n - 1: mean change
    still: np.ndarray  # n - 1

    @property
    def whole(self) -> bool:
        return bool(self.joins.all())

    def near(self, ts: list[float]) -> np.ndarray:
        """The frames closest to these times."""
        return self.gray[np.clip(np.rint(np.asarray(ts) * RATE).astype(int), 0, len(self.gray) - 1)].astype(np.float32)


def _gray(fr: list[np.ndarray]) -> np.ndarray:
    return np.stack([cv2.cvtColor(np.ascontiguousarray(f[..., :3]), cv2.COLOR_RGB2GRAY) for f in fr])


def _change(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.stack([cv2.resize(f, (72, 128), interpolation=cv2.INTER_AREA) for f in g]).astype(np.int16)
    d = np.abs(np.diff(s, axis=0)).reshape(len(s) - 1, -1)
    return d.mean(1), np.percentile(d, 99, axis=1) if len(d) else np.zeros(0)


def _backdrops(seq: Sequence) -> set[str]:
    """Generated backgrounds under other clips. They may move as they like: that is not something happening."""
    out: set[str] = set()
    vids = [t for t in seq.tracks if t.type == "video" and not t.hidden]
    for i, t in enumerate(vids):
        for c in t.clips:
            above = any(q.enabled and q.start < c.end and q.end > c.start and q.kind not in ("captions", "adjustment") for u in vids[i + 1 :] for q in u.clips)
            below = any(q.enabled and q.start < c.end and q.end > c.start for u in vids[:i] for q in u.clips)
            if c.kind == "generator" and c.duration >= 1.5 and above and not below and c.matte is None:
                out.add(c.id)
    return out


def watch(engine: Any, doc: Project, seq: Sequence) -> Strip:
    end = seq.end()
    light = lighten(doc, seq)
    if end <= WATCH:
        ts = np.arange(max(2, int(end * RATE))) / RATE
    else:
        ts = np.concatenate([np.arange(8 * RATE) / RATE + (end - 8) * k / 5 for k in range(6)])
    g = _gray(engine.frames(light, seq.id, ts.tolist(), WIDTH))
    joins = np.abs(np.diff(ts) - 1 / RATE) < 0.02
    seen = g
    if back := _backdrops(seq):
        rest = {c.id for t in seq.tracks for c in t.clips} - back
        seen = _gray(engine.frames(light, seq.id, ts.tolist(), WIDTH, rest))
    moves, top = _change(seen)
    return Strip(light, ts, g, joins, moves, (moves < STILL) | (top < FAINT))


def stills(s: Strip) -> list[tuple[float, float]]:
    """Every stretch in which nothing moves: (start, length)."""
    out, i = [], 0
    while i < len(s.still):
        j = i
        while j < len(s.still) and s.still[j] and s.joins[j]:
            j += 1
        if j > i:
            out.append((float(s.t[i]), (j - i) / RATE))
        i = max(j, i + 1)
    return out


def first_sound(mix: np.ndarray, rate: int) -> float | None:
    """Seconds until something can be heard."""
    hop = rate // 100
    n = len(mix) // hop
    lv = np.sqrt((mix[: n * hop].reshape(n, -1) ** 2).mean(1)) if n else np.zeros(0)
    on = np.flatnonzero(lv > 10 ** (-45 / 20))
    return float(on[0]) / 100 if len(on) else None


def judged(doc: Project, seq: Sequence, platform: str | None) -> bool:
    """Whether the targets for short vertical videos say anything about this one."""
    if any(c.sequence == seq.id for s in doc.sequences.values() for t in s.tracks for c in t.clips):
        return False  # a part of another sequence
    if platform == "app_store":
        return False  # an app is shown at its own pace there
    return not seq.loops and seq.height > seq.width and seq.end() <= SHORT and (platform is not None or seq.width / seq.height < 0.6)


def _on_screen(seq: Sequence, t: float) -> str | None:
    main = tl.main_track(seq)
    return next((c.id for c in main.clips if c.start <= t < c.end), None) if main and main.type == "video" else None


def measure(s: Strip, seq: Sequence, words: list[Word], mix: np.ndarray, rate: int) -> dict[str, Any]:
    end = seq.end()
    real = s.joins
    quiet = stills(s)
    longest = max(quiet, key=lambda q: q[1], default=(0.0, 0.0))
    live = np.flatnonzero(~s.still & real)
    cuts = int(((s.moves > CUT) & real).sum())
    seconds = max(0.1, float(real.sum()) / RATE)
    sound = first_sound(mix, rate)
    out: dict[str, Any] = {
        "frozen_pct": round(100 * float(s.still[real].mean())) if real.any() else 0,
        "longest_still_s": round(longest[1], 1), **({"longest_still_at": fmt(longest[0])} if longest[1] >= 0.3 else {}),
        **({"words_per_second": round(len(words) / end, 2)} if words else {}),
        "first_sound_s": None if sound is None else round(sound, 2),
        "first_change_s": round(float(s.t[live[0]]), 1) if len(live) else None,
        "shots_per_minute": round((cuts + 1) * 60 / seconds, 1),
    }  # fmt: skip
    if not s.whole:
        out["measured_on"] = f"{seconds:.0f} s in 6 places"
    return out


def judge(s: Strip, seq: Sequence, facts: dict[str, Any], words: list[Word], add: Add) -> None:
    """Compare with the measured targets. Every finding says when and what to do."""
    end = seq.end()
    first = facts["first_change_s"]
    if first is None:
        add("warning", f"Nothing moves in this video ({end:.1f}s)", 0.0, _on_screen(seq, 0.0), "add a slow zoom, a cut, or text that arrives")
        return
    late = first > TARGETS["first_change_s"] + 1e-6
    long = [q for q in stills(s) if q[1] > TARGETS["longest_still_s"] + 1e-6 and not (late and q[0] < 0.05)]
    for a, d in sorted(long, key=lambda q: -q[1])[:3]:
        c = _on_screen(seq, a + d / 2)
        last = a + d > end - 0.35
        how = f'cut it at {fmt(a + 0.5)}, or give the hold a slow zoom' if last else f'cut {d - 0.4:.1f}s out of it, or put a zoom, a cut or the next action at {fmt(a + 0.4)}'
        z = f' ({{"op":"zoom","clip":"{c}","start":{a + 0.3 - next(q.start for t in seq.tracks for q in t.clips if q.id == c):.1f},"to":1.2}})' if c else ""
        add("warning" if d >= (1.5 if last else 1.0) else "info", f"{'The end stands' if last else 'The picture stands'} still for {d:.1f}s; short videos that work never rest longer than 0.5 to 0.8s", a, c, how + z)
    if facts["frozen_pct"] > TARGETS["frozen_pct"]:
        spots = ", ".join(f"{fmt(a)} ({d:.1f}s)" for a, d in sorted(sorted(stills(s), key=lambda q: -q[1])[:4]))
        add("warning" if facts["frozen_pct"] >= 40 else "info", f"Nothing moves in {facts['frozen_pct']}% of the video; hits have 1%, good shorts up to 15%, rejected slow ones 41%", None, None, f"the longest rests: {spots}. Shorten them, or add a slow push-in, a punch-in or a new action")
    if late:
        add("warning" if first >= 0.5 else "info", f"The first {first:.1f}s are a still picture; viewers decide in the first second", 0.0, _on_screen(seq, 0.0), "start in the middle of an action: trim the start, or let a zoom or the first text move from frame one")
    sound = facts["first_sound_s"]
    if sound is not None and sound > TARGETS["first_sound_s"] + 0.05:
        add("warning" if sound >= 0.5 else "info", f"The first sound comes after {sound:.2f}s; it should be there within 0.2s", 0.0, None, "move the voice to the start, cut its leading silence, or put a sound on the first movement")
    rate = facts.get("words_per_second")
    if rate is not None and len(words) >= 8 and rate < TARGETS["words_per_second"]:
        gaps = [(b.t0 - a.t1, a) for a, b in zip(words, words[1:]) if b.t0 - a.t1 > 0.35]
        wait = "; ".join(f'{g:.1f}s after "{w.text}" at {fmt(w.t1)}' for g, w in sorted(gaps, key=lambda q: -q[0])[:3])
        quiet = max(0.0, words[0].t0) + max(0.0, end - words[-1].t1)
        what = f"pauses: {wait}. " if wait else ""
        tail = f"{quiet:.1f}s have no words at the start and end. " if quiet > 1.5 else ""
        add("warning" if rate < 1.5 else "info", f"Speech runs at {rate:.1f} words a second; short videos that hold have 2.2 or more", None, None, f"{what}{tail}op remove_silence(min_length=0.3), or op speed with 1.1 on the voice: edits tied to words follow")
