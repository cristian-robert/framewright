"""Signs that an edit broke something: speech cut off, scraps of sound, texts printed over each other, slivers of shots, empty moments."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.model import Clip, Project, Sequence, Track
from ..core.retime import is_plain
from ..core.timecode import fmt
from .pace import RATE, Add, Strip

OPEN = re.compile(r"[.?!…][\"”»')]*$")


def _sounding(doc: Project, seq: Sequence) -> Iterator[tuple[Track, Clip]]:
    solo = any(t.solo for t in seq.tracks)
    for t in seq.tracks:
        if t.muted or (solo and not t.solo):
            continue
        for c in t.clips:
            if c.enabled and not c.audio.mute and c.kind in ("video", "audio") and c.asset in doc.assets:
                yield t, c


def _heard_range(c: Clip) -> tuple[float, float]:
    lo, hi = tl.source_range(c)
    return (lo - c.audio.lead, hi + c.audio.tail) if is_plain(c.retime) else (lo, hi)


def _quote(ws: list[dict[str, Any]], n: int = 6) -> str:
    return " ".join(w["text"] for w in ws[:n]) + (" ..." if len(ws) > n else "")


def speech(doc: Project, seq: Sequence, add: Add) -> set[str]:
    """Voice lines that say less than was recorded, against the words of the recording."""
    flagged: set[str] = set()
    used: dict[str, set[int]] = {}
    clips = list(_sounding(doc, seq))
    for _, c in clips:
        t = tx.load(doc, c.asset or "")
        if t:
            lo, hi = _heard_range(c)
            used.setdefault(c.asset or "", set()).update(n for n, w in enumerate(t["words"]) if min(w["t1"], hi) - max(w["t0"], lo) > 0.6 * (w["t1"] - w["t0"]))
    for tr, c in clips:
        a = doc.assets[c.asset or ""]
        t = tx.load(doc, a.id)
        if not t or not t["words"] or c.retime.freeze is not None or c.retime.loop:
            continue
        ws, all_used = t["words"], used[a.id]
        lo, hi = _heard_range(c)
        mine = [n for n, w in enumerate(ws) if min(w["t1"], hi) - max(w["t0"], lo) > 0.6 * (w["t1"] - w["t0"])]
        line = tr.type == "audio" and bool({"voice", "tts"} & {*a.tags})  # recorded or made to be heard as a whole
        if not mine:
            if line and len(all_used) < len(ws):
                flagged.add(c.id)
                add("error", f'A voice line is cut to {c.duration:.2f}s: none of its {len(ws)} words is heard ("{_quote(ws)}")', c.start, c.id, f"op trim with src_in={max(0.0, ws[0]['t0'] - 0.05):.2f}, src_out={min(a.duration, ws[-1]['t1'] + 0.1):.2f} brings it back, or remove it")
            continue
        nxt = tl.next_clip(tr, c, seq.fps) or next((q for q in sorted(tr.clips, key=lambda q: q.start) if q.start >= c.end and q.start - c.end < 0.3), None)
        goes_on = nxt is not None and nxt.asset == c.asset  # words were taken out on purpose
        last = mine[-1]
        rest = [n for n in range(last + 1, len(ws)) if n not in all_used]
        if rest and rest[0] == last + 1 and not goes_on and not OPEN.search(ws[last]["text"]):
            gap = ws[last + 1]["t0"] - ws[last]["t1"]
            tight = hi - ws[last]["t1"] < 0.12 and gap < 0.15
            if line and gap < 0.6 or tight:
                to = next((n for n in rest if OPEN.search(ws[n]["text"])), rest[-1])
                flagged.add(c.id)
                add("warning" if line else "info", f'Speech stops in the middle of a sentence: after "{_quote(ws[max(0, last - 2) : last + 1])}" the words "{_quote(ws[last + 1 : to + 1])}" are missing', c.end, c.id, f"op trim with src_out={min(a.duration, ws[to]['t1'] + 0.1):.2f}, or end after a full sentence")
        first = mine[0]
        prev = tl.prev_clip(tr, c, seq.fps)
        lost = [n for n in range(first) if n not in all_used]
        if line and lost and lost[-1] == first - 1 and not OPEN.search(ws[first - 1]["text"]) and not (prev and prev.asset == c.asset):
            flagged.add(c.id)
            add("warning", f'The start of a voice line is cut off: "{_quote([ws[n] for n in lost])}" is missing before "{_quote(ws[first : first + 3])}"', c.start, c.id, f"op trim with src_in={max(0.0, ws[lost[0]]['t0'] - 0.05):.2f}")
    return flagged


def scraps(doc: Project, seq: Sequence, add: Add, known: set[str]) -> None:
    """A few hundredths of a much longer sound: what a cut or a trim left behind."""
    for tr, c in _sounding(doc, seq):
        a = doc.assets[c.asset or ""]
        if tr.type != "audio" or c.id in known or c.duration > 0.12 or c.retime.loop or a.duration < max(4 * c.duration, c.duration + 0.25):
            continue
        near = (tl.prev_clip(tr, c, seq.fps), tl.next_clip(tr, c, seq.fps))
        if any(q is not None and q.asset == c.asset for q in near):
            continue
        add("warning", f"Leftover of a sound: {c.duration:.2f}s of {a.name[:40]}, which is {a.duration:.1f}s long", c.start, c.id, "op remove, or op trim to its real length")


def slivers(seq: Sequence, add: Add) -> None:
    """A shot that is over before it is seen, between shots of ordinary length."""
    from ..ops.words import _rolls

    main = tl.main_track(seq)
    if main is None or main.type != "video":
        return
    shots: list[list[Clip]] = []
    for c in sorted((c for c in main.clips if c.enabled and c.kind in ("video", "image", "sequence", "html")), key=lambda c: c.start):
        if shots and _rolls(shots[-1][-1], c) and abs(shots[-1][-1].end - c.start) < 1.5 / seq.fps:
            shots[-1].append(c)  # one shot, cut inside: nobody sees that
        else:
            shots.append([c])
    size = [q[-1].end - q[0].start for q in shots]
    for i in range(1, len(shots) - 1):
        d, near = size[i], min(size[i - 1], size[i + 1])
        c = shots[i][0]
        if 4 / seq.fps <= d < 0.4 and near >= 0.8 and d < 0.25 * near and c.retime.freeze is None:
            add("warning" if d < 0.25 else "info", f"A shot of {d:.2f}s between shots of {size[i - 1]:.1f}s and {size[i + 1]:.1f}s: too short to be seen", c.start, c.id, "make it 0.7s or longer, or remove it with ripple=true")


# --------------------------------------------------------------------------- texts over each other


def bands(on: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The lines of a text: y0, y1, x0, x1 of each run of rows with ink."""
    rows = np.flatnonzero(np.diff(np.concatenate([[0], on.any(1).astype(np.int8), [0]])))
    out = []
    for a, b in zip(rows[::2], rows[1::2]):
        xs = np.flatnonzero(on[a:b].any(0))
        if b - a >= 4:
            out.append((int(a), int(b), int(xs[0]), int(xs[-1]) + 1))
    return out


def _collide(a: np.ndarray, b: np.ndarray) -> bool:
    """Letters of one text stand in the letters of the other. Lines that are only set close do not count."""
    if float((a & b).sum()) < 0.004 * max(60, min(int(a.sum()), int(b.sum()))):
        return False
    for y0, y1, x0, x1 in bands(a):
        for v0, v1, u0, u1 in bands(b):
            if min(y1, v1) - max(y0, v0) > 0.05 * min(y1 - y0, v1 - v0) and min(x1, u1) - max(x0, u0) > 0:
                return True
    return False


def _says(c: Clip) -> str:
    return "captions" if c.kind == "captions" else f'"{(c.text.text if c.text else "").splitlines()[0][:32] if c.text and c.text.text else c.name}"'


def texts(engine: Any, light: Project, seq: Sequence, add: Add) -> None:
    """Texts that lie on top of each other while both can be read."""
    cs = [c for t in seq.tracks if t.type == "video" and not t.hidden for c in t.clips if c.enabled and c.kind in ("text", "captions") and (c.kind == "captions" or (c.text and c.text.text.strip()))]
    pairs = []
    for i, a in enumerate(cs):
        for b in cs[i + 1 :]:
            lo, hi = max(a.start, b.start), min(a.end, b.end)
            twin = a.text and b.text and a.text.text == b.text.text
            if hi - lo >= 0.3 and not (a.group and a.group == b.group) and not twin and a.kind + b.kind != "captionscaptions":
                n = 6 if "captions" in (a.kind, b.kind) else 3
                pairs.append((a, b, [lo + (hi - lo) * (k + 1) / (n + 1) for k in range(n)]))
    if not pairs:
        return
    need: dict[str, set[float]] = {}
    for a, b, ts in pairs[:60]:
        for c in (a, b):
            need.setdefault(c.id, set()).update(round(t, 3) for t in ts)
    ink: dict[tuple[str, float], np.ndarray] = {}
    for cid, ts in need.items():
        order = sorted(ts)
        for t, f in zip(order, engine.frames(light, seq.id, order, 540, {cid}, transparent=True)):
            ink[cid, t] = f[..., 3] > 110
    for a, b, ts in pairs[:60]:
        hit = [t for t in ts if _collide(ink[a.id, round(t, 3)], ink[b.id, round(t, 3)])]
        if len(hit) < (1 if len(ts) > 3 else 2):
            continue
        big = max(_height(a, seq), _height(b, seq)) > 3 * max(1.0, min(_height(a, seq), _height(b, seq)))
        wraps = next((c for c in (a, b) if c.text and len(bands(ink[c.id, round(hit[0], 3)])) > len(c.text.text.splitlines())), None)
        how = f"{_says(wraps)} breaks into several lines: a smaller size, or max_width=null; or " if wraps else ""
        add("info" if big else "warning", f"Two texts are printed over each other: {_says(a)} and {_says(b)}", hit[0], b.id if b.kind == "text" else a.id, f"{how}move one, or end the first at {fmt(max(a.start, b.start))}")


def _height(c: Clip, seq: Sequence) -> float:
    return float(c.text.size) if c.text and isinstance(c.text.size, (int, float)) else min(seq.width, seq.height) * 0.06


# --------------------------------------------------------------------------- empty moments


def _detail(g: np.ndarray) -> np.ndarray:
    """Share of the picture that is an edge of something."""
    out = []
    for f in g:
        x = cv2.Sobel(f, cv2.CV_16S, 1, 0), cv2.Sobel(f, cv2.CV_16S, 0, 1)
        out.append(float(((np.abs(x[0]) + np.abs(x[1])) > 60).mean()))
    return np.asarray(out)


def _softened(seq: Sequence, t: float) -> bool:
    """A transition or a fade is under way: an empty moment is part of it."""
    for tr in seq.tracks:
        if tr.type != "video":
            continue
        for c in tr.clips:
            q = c.transition_in
            if q and c.start - q.duration * q.align - 0.06 <= t <= c.start + q.duration * (1 - q.align) + 0.06:
                return True
            q = c.transition_out
            if q and c.end - q.duration - 0.06 <= t <= c.end + 0.06:
                return True
    return False


def empties(s: Strip, seq: Sequence, add: Add) -> None:
    """For a moment there is only background: the old scene is gone and the new one is not there yet."""
    d = _detail(s.gray)
    n, i = len(d), 0
    while i < n:
        lo, hi = d[max(0, i - 12) : i], None
        if len(lo) < 3 or not s.joins[max(0, i - 3) : i].all():
            i += 1
            continue
        before = float(np.median(lo[-8:]))
        j = i
        while j < n and d[j] < 0.15 * before and (j == i or s.joins[j - 1]):
            j += 1
        hi = d[j : j + 8]
        if j > i and before > 0.012 and j - i <= 12 and len(hi) >= 3 and d[i:j].max() < 0.15 * min(before, float(np.median(hi))):
            at = float(s.t[i])
            if not any(_softened(seq, float(t)) for t in s.t[i:j]):
                black = s.gray[i:j].max() < 28
                long = (j - i) / RATE
                add("warning" if j - i >= 2 or black else "info", f"{'Black' if black else 'Almost nothing on screen'} for about {long:.1f}s between two scenes", at, None, "let the next scene start earlier, or the one before stay longer (op trim, op close_gaps)")
        i = max(j, i + 1)


def run(engine: Any, doc: Project, seq: Sequence, strip: Strip | None, add: Add) -> None:
    known = speech(doc, seq, add)
    scraps(doc, seq, add, known)
    slivers(seq, add)
    if strip is not None:
        texts(engine, strip.light, seq, add)
        empties(strip, seq, add)
