"""What goes on in a screen recording: where nothing happens, somebody types, scrolls or waits. Op speed_dead_time works from it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.model import Asset
from .registry import Job, P, Result, tool

STEP = 1 / 15  # seconds between two looks
TOUCHED = 14  # grey levels a pixel must change by
SPECK = 0.0002  # share of the picture: isolated changes below it are compression, a caret or a clock
BIG = 0.03  # above it the page itself changes


@dataclass
class Look:
    """What changed since the look before."""

    t: float
    share: float
    shift: float = 0.0  # px the content slid
    where: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))  # changed pixels, only kept for small changes
    old: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    new: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))


def _slid(a: np.ndarray, b: np.ndarray, moved: np.ndarray) -> float:
    """How far the content slid between two looks, 0 when it did something else."""
    import cv2

    ys, xs = np.flatnonzero(moved.any(1)), np.flatnonzero(moved.any(0))
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    if y1 - y0 < 60 or x1 - x0 < 60:
        return 0.0
    p, q = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    (dx, dy), _ = cv2.phaseCorrelate(p.astype(np.float32), q.astype(np.float32), cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F))
    sx, sy = round(dx), round(dy)
    if max(abs(sx), abs(sy)) < 2 or min(abs(sx), abs(sy)) > 2:
        return 0.0
    h, w = p.shape
    if abs(sy) > 0.8 * h or abs(sx) > 0.8 * w:
        return 0.0
    was = p[max(0, -sy) : h - max(0, sy), max(0, -sx) : w - max(0, sx)]
    now = q[max(0, sy) : h - max(0, -sy), max(0, sx) : w - max(0, -sx)]
    still = q[max(0, sy) : h - max(0, -sy), max(0, sx) : w - max(0, -sx)]
    before = p[max(0, sy) : h - max(0, -sy), max(0, sx) : w - max(0, -sx)]
    left = float((cv2.absdiff(was, now) > TOUCHED).mean())
    return float(np.hypot(sx, sy)) if left < 0.5 * float((cv2.absdiff(before, still) > TOUCHED).mean()) else 0.0


def _returns(thumbs: np.ndarray) -> bool:
    """The picture keeps coming back to where it was: a spinner or a shimmer, not progress."""
    n = len(thumbs)
    if n < 12:
        return False
    x = thumbs[:: max(1, n // 120)].reshape(-1, thumbs[0].size).astype(np.float32)
    d = np.sqrt(np.maximum(0, (x**2).sum(1)[:, None] + (x**2).sum(1)[None] - 2 * x @ x.T))
    hits = []
    for i in range(len(x) // 2, len(x)):
        away = np.maximum.accumulate(d[i, :i][::-1])[::-1]  # farthest it was between then and now
        hits.append(float((away / (d[i, :i] + 0.05 * d.max() + 1e-6)).max()))
    return float(np.median(hits)) > 2.5


def _kind(ls: list[Look], w: int) -> str:
    """What a run of small changes is: type, wait, still (a pointer, a caret, noise) or event (something appeared or moves)."""
    ls = [q for q in ls if len(q.where)]
    if not ls:
        return "still"
    cell = max(1, w // 32)
    if len(ls) > 3 and np.median([len(np.unique(q.where // w // cell * 64 + q.where % w // cell)) for q in ls]) > 24:
        return "event"  # changes all over the picture: a film or an animation, nothing to hurry through
    span = ls[-1].t - ls[0].t + STEP
    at, val = np.concatenate([q.where for q in ls]), np.concatenate([q.new for q in ls])
    first = np.concatenate([q.old for q in ls])
    when = np.concatenate([np.full(len(q.where), i) for i, q in enumerate(ls)])
    px, i0, n = np.unique(at, return_index=True, return_counts=True)
    back = np.unique(at[::-1], return_index=True)[1]
    last, t_last = val[::-1][back], when[::-1][back]
    stays = np.abs(last.astype(np.int16) - first[i0]) > TOUCHED
    grown = stays & (n <= 3)
    steps = np.bincount(t_last[grown], minlength=len(ls)) if grown.any() else np.zeros(1, int)
    parts = {int((ls[i].t - ls[0].t) * 2) for i in np.flatnonzero(steps >= 4)}  # half seconds in which something was added for good
    if span >= 1.0 and int((steps >= 4).sum()) >= 4 and int(grown.sum()) >= 40 and len(parts) >= 0.4 * span * 2:
        ys, xs = px[grown] // w, px[grown] % w
        solid = grown.sum() / max(1, (np.ptp(ys) + 1) * (np.ptp(xs) + 1))
        return "wait" if solid > 0.8 and np.ptp(xs) > 4 * np.ptp(ys) else "type"  # a bar that fills up is waiting
    hot = px[n >= max(4.0, 1.5 * span)]  # what keeps changing in the same place
    if span >= 0.8 and len(hot) and sum(np.isin(q.where, hot, assume_unique=True).sum() >= 3 for q in ls) * STEP > 0.5 * span:
        return "wait"
    if stays.sum() < max(12.0, 0.12 * len(px)):
        return "still"  # it came and went without leaving anything: the pointer
    return "event" if max(q.share for q in ls) >= SPECK else "still"


def segments(looks: list[Look], thumbs: np.ndarray, w: int, stop: float) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    """(stretches of one kind, moments when something new appeared)."""
    lab = ["scroll" if q.shift else "big" if q.share >= BIG else "small" if len(q.where) else "none" for q in looks]
    n = len(looks)
    end = [looks[i + 1].t if i + 1 < n else stop for i in range(n)]
    out: list[dict[str, Any]] = []
    events: list[dict[str, float]] = []

    def runs(mark: list[bool], gap: float) -> list[tuple[int, int]]:
        got: list[tuple[int, int]] = []
        for i in np.flatnonzero(mark):
            if got and looks[i].t - looks[got[-1][1]].t <= gap:
                got[-1] = (got[-1][0], int(i))
            else:
                got.append((int(i), int(i)))
        return got

    taken = np.zeros(n, bool)

    def event(i: int, j: int) -> None:
        events.append({"t0": looks[i].t - STEP, "t1": looks[j].t, "share": max(q.share for q in looks[i : j + 1])})

    for i, j in runs([q == "scroll" for q in lab], 0.45):
        taken[i : j + 1] = True
        if looks[j].t - looks[i].t >= 0.5:
            out.append({"t0": looks[i].t - STEP, "t1": looks[j].t, "kind": "scroll"})
        else:
            event(i, j)  # one page sliding over another
    for i, j in runs([q == "big" and not taken[k] for k, q in enumerate(lab)], 0.3):
        if taken[i : j + 1].any():
            j = i + int(np.argmax(taken[i : j + 1])) - 1
        taken[i : j + 1] = True
        if looks[j].t - looks[i].t >= 1.0 and _returns(thumbs[i : j + 1]):
            out.append({"t0": looks[i].t - STEP, "t1": looks[j].t, "kind": "wait"})
        else:
            event(i, j)
    k = 0
    while k < n:  # between them: clusters of small changes, and nothing at all
        if taken[k]:
            k += 1
            continue
        m = k
        while m + 1 < n and not taken[m + 1]:
            m += 1
        free = [k <= q <= m and lab[q] == "small" for q in range(n)]
        t = looks[k].t - STEP
        for i, j in runs(free, 1.0):
            kind = _kind(looks[i : j + 1], w)
            if kind == "event" and looks[j].t - looks[i].t > 1.0:  # several things one after the other
                for a, b in runs([i <= q <= j and free[q] for q in range(n)], 0.3):
                    if _kind(looks[a : b + 1], w) == "event":
                        event(a, b)
            elif kind == "event":
                event(i, j)
            elif kind != "still":
                first, final = i, j
                if kind == "wait":  # a spinner often follows a button that changed, and ends with a page that appears
                    usual = float(np.median([q.share for q in looks[i : j + 1] if len(q.where)]))
                    for a, b in runs([i <= q <= j and looks[q].share > max(5 * SPECK, 6 * usual) for q in range(n)], 0.2):
                        event(a, b)
                        if looks[a].t - looks[i].t < 1.0:
                            first = min(b + 1, j)
                        elif looks[j].t - looks[b].t < 1.0:
                            final = max(first, a - 1)
                a = looks[first].t - STEP
                if a > t + 1e-6:
                    out.append({"t0": t, "t1": a, "kind": "still"})
                out.append({"t0": a, "t1": looks[final].t, "kind": kind})
                t = looks[final].t
        if end[m] > t + 1e-6:
            out.append({"t0": t, "t1": end[m] - (STEP if m + 1 < n else 0), "kind": "still"})
        k = m + 1
    out = [{**q, "t0": round(max(0.0, q["t0"]), 3), "t1": round(q["t1"], 3)} for q in sorted(out, key=lambda q: q["t0"]) if q["t1"] - max(0.0, q["t0"]) > 0.05]
    return out, sorted(({k2: round(max(0.0, v), 5) for k2, v in e.items()} for e in events), key=lambda e: e["t0"])


@tool(
    "screen_activity", "video", "Screen recordings: where nothing happens, somebody types, scrolls or waits for something to load, and when something new appears",
    {"start": P(0.0, 0, None, "Start of the part to look at, seconds in the source"), "end": P(None, desc="End of the part; empty = to the end")},
    returns="stretches with their kind (still, type, scroll, wait) and the moments something new appeared", category="analysis",
)  # fmt: skip
def screen_activity(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    from ._vision_io import Source, span
    from ._vision_util import shrink

    a, b = span(asset, p)
    stop = b if b is not None else asset.duration
    src = Source(asset)
    W, H = src.fit(1280)
    looks: list[Look] = []
    thumbs: list[np.ndarray] = []
    prev: np.ndarray | None = None
    for f in src.frames(a, b, "gray", (W, H), STEP):
        img = f.img
        thumbs.append(shrink(img, 96))
        if prev is None:
            looks.append(Look(f.t, 0.0))
        else:
            m = cv2.absdiff(img, prev) > TOUCHED
            n = int(np.count_nonzero(m))
            q = Look(f.t, n / m.size)
            if q.share > 0.004:
                q.shift = _slid(prev, img, m)
            if n >= 4 and not q.shift and q.share < BIG:
                q.where = np.flatnonzero(m).astype(np.int32)
                q.old, q.new = prev.ravel()[q.where], img.ravel()[q.where]
            looks.append(q)
        prev = img
        job.progress((f.t - a) / max(0.01, stop - a), f"looking at {f.t:.1f} s")
    segs, events = segments(looks, np.array(thumbs), W, stop)
    total: dict[str, float] = {}
    for s in segs:
        total[s["kind"]] = round(total.get(s["kind"], 0.0) + s["t1"] - s["t0"], 2)
    long = [s for s in segs if s["t1"] - s["t0"] >= 1.0]
    return Result(data={"seconds": total, "stretches": long[:60], "events": len(events)}, sidecar={"segments": segs, "events": events, "start": a, "end": stop}, use="op speed_dead_time speeds these stretches up or cuts them.")
