"""Loops without a seam: find a place where the picture repeats, or lead the end into the start."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..core import hosts
from ..core import timeline as tl
from ..core.anim import is_animated
from ..core.errors import UserError
from ..core.model import Clip, Sequence, Track, Transition
from ..core.retime import source_span
from ..core.timecode import snap
from ..render.loops import STEPS, change, seam
from . import clips as cl
from .registry import Ed, op

RATE = 10
KINDS = {"dissolve": "crossfade", "motion": "morph_cut"}


def _moving(c: Clip) -> bool:
    """The clip carries movement of its own, which would jump at the seam."""
    t = c.transform
    own = [t.x, t.y, t.scale, t.rotation, c.opacity, *(v for e in c.effects for v in e.params.values()), *([c.view.zoom, c.view.x, c.view.y] if c.view else [])]
    return any(is_animated(v) for v in own) or bool(c.anim_in or c.anim_out or c.anim_loop or c.transition_in or c.transition_out or c.effects or c.masks or c.follow or c.retime.ramp or c.retime.remap)


class Reel:
    """The material of a clip as pictures, from lo to hi in clip seconds (0 = its present start)."""

    def __init__(self, ed: Ed, c: Clip, lo: float, hi: float):
        from ..media.small import lighten

        n = c.model_copy(deep=True)
        v = c.retime.speed
        n.start, n.src_in, n.duration = 0.0, max(0.0, c.src_in + lo * v), hi - lo
        n.transition_in = n.transition_out = None
        s = Sequence(id="_loop", width=ed.seq.width, height=ed.seq.height, fps=ed.fps, background=ed.seq.background, tracks=[Track(id="v1", clips=[n])])
        doc = ed.doc.model_copy(update={"sequences": {**ed.doc.sequences, "_loop": s}})
        self.ed, self.doc, self.lo, self.hi = ed, lighten(doc, s), lo, hi

    def at(self, ts: list[float], width: int = 200) -> list[np.ndarray]:
        assert self.ed.grab
        return [np.ascontiguousarray(f[..., :3]) for f in self.ed.grab(self.doc, "_loop", [min(max(0.0, t - self.lo), self.hi - self.lo - 0.5 / self.ed.fps) for t in ts], width)]


def _tiny(fr: list[np.ndarray]) -> np.ndarray:
    w = 64
    h = max(8, round(w * fr[0].shape[0] / fr[0].shape[1]))
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in fr]).astype(np.float32)


def _far(a: np.ndarray, b: np.ndarray) -> float:
    """Distance of two pictures: small changes everywhere and strong ones in one spot both count."""
    m, p = change(a, b)
    return m + p / 8


def _life(x: np.ndarray) -> np.ndarray:
    """How much has moved up to each frame, so the loop can be taken where something happens."""
    return np.concatenate([[0.0], np.cumsum([min(12.0, _far(a, b)) for a, b in zip(x, x[1:])])])


def _same_place(x: np.ndarray, size: range, limit: float) -> tuple[float, int, int] | None:
    """Two moments (start, end) that look alike and move alike. Of several that are alike enough, those with the most happening between."""
    found: list[tuple[float, int, int]] = []
    small = x.mean(3).reshape(len(x), -1)
    for d in size:
        a = np.arange(1, len(x) - d)
        if not len(a):
            continue
        rough = np.abs(small[a] - small[a + d]).mean(1) + np.abs(small[a - 1] - small[a + d - 1]).mean(1)
        for i in a[np.argsort(rough)[:12]]:
            found.append((max(_far(x[i], x[i + d]), _far(x[i - 1], x[i + d - 1])), int(i), int(i + d)))
    if not found:
        return None
    good = [f for f in found if f[0] <= limit]
    life = _life(x)
    return max(good, key=lambda f: life[f[2]] - life[f[1]] + 0.01 * (f[2] - f[1])) if good else min(found)


def _bends(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether following the movement brings one picture onto the other, so that a blend along it shows no double image."""
    p, q = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in (a, b))
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(p, q, None)
    h, w = p.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    back = cv2.remap(b, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    before, after = _far(a, b), _far(a, back)
    return after < 0.45 * before and float(np.hypot(flow[..., 0], flow[..., 1]).max()) < 0.12 * w


@op("smart")
def make_loop(ed: Ed, clip: str | None = None, duration: Any = None, method: str = "auto", blend: float | None = None) -> dict[str, Any]:
    """Turn a clip, or without clip the whole sequence, into a loop whose last frame leads into its first. method: cut = a start and an end
    that look and move alike, nothing is blended; dissolve = the last moments fade into what comes just before the start; motion = the same
    along the movement, for shots that differ only a little; any transition id; auto takes the first of these that works and says why.
    duration: length of the loop (default as long as the material allows). blend: seconds of overlap (0.6). Material beside the clip is
    used where needed. A sequence of several clips becomes one nested clip. The seam is measured on the finished frames."""
    if ed.grab is None:
        raise UserError("make_loop has to look at the pictures, and there is no renderer here")
    if clip is None:
        shown = [(t, c) for t in ed.seq.tracks for c in t.clips if c.enabled]
        if not shown:
            raise UserError("The sequence is empty")
        clip = shown[0][1].id if len(shown) == 1 else ""
    if not clip or _moving(ed.find(clip)[1]) or len(hosts.family(ed.seq, [ed.find(clip)[1].id])) > 1:
        from .structure import nest

        clip = str(nest(ed, clip or "all", name="Loop content")["clip"])
    tr, c = ed.find(clip)
    if c.kind not in ("video", "sequence"):
        raise UserError(f"{c.id} is a {c.kind} clip; a loop is made from a video or a sequence", "Without clip the whole sequence is taken")
    if c.retime.reverse or c.retime.freeze is not None or c.retime.loop:
        raise UserError(f"{c.id} is reversed, frozen or already repeating", "Set it to normal playing first")
    fps, h = ed.fps, 1 / ed.fps
    head, tail = _spare(ed, c)
    want = snap(ed.length(duration, c.start, c.duration), fps) if duration is not None else None
    if want is not None and want < 0.5:
        raise UserError("A loop needs at least 0.5 s")
    lap = snap(blend if blend is not None else min(0.6, 0.12 * (want or c.duration)), fps)
    if not 2 * h <= lap <= 0.5 * (want or c.duration):
        raise UserError(f"blend={lap:g} does not fit a loop of {want or c.duration:.2f}s", "Use 0.2 to 1 second, at most half of the loop")
    need = max(0.0, (want or 0.0) + lap + 0.2 - c.duration)  # reach beside the clip only for what is missing
    hi = c.duration + min(tail, need)
    lo = -min(head, max(0.0, need - (hi - c.duration)))
    if hi - lo > 90:
        raise UserError(f"{c.id} is {hi - lo:.0f}s long", "Trim it to the part that should repeat, at most 90 s")
    if want is not None and hi - lo < want - h:
        raise UserError(f"There are only {hi - lo:.2f}s of material for a loop of {want:.2f}s", "Ask for a shorter one, or slow the clip down first")
    reel = Reel(ed, c, lo, hi)
    n = int((hi - lo) * RATE + 1e-6)
    x = _tiny(reel.at([lo + i / RATE for i in range(n)]))
    step = float(np.median([_far(a, b) for a, b in zip(x, x[1:])])) if n > 1 else 0.0
    limit = max(2.0, min(6.0, 1.2 * step))
    known = method in ("auto", "cut", *KINDS)
    if not known:
        from ..render.registry import registry

        registry().get("transition", method)
    why = ""
    found: tuple[float, float, float] | None = None  # distance, start, end
    if method in ("auto", "cut"):
        sizes = range(max(5, round((want - 0.05 * want) * RATE)), min(n - 1, round((want + 0.05 * want) * RATE)) + 1) if want else range(max(5, n // 2), n - 1)
        got = _same_place(x, sizes, limit)
        if got and (got[0] <= 1.6 * limit or method == "cut"):
            found = _exact(reel, lo + got[1] / RATE, lo + got[2] / RATE, lo, hi, h)
        near = found[0] if found else got[0] if got else None
        life = _life(x)
        dull = got is not None and (life[got[2]] - life[got[1]]) / (got[2] - got[1]) < 0.4 * life[-1] / len(x)
        if method == "auto" and found and found[0] <= limit and dull:
            why, found = "the moments that look alike have hardly anything happening between them", None
        elif method == "auto" and (found is None or found[0] > limit):
            why = "no two moments look alike" + (f" (the nearest pair differs by {near:.1f}, up to {limit:.1f} passes for the same)" if near is not None else "")
            found = None
        elif found is None:
            raise UserError("The clip is too short to look for a cut point", "Give a longer clip or a shorter duration, or use method='dissolve'")
    c = ed.find(c.id)[1]
    v = c.retime.speed
    if found:
        dist, a, b = found
        used = "cut"
        size = snap(b - a, fps)
        parts = [_place(ed, tr, c, a, size, v)]
        why = f"start and end differ by {dist:.1f}, neighbouring moments by {step:.1f}"
        lap = 0.0
    else:
        size = want if want is not None else snap(hi - lo - lap - 0.5 * h, fps)
        a = _calm(x, lo, hi, size, lap)
        used = method
        if method == "auto":
            p, q = reel.at([a + size - lap / 2, a - lap / 2], 320)
            used = "motion" if _bends(p, q) else "dissolve"
        first = _place(ed, tr, c, a, size, v)
        one, two = tl.split_clip(ed.find(first)[1], ed.find(first)[1].start + size - lap, fps)
        two.src_in = round(max(0.0, one.src_in - lap * v), 6)
        two.transition_in = Transition(type=KINDS.get(used, used), duration=lap, align=0.0, ease="in_out_sine" if used in KINDS else "linear")
        i = next(k for k, z in enumerate(tr.clips) if z.id == first)
        tr.clips[i : i + 1] = [one, two]
        parts = [one.id, two.id]
    ed.touched += parts
    ed.seq.loops = True
    out: dict[str, Any] = {"clips": parts, "length": round(size, 3), "method": used, **({"blend": lap} if lap else {}), "from": round(a, 2), "why": why or "as asked"}
    whole = len([1 for t in ed.seq.tracks for z in t.clips if z.enabled]) == len(parts)
    if whole:
        out["seam"] = look(ed.grab, ed.doc, ed.seq)
        if out["seam"]["seam"] != "not visible":
            ed.warn("The seam still shows: try another part of the clip, a longer blend, or method='dissolve'")
    else:
        ed.warn("Other clips play in this sequence too; the seam is only even where they repeat as well. Without clip= everything becomes one loop")
    return out


def _spare(ed: Ed, c: Clip) -> tuple[float, float]:
    """Unused material before and after the clip, in clip seconds."""
    if c.kind == "sequence":
        return c.src_in / c.retime.speed, max(0.0, (ed.doc.seq(c.sequence).end() - c.src_in - source_span(c)) / c.retime.speed)
    return tl.handles(ed.doc, c)


def _exact(reel: Reel, a: float, b: float, lo: float, hi: float, h: float) -> tuple[float, float, float]:
    """The best pair of frames around a pair of tenths of a second."""
    k = int(0.12 / h)
    aa = sorted({round(t, 6) for i in range(-k, k + 1) if lo + h <= (t := snap(a, 1 / h) + i * h)})
    bb = sorted({round(t, 6) for i in range(-k, k + 1) if (t := snap(b, 1 / h) + i * h) <= hi - 0.5 * h})
    want = sorted({round(t, 6) for q in (aa, bb) for t in (*q, *(z - h for z in q))})
    pic = dict(zip(want, reel.at(want, 240)))
    return min((max(_far(pic[p], pic[q]), _far(pic[round(p - h, 6)], pic[round(q - h, 6)])), p, q) for p in aa for q in bb)


def _calm(x: np.ndarray, lo: float, hi: float, size: float, lap: float) -> float:
    """Where the two parts that are laid over each other differ little and much happens in between."""
    first, last = lo + lap, hi - size
    if last <= first:
        return max(first, last) if last > lo else first
    k = max(1, round(lap * RATE))
    tries: list[tuple[float, float, float]] = []
    life = _life(x)
    for i in range(int((last - first) * RATE) + 1):
        a = first + i / RATE
        p, q = round((a - lap - lo) * RATE), round((a + size - lap - lo) * RATE)
        span = [j for j in range(k + 1) if 0 <= p + j < len(x) and 0 <= q + j < len(x)]
        if span:
            tries.append((float(np.mean([_far(x[p + j], x[q + j]) for j in span])), a, float(life[min(q + k, len(x) - 1)] - life[p + k])))
    least = min(t[0] for t in tries)
    return max((t for t in tries if t[0] <= 1.25 * least + 1), key=lambda t: t[2])[1]


def _place(ed: Ed, tr: Track, c: Clip, a: float, size: float, v: float) -> str:
    """The clip shows its material from a, for this long; what follows on the main track moves along."""
    c.src_in = round(max(0.0, c.src_in + a * v), 6)
    cl._retimed(ed, tr, c, c.model_copy(deep=True), size, None)
    return c.id


def look(grab: Any, doc: Any, seq: Sequence) -> dict[str, Any]:
    """The seam of a sequence, on rendered frames."""
    h, end = 1 / seq.fps, seq.end()
    k = min(STEPS, max(1, int(end / h / 2)))
    ts = [end - (k - i) * h for i in range(k)] + [i * h for i in range(k)]
    fr = [np.ascontiguousarray(f[..., :3]) for f in grab(doc, seq.id, [t + h * 0.01 for t in ts], 480)]
    return seam(fr[:k], fr[k:])
