"""How well the end of a loop leads into its start: in the timeline, and in a finished file, where compression adds its own jump."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError

EDGE = 5  # frames on each side of the seam whose quality is judged
STEPS = 9  # frames on each side whose movement is the yardstick


def change(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How different two pictures are, 0..255: on average, and where they differ most (the strongest fiftieth of the picture)."""
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    d = d.mean(2) if d.ndim == 3 else d
    d = cv2.blur(d, (3, 3)).ravel()
    n = max(1, len(d) // 50)
    return float(d.mean()), float(np.partition(d, -n)[-n:].mean())


def seam(end: list[np.ndarray], start: list[np.ndarray]) -> dict[str, Any]:
    """end: the last frames in order, start: the first ones. The step across the seam against the steps on both sides of it."""
    jump = change(end[-1], start[0])
    steps = [change(a, b) for q in (end, start) for a, b in zip(q, q[1:])]
    usual = [float(np.percentile([s[k] for s in steps], 75)) if steps else 0.0 for k in (0, 1)]  # a hard cut nearby is not usual
    even = jump[0] <= max(1.2, 1.6 * usual[0]) and jump[1] <= max(12.0, 1.6 * usual[1])
    return {"jump": round(jump[0], 2), "usual_step": round(usual[0], 2), "strongest_spot": round(jump[1], 1), "usual_spot": round(usual[1], 1), "seam": "not visible" if even else "visible jump"}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    e = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 99.0 if e < 1e-6 else min(99.0, 10 * float(np.log10(255**2 / e)))


def gray_frames(path: str | Path, limit: int = 1800) -> Iterator[np.ndarray]:
    """The frames of a file as brightness, one at a time in presentation order: together they can be many gigabytes."""
    import av

    n = 0
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for f in c.decode(s):
            n += 1
            if n > limit:
                raise UserError(f"{Path(path).name} is longer than {limit} frames", "A loop for a page is 3 to 20 seconds long")
            yield f.reformat(format="gray").to_ndarray()[: f.height, : f.width].copy()
    if n < 4:
        raise UserError(f"{Path(path).name} has only {n} frames")


def detail(f: np.ndarray) -> float:
    return float(np.abs(cv2.Laplacian(f, cv2.CV_16S)).mean())


def measure(path: str | Path, master: str | Path | None = None) -> dict[str, Any]:
    """Facts about the seam of a finished loop. With the master: how much worse than usual the pictures beside the seam are."""
    head: list[np.ndarray] = []
    tail: deque[np.ndarray] = deque(maxlen=STEPS)
    true: list[np.ndarray] = []  # the first and the last frame of the master
    noise: list[float] = []
    n = of = 0
    for a, b in zip_longest(gray_frames(path), gray_frames(master) if master else ()):
        if a is not None:
            n += 1
            tail.append(a)
            if len(head) < STEPS:
                head.append(a)
        if b is not None:
            of += 1
            true = [true[0] if true else b, b]
        if a is not None and b is not None:
            noise.append(psnr(a, b))
    k, m = min(EDGE, n // 2), min(STEPS, n // 2)
    start, end = head[:m], list(tail)[-m:]
    out = {"frames": n, **seam(end, start)}
    if n == of:
        q = np.array(noise)
        out |= {"quality_db": round(float(np.median(q)), 1), "last_frames_db": round(float(q[-k:].mean()), 1), "first_frames_db": round(float(q[:k].mean()), 1), "worst_frame_db": round(float(q.min()), 1)}
        out["added_by_compression"] = round(max(0.0, out["jump"] - change(true[1], true[0])[0]), 2)
    else:
        first, last = (float(np.mean([detail(f) for f in fs])) for fs in (start[:k], end[-k:]))
        out["detail_of_last_frames"] = f"{100 * last / max(1e-6, first):.0f}% of the first ones"
    return out


def check_file(path: str) -> dict[str, Any]:
    """The seam of any video file."""
    r = measure(path)
    fix = None
    if r["seam"] != "not visible":
        fix = "op make_loop on the clip or sequence, then export(preset='landing')"
    elif float(r["detail_of_last_frames"].split("%")[0]) < 88:
        fix = "the last frames are softer than the first: export(preset='landing') encodes across the seam"
    return {**r, **({"fix": fix} if fix else {})}
