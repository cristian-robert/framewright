"""Take the recorded mouse pointer out of a screen recording. What it covers is taken from the moment before it came or after it left."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from ._vision_io import Source

RING = 7  # px around the pointer that tell whether the page changed


@dataclass
class _Stay:
    """Frames with the pointer in one place and the same page around it."""

    box: tuple[int, int, int, int]
    ring: np.ndarray
    frames: list[int]
    past: np.ndarray | None
    patch: np.ndarray
    left: np.ndarray  # pixels not seen yet after the pointer moved on
    good: bool = False
    guess: np.ndarray | None = None  # the older page, repainted the way its surroundings changed


def _boxes(src: Source, seen: list[tuple[float, float, float, float, float]]) -> Callable[[float], tuple[int, int, int, int] | None]:
    """Pointer box in source pixels at a time, with room for its shadow. ``seen``: t, x, y, w, h as shares of the picture."""
    v = np.array(seen)
    w, h = src.size
    side = np.array([w, h, w, h])

    def at(t: float) -> tuple[int, int, int, int] | None:
        i = int(np.searchsorted(v[:, 0], t))
        a, b = v[max(0, i - 1)], v[min(len(v) - 1, i)]
        if min(abs(a[0] - t), abs(b[0] - t)) > 1.0:
            return None
        if len(v) > 2 and not v[0, 0] <= t <= v[-1, 0]:  # just before it was first noticed it came from further back
            a, b = (v[0], v[2]) if t < v[0, 0] else (v[-3], v[-1])
            k = float(np.clip((t - a[0]) / max(1e-3, b[0] - a[0]), -4, 5))
        else:
            k = 0.0 if b[0] <= a[0] else float(np.clip((t - a[0]) / (b[0] - a[0]), 0, 1))
        x, y, bw, bh = (a[1:] * (1 - k) + b[1:] * k) * side
        bw, bh = max(a[3], b[3]) * w, max(a[4], b[4]) * h
        pad = max(4.0, 0.3 * max(bw, bh))
        x0, y0 = int(max(0, x - pad * 0.7)), int(max(0, y - pad * 0.7))
        x1, y1 = int(min(w, x + bw + pad)), int(min(h, y + bh + pad * 1.3))
        return (x0, y0, x1, y1) if x1 - x0 > 3 and y1 - y0 > 3 else None

    return at


def _around(img: np.ndarray, b: tuple[int, int, int, int]) -> np.ndarray:
    """The frame of pixels around a box, as one row."""
    x0, y0, x1, y1 = b
    h, w = img.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - RING), max(0, y0 - RING), min(w, x1 + RING), min(h, y1 + RING)
    return np.concatenate([img[Y0:y0, X0:X1].reshape(-1, 3), img[y1:Y1, X0:X1].reshape(-1, 3), img[y0:y1, X0:x0].reshape(-1, 3), img[y0:y1, x1:X1].reshape(-1, 3)])


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and (len(a) == 0 or float((np.abs(a.astype(np.int16) - b).max(1) > 14).mean()) < 0.05)


def _repaint(old: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """A piece of page whose surroundings changed colour, a pressed button for example: every colour that also occurs around it changes along."""
    if before.shape != after.shape or not len(before):
        return old
    key, first = np.unique(before // 8, axis=0, return_index=True)
    if len(key) > 160:
        first = first[np.linspace(0, len(first) - 1, 160).astype(int)]
    a, px = before[first].astype(np.float32), old.reshape(-1, 3).astype(np.float32)
    d = np.abs(px[:, None] - a[None]).max(2)
    i = d.argmin(1)
    new = px + (after[first].astype(np.float32) - a)[i]
    return np.where((d.min(1) < 24)[:, None], np.clip(new, 0, 255), px).reshape(old.shape).astype(np.uint8)


def _hidden(shape: tuple[int, int], b: tuple[int, int, int, int], c: tuple[int, int, int, int] | None) -> np.ndarray:
    """Which pixels of box b the box c covers."""
    m = np.zeros((b[3] - b[1], b[2] - b[0]), bool)
    if c is not None:
        m[max(0, c[1] - b[1]) : max(0, c[3] - b[1]), max(0, c[0] - b[0]) : max(0, c[2] - b[0])] = True
    del shape
    return m


def patches(src: Source, seen: list[tuple[float, float, float, float, float]], a: float, b: float | None, tell: Callable[[float], None]) -> dict[int, tuple[tuple[int, int, int, int], np.ndarray]]:
    """The page under the pointer for every frame."""
    import cv2

    at = _boxes(src, seen)
    plate = age = None
    moved: np.ndarray | None = None  # when each pixel last changed for a reason other than the pointer
    waiting: list[_Stay] = []
    done: list[_Stay] = []
    prev_box: tuple[int, int, int, int] | None = None
    last: _Stay | None = None
    for f in src.frames(a, b):
        img, t = f.img, f.t
        tell(t)
        box = at(t)
        if plate is None or age is None or moved is None:
            plate, age, moved = img.copy(), np.full(img.shape[:2], t, np.float32), np.full(img.shape[:2], -1.0, np.float32)
            if box:
                age[box[1] : box[3], box[0] : box[2]] = -1e6  # never seen without the pointer
            prev_box = box
            if box:
                waiting.append(_Stay(box, _around(img, box), [f.i], None, img[box[1] : box[3], box[0] : box[2]].copy(), np.ones((box[3] - box[1], box[2] - box[0]), bool)))
            continue
        # finish what earlier frames wait for: this frame may show what the pointer hid there
        still = []
        for s in waiting:
            x0, y0, x1, y1 = s.box
            if s.past is not None and (box != s.box or s.frames[-1] != f.i - 1):
                done.append(s)
                continue
            if box == s.box:
                still.append(s)
                continue
            free = s.left & ~_hidden(img.shape[:2], s.box, box)
            ring = _around(img, s.box)
            cover = _around(np.repeat(_mask(img.shape[:2], box)[..., None], 3, 2), s.box) if box else np.zeros_like(ring)
            ok = cover[:, 0] == 0
            if not _same(ring[ok], s.ring[ok]):
                done.append(s)
                continue
            s.patch[free] = img[y0:y1, x0:x1][free]
            s.left &= ~free
            if not s.left.any():
                s.good = True
                done.append(s)
            else:
                still.append(s)
        waiting = still
        if box:
            x0, y0, x1, y1 = box
            here = next((s for s in waiting if s.box == box and s.frames[-1] == f.i - 1), None)
            if here is not None and _same(_around(img, box), here.ring):
                here.frames.append(f.i)
            else:
                oldest = float(age[y0:y1, x0:x1].min())
                since = _around(np.repeat(moved[..., None], 3, 2), box)[:, 0]
                now = _around(np.abs(img.astype(np.int16) - plate).max(2)[..., None].repeat(3, 2), box)[:, 0] > 14
                fresh = oldest > -1e5 and float(((since > oldest + 1e-3) | now).mean()) < 0.05
                ring = _around(img, box)
                guess = None
                if fresh:
                    guess = plate[y0:y1, x0:x1].copy()
                elif last is not None and last.box == box and last.guess is not None:
                    guess = _repaint(last.guess, last.ring, ring)
                last = _Stay(box, ring, [f.i], guess if fresh else None, img[y0:y1, x0:x1].copy(), np.ones((y1 - y0, x1 - x0), bool), guess=guess)
                waiting.append(last)
        # the plate: the page as last seen in every place
        open_ = np.ones(img.shape[:2], bool)
        if box:
            open_[box[1] : box[3], box[0] : box[2]] = False
        diff = cv2.absdiff(img, plate).max(2) > 14
        was = _mask(img.shape[:2], prev_box).astype(bool)
        moved[diff & open_ & ~was] = t
        np.copyto(plate, img, where=open_[..., None])
        age[open_] = t
        prev_box = box
    done += waiting
    out: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] = {}
    for s in done:
        got = s.past if s.past is not None else s.patch if s.good else None
        if got is None:  # the page changed on both sides: what was there, repainted, else its surroundings grown into the hole
            got = s.guess if s.guess is not None else s.patch if s.left.mean() < 0.15 else None
        for i in s.frames:
            out[i] = (s.box, got if got is not None else np.zeros((0, 0, 3), np.uint8))
    return out


def _mask(shape: tuple[int, int], b: tuple[int, int, int, int] | None) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if b:
        m[b[1] : b[3], b[0] : b[2]] = 1
    return m


def cleaned(src: Source, found: dict[int, tuple[tuple[int, int, int, int], np.ndarray]], a: float, b: float | None, tell: Callable[[float], None]) -> Iterator[tuple[int, int, np.ndarray]]:
    import cv2

    for f in src.frames(a, b):
        tell(f.t)
        img = f.img
        if f.i in found:
            (x0, y0, x1, y1), p = found[f.i]
            img = img.copy()
            if p.size:
                m = np.zeros(p.shape[:2], np.float32)
                m[2:-2, 2:-2] = 1
                m = cv2.blur(m, (3, 3))[..., None]
                img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - m) + p * m + 0.5).astype(np.uint8)
            else:
                X0, Y0, X1, Y1 = max(0, x0 - 12), max(0, y0 - 12), min(img.shape[1], x1 + 12), min(img.shape[0], y1 + 12)
                hole = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
                hole[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = 255
                img[Y0:Y1, X0:X1] = cv2.inpaint(np.ascontiguousarray(img[Y0:Y1, X0:X1]), hole, 4, cv2.INPAINT_TELEA)
        yield f.pts, f.dur, img
