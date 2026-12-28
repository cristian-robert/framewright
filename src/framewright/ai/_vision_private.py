"""Reads everything a recording shows, with as few looks of the text recogniser as is safe.

A frame counts as known when it was read itself, when it is the same as one that was read, or when every piece of it that could be text is
found, moved, in a read frame right before or after it. Whatever is left over is read too. So a line that is only there while a page scrolls
is seen, and a page that stands still for a minute costs one look.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..core.model import Asset
from ..core.paths import reading_file, write_private
from ..core.private import Box
from ..media.shown import bare

SIDE = 2560  # longest side for reading
WORK = 1280  # and for following
GAP = 0.3  # s: longest stretch of change between two looks
FINE = 0.07  # s: looks are never closer than this, unless all=True
MATCH = 0.78  # correlation at which a piece of text counts as the same
Tell = Callable[[float, str], None]
WIDTH = {**dict.fromkeys("iIlj.,:;'|!", 0.5), **dict.fromkeys("mwMW@", 1.5), **dict.fromkeys("frt-/()", 0.7), **dict.fromkeys("ABCDEFGHKLNOPQRSTUVXYZ_=", 1.2)}


@dataclass
class Text:
    """A line of text in one look, and the frames it was followed to."""

    text: str
    conf: float
    box: Box
    words: list[tuple[int, int, Box]]  # character positions and box
    ink: list[tuple[float, float]]  # x ranges that hold letters, with some room left and right of the line
    bg: str = "#FFFFFF"
    fg: str = "#000000"
    flat: bool = True  # an even background
    runs: list[list[float]] = field(default_factory=list)  # [first frame, last frame, dx, dy, from, to]: the move in shares of the picture, the part that shows in shares of the line
    kin: int = -1  # the same line in the look before
    done: list[int] = field(default_factory=list)  # first or last frames next to which something else that was read stands in its place

    def span(self, a: int, b: int) -> Box:
        """Box of some of its characters, out to the next gap between letters."""
        x0, y0, x1, y1 = self.box
        hit = [w for i, j, w in self.words if i < b and a < j]
        a0, b0 = self.text.rfind(" ", 0, a + 1) + 1, self.text.find(" ", b - 1)
        b0 = len(self.text) if b0 < 0 else b0
        inside = (a > a0 and a - a0 > 1, b < b0 and b0 - b > 1)  # begins or ends within a word, such as the value of NAME=value
        if a <= 0 and b >= len(self.text.rstrip()):
            l, r = x0, x1
        elif hit:
            l, r = min(w[0] for w in hit), max(w[2] for w in hit)
        else:
            n = max(1, len(self.text))
            l, r = x0 + (x1 - x0) * a / n, x0 + (x1 - x0) * b / n
        for _ in range(3):
            for u, v in self.ink:
                if min(r, v) - max(l, u) > 0.3 * min(v - u, r - l):  # not the end of the word beside it
                    l, r = min(l, u), max(r, v)
        if any(inside):  # by the usual widths of letters, a little generous
            n = max(1, b0 - a0)
            wide = [WIDTH.get(c, 1.0) for c in self.text[a0:b0]]
            tot, w = sum(wide), r - l
            cut = lambda k: (min(sum(wide[: k - a0]) / tot, (k - a0) / n), max(sum(wide[: k - a0]) / tot, (k - a0) / n))  # noqa: E731
            if inside[0]:
                l = l + max(0.0, cut(a)[0] - 0.4 / n) * w  # noqa: E741
            if inside[1]:
                r = r - (1 - min(1.0, cut(b)[1] + 0.4 / n)) * (r - l if not inside[0] else w)
        return l, y0, r, y1


    def room(self, a: float, b: float, most: float) -> tuple[float, float]:
        """How far a cover may go to the left and right of a..b without touching the words beside it."""
        left = [a - v for u, v in self.ink if v <= a + 1e-6]
        right = [u - b for u, v in self.ink if u >= b - 1e-6]
        return min(most, 0.6 * min(left, default=9)), min(most, 0.6 * min(right, default=9))


@dataclass
class Look:
    i: int  # frame number
    t: float
    texts: list[Text]
    still: list[int] = field(default_factory=list)  # first and last frame that look the same as this one


@dataclass
class Reading:
    """What is written in a recording or picture, and where, on every frame."""

    size: tuple[int, int]
    times: list[float]
    looks: list[Look]
    loose: list[list[float]]  # [first frame, last frame, x0, y0, x1, y1]: changes nobody could account for
    seconds: float = 0.0
    moved: int = 0  # frames that differ from the one before

    def dump(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def load(d: dict[str, Any]) -> Reading:
        looks = [Look(q["i"], q["t"], [Text(**{**x, "box": tuple(x["box"]), "words": [(a, b, tuple(w)) for a, b, w in x["words"]], "ink": [tuple(v) for v in x["ink"]]}) for x in q["texts"]], q["still"]) for q in d["looks"]]
        return Reading(tuple(d["size"]), d["times"], looks, d["loose"], d["seconds"], d["moved"])


# --------------------------------------------------------------------------- one look


def recognise(img: np.ndarray) -> list[Text]:
    """Every line of text in a BGRA picture. Without spelling correction, which would turn codes and addresses into words."""
    from ._vision_apple import apple

    got = apple().call("vision", img=np.ascontiguousarray(img), do=["text"], langs=[], min_height=0.0, words=True, correct=False)["text"]
    out = []
    for q in got:
        if not q["text"].strip():
            continue
        at, words = 0, []
        for w, b in q["words"]:
            k = q["text"].find(w, at)
            if k >= 0:
                words.append((k, k + len(w), tuple(float(v) for v in b)))
                at = k + len(w)
        t = Text(q["text"], float(q["conf"]), tuple(float(v) for v in q["box"]), words, [])
        dress(t, img)
        out.append(t)
    return out


def dress(t: Text, img: np.ndarray) -> None:
    """Where the letters of a line are, and its colours."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = t.box[0] * W, t.box[1] * H, t.box[2] * W, t.box[3] * H
    h = max(4.0, y1 - y0)
    a, b, c, d = max(0, int(x0 - 1.2 * h)), min(W, int(x1 + 1.2 * h) + 1), max(0, int(y0 - 0.15 * h)), min(H, int(y1 + 0.15 * h) + 1)
    p = img[c:d, a:b, :3].astype(np.int16)
    if p.size == 0:
        return
    rim = np.concatenate([p[:2].reshape(-1, 3), p[-2:].reshape(-1, 3)])
    bg = np.median(rim, 0)
    far = np.abs(p - bg).max(-1)
    top = float(np.percentile(far, 98))
    t.flat = float(np.mean(np.abs(rim - bg).max(-1) > 16)) < 0.2
    t.bg = _hex(bg)
    if top < 12:
        return
    t.fg = _hex(np.median(p[far > 0.7 * top], 0))
    cols = np.flatnonzero((far > max(10.0, 0.3 * top)).any(0))
    if not len(cols):
        return
    cut = np.flatnonzero(np.diff(cols) > max(2, 0.1 * h))
    t.ink = [((a + int(cols[i])) / W, (a + int(cols[j]) + 1) / W) for i, j in zip([0, *(cut + 1)], [*cut, len(cols) - 1], strict=True)]


def _hex(bgr: np.ndarray) -> str:
    b, g, r = (int(round(float(v))) for v in bgr[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


# --------------------------------------------------------------------------- what moved where


@dataclass
class Frame:
    i: int
    t: float
    img: np.ndarray
    g: np.ndarray  # small, gray, slightly soft
    look: Look | None = None

    @cached_property
    def level(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance around every pixel."""
        m = _box(self.g)
        return m, np.maximum(_box(self.g * self.g) - m * m, 0)


def _box(a: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.blur(a, (33, 13), borderType=cv2.BORDER_REFLECT)


class Known:
    """Which parts of a frame that could be text are not found in a frame that was read."""

    def __init__(self, f: Frame):
        self.f = f
        self.left = f.level[1] > 9.0  # some texture; an even area has nothing to read
        self.moves: dict[int, list[tuple[int, int]]] = {}

    def take(self, ref: Frame, dx: int, dy: int) -> int:
        """Crosses off what is in ``ref`` after a move by (dx, dy). How much that was."""
        g, r = self.f.g, ref.g
        H, W = g.shape
        x0, x1, y0, y1 = max(0, dx), min(W, W + dx), max(0, dy), min(H, H + dy)
        if x1 - x0 < 24 or y1 - y0 < 10:
            return 0
        here, there = np.s_[y0:y1, x0:x1], np.s_[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        (ma, va), (mb, vb) = (tuple(q[here] for q in self.f.level), tuple(q[there] for q in ref.level))
        c = _box(g[here] * r[there]) - ma * mb
        ok = (c > 0) & (vb > np.maximum(1.5, 0.02 * va)) & (c * c > MATCH * MATCH * va * vb)  # an empty place explains nothing
        part = self.left[here]
        n = int((part & ok).sum())
        part &= ~ok
        return n

    def rest(self) -> list[tuple[int, int, int, int]]:
        """Boxes of what is left and large enough to be a word."""
        import cv2

        m = self.left.astype(np.uint8)
        if not m.any():
            return []
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 9), np.uint8))
        _, _, st, _ = cv2.connectedComponentsWithStats(m)
        return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, n in st[1:] if w >= 44 and h >= 7 and n > 260]

    def explain(self, refs: list[Frame], hints: list[tuple[int, int]]) -> None:
        for r in refs:
            self.moves[r.i] = []
        for d in [(0, 0), *hints]:
            for r in refs:
                if d not in self.moves[r.i] and np.count_nonzero(self.left) > 260 and self.take(r, *d) > 200:
                    self.moves[r.i].append(d)
        for _ in range(5):
            rest = self.rest()
            if not rest:
                return
            found = False
            for x0, y0, x1, y1 in sorted(rest, key=lambda b: (b[0] - b[2]) * (b[3] - b[1]))[:3]:
                for r in refs:
                    d = self.search(r, x0, y0, x1, y1)
                    if d and d not in self.moves[r.i] and self.take(r, *d) > 150:
                        self.moves[r.i].append(d)
                        found = True
            if not found:
                return

    def search(self, ref: Frame, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int] | None:
        """Where a piece of this frame was in ``ref``."""
        import cv2

        g = self.f.g
        H, W = g.shape
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        w, h = min(220, max(80, x1 - x0)), min(120, max(36, y1 - y0))
        a, b = min(max(0, cx - w // 2), W - w), min(max(0, cy - h // 2), H - h)
        tpl = g[b : b + h, a : a + w]
        if rough(tpl) < 2:
            return None
        k = 4
        small, st = (cv2.resize(q, (max(1, q.shape[1] // k), max(1, q.shape[0] // k)), interpolation=cv2.INTER_AREA) for q in (ref.g, tpl))
        _, s, _, at = cv2.minMaxLoc(cv2.matchTemplate(small, st, cv2.TM_CCOEFF_NORMED))
        if s < 0.5:
            return None
        u, v = at[0] * k, at[1] * k
        X0, Y0 = max(0, u - 6), max(0, v - 6)
        win = ref.g[Y0 : min(H, v + h + 6), X0 : min(W, u + w + 6)]
        if win.shape[0] < h or win.shape[1] < w:
            return None
        _, s, _, at = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
        return (a - X0 - at[0], b - Y0 - at[1]) if s > 0.7 else None


def same_patch(ref: np.ndarray, g: np.ndarray, box: tuple[int, int, int, int], dx: int, dy: int, stays: bool = False) -> tuple[float, int, int]:
    """How well a line of ``ref`` is found in ``g`` after a move, with its exact place. A line that slides under a bar counts by its upper or
    lower part. Its left or right part alone counts only where it was before (stays): rows of a list often begin with the same words."""
    import cv2

    H, W = g.shape
    x0, y0, x1, y1 = box
    # the part that would be inside the picture
    a, b, c, d = max(x0, -dx), min(x1, W - dx), max(y0, -dy), min(y1, H - dy)
    if b - a < 10 or d - c < 5 or (b - a) * (d - c) < 0.12 * (x1 - x0) * (y1 - y0):
        return 0.0, dx, dy
    best = (0.0, dx, dy)
    mx, my = (a + b) // 2, (c + d) // 2
    for n, (p, q, r, s) in enumerate([(a, b, c, d), (a, b, c, my), (a, b, my, d), *([(a, mx, c, d), (mx, b, c, d)] if stays else [])]):
        if q - p < 14 or s - r < 5:
            continue
        tpl = ref[r:s, p:q]
        if n == 0 and rough(tpl) < 2:
            break
        X0, Y0 = max(0, p + dx - 2), max(0, r + dy - 2)
        win = g[Y0 : min(H, s + dy + 2), X0 : min(W, q + dx + 2)]
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1] or n == 0 and rough(win) < 0.8:
            continue
        _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
        v -= 0.0 if n == 0 else 0.06
        if v > best[0]:
            best = (float(v), X0 + at[0] - p, Y0 + at[1] - r)
        if n == 0 and (v > 0.85 or v < 0.2 and not stays):
            break
    return best


def rough(a: np.ndarray) -> float:
    import cv2

    return float(cv2.meanStdDev(a)[1][0, 0])


def around(b: Box, W: int, H: int) -> tuple[int, int, int, int]:
    return max(0, int(b[0] * W) - 1), max(0, int(b[1] * H) - 1), min(W, int(b[2] * W) + 2), min(H, int(b[3] * H) + 2)


def along(ref: np.ndarray, g: np.ndarray, box: tuple[int, int, int, int], was: tuple[int, int], step: tuple[int, int], reach: int = 200) -> tuple[float, int, int]:
    """Looks for a line further up and down, or left and right when it was going there, than a steady move would take it."""
    import cv2

    H, W = g.shape
    x0, y0, x1, y1 = box
    side = abs(step[0]) > abs(step[1])
    ry, rx = (4, reach) if side else (reach, 4)
    gx, gy = was[0] + step[0], was[1] + step[1]
    # what may still be inside the picture at the far end of the search is matched as a whole; the rest is left to same_patch
    X0, X1, Y0, Y1 = max(0, x0 + gx - rx), min(W, x1 + gx + rx), max(0, y0 + gy - ry), min(H, y1 + gy + ry)
    tpl, win = ref[y0:y1, x0:x1], g[Y0:Y1, X0:X1]
    if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1] or rough(tpl) < 2:
        return 0.0, gx, gy
    _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
    m = tpl.shape[1] // 2
    hit = win[at[1] : at[1] + tpl.shape[0], at[0] : at[0] + tpl.shape[1]]
    for p, q in ((hit[:, :m], tpl[:, :m]), (hit[:, m:], tpl[:, m:])):  # all of it, not only the words that every row begins with
        if q.shape[1] > 12 and q.std() > 2 and float(cv2.matchTemplate(np.ascontiguousarray(p), np.ascontiguousarray(q), cv2.TM_CCOEFF_NORMED)[0, 0]) < 0.6:
            return 0.0, gx, gy
    return float(v), X0 + at[0] - x0, Y0 + at[1] - y0


# --------------------------------------------------------------------------- a whole recording


class Scan:
    def __init__(self, size: tuple[int, int], fine: float):
        self.size = size
        self.fine = fine
        self.looks: list[Look] = []
        self.loose: list[list[float]] = []
        self.seconds = 0.0

    def frame(self, i: int, t: float, img: np.ndarray) -> Frame:
        import cv2

        k = WORK / max(self.size)
        g = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        if k < 1:
            g = cv2.resize(g, (round(self.size[0] * k), round(self.size[1] * k)), interpolation=cv2.INTER_AREA)
        return Frame(i, t, img, cv2.GaussianBlur(g, (0, 0), 0.8).astype(np.float32))

    def read(self, f: Frame, near: list[Frame]) -> Look:
        """The text of a frame. When only a band of it is new, only that band is read."""
        t0 = time.monotonic()
        H, W = f.g.shape
        band = None
        if near and near[0].look:
            k = Known(f)
            k.take(near[0], 0, 0)
            rest = k.rest()
            if rest:
                y0, y1 = min(b[1] for b in rest) - 40, max(b[3] for b in rest) + 40
                for _ in range(2):  # never through a line
                    for q in near[0].look.texts:
                        if q.box[1] * H < y1 and q.box[3] * H > y0:
                            y0, y1 = min(y0, q.box[1] * H - 6), max(y1, q.box[3] * H + 6)
                band = (max(0, int(y0)), min(H, int(y1) + 1)) if y1 - y0 < 0.45 * H else None
        if band and near[0].look:
            n = f.img.shape[0]
            r0, r1 = round(band[0] / H * n), round(band[1] / H * n)
            texts = recognise(f.img[r0:r1])
            for q in texts:
                f0 = lambda v, a=r0, b=r1: (a + v * (b - a)) / n  # noqa: E731
                q.box = (q.box[0], f0(q.box[1]), q.box[2], f0(q.box[3]))
                q.words = [(i, j, (w[0], f0(w[1]), w[2], f0(w[3]))) for i, j, w in q.words]
            for q in near[0].look.texts:
                if q.box[3] * H <= band[0] + 6 or q.box[1] * H >= band[1] - 6:
                    texts.append(Text(q.text, q.conf, q.box, q.words, q.ink, q.bg, q.fg, q.flat))
        else:
            texts = recognise(f.img)
        f.look = Look(f.i, f.t, texts, [f.i, f.i])
        for q in texts:
            q.runs = [[f.i, f.i, 0.0, 0.0, 0.0, 1.0]]
        self.looks.append(f.look)
        self.seconds += time.monotonic() - t0
        return f.look

    def between(self, a: Frame, mid: list[Frame], b: Frame) -> None:
        """Accounts for the frames between two looks, with more looks where that is not enough."""
        assert a.look and b.look
        moves: dict[int, dict[int, list[tuple[int, int]]]] = {}
        open_at: dict[int, np.ndarray] = {}
        hints: list[tuple[int, int]] = []
        open_: list[tuple[int, list[tuple[int, int, int, int]]]] = []
        for n, f in enumerate(mid):
            k = Known(f)
            k.explain([a, b], hints)
            moves[f.i], open_at[f.i] = k.moves, k.left
            hints = list(dict.fromkeys([d for m in k.moves.values() for d in m if d != (0, 0)] + hints))[:4]
            rest = k.rest()
            if rest:
                open_.append((n, rest))
        if open_ and (b.t - a.t) > self.fine and len(mid) > 0:
            n = open_[len(open_) // 2][0]
            if len(mid) == 1 or min(mid[n].t - a.t, b.t - mid[n].t) > 0.4 * self.fine:
                m = mid[n]
                self.read(m, [a])
                self.between(a, mid[:n], m)
                self.between(m, mid[n + 1 :], b)
                return
        H, W = b.g.shape
        for n, rest in open_:
            xs = np.array(rest, float)
            self.loose.append([mid[n].i, mid[n].i, xs[:, 0].min() / W, xs[:, 1].min() / H, xs[:, 2].max() / W, xs[:, 3].max() / H])
        self.follow(a, mid, moves, open_at)
        self.follow(b, mid[::-1], moves, open_at)
        self.link(a, b)

    def follow(self, ref: Frame, frames: list[Frame], moves: dict[int, dict[int, list[tuple[int, int]]]], open_at: dict[int, np.ndarray]) -> None:
        """Where each line of a look is in the frames next to it, until it is gone."""
        assert ref.look
        H, W = ref.g.shape
        found: dict[int, list[tuple[int, int]]] = {f.i: list(moves[f.i].get(ref.i, [])) for f in frames}  # moves that fitted a line, for the lines after it
        way: dict[int, dict[int, tuple[int, int]]] = {f.i: {} for f in frames}
        part: dict[tuple[int, int], tuple[float, float]] = {}
        for n, q in enumerate(ref.look.texts):
            box = around(q.box, W, H)
            was, step, miss = (0, 0), (0, 0), 0
            last, known = -1, False
            for f in frames:
                best = (0.0, 0, 0)
                for d in dict.fromkeys([was, (was[0] + step[0], was[1] + step[1]), *found[f.i], (0, 0)]):
                    got = same_patch(ref.g, f.g, box, *d, stays=d == was)
                    if got[0] > best[0] + 0.02:
                        best = got
                    if best[0] > 0.93:
                        break
                if best[0] < MATCH - 0.06:
                    best = along(ref.g, f.g, box, was, step)
                s, dx, dy = best
                if s < MATCH - 0.06:
                    miss += 1
                    if miss == 1:
                        here = open_at[f.i][max(0, box[1] + was[1]) : max(0, box[3] + was[1]), max(0, box[0] + was[0]) : max(0, box[2] + was[0])]
                        known = here.size == 0 or float(here.mean()) < 0.08  # what stands there now was read as well
                        last = f.i
                    if miss > 2:
                        break
                    continue
                if (dx, dy) not in found[f.i]:
                    found[f.i].insert(0, (dx, dy))
                step, was, miss = (dx - was[0], dy - was[1]), (dx, dy), 0
                way[f.i][n] = (dx, dy)
                last = -1
                if s < 0.93 and (dx, dy) == (0, 0):
                    part[f.i, n] = showing(ref.g, f.g, box)
            if last >= 0 and known:
                q.done.append(last)
        for f in frames:
            votes = Counter(way[f.i].values())
            for n, (dx, dy) in way[f.i].items():
                q = ref.look.texts[n]
                most = max(votes, key=lambda d: votes[d])
                alone = sum(v for d, v in votes.items() if abs(d[0] - dx) <= 2 and abs(d[1] - dy) <= 2) < 0.2 * len(way[f.i])
                y = (q.box[1] + q.box[3]) / 2 + most[1] / H
                if alone and votes[most] >= 3 and (dx, dy) != (0, 0) and not 0 < y < 1:
                    continue  # the page took it out of the picture, and what was found is the next row of a list
                put(q.runs, f.i, dx / W, dy / H, *part.get((f.i, n), (0.0, 1.0)))
        for q in ref.look.texts:
            q.runs.sort()

    def link(self, a: Frame, b: Frame) -> None:
        """Which line of a look is the same as one of the look before, by its pixels, whatever was read. A line that is only half in the picture
        in one of them, and was not read there, is added to it."""
        assert a.look and b.look
        H, W = b.g.shape

        def found(ref: Frame, g: np.ndarray, q: Text, near: list[float], nxt: list[float] | None) -> tuple[int, int] | None:
            was = (round(near[2] * W), round(near[3] * H))
            step = (was[0] - round(nxt[2] * W), was[1] - round(nxt[3] * H)) if nxt else (0, 0)
            s, dx, dy = along(ref.g, g, around(q.box, W, H), was, step, 60)
            return (dx, dy) if s >= MATCH else None

        def cut(ref: Frame, g: np.ndarray, q: Text, moves: Counter[tuple[int, int]]) -> tuple[int, int] | None:
            """The same for a line that is partly outside the picture there: it went where the others went."""
            for d, _ in moves.most_common(4):
                y0, y1 = q.box[1] * H + d[1], q.box[3] * H + d[1]
                if (y0 < 0 or y1 > H) and min(H, y1) - max(0, y0) > 0.3 * (y1 - y0):
                    s, dx, dy = same_patch(ref.g, g, around(q.box, W, H), *d)
                    if s >= MATCH - 0.06:
                        return dx, dy
            return None

        def there(look: Look, b: Box, d: tuple[int, int], loose: bool) -> int | None:
            x0, y0, x1, y1 = b[0] + d[0] / W, b[1] + d[1] / H, b[2] + d[0] / W, b[3] + d[1] / H
            for n, p in enumerate(look.texts):
                high, wide = min(y1, p.box[3]) - max(y0, p.box[1]), min(x1, p.box[2]) - max(x0, p.box[0])
                if high > 0.6 * min(y1 - y0, p.box[3] - p.box[1]) and wide > (0.3 * min(x1 - x0, p.box[2] - p.box[0]) if loose else 0.6 * max(x1 - x0, p.box[2] - p.box[0])):
                    return n
            return None

        def ghost(q: Text, dx: int, dy: int, i0: int, i1: int) -> Text:
            u, v = dx / W, dy / H
            g = Text(q.text, q.conf, (q.box[0] + u, q.box[1] + v, q.box[2] + u, q.box[3] + v), [(m, n, (w[0] + u, w[1] + v, w[2] + u, w[3] + v)) for m, n, w in q.words], [(x + u, y + u) for x, y in q.ink], q.bg, q.fg, q.flat)
            g.runs = [[i0, i1, 0.0, 0.0, 0.0, 1.0]]
            return g

        taken = set()
        back: Counter[tuple[int, int]] = Counter()
        lost = []
        for q in b.look.texts:
            d = found(b, a.g, q, q.runs[0], q.runs[1] if len(q.runs) > 1 and q.runs[0][0] < b.i else None)
            if d is None:
                lost.append(q)
                continue
            back[d] += 1
            n = there(a.look, q.box, d, False)
            if n is not None:
                q.kin = n
                taken.add(n)
            elif there(a.look, q.box, d, True) is None:
                lost.append(q)
        for q in lost:
            d = cut(b, a.g, q, back)
            if d is not None and there(a.look, q.box, d, True) is None:
                a.look.texts.append(ghost(q, *d, *a.look.still))
                q.kin = len(a.look.texts) - 1
                taken.add(q.kin)
        on = Counter({(-x, -y): v for (x, y), v in back.items()})
        for n, p in enumerate(list(a.look.texts)):
            if n in taken:
                continue
            d = cut(a, b.g, p, on)
            if d is not None and there(b.look, p.box, d, True) is None:
                g = ghost(p, *d, b.i, b.i)
                g.kin = n
                b.look.texts.append(g)


def showing(ref: np.ndarray, g: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
    """The part of a line, from left to right, that is still there when a window lies over the rest of it."""
    x0, y0, x1, y1 = box
    a, b = ref[y0:y1, x0:x1], g[y0:y1, x0:x1]
    w = x1 - x0
    best = (0.0, 1.0)
    fits = 0.0
    for p, q in ((0, w // 2), (w - w // 2, w)):
        u, v = a[:, p:q], b[:, p:q]
        if rough(u) < 2:
            continue
        k = float(((u - u.mean()) * (v - v.mean())).mean()) / float(u.var())  # the page below may be dimmed
        if k < 0.15 or k < fits:
            continue
        off = np.abs(b - (v.mean() + k * (a - u.mean()))).max(0) > max(12.0, 0.4 * k * float(np.ptp(a)))
        bad = np.convolve(off, np.ones(5), "same") >= 4
        if p == 0:
            end = int(np.argmax(bad)) if bad.any() else w
            got = (0.0, end / w)
        else:
            end = int(np.argmax(bad[::-1])) if bad.any() else w
            got = (1 - end / w, 1.0)
        if end >= 0.35 * w:
            best, fits = got, k
    return round(best[0], 2), round(best[1], 2)


def put(runs: list[list[float]], i: int, dx: float, dy: float, a: float = 0.0, b: float = 1.0) -> None:
    """Adds a frame to the frames a line was followed to, in either direction."""
    for r in runs:
        if abs(r[2] - dx) < 1e-9 and abs(r[3] - dy) < 1e-9 and abs(r[4] - a) < 0.03 and abs(r[5] - b) < 0.03 and r[0] - 1 <= i <= r[1] + 1:
            r[0], r[1] = min(r[0], i), max(r[1], i)
            return
    runs.append([i, i, dx, dy, a, b])


def differs(a: Frame, b: Frame) -> bool:
    """Whether something as large as a letter or two is different."""
    import cv2

    d = np.abs(a.g - b.g) > 7
    if d.sum() < 24:
        return False
    m = cv2.dilate(d.astype(np.uint8), np.ones((3, 7), np.uint8))
    _, _, st, _ = cv2.connectedComponentsWithStats(m)
    return bool(((st[1:, 2] >= 14) & (st[1:, 3] >= 6)).any())


def read_all(asset: Asset, a: float, b: float | None, tell: Tell, every: bool = False) -> Reading:
    """The whole recording. every: read each frame that changed."""
    from ._vision_io import Source

    src = Source(bare(asset, "the search itself"))
    size = src.fit(SIDE)
    fine = 0.0 if every else FINE
    s = Scan(size, fine)
    stop = b if b is not None else src.duration
    times: list[float] = []
    ref: Frame | None = None
    hold: list[Frame] = []
    moved = 0
    still = 0

    def close(end: Frame) -> Frame:
        """Everything up to ``end`` is done; it is the next frame to compare with."""
        nonlocal hold
        assert ref
        s.read(end, [ref])
        s.between(ref, [f for f in hold if f.i < end.i], end)
        later = [f for f in hold if f.i > end.i]
        hold = []
        for f in later:  # they were the same as ``end``
            stay(end, f.i)
        return end

    def stay(at: Frame, i: int) -> None:
        assert at.look
        at.look.still = [min(at.look.still[0], i), max(at.look.still[1], i)]
        for q in at.look.texts:
            put(q.runs, i, 0.0, 0.0)

    n = 0
    for fr in src.frames(a, b, "bgra", size):
        f = s.frame(n, fr.t, fr.img)
        times.append(round(fr.t, 5))
        n += 1
        tell((fr.t - a) / max(0.01, stop - a), f"reading {fr.t:.1f} s, {len(s.looks)} looks")
        if ref is None:
            s.read(f, [])
            ref = f
            continue
        last = hold[-1] if hold else ref
        new = differs(last, f)
        moved += new
        if not hold and not differs(ref, f):
            stay(ref, f.i)
            continue
        still = 0 if new else still + 1
        hold.append(f)
        if still >= 2:
            ref = close(hold[-1 - still])
            still = 0
        elif f.t - ref.t >= GAP and hold[0].i < f.i or every and new:
            ref = close(f)
            still = 0
    if hold:
        close(hold[-1])
    s.looks.sort(key=lambda q: q.i)
    return Reading(src.size, times, s.looks, _joined(s.loose, times), round(s.seconds, 2), moved)


def _joined(loose: list[list[float]], times: list[float]) -> list[list[float]]:
    out: list[list[float]] = []
    for q in sorted(loose):
        if out and times[int(q[0])] - times[int(out[-1][1])] < 0.5:
            p = out[-1]
            p[1] = q[1]
            p[2:] = [min(p[2], q[2]), min(p[3], q[3]), max(p[4], q[4]), max(p[5], q[5])]
        else:
            out.append(list(q))
    return out


def read_still(img: np.ndarray) -> Reading:
    """A picture. BGRA."""
    from ._vision_util import shrink

    t0 = time.monotonic()
    look = Look(0, 0.0, recognise(shrink(img, 5000)), [0, 0])
    for q in look.texts:
        q.runs = [[0, 0, 0.0, 0.0, 0.0, 1.0]]
    return Reading((img.shape[1], img.shape[0]), [0.0], [look], [], round(time.monotonic() - t0, 2), 0)


def reading(asset: Asset, a: float, b: float | None, tell: Tell, every: bool = False) -> tuple[Reading, bool]:
    """The same, kept on this Mac for a week, so that another search in the same recording costs nothing. And whether it was kept."""
    code = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]
    f = reading_file(json.dumps(["all", asset.path, asset.mtime, a, b, every, code]))
    if f.exists():
        return Reading.load(json.loads(f.read_text(encoding="utf-8"))), True
    if asset.kind != "video":
        from .tools_vision import bgra8

        got = read_still(np.ascontiguousarray(bgra8(bare(asset, "the search itself"))[0]))
    else:
        got = read_all(asset, a, b, tell, every)
    write_private(f, json.dumps(got.dump(), ensure_ascii=False))
    return got, False
