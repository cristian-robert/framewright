"""From everything a recording shows to the places that have to be covered, on every frame, and the moments that stay uncertain."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import private as pv
from ..core.private import Box, Hit, Line
from ..render.covers import PAD
from ._vision_names import person
from ._vision_private import Reading, Text

SIDE_PAD = 0.32  # room left and right, times the height of the letters
HOLD = 0.35  # s: a place seen before and after a gap this short is covered in between
TYPED = 15.0  # s: how far back the beginning of a word is looked for while it is typed


@dataclass
class Part:
    """A private piece of one line in one look."""

    look: int
    line: int
    hit: Hit
    text: str
    box: Box
    from_: int = -1  # the place it ended up in


@dataclass
class Place:
    kind: str
    text: str
    sure: bool
    why: str
    line: Text
    at: np.ndarray  # box on every frame, NaN where it is not on screen
    seen: float = 0.0  # a moment at which it was read
    done: set[int] = field(default_factory=set)  # frames on which something else that was read stands in its place


@dataclass
class Doubt:
    """Something the caller should look at."""

    a: float
    b: float
    box: Box
    why: str
    at: float
    kind: str = ""
    hint: str = ""


def find(r: Reading, kinds: Iterable[str], words: Sequence[str], keep: Sequence[str]) -> tuple[list[Place], list[Doubt]]:
    kinds = tuple(kinds)
    W, H = r.size
    asp = W / H
    pages = [[Line(q.text, q.box) for q in k.texts] for k in r.looks]
    first = [pv.page(p, asp, kinds, words, keep, person_=person) for p in pages]
    known = sorted({w for n, got in enumerate(first) for i, h, open_ in got if h.kind == "name" and h.sure and not open_ for w in pv.name_parts(pages[n][i].text[h.a : h.b])}) if "name" in kinds else []
    values = sorted({(h.kind, v) for n, got in enumerate(first) for i, h, open_ in got if h.sure and not open_ and len(v := pv.squash(pages[n][i].text[h.a : h.b])) >= 6})
    found = [pv.page(p, asp, kinds, words, keep, known, values, person) for p in pages] if known or values and len(pages) > 1 else first
    parts: list[Part] = []
    open_: list[Part] = []
    for n, got in enumerate(found):
        for i, h, maybe in got:
            q = r.looks[n].texts[i]
            (open_ if maybe else parts).append(Part(n, i, h, q.text[h.a : h.b], q.span(h.a, h.b)))
    parts += _same_line(r, parts)
    parts += _typed(r, parts)
    places = _joined(r, parts)
    places = _held(r, places)
    return places, _doubts(r, places, open_, keep)


def _same_line(r: Reading, parts: list[Part]) -> list[Part]:
    """A line that was read well once is private in every look it is in, also where it was read badly."""
    have = {(p.look, p.line) for p in parts}
    by: dict[tuple[int, int], list[Part]] = {}
    for p in parts:
        by.setdefault((p.look, p.line), []).append(p)
    out: list[Part] = []

    def carry(ps: list[Part], n: int, i: int) -> list[Part]:
        got = []
        for p in ps:
            a, b = r.looks[p.look].texts[p.line].box, r.looks[n].texts[i].box
            box = (p.box[0] - a[0] + b[0], b[1], p.box[2] - a[0] + b[0], b[3])
            s, whole = pv.squash(r.looks[n].texts[i].text), pv.squash(r.looks[p.look].texts[p.line].text)
            if len(s) < len(whole) and s in whole and b[2] - b[0] < 0.9 * (a[2] - a[0]):  # a window lies over the rest of it
                room = 0.6 * (b[3] - b[1])
                box = (max(box[0], b[0] - room), box[1], min(box[2], b[2] + room), box[3])
            got.append(Part(n, i, p.hit, p.text, box))
        out.extend(got)
        have.add((n, i))
        by[(n, i)] = got
        return got

    for n in range(1, len(r.looks)):
        for i, q in enumerate(r.looks[n].texts):
            if q.kin >= 0 and (n - 1, q.kin) in have and (n, i) not in have:
                carry(by[(n - 1, q.kin)], n, i)
    for n in range(len(r.looks) - 1, 0, -1):
        for i, q in enumerate(r.looks[n].texts):
            if q.kin >= 0 and (n, i) in have and (n - 1, q.kin) not in have:
                carry(by[(n, i)], n - 1, q.kin)
    return out


def _typed(r: Reading, parts: list[Part]) -> list[Part]:
    """The beginning of a private value while it is typed or deleted, covered as wide as the whole."""
    out: list[Part] = []
    have = {(p.look, p.line) for p in parts}
    todo = {(p.look, p.line, p.hit.a): p for p in parts if len(pv.squash(p.text)) >= 4}
    for p in todo.values():
        src = r.looks[p.look]
        whole = src.texts[p.line]
        lead, val = pv.squash(whole.text[: p.hit.a]), pv.squash(p.text)
        for way in (-1, 1):
            n, now = p.look + way, val
            while 0 <= n < len(r.looks) and abs(r.looks[n].t - src.t) < TYPED:
                hit = None
                for i, q in enumerate(r.looks[n].texts):
                    if (n, i) in have:
                        continue
                    s = pv.squash(q.text)
                    if lead and s.startswith(lead):
                        s = s[len(lead) :]
                    elif lead and len(s) > len(val):
                        continue
                    h = whole.box[3] - whole.box[1]
                    if s and len(s) <= len(now) and (now.startswith(s) or len(s) >= 5 and s[0] == now[0] and pv.like(now[: len(s)], s) > 0.79) and abs((q.box[1] + q.box[3]) / 2 - (whole.box[1] + whole.box[3]) / 2) < 0.7 * h and (abs(q.box[0] - whole.box[0]) < 1.2 * h or q.box[0] >= p.box[0] - h and q.box[2] <= p.box[2] + h):
                        hit = (i, q, s)
                        break
                if hit is None:
                    break
                i, q, now = hit
                box = (min(p.box[0], q.span(len(q.text) - len(now), len(q.text))[0] if lead else q.box[0]), min(q.box[1], p.box[1]), max(p.box[2], q.box[2]), max(q.box[3], p.box[3]))
                out.append(Part(n, i, p.hit, p.text, box))
                have.add((n, i))
                n += way
    return out


def _joined(r: Reading, parts: list[Part]) -> list[Place]:
    """One place for everything that is the same piece of text, in however many looks."""
    F = len(r.times)
    made: list[Place] = []
    where: dict[tuple[int, int], list[Place]] = {}
    for p in sorted(parts, key=lambda p: (p.look, -p.hit.sure)):
        q = r.looks[p.look].texts[p.line]
        at = np.full((F, 4), np.nan, np.float32)
        h = q.box[3] - q.box[1]
        asp = r.size[1] / r.size[0]
        left, right = q.room(p.box[0], p.box[2], SIDE_PAD * h * asp)
        box = np.array([p.box[0] - left, p.box[1] - PAD * h, p.box[2] + right, p.box[3] + PAD * h], np.float32)
        wide = q.box[2] - q.box[0]
        for i0, i1, dx, dy, a, b in q.runs:
            seen = box.copy()
            if b < 1:
                seen[2] = min(box[2], q.box[0] + b * wide + SIDE_PAD * h * asp)
            if a > 0:
                seen[0] = max(box[0], q.box[0] + a * wide - SIDE_PAD * h * asp)
            if seen[2] > seen[0]:
                at[int(i0) : int(i1) + 1] = seen + np.array([dx, dy, dx, dy], np.float32)
        old = next((o for o in (where.get((p.look - 1, q.kin), []) if q.kin >= 0 else []) if _meet(o.at[r.looks[p.look - 1].i] if not np.isnan(o.at[r.looks[p.look - 1].i, 0]) else _nearest(o.at, r.looks[p.look].i), at[r.looks[p.look].i], _alike(o.text, p.text))), None)
        if old is None:
            old = next((o for o in made if _overlap(o.at, at, _alike(o.text, p.text))), None)
        if old is None:
            old = Place(p.hit.kind, p.text, p.hit.sure, p.hit.why, q, at, r.looks[p.look].t, set(q.done))
            made.append(old)
        else:
            old.done |= set(q.done)
            both = np.fmin(old.at, at), np.fmax(old.at, at)
            old.at = np.column_stack([both[0][:, 0], both[0][:, 1], both[1][:, 2], both[1][:, 3]])
            if p.hit.sure and (not old.sure or q.conf > old.line.conf):
                old.kind, old.text, old.sure, old.why, old.line, old.seen = p.hit.kind, p.text, True, p.hit.why, q, r.looks[p.look].t
        where.setdefault((p.look, p.line), []).append(old)
    return made


def _nearest(at: np.ndarray, i: int) -> np.ndarray:
    ok = np.flatnonzero(~np.isnan(at[:, 0]))
    return at[ok[np.argmin(np.abs(ok - i))]] if len(ok) else at[0]


def _alike(a: str, b: str) -> bool:
    return pv.like(pv.squash(a), pv.squash(b)) > 0.6


def _over(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How much two boxes share: of the smaller one, and of both together."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if not (w > 0 and h > 0):
        return 0.0, 0.0
    u, v = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return float(w * h / min(u, v)), float(w * h / (u + v - w * h))


def _meet(a: np.ndarray, b: np.ndarray, alike: bool) -> bool:
    """The same piece of text: in one spot, and for different words really the same spot, since a window may stand over another line."""
    small, both = _over(a, b)
    return small > 0.2 if alike else both > 0.45


def _overlap(a: np.ndarray, b: np.ndarray, alike: bool) -> bool:
    """On most frames where both are there, they are in the same spot."""
    both = np.flatnonzero(~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0]))
    if not len(both):
        return False
    some = both[:: max(1, len(both) // 8)]
    return sum(_meet(a[i], b[i], alike) for i in some) > len(some) / 2


def _held(r: Reading, places: list[Place]) -> list[Place]:
    """Joins the pieces of a place across short gaps, and lets every cover start a little early and end a little late."""
    t = np.array(r.times)
    F = len(t)
    if F <= 1:
        return places
    step = float(np.median(np.diff(t)))
    ends = [(np.flatnonzero(~np.isnan(p.at[:, 0]))) for p in places]
    order = sorted(range(len(places)), key=lambda k: ends[k][0] if len(ends[k]) else 0)
    gone: set[int] = set()
    for k in order:
        if k in gone:
            continue
        p = places[k]
        grew = True
        while grew:
            grew = False
            last = np.flatnonzero(~np.isnan(p.at[:, 0]))[-1]
            for j in order:
                if j == k or j in gone or not len(ends[j]):
                    continue
                q, start = places[j], ends[j][0]
                if last < start and t[start] - t[last] <= HOLD and (pv.like(pv.squash(p.text), pv.squash(q.text)) > 0.75):
                    p.at = np.where(np.isnan(p.at), q.at, p.at)
                    p.sure = p.sure or q.sure
                    gone.add(j)
                    grew = True
                    break
    loose = np.zeros(F + 2, bool)  # moments at which the picture fades or changes shape, so that the last sighting is not the last frame
    for a, b, *_ in r.loose:
        loose[max(0, int(a) - 1) : int(b) + 2] = True
    for p0, p1 in zip(r.looks, r.looks[1:], strict=False):
        if 0 < p1.i - p0.i and p1.t - p0.t < 0.12 and p0.i > 0:
            loose[max(0, p0.i - 2) : p1.i + 3] = True
    out = [p for k, p in enumerate(places) if k not in gone]
    for p in out:
        ok = np.flatnonzero(~np.isnan(p.at[:, 0]))
        for u, v in zip(ok, ok[1:], strict=False):  # what lies between two sightings: the whole way from one to the other
            if v - u > 1 and t[v] - t[u] <= HOLD + step:
                p.at[u + 1 : v] = _around(p.at[u], p.at[v])
        was = p.at.copy()  # a window that fades away shows a line again bit by bit: as wide as it is a moment before or after
        for n in range(1, max(2, round(0.1 / step)) + 1):
            for way in (n, -n):
                near = np.full_like(was, np.nan)
                near[max(0, way) : F + min(0, way)] = was[max(0, -way) : F - max(0, way)]
                one = np.abs(near - was)
                same = (np.maximum(one[:, 1], one[:, 3]) < 0.002) & (np.minimum(one[:, 0], one[:, 2]) < 0.002)
                p.at[same] = np.column_stack([np.minimum(p.at[same, 0], near[same, 0]), p.at[same, 1], np.maximum(p.at[same, 2], near[same, 2]), p.at[same, 3]])
        cur = np.flatnonzero(~np.isnan(p.at[:, 0]))
        cuts = np.flatnonzero(np.diff(cur) > 1)
        for u, v in zip(np.r_[cur[0], cur[cuts + 1]], np.r_[cur[cuts], cur[-1]], strict=True):
            for edge, way in ((u, -1), (v, 1)):
                near = edge + way
                more = 1 if near in p.done else max(2, round((0.15 if 0 <= near < F and loose[near] else 0.035) / step))
                back = edge - way
                speed = p.at[edge] - p.at[back] if u <= back <= v and u != v else np.zeros(4, np.float32)
                for n in range(1, more + 1):
                    if 0 <= edge + way * n < F and np.isnan(p.at[edge + way * n, 0]):
                        there, room = p.at[edge] + speed * n, 0.5 * np.abs(speed) * n
                        p.at[edge + way * n] = there + room * np.array([-1, -1, 1, 1], np.float32)
    return out


def _around(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])], np.float32)


def _doubts(r: Reading, places: list[Place], open_: list[Part], keep: Sequence[str]) -> list[Doubt]:
    out: list[Doubt] = []
    t = np.array(r.times)

    def covered(i: int, b: Box) -> bool:
        return any(not np.isnan(p.at[i, 0]) and _over(p.at[i], np.array(b))[0] > 0.8 for p in places)

    stay = [pv.squash(k) for k in keep]
    by: dict[tuple[str, str], Doubt] = {}
    for p in open_:
        q, k = r.looks[p.look].texts[p.line], r.looks[p.look]
        if covered(k.i, p.box):
            continue
        key = (p.hit.kind, pv.squash(p.text))
        a, b = t[int(min(u[0] for u in q.runs))], t[int(max(u[1] for u in q.runs))]
        if key in by:
            by[key].a, by[key].b = min(by[key].a, a), max(by[key].b, b)
        else:
            by[key] = Doubt(a, b, p.box, p.hit.why, k.t, p.hit.kind, pv.hint(p.hit.kind, p.text))
    out += by.values()
    small: dict[str, Doubt] = {}
    for k in r.looks:
        for q in k.texts:
            px = (q.box[3] - q.box[1]) * r.size[1]
            s = pv.squash(q.text)
            odd = q.conf < 0.45 and len(s) >= 4 and (sum(c.isdigit() for c in s) >= 5 or "@" in q.text)
            tiny = px < 9 and len(s) >= 6 and r.size[1] > 300
            if (odd or tiny) and not covered(k.i, q.box) and not any(w and w in s for w in stay):
                a, b = t[int(min(u[0] for u in q.runs))], t[int(max(u[1] for u in q.runs))]
                key2 = f"{'odd' if odd else 'tiny'} {round(q.box[1] * 12)}"
                if key2 in small:
                    d = small[key2]
                    d.a, d.b, d.box = min(d.a, a), max(d.b, b), (min(d.box[0], q.box[0]), min(d.box[1], q.box[1]), max(d.box[2], q.box[2]), max(d.box[3], q.box[3]))
                else:
                    small[key2] = Doubt(a, b, q.box, "could not be read well" if odd else f"text only {px:.0f} px tall, too small to be read reliably", k.t)
    out += small.values()
    for a, b, x0, y0, x1, y1 in r.loose:
        m = int((a + b) // 2)
        out.append(Doubt(float(t[int(a)]), float(t[int(b)]), (x0, y0, x1, y1), "kept changing faster than it was read", float(t[m])))
    return sorted(out, key=lambda d: d.a)


# --------------------------------------------------------------------------- into the form that is stored


def paths(at: np.ndarray, times: Sequence[float], still: bool = False, ends: tuple[bool, bool] = (True, True)) -> list[list[list[float]]]:
    """[[t, x0, y0, x1, y1], ...] with as few keys as hold the box within a third of a pixel or so.
    ends: whether the first and last frame are those of the file, so that a cover on them stays beyond."""
    if still:
        return [[[0.0, *(round(float(v), 5) for v in at[0])]]]
    ok = np.flatnonzero(~np.isnan(at[:, 0]))
    if not len(ok):
        return []
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.04
    out = []
    cuts = np.flatnonzero(np.diff(ok) > 1)
    for u, v in zip(np.r_[ok[0], ok[cuts + 1]], np.r_[ok[cuts], ok[-1]], strict=True):
        u, v = int(u), int(v)
        keys = [u]
        i = u
        while i < v:
            j = min(v, i + 1)
            hop = 1
            while j < v:  # as far as a straight line goes
                n = min(v, j + hop)
                f = (np.array(times[i : n + 1]) - times[i]) / max(1e-6, times[n] - times[i])
                if np.abs(at[i] + (at[n] - at[i]) * f[:, None] - at[i : n + 1]).max() < 2e-4:
                    j, hop = n, hop * 2
                elif hop > 1:
                    hop //= 2
                else:
                    break
            keys.append(j)
            i = j
        piece = [[round(float(times[k]), 4), *(round(float(x), 5) for x in at[k])] for k in dict.fromkeys(keys)]
        piece[0][0] = -1.0 if u == 0 and ends[0] else round(piece[0][0] - 0.4 * step, 4)
        end = round(float(times[v]) + (9e4 if v == len(times) - 1 and ends[1] else 0.6 * step), 4)
        piece.append([end, *piece[-1][1:]])
        out.append(piece)
    return out


def _size(p: Place, r: Reading) -> float:
    """How large the letters are, from the width of the line: the height a recogniser gives differs from row to row of one table."""
    from ..core.anim import EvalCtx
    from ..core.model import TextSpec
    from ..render.text import layout_text

    q = p.line
    wide = layout_text(TextSpec(text=q.text, font="Inter", weight=500, size=100, max_width=None), EvalCtx(w=8000, h=2000)).w
    ink = [v for u, v in q.ink if u < q.box[2] and v > q.box[0]]
    first = [u for u, v in q.ink if u < q.box[2] and v > q.box[0]]
    if not ink or wide < 10:
        return 0.0
    size = (max(ink) - min(first)) * r.size[0] / wide * 100 / r.size[1]
    return round(size, 5) if 0.5 < size / (q.box[3] - q.box[1]) < 1.3 else 0.0


def store(places: list[Place], r: Reading, style: str, color: str | None, still: bool = False, ends: tuple[bool, bool] = (True, True)) -> list[dict[str, Any]]:
    out = []
    for p in places:
        ps = paths(p.at, r.times, still, ends)
        if not ps:
            continue
        seed = int(hashlib.sha1(pv.squash(p.text).encode()).hexdigest()[:6], 16)
        out.append({
            "what": p.kind, "hint": pv.hint(p.kind, p.text), "style": style, "color": color, "ink": p.line.fg, "even": p.line.flat, "say": pv.made_up(p.kind, p.text, seed), "size": _size(p, r), "paths": ps, "sure": p.sure,
        })  # fmt: skip
    return out


def by_hand(r: Reading, q: Any, style: str, color: str | None, still: bool, length: float) -> dict[str, Any]:
    """A place the caller names: put for a time, or going with the text around it from one moment on, in both directions."""
    from ..core.errors import UserError

    how = 'Use {"box":[x0,y0,x1,y1],"t":3.2} or {"box":[...],"start":2,"end":5}, box in shares 0..1 of the picture'
    box = q.get("box") if isinstance(q, dict) else None
    if not isinstance(q, dict) or not isinstance(box, (list, tuple)) or len(box) != 4 or not all(isinstance(v, (int, float)) and -0.01 <= v <= 1.01 for v in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise UserError(f"add: {q!r} is not understood", how)
    if extra := set(q) - {"box", "t", "start", "end", "style", "color"}:
        raise UserError(f"add: {', '.join(sorted(extra))} is not understood", how)
    base = {"what": "place", "style": q.get("style") or style, "color": q.get("color") or color, "even": False, "say": ""}
    b = np.array(box, np.float32)
    if still:
        return {**base, "paths": [[[0.0, *(round(float(v), 5) for v in b)]]]}
    if "t" not in q:
        u, v = float(q.get("start", 0.0)), float(q.get("end", length))
        if not 0 <= u < v:
            raise UserError(f"add: {u:g} to {v:g} s is not a range", how)
        return {**base, "paths": [[[u if u > 0 else -1.0, *map(float, b)], [v if v < length - 0.05 else v + 9e4, *map(float, b)]]]}
    t = np.array(r.times)
    at = np.full((len(t), 4), np.nan, np.float32)
    here = int(np.argmin(np.abs(t - float(q["t"]))))
    n = min(range(len(r.looks)), key=lambda k: abs(r.looks[k].i - here))
    # the line whose place at that moment is nearest leads
    first = _leader(r, n, b, here)
    at[here] = b
    if first is None:
        lo, hi = here, here
        while lo > 0 and t[here] - t[lo] < 0.5:
            lo -= 1
        while hi + 1 < len(t) and t[hi] - t[here] < 0.5:
            hi += 1
        at[lo : hi + 1] = b
        return {**base, "paths": paths(at, r.times)}
    line, off = first
    for way in (-1, 1):
        k, i, cur = n, line, b - np.array([off[0], off[1], off[0], off[1]], np.float32)  # as it stands in look k
        while True:
            for i0, i1, dx, dy, *_ in r.looks[k].texts[i].runs:
                at[int(i0) : int(i1) + 1] = cur + np.array([dx, dy, dx, dy], np.float32)
            nxt = _hop(r, k, way, cur)
            if nxt is None:
                break
            k, i, cur = nxt
    return {**base, "paths": paths(_filled(at, t), r.times)}


def _leader(r: Reading, n: int, b: np.ndarray, here: int) -> tuple[int, tuple[float, float]] | None:
    best = None
    for i, q in enumerate(r.looks[n].texts):
        run = next((u for u in q.runs if u[0] <= here <= u[1]), None)
        if run is None:
            continue
        x, y = (q.box[0] + q.box[2]) / 2 + run[2], (q.box[1] + q.box[3]) / 2 + run[3]
        d = max(0.0, float(b[0]) - x, x - float(b[2])) * 0.5 + max(0.0, float(b[1]) - y, y - float(b[3]))
        if best is None or d < best[0]:
            best = (d, i, (float(run[2]), float(run[3])))
    return None if best is None else (best[1], best[2])


def _hop(r: Reading, k: int, way: int, cur: np.ndarray) -> tuple[int, int, np.ndarray] | None:
    """The same place in the look before or after, by the nearest line that is in both."""
    m = k + way
    if not 0 <= m < len(r.looks):
        return None
    late = max(k, m)
    y = float(cur[1] + cur[3]) / 2
    best = None
    for i, q in enumerate(r.looks[late].texts):
        if q.kin < 0:
            continue
        p = r.looks[late - 1].texts[q.kin]
        mine, other, j = (p, q, i) if way > 0 else (q, p, q.kin)
        d = abs((mine.box[1] + mine.box[3]) / 2 - y)
        if best is None or d < best[0]:
            dx, dy = other.box[0] - mine.box[0], (other.box[1] + other.box[3] - mine.box[1] - mine.box[3]) / 2
            best = (d, j, cur + np.array([dx, dy, dx, dy], np.float32))
    return None if best is None else (m, best[1], best[2])


def _filled(at: np.ndarray, t: np.ndarray) -> np.ndarray:
    ok = np.flatnonzero(~np.isnan(at[:, 0]))
    for u, v in zip(ok, ok[1:], strict=False):
        if v - u > 1 and t[v] - t[u] <= HOLD * 2:
            at[u + 1 : v] = _around(at[u], at[v])
    return at
