"""Ranking stretches of a long recording as stand-alone moments. Every number can be traced back to something in the recording."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._speech_text import Words, is_filler, plain
from ._story_text import Lang, Sentence, tidy_title

HOP = 0.02  # seconds per level value
WEIGHTS = {"hook": 26, "whole": 24, "substance": 18, "energy": 12, "pace": 8, "reaction": 8, "exchange": 4, "picture": 4, "topic": 40}
MEANING = {
    "hook": "how the first seconds grab", "whole": "starts and ends without missing context", "substance": "questions, numbers, strong words and a subject of its own",
    "energy": "louder, faster or livelier than the rest of the recording", "pace": "no dead air", "reaction": "laughter and applause", "exchange": "people answering each other",
    "picture": "cuts per minute", "topic": "how much of it is about the query",
}  # fmt: skip


@dataclass
class Recording:
    """Everything known about the recording, prepared once."""

    words: Words
    said: list[Sentence]
    lang: Lang
    length: float
    level: np.ndarray  # dBFS per HOP
    reactions: list[dict[str, Any]] | None = None  # {sound, t0, t1}
    cuts: list[float] | None = None
    query: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        spoken = [self.loud(s.t0, s.t1) for s in self.said]
        self.typical = float(np.median(spoken)) if spoken else -30.0
        self.spread = max(1.5, float(np.std(spoken))) if spoken else 3.0
        self.loudness = [(v - self.typical) / self.spread for v in spoken]
        rate = [len(s.tokens) / max(0.4, s.t1 - s.t0) for s in self.said]
        fair = [r for r, s in zip(rate, self.said) if len(s.tokens) >= 4] or rate or [1.0]
        self.rate_typical = float(np.median(fair))
        self.rate = [r / self.rate_typical if len(s.tokens) >= 4 else 1.0 for r, s in zip(rate, self.said)]
        self.content = [[t for t in s.tokens if self.carries(t)] for s in self.said]
        self.total = Counter(t for c in self.content for t in c)
        self.speakers = len({s.speaker for s in self.said if s.speaker})
        self.lean = [self.lang.leaning(s) for s in self.said]
        rests = [self.rest(s) for s in self.said[:-1]]
        long = max(0.8, 1.8 * float(np.median(rests))) if rests else 0.8
        # 0..1: how clearly one subject ends and the next begins after each sentence
        self.breaks = [min(1.0, max(0.0, q - long) / 0.6 + 0.3 * (q > long * 0.7)) for q in rests] + [1.0]
        self.hits = [[q for q in self.query if any(same_stem(q, t) for t in s.tokens)] for s in self.said]

    def carries(self, token: str) -> bool:
        """A word that says what a passage is about."""
        return len(token) > 3 and token not in self.lang.common and not is_filler(token, self.lang.code)

    def rest(self, s: Sentence) -> float:
        """The silence after a sentence, without the laughter in it."""
        return s.after - sum(max(0.0, min(q["t1"], s.t1 + s.after) - max(q["t0"], s.t1)) for q in self.reactions or [])

    def loud(self, a: float, b: float) -> float:
        q = self.level[int(a / HOP) : max(int(a / HOP) + 1, int(b / HOP))]
        return float(10 * np.log10(np.mean(10 ** (q / 10)) + 1e-10)) if len(q) else -100.0


def same_stem(q: str, t: str) -> bool:
    """robot = robots = robotic, carte = cartea = cartilor: endings differ, the first two thirds do not."""
    if q == t:
        return True
    k = max(4, math.ceil(max(len(q), len(t)) * 0.6))
    return len(q) >= 4 and len(t) >= 4 and q[:k] == t[:k]


@dataclass
class Moment:
    i: int  # sentences[i:j]
    j: int
    parts: dict[str, float]
    score: float
    why: list[str]
    watch: list[str]
    after: float = 0.0  # end of the laughter that belongs to the last line, if any


def short(s: str, n: int = 48) -> str:
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "..."


def said(s: str, n: int = 48) -> str:
    return f"'{short(s, n)}'"


def hook(r: Recording, i: int, j: int, why: list[str], watch: list[str]) -> float:
    """What a viewer gets in the first three or four seconds."""
    s, v = r.said[i], 0.25
    k = i  # a very short opener ("Listen.") counts together with the next sentence
    while k + 1 < j and r.said[k].t1 - s.t0 < 1.5:
        k += 1
    first = [t for q in r.said[i : k + 1] for t, w in timed(r, q) if w < s.t0 + 4]
    strong = [t for t in first if t in r.lang.strong]
    if r.lang.asks(s) or r.said[k].question and r.said[k].t1 < s.t0 + 6:
        v += 0.35 * (1 - 0.7 * r.lean[i][0])
        why.append(f"opens with a question: {said(s.text if s.question or k == i else r.said[k].text)}")
    if any(r.lang.number(t) for t in first):
        v += 0.2
        why.append("a number in the first seconds")
    if strong:
        v += 0.15 + 0.08 * min(2, len(strong) - 1)
        why.append(f"strong opening words: {', '.join(dict.fromkeys(strong))}")
    if any(t in r.lang.you for t in first):
        v += 0.1
    v += 0.12 if 3 <= len(s.tokens) <= 12 else 0.06 if len(s.tokens) <= 18 else 0
    if len(first) < 4:
        v -= 0.1
    if r.loudness[i] > 0.8:
        v += 0.1
    if s.tokens and is_filler(s.tokens[0], r.lang.code):
        v -= 0.15
        watch.append(f"starts with '{s.text.split()[0]}': trim it")
    return v


def timed(r: Recording, s: Sentence) -> list[tuple[str, float]]:
    return [(t, w["t0"]) for w in r.words[s.i : s.j] for t in plain(w["text"]).split()]


def whole(r: Recording, i: int, j: int, why: list[str], watch: list[str]) -> float:
    a, b = r.said[i], r.said[j - 1]
    opens = max(r.breaks[i - 1], 0.6 * (r.said[i - 1].speaker != a.speaker)) if i else 1.0
    closes = max(r.breaks[j - 1], 0.6 * (j < len(r.said) and r.said[j].speaker != b.speaker))
    v = 0.58 + 0.25 * opens + 0.17 * closes
    if not opens:
        k = next((k for k in range(i - 1, -1, -1) if not k or r.breaks[k - 1] > 0.3 or r.said[k - 1].speaker != a.speaker), 0)
        if a.t0 - r.said[k].t0 < 15:
            watch.append(f"starts in the middle; the thought begins at {r.said[k].t0:.1f} s: {said(r.said[k].text)}")
    inner = max(range(i, j - 1), key=lambda k: r.breaks[k], default=None)
    if inner is not None and r.breaks[inner] > 0.3:
        v -= 0.4 * r.breaks[inner]
        watch.append(f"a new subject may start at {r.said[inner + 1].t0:.1f} s, after a pause of {r.said[inner].after:.1f} s")
    lean, word = r.lean[i]
    if a.before > 3 and lean < 1:
        lean *= 0.5  # after a long pause a new thought begins, whatever its first word
    if lean:
        v -= 0.75 * lean
        if lean >= 0.6:
            watch.append(f"the first line leans on what came before ('{word}')")
    if i and r.said[i - 1].question and a.before < 2.5 and not a.question:
        v -= 0.3
        watch.append(f"answers a question that is left out: {said(r.said[i - 1].text)}")
    if not b.ends:
        v -= 0.45
        watch.append("the last sentence is not finished")
    elif b.question:
        v -= 0.25
        watch.append("ends on a question without its answer")
    elif j < len(r.said) and r.lean[j][0] >= 0.7 and b.after < 1.0 and r.said[j].speaker == b.speaker:
        v -= 0.2
        watch.append(f"the thought goes on after the end ({said(r.said[j].text, 30)})")
    elif b.after >= 0.8:
        why.append(f"ends on a finished sentence before a pause of {b.after:.1f} s" if j < len(r.said) else "ends where the talk ends")
    if a.before >= 0.8 and not lean and i:
        why.append("starts fresh after a pause")
    return v


def substance(r: Recording, i: int, j: int, why: list[str]) -> float:
    ss = r.said[i:j]
    n = len(ss)
    asks = sum(s.question for s in ss)
    numbers = [w["text"].strip(".,!?;:") for s in ss for w in r.words[s.i : s.j] if any(r.lang.number(t) for t in plain(w["text"]).split())]
    strong = Counter(t for s in ss for t in s.tokens if t in r.lang.strong)
    inside = Counter(t for c in r.content[i:j] for t in c)
    own = [t for t, c in inside.most_common() if c >= 2 and c >= 0.5 * r.total[t]]
    minutes = max(0.25, (ss[-1].t1 - ss[0].t0) / 60)
    v = 0.3 * min(1, asks / max(1, 0.25 * n)) + 0.25 * min(1, len(numbers) / minutes / 4) + 0.2 * min(1, sum(strong.values()) / minutes / 5) + 0.25 * min(1, len(own) / 3)
    if numbers:
        why.append(f"concrete: {', '.join(dict.fromkeys(numbers[:4]))}")
    if len(own) >= 2:
        why.append(f"a subject of its own: {', '.join(own[:4])}")
    if asks >= 2:
        why.append(f"{asks} questions")
    return v


def energy(r: Recording, i: int, j: int, why: list[str]) -> float:
    dur = np.array([s.t1 - s.t0 for s in r.said[i:j]])
    lv, rt = np.array(r.loudness[i:j]), np.array(r.rate[i:j])
    mean = float((lv * dur).sum() / dur.sum())
    lift = mean * r.spread
    fast = float((rt * dur).sum() / dur.sum())
    if lift > 1.5:
        why.append(f"{lift:.0f} dB louder than the rest of the talk")
    if fast > 1.15:
        why.append(f"{(fast - 1) * 100:.0f}% faster than usual")
    return 0.4 + 0.25 * mean + 0.6 * (fast - 1) + 0.12 * float(np.ptp(lv))


def reaction(r: Recording, a: float, b: float, why: list[str]) -> float | None:
    if r.reactions is None:
        return None
    near = [q for q in r.reactions if q["t1"] > a and q["t0"] < b + 1.5]
    if not near:
        return 0.0
    for name in dict.fromkeys(q["sound"] for q in near):
        t = next(q["t0"] for q in near if q["sound"] == name)
        why.append(f"{name} at {max(a, t):.1f} s")
    late = any(q["t1"] > b - 3 for q in near)  # a laugh at the end means the point landed
    return 0.45 + 0.12 * len(near) + 0.3 * late


def exchange(r: Recording, i: int, j: int, why: list[str]) -> float | None:
    if r.speakers < 2:
        return None
    who = [s.speaker for s in r.said[i:j]]
    turns = sum(a != b for a, b in zip(who, who[1:]))
    if turns >= 2:
        why.append(f"{len(set(who))} people, {turns + 1} turns")
    return min(1.0, turns / 4)


def pace(r: Recording, i: int, j: int, watch: list[str]) -> float:
    ss = r.said[i:j]
    holes = [r.words[k + 1]["t0"] - r.words[k]["t1"] for k in range(ss[0].i, ss[-1].j - 1)]
    dead = sum(h - 0.6 for h in holes if h > 0.6)
    worst = max(holes, default=0.0)
    if worst > 2.5:
        k = holes.index(worst) + ss[0].i
        watch.append(f"{worst:.1f} s without words at {r.words[k]['t1']:.1f} s")
    return 1.0 - 2.5 * dead / max(1.0, ss[-1].t1 - ss[0].t0)


def judge(r: Recording, i: int, j: int) -> Moment:
    why: list[str] = []
    watch: list[str] = []
    a, b = r.said[i].t0, r.said[j - 1].t1
    parts: dict[str, float | None] = {}
    if r.query:
        found = Counter(q for h in r.hits[i:j] for q in h)
        share = sum(bool(h) for h in r.hits[i:j]) / (j - i)
        parts["topic"] = min(1.0, 0.5 * len(found) / len(r.query) + 0.6 * share + 0.1 * bool(r.hits[i])) if found else 0.0
        if found:
            why.append(f"about {', '.join(found)} in {sum(bool(h) for h in r.hits[i:j])} of {j - i} sentences")
    parts |= {
        "hook": hook(r, i, j, why, watch), "whole": whole(r, i, j, why, watch), "substance": substance(r, i, j, why), "energy": energy(r, i, j, why),
        "pace": pace(r, i, j, watch), "reaction": reaction(r, a, b, why), "exchange": exchange(r, i, j, why),
        "picture": min(1.0, sum(a < c < b for c in r.cuts) / max(0.2, (b - a) / 60) / 12) if r.cuts else None,
    }  # fmt: skip
    got = {k: float(np.clip(v, 0, 1)) for k, v in parts.items() if v is not None}
    score = 100 * sum(WEIGHTS[k] * v for k, v in got.items()) / sum(WEIGHTS[k] for k in got)
    return Moment(i, j, {k: round(100 * v) for k, v in got.items()}, score, why, watch)


def windows(r: Recording, shortest: float, longest: float) -> list[tuple[int, int]]:
    out = []
    n = len(r.said)
    for i in range(n):
        for j in range(i + 1, n + 1):
            d = r.said[j - 1].t1 - r.said[i].t0
            if d > longest:
                break
            if d >= shortest:
                out.append((i, j))
    return out


def pick(r: Recording, count: int, shortest: float, longest: float, progress: Callable[[float], None]) -> tuple[list[Moment], list[Moment]]:
    """(the picks, best first; every candidate, best first). Picks never share material and differ in what they talk about."""
    todo = windows(r, shortest, longest)
    found = []
    for k, (i, j) in enumerate(todo):
        if k % 500 == 0:
            progress(k / len(todo))
        if not r.query or any(r.hits[i:j]):
            found.append(judge(r, i, j))
    found.sort(key=lambda m: (-m.score, m.i, m.j))
    bags = [Counter(t for c in r.content[m.i : m.j] for t in c) for m in found[:4000]]
    left = list(range(len(bags)))
    picks: list[int] = []
    while left and len(picks) < count:
        like = lambda k: max((alike(bags[k], bags[p]) for p in picks), default=0.0)  # noqa: E731
        best, best_v = -1, -1e9
        for k in left:
            if found[k].score <= best_v:
                break  # sorted: nothing further down can win
            v = found[k].score - 30 * like(k)
            if v > best_v:
                best, best_v = k, v
        picks.append(best)
        m = found[best]
        left = [k for k in left if found[k].j <= m.i or found[k].i >= m.j]
    return [found[k] for k in sorted(picks)], found


def alike(a: Counter[str], b: Counter[str]) -> float:
    dot = sum(v * b[k] for k, v in a.items())
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values())) if dot else 0.0


def quiet_at(level: np.ndarray, a: float, b: float) -> float | None:
    """The quietest moment between two times."""
    i, j = math.ceil(a / HOP), int(b / HOP)
    if j - i < 1 or j > len(level):
        return None
    return (i + int(np.argmin(level[i:j]))) * HOP + HOP / 2


def edges(r: Recording, m: Moment, lead: float = 0.2, tail: float = 0.45) -> tuple[float, float]:
    """Cut points in the pauses around a moment: a breath before the first word, the last word and any laugh after it left whole."""
    a, b = r.said[m.i], r.said[m.j - 1]
    prev = r.words[a.i - 1]["t1"] if a.i else 0.0
    nxt = r.words[b.j]["t0"] if b.j < len(r.words) else r.length
    start, end = a.t0, b.t1
    if a.t0 > prev:
        lo = max(prev, a.t0 - lead)
        start = lo if a.i == 0 or a.t0 - prev > 2 * lead else quiet_at(r.level, lo, a.t0) or (lo + a.t0) / 2
    if nxt > b.t1:
        far = tail
        for q in r.reactions or []:
            if q["t0"] < b.t1 + 1.2 and q["t1"] > b.t1 + 0.2:
                far = max(far, min(q["t1"] - b.t1 + 0.1, 4.0))
        hi = min(nxt, b.t1 + far)
        end = hi if nxt - b.t1 > far + 0.1 else quiet_at(r.level, b.t1, hi) or (b.t1 + hi) / 2
        m.after = end if far > tail else 0.0
    return round(min(start, a.t0), 3), round(max(end, b.t1), 3)


def title(r: Recording, m: Moment) -> str:
    """The most telling sentence of the moment, as a heading."""

    def appeal(s: Sentence, k: int) -> float:
        n = len(s.tokens)
        v = 1.2 * s.question + 0.7 * any(r.lang.number(t) for t in s.tokens) + 0.6 * min(2, sum(t in r.lang.strong for t in s.tokens)) + 0.3 * len({t for t in s.tokens if any(same_stem(q, t) for q in r.query)})
        inside = Counter(t for c in r.content[m.i : m.j] for t in c)
        v += 0.25 * min(3, sum(inside[t] >= 2 for t in set(r.content[k])))
        v -= 0.8 * r.lean[k][0] + (0.8 if n < 3 else 0) + 0.06 * max(0, n - 10) + (0.3 if not s.ends else 0)
        return v + 0.2 * (k == m.i)

    best = max(range(m.i, m.j), key=lambda k: (appeal(r.said[k], k), -k))
    return tidy_title(r.said[best].text, r.lang)
