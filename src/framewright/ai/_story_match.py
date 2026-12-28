"""Finding the lines of a script in what was really said: other spelling, misheard words, repeats and false starts included.

A line is compared with a transcript letter by letter, without spaces, so "cannot" fits "can not" and "Selia" nearly fits "Celia". The words
of each place found are then paired up to tell what is missing, added or different.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ._speech_text import Words, is_filler, plain, sound, sounds_like
from ._story_text import NUMBERS

SKIP = 0.9  # price of a letter that was said but is not in the script; a wrong or missing letter costs 1
TURNS = {"not", "no", "never", "nu", "nici", "niciodata", "fara", "without"}  # with or without one of these a line says the opposite
SPELLED = {plain(w) for ws in NUMBERS.values() for w in ws} | {"one", "un", "una", "unu", "o"}


@dataclass
class Line:
    n: int  # 1-based place in the script
    text: str
    speaker: str | None = None

    @property
    def words(self) -> list[str]:
        return [w for w in (plain(t) for t in self.text.split()) if w]


@dataclass
class Take:
    asset: str
    i: int  # words[i:j] of the asset's transcript
    j: int
    t0: float
    t1: float
    score: float  # 0..1
    heard: str
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    changed: list[tuple[str, str]] = field(default_factory=list)  # (script, heard)
    order: int = 0  # place in the order of recording, over all assets
    speaker: str | None = None


def script_lines(script: str | list[str], speakers: set[str]) -> tuple[list[Line], list[str]]:
    """(lines to find, what was left out). One line per row; a single block of text is split at its full stops. Stage directions in
    brackets, headings and rules go; a name in front ("ANNA: ...") says who speaks."""
    rows = [str(s) for s in script] if isinstance(script, list) else script.splitlines()
    rows = [r.strip() for r in rows if r.strip()]
    if len(rows) == 1 and not isinstance(script, list):
        rows = re.split(r"(?<=[.?!…])\s+(?=[^\W\d_a-z]|[\"“„«'¿¡\d])", rows[0])
    out: list[Line] = []
    left: list[str] = []
    known = {plain(s): s for s in speakers}
    for r in rows:
        t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", r)
        t = re.sub(r"^\s*(?:[-*•–—]\s+|\d+[.)]\s+)", "", t).strip()
        who = None
        m = re.match(r"([^\W\d_][\w .'’-]{0,24}):\s+(?=\S)", t)
        if m and (m.group(1).isupper() or plain(m.group(1)) in known):
            who, t = known.get(plain(m.group(1))), t[m.end() :]
        heading = r.startswith("#") or re.match(r"(INT|EXT|FADE|CUT TO)\b[ .:/]", r)
        if heading or not plain(t).strip():
            left.append(r[:60])
        else:
            out.append(Line(len(out) + 1, re.sub(r"\s+", " ", t), who))
    return out, left


class Speech:
    """A transcript as one long row of letters that knows which word each letter belongs to."""

    def __init__(self, asset: str, words: Words, order: int):
        self.asset, self.words, self.order = asset, words, order
        self.bare = [plain(w["text"]).replace(" ", "").replace("'", "") for w in words]
        self.owner = np.repeat(np.arange(len(words)), [len(b) for b in self.bare])
        self.letters = codes("".join(self.bare))
        n = len(self.letters)
        first = np.ones(n, bool)
        first[1:] = self.owner[1:] != self.owner[:-1]
        self.first = first  # letters that begin a word
        self.last = np.append(first[1:], True) if n else first

    def fits(self, line: str, most: int = 12) -> list[tuple[int, int, float]]:
        """Places where the line may be: word ranges [i, j) with a score, best first, not overlapping."""
        s = codes(line)
        m, n = len(s), len(self.letters)
        if not m or not n:
            return []
        # cost[j] = cheapest way to read s[:k] in letters that end at j; begin[j] = where that reading starts
        far = 1e6
        cost = np.append(np.where(self.first, 0.0, far), far)
        begin = np.arange(n + 1)
        ramp = np.arange(n + 1) * SKIP
        at = np.arange(n + 1)
        for k in range(m):
            swap = np.empty(n + 1)
            swap[0] = far
            swap[1:] = cost[:-1] + (self.letters != s[k])
            drop = cost + 1
            take = swap <= drop
            base = np.where(take, swap, drop)
            origin = np.where(take, np.append(0, begin[:-1]), begin)
            low = np.minimum.accumulate(base - ramp)
            idx = np.maximum.accumulate(np.where(base - ramp <= low + 1e-9, at, 0))
            cost, begin = low + ramp, origin[idx]
        ends = np.flatnonzero(self.last) + 1
        score = 1 - cost[ends] / m
        out: list[tuple[int, int, float]] = []
        for e in np.argsort(-score, kind="stable"):
            if score[e] < 0.4 or len(out) >= most:
                break
            b, end = int(begin[ends[e]]), int(ends[e])
            if end <= b:
                continue
            i, j = int(self.owner[b]), int(self.owner[end - 1]) + 1
            if all(j <= p or i >= q for p, q, _ in out):
                out.append((i, j, float(score[e])))
        return out


def codes(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("utf-32-le"), np.uint32).astype(np.int64)


def word_fit(a: str, b: str) -> float:
    """1 = the same word, 0 = another word. A number may be spelled either way."""
    if a == b:
        return 1.0
    if a.isdigit() != b.isdigit() and (a in SPELLED or b in SPELLED or a.isdigit() and b.isdigit()):
        return 0.9
    if min(len(a), len(b)) <= 2 and sound(a) != sound(b):
        return 0.0
    r = sounds_like(a, b)
    return r if r >= 0.6 else 0.0


Pair = tuple[tuple[int, ...], tuple[int, ...], float]


def pair_words(want: list[str], have: list[str]) -> list[Pair]:
    """Line up two wordings: (places in want, places in have, fit). An empty side means missing or added; two places on one side are
    words written together on the other: "we are" = "we're", "robothand" = "robot hand"."""
    n, m = len(want), len(have)
    steps = ((1, 1), (2, 1), (1, 2), (0, 1), (1, 0))
    best = np.zeros((n + 1, m + 1))
    back: dict[tuple[int, int], tuple[int, int, float]] = {}
    for i in range(n + 1):
        for j in range(m + 1):
            for p, q in steps:
                if p > i or q > j:
                    continue
                f = 0.0
                if p and q:
                    a, b = "".join(want[i - p : i]), "".join(have[j - q : j])
                    short = p + q > 2 and "'" in a + b  # "I am" = "I'm"
                    f = sounds_like(a, b) if short else word_fit(a.replace("'", ""), b.replace("'", ""))
                    if not f or p + q > 2 and f < (0.75 if short else 0.92):
                        continue
                v = best[i - p, j - q] + f * p
                if (i, j) not in back or v > best[i, j] + 1e-9:
                    best[i, j], back[i, j] = v, (p, q, f)
    out: list[Pair] = []
    i, j = n, m
    while i or j:
        p, q, f = back[i, j]
        out.append((tuple(range(i - p, i)), tuple(range(j - q, j)), f))
        i, j = i - p, j - q
    return out[::-1]


def compare(line: Line, sp: Speech, i: int, j: int, letters: float) -> Take:
    """Judge one place word by word."""
    ws = sp.words[i:j]
    want = line.words
    have = [plain(w["text"]).replace(" ", "") for w in ws]
    pairs = pair_words(want, have)
    size = [len(w) + 1 for w in want]
    got = sum(f * size[k] for a, b, f in pairs if b for k in a)
    lost = [k for a, b, _ in pairs if not b for k in a]
    extra = [k for a, b, _ in pairs if not a for k in b if have[k]]
    slips = [k for k in extra if is_filler(ws[k]["text"], "") or k and have[k] == have[k - 1] or k + 1 < len(have) and have[k] == have[k + 1]]
    words = (got - 0.4 * sum(len(have[k]) + 1 for k in extra if k not in slips) - 0.12 * len(slips)) / sum(size)  # an "um" can be cut out later
    letters = min(1.0, letters + SKIP * sum(len(have[k]) for k in slips) / sum(len(w) for w in want))
    holes = sum(q["t0"] - p["t1"] > 1.2 for p, q in zip(ws, ws[1:]))
    score = 0.4 * letters + 0.6 * words - 0.03 * holes - 0.15 * any(q in TURNS for q in (*(want[k] for k in lost), *(have[k] for k in extra)))
    raw = [w.strip(".,!?;:\"“”„") for w in line.text.split() if plain(w)]
    heard = [w["text"].strip(".,!?;:\"“”„") for w in ws]
    changed = [(" ".join(raw[k] for k in a), " ".join(heard[k] for k in b)) for a, b, f in pairs if a and b and f < 0.86 and len(a) == len(b)]
    return Take(
        sp.asset, i, j, ws[0]["t0"], ws[-1]["t1"], round(float(np.clip(score, 0, 1)), 3), " ".join(w["text"] for w in ws),
        [raw[k] for k in lost], [heard[k] for k in extra], changed, sp.order, ws[0].get("speaker"),
    )  # fmt: skip


def tighten(line: Line, sp: Speech, i: int, j: int) -> tuple[int, int]:
    """Drop words at the ends that are not in the line: a neighbour's "so", a hesitation."""
    want = [w.replace("'", "") for w in line.words]
    text = "".join(want)
    starts, ends = [*want[:3], "".join(want[:2])], [*want[-3:], "".join(want[-2:])]

    def stray(k: int, near: list[str]) -> bool:
        return is_filler(sp.words[k]["text"], "") or sp.bare[k] not in text and not any(word_fit(w, sp.bare[k]) for w in near)

    while j - i > 1 and stray(i, starts):
        i += 1
    while j - i > 1 and stray(j - 1, ends):
        j -= 1
    return i, j


def find_takes(line: Line, speech: list[Speech]) -> list[Take]:
    """Every place where the line was said, best first."""
    text = "".join(w.replace(" ", "").replace("'", "") for w in line.words)
    out = []
    for sp in speech:
        for i, j, letters in sp.fits(text):
            i, j = tighten(line, sp, i, j)
            t = compare(line, sp, i, j, letters)
            if line.speaker and t.speaker and plain(t.speaker) != plain(line.speaker):
                t.score = round(t.score * 0.8, 3)
            out.append(t)
    return sorted(out, key=lambda t: (-t.score, -t.order, -t.t0))


NEAR = 0.05  # takes this close in score count as equally good; then the later one wins


def follows(a: Take, b: Take) -> bool:
    """b was said right after a, in the same recording."""
    return a.asset == b.asset and a.j <= b.i and b.t0 - a.t1 < 6 and b.i - a.j < 12


def choose(lines: list[Line], takes: list[list[Take]], least: float) -> list[Take | None]:
    """One take per line: the best wording, among equals the latest; a short line that is said in many places goes with its neighbours."""
    paths: list[tuple[float, list[Take | None]]] = [(0.0, [])]
    for line, found in zip(lines, takes):
        ok = [t for t in found if t.score >= least][:10]
        if not ok:
            paths = [(v, [*p, None]) for v, p in paths]
            continue
        top = ok[0].score
        late = max((t for t in ok if t.score >= top - NEAR), key=lambda t: (t.order, t.t0))
        bond = 0.15 if len(line.words) <= 3 else 0.03
        new = []
        for t in ok:
            here = t.score + (0.06 if t is late else 0.0)
            best = max(paths, key=lambda q: q[0] + link(q[1], t, bond))
            new.append((best[0] + here + link(best[1], t, bond), [*best[1], t]))
        paths = new
    return max(paths, key=lambda q: q[0])[1]


def link(path: list[Take | None], t: Take, bond: float) -> float:
    before = next((q for q in reversed(path) if q), None)
    if before is None:
        return 0.0
    if any(q and q.asset == t.asset and q.i < t.j and t.i < q.j for q in path):
        return -0.3  # the same words cannot serve two lines
    return bond if follows(before, t) else 0.0


def broken_off(line: Line, t: Take) -> bool:
    """A false start: the first words are there, the rest never came."""
    raw = [plain(w) for w in line.text.split() if plain(w)]
    return 0 < len(t.missing) <= len(raw) - 2 and raw[-len(t.missing) :] == [plain(w) for w in t.missing] and len(t.extra) + len(t.changed) <= 1


def reason(line: Line, t: Take, found: list[Take], before: Take | None) -> str:
    """Why this take, in words. ``found`` holds every take, false starts too."""
    starts = [q for q in found if q is not t and broken_off(line, q)]
    whole = [q for q in found if q not in starts]
    good = [q for q in whole if q.score >= t.score - NEAR]
    if len(whole) == 1:
        s = "the only complete take" if starts else "the only take"
    elif len(good) == 1:
        s = f"the best wording of {len(whole)} takes"
    elif t is max(good, key=lambda q: (q.order, q.t0)):
        s = f"the latest of {len(good)} equally good takes" + (f" ({len(whole)} in all)" if len(whole) > len(good) else "")
    elif before and follows(before, t):
        s = "said right after the line before it"
    else:
        s = f"the best wording of {len(whole)} takes"
    return s + (f"; {len(starts)} broken off" if starts else "")
