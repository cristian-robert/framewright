"""Does a generated voice say its text? Two recognisers write down what they hear, letter by letter against what was meant."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _speech_asr as asr
from . import _speech_models as models
from ._speech_spoken import Said, speakable
from ._speech_text import plain, sound

Words = list[dict[str, Any]]
SURE = 0.75  # below this a recogniser is guessing


@dataclass
class Ear:
    """One word as one recogniser heard it."""

    like: float = 0.0  # share of its letters that were heard, 1 = all and nothing else
    conf: float = 0.0
    text: str = ""
    t0: float | None = None
    t1: float | None = None


@dataclass
class Verdict:
    words: list[dict[str, Any]] = field(default_factory=list)  # per written word: {ok, score, heard, conf}
    times: list[tuple[float, float] | None] = field(default_factory=list)  # per written word, seconds in the line
    extra: list[str] = field(default_factory=list)  # heard, but not in the text
    score: float = 0.0  # 0..1, to compare takes
    by: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(w["ok"] for w in self.words) and not self.extra


def pair_letters(a: str, b: str) -> list[tuple[int | None, int | None]]:
    """Cheapest way to turn a into b: pairs of positions, None where one side has nothing."""
    n, m = len(a), len(b)
    A, B = np.frombuffer(a.encode("utf-32-le"), np.uint32), np.frombuffer(b.encode("utf-32-le"), np.uint32)
    cost = np.zeros((n + 1, m + 1), np.float32)
    cost[:, 0], cost[0] = np.arange(n + 1), np.arange(m + 1)
    ramp = np.arange(m + 1, dtype=np.float32)
    for i in range(1, n + 1):
        best = np.minimum(cost[i - 1, :-1] + 1.1 * (B != A[i - 1]), cost[i - 1, 1:] + 1)
        row = np.concatenate([[cost[i, 0]], best])
        cost[i] = np.minimum.accumulate(row - ramp) + ramp  # insertions run along the row
    out: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and abs(cost[i, j] - cost[i - 1, j - 1] - 1.1 * float(A[i - 1] != B[j - 1])) < 1e-3:
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and abs(cost[i, j] - cost[i - 1, j] - 1) < 1e-3:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def _letters(s: str) -> str:
    return plain(s).replace(" ", "").replace("'", "").replace("_", "")


def hear(meant: list[str], heard: Words) -> tuple[list[Ear], list[str]]:
    """What each meant word was heard as, and the heard words that belong to none of them."""
    a = [_letters(m) for m in meant]
    b = [_letters(h["text"]) for h in heard]
    pairs = pair_letters("".join(a), "".join(b))
    owner_a = [i for i, s in enumerate(a) for _ in s]
    owner_b = [(j, k) for j, s in enumerate(b) for k in range(len(s))]
    ears = [Ear() for _ in a]
    hits, extra_letters = [0] * len(a), [0] * len(a)
    touched: list[dict[int, int]] = [{} for _ in a]
    used = [0] * len(b)
    at = 0
    text_a, text_b = "".join(a), "".join(b)
    for p, q in pairs:
        if p is not None:
            at = owner_a[p]
        if q is None or not a:
            continue
        j, k = owner_b[q]
        if p is None:
            # a letter too many counts against the word whose neighbour letters come from the same heard word
            if touched[at].get(j):
                extra_letters[at] += 1
            continue
        w = at
        same = text_a[p] == text_b[q]
        hits[w] += same
        used[j] += same
        touched[w][j] = touched[w].get(j, 0) + 1
        h = heard[j]
        step = (h["t1"] - h["t0"]) / max(1, len(b[j]))
        s, e = h["t0"] + k * step, h["t0"] + (k + 1) * step
        ears[w].t0 = s if ears[w].t0 is None else min(ears[w].t0, s)  # type: ignore[type-var]
        ears[w].t1 = e if ears[w].t1 is None else max(ears[w].t1, e)  # type: ignore[type-var]
    for i, s in enumerate(a):
        js = sorted(touched[i])
        ears[i].text = " ".join(heard[j]["text"] for j in js)
        if not s:
            ears[i].like = ears[i].conf = 1.0
            continue
        ears[i].like = hits[i] / (len(s) + extra_letters[i])
        ears[i].conf = min((float(heard[j].get("conf", 1.0)) for j in js if used[j]), default=0.0)
    extra = [heard[j]["text"] for j in range(len(b)) if len(b[j]) > 1 and used[j] < 0.34 * len(b[j])]
    return ears, extra


LINKS = {"ro": {"si", "de"}, "en": {"and"}}
COUNTING = re.compile(r"(zero|un|una|unu|o|doi|doua|trei|patru|cinci|sase|sapte|opt|noua|zece|\w+sprezece|\w+zeci|suta|sute|mie|mii|milion|milioane|miliarde?|virgula|"
                      r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|(twen|thir|for|fif|six|seven|eigh|nine)ty(\w+)?|hundred|thousand|million|billion|point|oh)$")  # fmt: skip


def _join_numbers(texts: list[str], lang: str) -> list[str]:
    """The same words without the "and" and "of" that stand between parts of a number."""
    links = LINKS.get(lang.split("-")[0].lower(), set())
    flat = [(i, w) for i, t in enumerate(texts) for w in t.replace("-", " ").split()]
    key = [plain(w) for _, w in flat]
    out: list[list[str]] = [[] for _ in texts]
    for k, (i, w) in enumerate(flat):
        if key[k] in links and 0 < k < len(flat) - 1 and COUNTING.match(key[k - 1]) and COUNTING.match(key[k + 1]):
            continue
        out[i].append(w)
    return [" ".join(w) for w in out]


def compare(said: list[Said], heard: Words, lang: str) -> tuple[list[Ear], list[str]]:
    """A recogniser writes "e-mail" or "23.225" where the voice was told "imeil" or the number in words: the better match of both counts."""
    if not heard:
        return [Ear() for _ in said], []
    spoken: Words = []
    for h, s in zip(heard, speakable(" ".join(h["text"] for h in heard), lang)):
        spoken.append({**h, "text": s.say})
    # a recogniser writes "twenty-three thousand and five" as 23.000 5: the little words between numbers are lost, so they do not count
    bare = _join_numbers([h["text"] for h in spoken], lang)
    spoken = [{**h, "text": t} for h, t in zip(spoken, bare)]
    a, extra_a = hear(_join_numbers([s.say for s in said], lang), spoken)
    b, extra_b = hear([s.text for s in said], heard)
    out = []
    for x, y, s in zip(a, b, said):
        e = x if x.like >= y.like else y
        if e.like < 1 and e.text and sound(e.text) == sound(s.say):  # only spelled differently
            e.like = 1.0
        if e.t0 is None and x.t0 is not None:
            e.t0, e.t1 = x.t0, x.t1
        e.text = y.text or x.text
        out.append(e)
    return out, extra_a if len(extra_a) <= len(extra_b) else extra_b


def judge(said: list[Said], heard: dict[str, Words], lang: str) -> Verdict:
    """The verdict on one line from what each recogniser wrote."""
    v = Verdict(by=list(heard))
    if not heard:
        return v
    views = {k: compare(said, ws, lang) for k, ws in heard.items()}
    ears = [e for e, _ in views.values()]
    for i, s in enumerate(said):
        es = [e[i] for e in ears]
        full = [e for e in es if e.like > 0.99]
        # one recogniser may complete a garbled word to the likely one: it counts only when it is sure, or when the other agrees
        if len(es) == 1:
            ok = bool(full) and full[0].conf >= SURE
        else:
            ok = (len(full) == 2 and max(e.conf for e in full) >= 0.5) or (len(full) == 1 and full[0].conf >= SURE and min(e.like for e in es) >= 0.6)
        score = float(np.mean([e.like * (0.6 + 0.4 * min(1.0, e.conf / 0.9)) for e in es]))
        d: dict[str, Any] = {"text": s.text, "ok": ok, "score": round(score, 3)}
        if not ok:
            d["heard"] = list(dict.fromkeys(e.text or "(nothing)" for e in es))
            d["conf"] = round(min(e.conf for e in es), 2)
        v.words.append(d)
        timed = [(e.t0, e.t1) for e in es if e.t0 is not None and e.t1 is not None and e.like >= 0.5]
        # two clocks are better than one, unless one of them is lost
        both = len(timed) == 2 and abs(timed[0][0] - timed[1][0]) < 0.25
        v.times.append((float(np.mean([a for a, _ in timed])), float(np.mean([b for _, b in timed]))) if both else timed[0] if timed else None)
    lists = [x for _, x in views.values()]
    if all(lists):  # only words that every recogniser heard on top
        v.extra = min(lists, key=len)
    weight = [max(1, len(s.say)) for s in said] or [1]
    v.score = float(np.average([w["score"] for w in v.words], weights=weight)) - 0.1 * len(v.extra) - 0.05 * sum(not w["ok"] for w in v.words) if v.words else 0.0
    return v


def listen(x: np.ndarray, lang: str, engine: str) -> Words:
    """What one recogniser hears in a line of 16 kHz sound, with times in the line."""
    pad = 0.3
    peak = float(np.abs(x).max(initial=0))
    if peak < 1e-3:
        return []
    y = np.concatenate([np.zeros(int(pad * asr.SR16), np.float32), x * (0.35 / peak), np.zeros(int(pad * asr.SR16), np.float32)])
    if engine == "parakeet":
        ws, late = asr.parakeet_words(y, []), asr.PARAKEET_LATE
    else:
        ws, late = asr.whisper_words(y, engine, lang, [], ""), asr.WHISPER_LATE
    models.rest()
    end = len(x) / asr.SR16
    return [{**w, "t0": min(max(0.0, w["t0"] - pad - late), end), "t1": min(max(0.0, w["t1"] - pad - late), end)} for w in ws]


def ears_for(lang: str) -> list[str]:
    """The recognisers that know a language, most literal first."""
    two = lang.split("-")[0].lower()
    return (["parakeet"] if two in asr.PARAKEET else []) + ["whisper-turbo" if two in asr.TURBO else "whisper-large"]


def dismiss(ears: list[str]) -> None:
    """Take the recognisers out of memory: about 1 GB each, and seconds to load again."""
    for e in ears:
        models.unload({"parakeet": "parakeet-v3"}.get(e, e))
