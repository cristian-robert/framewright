"""A voice-over: the parts that are bought in one go, the exact time of every written word, and what recognisers make of it."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.paths import cache_dir
from . import _speech_asr as asr
from . import _speech_check as chk
from . import _speech_eleven as eleven
from . import _speech_models as models
from ._speech_spoken import Said, other_reading, speakable
from ._speech_text import spread

Progress = Callable[[float, str], None]
SLOWEST, FASTEST = 0.8, 1.2  # what a finished voice can be slowed down or hurried by without sounding treated
LONGEST = 800  # characters said in one go: long enough for a melody across sentences, short enough to lose little
TAG = re.compile(r"\[[^\[\]\d][^\[\]]{0,60}\]")  # [whispers], [excited]: directions for the voice, not part of the text
IPA = re.compile(r"/([^/\s]+)/")
SOUNDS = str.maketrans({"ʃ": "ș", "ʒ": "j", "ŋ": "n", "ɡ": "g", "θ": "t", "ð": "d", "æ": "e", "ʌ": "a", "ə": "ă", "ɨ": "î", "ɪ": "i", "ʊ": "u", "ɛ": "e", "ɔ": "o", "ɑ": "a", "ɐ": "a", "ɹ": "r", "ɾ": "r", "ʁ": "r", "ʤ": "gi", "ʧ": "ci", "ˈ": "", "ˌ": "", "ː": "", ".": ""})  # fmt: skip


@dataclass
class Part:
    """What is said, and paid for, in one go."""

    words: list[str]  # as written
    told: str  # what the voice gets
    spans: list[tuple[int, int]]  # where each written word is in ``told``
    said: list[Said]  # how each word should sound, in full, to compare with what is heard
    sentences: list[tuple[int, int]]  # ranges of words
    pause: float = 0.0  # silence after it


@dataclass
class Take:
    """One part as it was spoken: mono sound at 48 kHz and the time of every written word."""

    y: np.ndarray
    words: list[dict[str, Any]]
    how: str
    verdict: chk.Verdict = field(default_factory=chk.Verdict)

    @property
    def seconds(self) -> float:
        from ..audio.source import SR

        return len(self.y) / SR


def sentences(text: str, longest: int = 280) -> list[list[str]]:
    """Sentences by paragraph."""
    out: list[list[str]] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        marked = re.sub(r"([.!?…。！？][\"'”’»)]*)\s+(?=[^\s\d,;a-zăâîșț])", r"\1\n", para)
        marked = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|St|Sr|Jr|No|Nr|Str|dl|dna|Hr|Fr|Sra|vs|etc|[A-Z])\.\n", r"\1. ", marked)
        bits: list[str] = []
        for s in (" ".join(q.split()) for q in marked.split("\n") if q.strip()):
            bits.append(s)
            while len(bits[-1]) > longest:
                t = bits.pop()
                cut = max((t.rfind(c, 40, longest) for c in (";", ":", ",", " – ", " - ")), default=-1)
                cut = cut if cut > 40 else t.rfind(" ", 0, longest)
                cut = cut if cut > 0 else longest
                bits += [t[: cut + 1].strip(), t[cut + 1 :].strip()]
        out.append([b for b in bits if b])
    return out


def by_ear(say: str) -> str:
    """/ˈpliro/ in letters a recogniser may write."""
    return IPA.sub(lambda m: m[1].translate(SOUNDS), say)


def part(lines: list[str], lang: str, custom: dict[str, str], model: str, pause: float = 0.0) -> Part:
    """Sentences to be said in one go. Romanian numbers, dates and abbreviations are spelled out; in other languages the voice reads them itself."""
    can = eleven.MODELS[model]
    words: list[str] = []
    ranges: list[tuple[int, int]] = []
    tags: dict[int, list[str]] = {}
    for ln in lines:
        a = len(words)
        at = 0
        for m in TAG.finditer(ln):
            words += ln[at : m.start()].split()
            tags.setdefault(len(words), []).append(m[0])
            at = m.end()
        words += ln[at:].split()
        if len(words) > a:
            ranges.append((a, len(words)))
    text = " ".join(words)
    full = speakable(text, lang, custom)
    sent = full if lang.startswith("ro") else speakable(text, lang, custom, full=False)
    told, spans = "", []
    for i, s in enumerate(sent):
        for t in tags.get(i, []) if can.tags else []:
            told += (" " if told else "") + t
        say = s.say if can.tags else by_ear(s.say)
        told += " " if told and say else ""
        spans.append((len(told), len(told) + len(say)))
        told += say
    for t in tags.get(len(sent), []) if can.tags else []:
        told += " " + t
    return Part(words, told, spans, [Said(s.text, by_ear(s.say)) for s in full], ranges, pause)


def script(text: str, lang: str, custom: dict[str, str], model: str) -> list[Part]:
    """A text as parts: one per paragraph, and more when a paragraph is long."""
    out: list[Part] = []
    longest = min(LONGEST, eleven.MODELS[model].longest // 2)
    for para in sentences(text):
        group: list[str] = []
        for s in para:
            if group and len(" ".join(group)) + len(s) > longest:
                out.append(part(group, lang, custom, model, 0.3))
                group = []
            group.append(s)
        out.append(part(group, lang, custom, model, 0.6))
    out = [p for p in out if p.words]
    if out:
        out[-1].pause = 0.0
    return out


def orders(parts: list[Part], voices: list[dict[str, Any]], lang: str, model: str, settings: dict[str, float] | None = None, takes: dict[int, int] | None = None) -> list[eleven.Order]:
    two = lang.split("-")[0].lower()
    told = [p.told for p in parts]
    return [
        eleven.Order(p.told, v, two, model, settings, (takes or {}).get(i, 1), before=told[i - 1] if i else "", after=told[i + 1] if i + 1 < len(told) else "")
        for i, (p, v) in enumerate(zip(parts, voices))
    ]  # fmt: skip


# ---- the times


def char_times(told: str, alignment: dict[str, Any] | None) -> list[tuple[float, float] | None]:
    """When each character of ``told`` is said."""
    if not alignment or not alignment.get("characters"):
        return [None] * len(told)
    chars, when = "", []
    for c, a, b in zip(alignment["characters"], alignment["character_start_times_seconds"], alignment["character_end_times_seconds"]):
        chars += c
        when += [(float(a), float(b))] * len(c)
    if chars == told:
        return list(when)
    out: list[tuple[float, float] | None] = [None] * len(told)  # they changed something on the way: spaces, quotes
    for i, j, n in difflib.SequenceMatcher(None, told, chars, autojunk=False).get_matching_blocks():
        out[i : i + n] = when[j : j + n]
    return out


def word_times(p: Part, alignment: dict[str, Any] | None) -> list[tuple[float, float] | None]:
    """When each written word is said, from its first to its last letter; None where nothing is said for it."""
    at = char_times(p.told, alignment)
    out: list[tuple[float, float] | None] = []
    for a, b in p.spans:
        ts = [at[k] for k in range(a, b) if p.told[k].isalnum() and at[k]] or [at[k] for k in range(a, b) if at[k]]
        out.append((ts[0][0], max(ts[0][0] + 0.02, ts[-1][1])) if ts else None)  # type: ignore[index]
    return out


def _fill(p: Part, known: list[tuple[float, float] | None], total: float) -> list[dict[str, Any]]:
    """Every written word with a time: those without one share the room between their neighbours."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(known):
        k = known[i]
        if k is not None:
            t0 = max(k[0], out[-1]["t0"] + 0.02 if out else 0.0)
            if out:
                out[-1]["t1"] = min(out[-1]["t1"], max(t0, out[-1]["t0"] + 0.02))
            out.append({"t0": t0, "t1": max(t0 + 0.02, k[1]), "text": p.words[i]})
            i += 1
            continue
        j = i
        while j < len(known) and known[j] is None:
            j += 1
        a, b = out[-1]["t1"] if out else 0.0, known[j][0] if j < len(known) else total  # type: ignore[index]
        step = max(0.02, (b - a) / (j - i))
        for n in range(i, j):
            t0 = max(a + (n - i) * step, out[-1]["t0"] + 0.02 if out else 0.0)
            out.append({"t0": t0, "t1": t0 + step, "text": p.words[n]})
        i = j
    return out


def hear(o: eleven.Order, p: Part) -> Take:
    """A part that was bought, without the silence at its ends."""
    from ..audio.source import SR, as_float, load
    from ..media.probe import probe

    y = as_float(np.asarray(load(probe(o.file)))).mean(1)
    known = word_times(p, o.note.get("alignment"))
    e = np.abs(y)
    on = np.flatnonzero(e > max(0.008 * float(e.max(initial=0)), 5e-4))
    if not len(on):
        raise UserError(f"The voice {o.voice['name']} made no sound for: {o.told[:80]!r}", f"The file is {o.file}. Another wording, or another take, is another part to pay for")
    a, b = max(0, on[0] - int(0.03 * SR)), min(len(y), on[-1] + int(0.08 * SR))
    y = y[a:b].copy()
    if sum(k is not None for k in known) >= 0.5 * len(known):
        lead, total = a / SR, len(y) / SR
        moved = [None if k is None else (min(max(0.0, k[0] - lead), total), min(max(0.0, k[1] - lead), total)) for k in known]
        return Take(y, _fill(p, moved, total), "from ElevenLabs")
    rough = spread(" ".join(s.say.replace(" ", "_") or "_" for s in p.said), 0.0, len(y) / SR, [])
    return Take(y, [{"t0": r["t0"], "t1": r["t1"], "text": w} for r, w in zip(rough, p.words)], "estimated")


def paced(t: Take, speed: float) -> Take:
    """The same take slower or faster, at the same pitch. Costs nothing."""
    from ..audio.engine import _stretch

    if abs(speed - 1) < 0.005:
        return t
    n = round(len(t.y) / speed)
    y = _stretch(np.stack([t.y, t.y], 1), speed, 0.0, n)[:, 0]
    return Take(y, [{**w, "t0": w["t0"] / speed, "t1": w["t1"] / speed} for w in t.words], t.how, t.verdict)


def assemble(takes: list[Take], pauses: list[float]) -> tuple[np.ndarray, list[float]]:
    """The takes one after the other, about -18 LUFS and never clipped; and where each starts."""
    from ..audio.source import SR

    parts, starts, n = [], [], 0
    for t, pause in zip(takes, pauses):
        starts.append(n / SR)
        parts += [_level(t.y), np.zeros(int(pause * SR), np.float32)]
        n += len(parts[-2]) + len(parts[-1])
    out = np.concatenate(parts)
    return out * min(1.0, 0.89 / max(1e-3, float(np.abs(out).max(initial=0)))), starts


def _level(y: np.ndarray, rms: float = 0.13) -> np.ndarray:
    loud = np.abs(y) > 0.05 * float(np.abs(y).max(initial=0))
    now = float(np.sqrt((y[loud] ** 2).mean())) if loud.any() else rms
    return y * np.float32(min(rms / max(now, 1e-3), 0.89 / max(1e-3, float(np.abs(y).max(initial=0)))))


def _resample(y: np.ndarray, a: int, b: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(a, b)
    return resample_poly(y, b // g, a // g).astype(np.float32) if a != b else y


# ---- the check: recognisers of this Mac write down what they hear


def _load_ears(lang: str, progress: Progress) -> list[str]:
    """Recognisers for a language, downloaded when missing."""
    got = []
    for name in chk.ears_for(lang):
        try:
            models.folder("parakeet-v3" if name == "parakeet" else name, progress)
            got.append(name)
        except UserError:
            continue
    return got


def check(os: list[eleven.Order], parts: list[Part], takes: list[Take], lang: str, progress: Progress) -> list[str]:
    """Give every take its verdict, sentence by sentence; returns who listened. What was heard once is remembered."""
    from ..audio.source import SR

    two = lang.split("-")[0].lower()
    keep = cache_dir("voice-check")
    files = [keep / f"{o.file.stem}-{hashlib.sha1(json.dumps([[s.say for s in p.said], two, chk.ears_for(lang)], ensure_ascii=False).encode()).hexdigest()[:12]}.json" for o, p in zip(os, parts)]
    heard: list[dict[str, list[chk.Words]]] = [json.loads(f.read_text()) if f.exists() else {} for f in files]
    new = [i for i, h in enumerate(heard) if not h]
    if new:
        ears = _load_ears(lang, lambda f, m: progress(0.0, m))
        total = max(1, len(ears) * sum(len(parts[i].sentences) for i in new))
        n = 0
        try:
            for ear in ears:  # one recogniser at a time, so that only one is in memory
                for i in new:
                    x = _resample(takes[i].y, SR, asr.SR16)
                    heard[i][ear] = []
                    for a, b in parts[i].sentences:
                        t0, t1 = _around(takes[i].words, a, b)
                        ws = chk.listen(x[int(t0 * asr.SR16) : int(t1 * asr.SR16)], two, ear)
                        heard[i][ear].append([{**w, "t0": w["t0"] + t0, "t1": w["t1"] + t0} for w in ws])
                        n += 1
                        progress(n / total, "listening to what was said")
                chk.dismiss([ear])
        finally:
            chk.dismiss(chk.ears_for(lang))
        for i in new:
            if heard[i]:
                files[i].write_text(json.dumps(heard[i], ensure_ascii=False))
    for p, t, h in zip(parts, takes, heard):
        whole = chk.Verdict(by=list(h))
        for k, (a, b) in enumerate(p.sentences if h else []):
            v = chk.judge(p.said[a:b], {ear: lines[k] for ear, lines in h.items()}, lang)
            whole.words += v.words
            whole.extra += v.extra
        t.verdict = whole
    return list(heard[0]) if heard else []


def _around(words: list[dict[str, Any]], a: int, b: int) -> tuple[float, float]:
    """The sound of words a to b with a little air, but nothing of the neighbours."""
    t0 = words[a]["t0"] - 0.15 if a == 0 else max(words[a]["t0"] - 0.15, (words[a - 1]["t1"] + words[a]["t0"]) / 2)
    t1 = words[b - 1]["t1"] + 0.3 if b == len(words) else min(words[b - 1]["t1"] + 0.3, (words[b - 1]["t1"] + words[b]["t0"]) / 2)
    return max(0.0, t0), t1


def doubts(p: Part, t: Take, at: float, lang: str) -> list[dict[str, Any]]:
    """Words of a take that may have come out wrong, with another spelling to try where one is known."""
    out: list[dict[str, Any]] = []
    for k, w in enumerate(t.verdict.words):
        if not w["ok"]:
            told = p.told[p.spans[k][0] : p.spans[k][1]]
            other = other_reading(p.words[k], told, lang)
            word, spell = (re.sub(r"^\W+|\W+$", "", x or "") for x in (p.words[k], other))
            out.append({"t": round(at + t.words[k]["t0"], 2), "word": p.words[k], "voice_was_told": told, "heard": w["heard"], "conf": w["conf"], **({"try": {word: spell}} if other and other != told and word != spell else {})})
    if t.verdict.extra:
        out.append({"t": round(at, 2), "word": "", "heard_on_top": t.verdict.extra, "line": " ".join(p.words)[:80]})
    return out


def report(ears: list[str], doubt: list[dict[str, Any]]) -> dict[str, Any]:
    """What the listeners made of it, for the agent."""
    if not ears:
        return {"checked_by": [], "note": "Nobody listened: no recogniser for this language is installed. Have a person listen."}
    d: dict[str, Any] = {"checked_by": ears, "all_words_understood": not doubt}
    if doubt:
        d["doubtful"] = doubt[:30]
        d["next"] = (
            "Nothing was said again, because that costs characters. Listen to these words first: a recogniser may be wrong, above all with names. "
            'To change one, repeat the call with pronounce={"word": "as it sounds"} (or IPA: "/ˈpliro/"), with another wording, or with take={"<part>": 2} for another performance. Only the part that changes is paid for again.'
        )
    return d


def rough_seconds(p: Part, voice: str) -> float:
    """How long a part will take, from the pace of the voice so far."""
    return len(TAG.sub("", p.told)) / eleven.pace(voice)
