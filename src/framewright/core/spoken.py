"""Times that are spoken words: "@publish", "@publish#2.end+0.2". Read here, found in the speech that is heard, and kept as ties.

A tie is that text, stored on the clip (start, end, a field), on a keyframe ("word") or on a marker, together with the words around it.
Where the word is now is always computed from the transcripts; nothing here stores a time.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from . import transcript as tx
from .errors import UserError
from .model import Clip, Marker, Project, Sequence, Tie
from .retime import source_time
from .timecode import fmt, parse_time

HOW = '"@word" is the start of a spoken word or phrase, "@word.end" its end, "@word#2" the second time it is said, "@word.end+0.2" or "@word-3f" a little later or earlier'


@dataclass(frozen=True)
class Ref:
    text: str
    nth: int | None = None
    edge: str = "start"
    off: float = 0.0
    whole: str = ""  # everything after the @, for words that look as if they had an offset ("covid-1s")


@dataclass(frozen=True)
class Heard:
    t0: float
    t1: float
    text: str
    clip: str


@dataclass(frozen=True)
class Spot:
    """Where a word is right now."""

    t: float
    ref: Ref
    near: str
    clip: str
    said: str
    span: tuple[float, float] = (0.0, 0.0)  # from the first to the last sound of the phrase


def is_word(v: object) -> bool:
    return isinstance(v, str) and v.lstrip().startswith("@")


@lru_cache(4096)
def plain(s: str) -> str:
    """Letters and digits only, without accents: how words are compared."""
    s = unicodedata.normalize("NFKD", s.casefold())
    return "".join(ch for ch in s if ch.isalnum())


def parse(v: str, fps: float = 30.0) -> Ref:
    s = whole = v.strip()[1:].strip()
    off, edge, nth = 0.0, "start", None
    m = re.fullmatch(r"(.*?)(\s*)([+-])\s*(\d+(?:\.\d+)?|\.\d+)\s*(ms|frames|f|s)?", s, re.S)
    if m and m.group(1).strip() and (m.group(2) or m.group(5) or "." in m.group(4) or re.search(r"(\.(start|end)|#\d+)$", m.group(1))):
        off = parse_time(m.group(4) + (m.group(5) or "s"), fps) * (-1 if m.group(3) == "-" else 1)
        s = m.group(1).rstrip()
    while q := re.fullmatch(r"(.+?)(?:\.(start|end)|#(\d+))", s, re.S):
        s = q.group(1).rstrip()
        if q.group(2):
            edge = q.group(2)
        else:
            nth = int(q.group(3))
    s = s.strip("\"'“”„ ")
    if not plain(s) or nth == 0:
        raise UserError(f"{v!r} does not name a word", HOW)
    return Ref(s, nth, edge, off, whole)


def show(r: Ref) -> str:
    """The shortest way to write it."""
    o = round(r.off, 3)
    return f"@{r.text}" + (f"#{r.nth}" if r.nth else "") + (".end" if r.edge == "end" else "") + (f"{'' if r.edge == 'end' or r.nth else ' '}{o:+g}" if abs(o) >= 0.0005 else "")


def nudge(v: str, by: float, fps: float = 30.0) -> str:
    r = parse(v, fps)
    return show(replace(r, off=r.off + by))


# --------------------------------------------------------------------------- finding words


def heard(doc: Project, seq: Sequence, depth: int = 0) -> list[Heard]:
    """Words heard on this sequence. A nested one also hears the speech of the sequence it plays in."""
    out = [Heard(w.t0, w.t1, w.text, c) for w, c in tx.carried_words(doc, seq)]
    if depth < 3:
        hosts = [(s, c) for s in doc.sequences.values() for t in s.tracks for c in t.clips if c.sequence == seq.id and c.enabled]
        if len(hosts) == 1:
            s, h = hosts[0]
            for w in heard(doc, s, depth + 1):
                if w.clip != h.id and w.t0 < h.end and w.t1 > h.start and h.retime.freeze is None:
                    a, b = sorted(source_time(h, w_t - h.start, None, 0.0) for w_t in (w.t0, w.t1))
                    out.append(Heard(round(a, 3), round(b, 3), w.text, ""))
            out.sort(key=lambda w: w.t0)
    return out


def source_words(doc: Project, asset: str) -> list[Heard]:
    t = tx.load(doc, asset)
    if not t:
        raise UserError(f"{asset} has no transcript, so its words are not known", f"Run media_transcribe(assets=['{asset}']) first, or give seconds")
    return [Heard(w["t0"], w["t1"], w["text"], "") for w in t["words"]]


def _hits(words: list[Heard], text: str) -> list[tuple[int, int]]:
    """Every [i, j) that says this text. Compared letter by letter across the gaps, so "e mail" finds "e-mail"."""
    want, have, out = plain(text), [plain(w.text) for w in words], []
    for i, h in enumerate(have):
        if not h or not (want.startswith(h) or h == want):
            continue
        got, j = "", i
        while j < len(have) and len(got) < len(want):
            got += have[j]
            j += 1
        if got == want:
            out.append((i, j))
    return out


def _around(words: list[Heard], i: int, j: int, n: int = 3) -> str:
    return " ".join(w.text for w in words[max(0, i - n) : i]) + "|" + " ".join(w.text for w in words[j : j + n])


def _phrase(words: list[Heard], i: int, j: int) -> str:
    a, b = max(0, i - 2), min(len(words), j + 3)
    return " ".join(w.text for w in words[a:b])


def close(words: list[Heard], text: str) -> list[str]:
    """What is said that looks like it, best first."""
    want, k = plain(text), len(text.split())
    got: dict[str, tuple[float, float]] = {}
    for n in {max(1, k - 1), k, k + 1}:
        for i in range(len(words) - n + 1):
            raw = " ".join(w.text for w in words[i : i + n])
            p = plain(raw)
            if not p:
                continue
            r = SequenceMatcher(None, want, p).ratio() + (0.25 if want in p or (len(p) > 3 and p in want) else 0)
            say = raw.strip(".,!?;:…\"“”„ ")
            if r > 0.6 and r > got.get(say, (0.0, 0.0))[0]:
                got[say] = (r, words[i].t0)
    return [f"@{s} at {t:.2f}" for s, (_, t) in sorted(got.items(), key=lambda q: -q[1][0])[:4]]


def find(words: list[Heard], v: str | Ref, fps: float = 30.0, where: str = "here") -> Spot:
    """The one place a reference names. More than one place, or none, is an error that lists the choices."""
    r = parse(v, fps) if isinstance(v, str) else v
    hits = _hits(words, r.text)
    if r.whole and r.off and plain(r.whole) != plain(r.text) and (exact := _hits(words, r.whole)):
        r, hits = Ref(r.whole), exact
    if not hits:
        near = close(words, r.text)
        said = " ".join(w.text for w in words)
        raise UserError(f"Nobody says {r.text!r} {where}", f"Close: {'; '.join(near)}" if near else f"What is said: {said[:300]}{'...' if len(said) > 300 else ''}")
    n = r.nth or 1
    if (len(hits) > 1 and not r.nth) or n > len(hits):
        every = "; ".join(f'@{r.text}#{k} at {words[i].t0:.2f} ("{_phrase(words, i, j)}")' for k, (i, j) in enumerate(hits[:12], 1))
        times = "once" if len(hits) == 1 else f"{len(hits)} times"
        raise UserError(f"{r.text!r} is said {times} {where}" + ("" if n > len(hits) else ", so say which one"), every)
    return _spot(words, r, *hits[n - 1], n, len(hits))


def _spot(words: list[Heard], r: Ref, i: int, j: int, n: int, of: int) -> Spot:
    t = (words[i].t0 if r.edge == "start" else words[j - 1].t1) + r.off
    return Spot(t, replace(r, nth=n if of > 1 else None, whole=""), _around(words, i, j), words[i].clip if r.edge == "start" else words[j - 1].clip, " ".join(w.text for w in words[i:j]), (words[i].t0, words[j - 1].t1))


def _same(a: list[str], b: list[str]) -> float:
    """How far two runs of words agree, counted from the tied word outwards; the nearest counts most, one at another place a little."""
    return sum(w for x, y, w in zip(a, b, (3.0, 2.0, 1.0)) if x and x == y) + 0.5 * len({x for x in a if len(x) > 2} & {*b})


def again(words: list[Heard], tie: Tie, fps: float, was: float | None = None) -> Spot | None:
    """A tied word in the speech as it is now. Its neighbours decide between several, and whether this is still the same moment at all."""
    r = parse(tie.at, fps)
    hits = _hits(words, r.text)
    if not hits:
        return None
    before, _, after = tie.near.partition("|")
    want = [plain(x) for x in reversed(before.split())], [plain(x) for x in after.split()]

    def score(h: tuple[int, int]) -> float:
        i, j = h
        return _same(want[0], [plain(w.text) for w in reversed(words[max(0, i - 3) : i])]) + _same(want[1], [plain(w.text) for w in words[j : j + 3]])

    pts = [score(h) for h in hits]
    best = max(pts)
    same = [k for k, p in enumerate(pts) if p == best]
    k = min(same, key=lambda q: abs(q + 1 - (r.nth or 1)))
    alone = not any(want[0] + want[1]) or len(r.text.split()) > 2
    if best == 0 and not alone and (len(hits) > 1 or was is None or abs(words[hits[k][0]].t0 - was) > 1.5):
        return None  # the same word in another sentence
    return _spot(words, r, *hits[k], k + 1, len(hits))


def tie_of(s: Spot, off: float = 0.0) -> Tie:
    return Tie(at=show(replace(s.ref, off=s.ref.off + off)), near=s.near)


def seq_time(doc: Project, seq: Sequence, v: Any, end: float | None = None) -> float:
    """A time on the sequence, in any spelling."""
    if is_word(v):
        words = heard(doc, seq)
        if not words:
            miss = tx.missing(doc, seq)
            raise UserError(f"{v!r}: no speech is known on this timeline", f"Run media_transcribe on {', '.join(miss) or 'the clip with the voice'} first, or give seconds")
        return max(0.0, find(words, v, seq.fps, "on this timeline").t)
    return parse_time(v, seq.fps, seq.end() if end is None else end)


# --------------------------------------------------------------------------- ties in a document


def keys_in(o: Any) -> Iterator[dict[str, Any]]:
    """Every tied keyframe inside a value, as the stored object itself."""
    if isinstance(o, BaseModel):
        for k in type(o).model_fields:
            if k not in ("clips", "ties"):
                yield from keys_in(getattr(o, k))
    elif isinstance(o, dict):
        if isinstance(o.get("kf"), list):
            yield from (k for k in o["kf"] if isinstance(k, dict) and "word" in k)
        else:
            for v in o.values():
                yield from keys_in(v)
    elif isinstance(o, list):
        for v in o:
            yield from keys_in(v)


def tracks_of_keys(o: Any) -> Iterator[list[dict[str, Any]]]:
    """Every keyframe list inside a value."""
    if isinstance(o, BaseModel):
        for k in type(o).model_fields:
            if k not in ("clips", "ties"):
                yield from tracks_of_keys(getattr(o, k))
    elif isinstance(o, dict):
        if isinstance(o.get("kf"), list):
            yield o["kf"]
        else:
            for v in o.values():
                yield from tracks_of_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from tracks_of_keys(v)


def whole_sequence(seq: Sequence) -> list[Any]:
    """What is animated in sequence time and not in the time of a clip."""
    return [seq.camera, seq.effects, seq.master_fx, seq.master_gain_db, *seq.buses, *seq.tracks]


@dataclass
class Link:
    """One tied moment: a clip's edge or field, a keyframe, or a marker."""

    tie: Tie
    pos: float  # where it is now, sequence time
    clip: Clip | None
    what: str
    key: dict[str, Any] | None = None
    marker: Marker | None = None

    @property
    def id(self) -> tuple[str, str]:
        owner = self.clip.id if self.clip else self.marker.id if self.marker else "sequence"
        return owner, self.what


def field(c: Clip, path: str, new: float | None = None) -> float | None:
    """A tied field in sequence time, or None when it is gone. new: put it there first. Paths go through ids and indexes:
    effects.fx_1.start, captions.hide.0.1."""
    o: Any = c
    *way, last = path.split(".")
    for p in way:
        o = next((x for i, x in enumerate(o) if p in (str(i), getattr(x, "id", None))), None) if isinstance(o, list) else getattr(o, p, None)
    base = 0.0 if way and way[0] == "captions" else c.start  # captions keep these in sequence time
    if isinstance(o, list):
        i = int(last)
        if i >= len(o):
            return None
        if new is not None:
            o[i] = round(new - base, 6)
        return base + float(o[i])
    v = getattr(o, last, None)
    if v is None:
        return None
    if new is not None:
        setattr(o, last, round(new - base, 6))
        return new
    return base + float(v)


def links(seq: Sequence, keys: bool = True) -> list[Link]:
    """Everything tied to a word on a sequence."""
    raw = seq.model_dump_json(exclude_defaults=True)
    if not any(k in raw for k in ('"ties":', '"word":', '"tie":')):  # most sequences: nothing to walk through
        return []
    out: list[Link] = []
    for tr in seq.tracks:
        for c in tr.clips:
            for what, tie in c.ties.items():
                pos = c.start if what == "start" else c.end if what == "end" else field(c, what)
                if pos is not None:
                    out.append(Link(tie, pos, c, what))
            if keys:
                out += [_key_link(k, c) for k in keys_in(c)]
    if keys:
        for o in whole_sequence(seq):
            out += [_key_link(k, None) for k in keys_in(o)]
    out += [Link(m.tie, m.t, None, "marker", marker=m) for m in seq.markers if m.tie]
    return out


def _key_link(k: dict[str, Any], c: Clip | None) -> Link:
    word = show(replace(parse(k["word"]), off=0.0))  # the keyframes of one move are one tied moment
    return Link(Tie(at=k["word"], near=k.get("near", "")), (c.start if c else 0.0) + k["t"], c, f"key {word}", k)


def loosen(c: Clip) -> Clip:
    """For a copy that lives at another moment: it keeps its times and forgets the words."""
    c.ties = {}
    for k in list(keys_in(c)):
        k.pop("word", None)
        k.pop("near", None)
    return c


def settle_keys(doc: Project, seq: Sequence) -> list[str]:
    """Keyframes written as [["@word", value], ...] get their time, now that the clip has its place. Returns what looks like a mistake."""
    out: list[str] = []
    words: list[Heard] | None = None
    for start, o in [(0.0, whole_sequence(seq)), *((c.start, c) for tr in seq.tracks for c in tr.clips)]:
        for ks in tracks_of_keys(o):
            fresh = [k for k in ks if "word" in k and "near" not in k]
            for k in fresh:
                if words is None:
                    words = heard(doc, seq)
                    if not words:
                        seq_time(doc, seq, k["word"])  # says what is missing
                s = find(words, k["word"], seq.fps, "on this timeline")
                if isinstance(o, Clip) and not o.start - 0.05 <= s.t <= o.end + 0.05:
                    out.append(f"{k['word']} is said at {fmt(s.t)}, when {o.id} is not on screen ({fmt(o.start)}-{fmt(o.end)}): that keyframe is not seen")
                k["t"], k["word"], k["near"] = round(s.t - start, 6), tie_of(s).at, s.near
            if fresh:
                ks.sort(key=lambda k: k["t"])
    return out
