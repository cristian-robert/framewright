"""Dubbing arithmetic: spoken sentences with their time slots, who says them, and how a new line fits into the old one's time."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SLOWEST, NATURAL, FASTEST = 0.93, 1.15, 1.2  # speeds of the voice: above NATURAL people notice, above FASTEST it sounds treated
GAP = 0.1  # silence kept between two lines
LATE = 0.6  # a line may start this much after the original before it is hurried


@dataclass
class Sentence:
    t0: float
    t1: float
    text: str
    speaker: str = ""
    limit: float = 0.0  # the voice must be done here: next line, or the end of the picture

    @property
    def slot(self) -> float:
        return max(0.2, self.limit - self.t0)


@dataclass
class Placed:
    start: float
    speed: float
    seconds: float
    late: float = 0.0  # seconds after the original began
    over: float = 0.0  # seconds it runs past its slot, even at the fastest speed
    room: float = 0.0  # seconds the line may take at a natural pace


def sentences(words: list[dict[str, Any]], end: float, pause: float = 1.0, longest: float = 12.0) -> list[Sentence]:
    """Whole sentences per speaker, since a translation needs them; cut only at a real pause or when they get too long to follow."""
    words = [dict(w) for w in words]
    for i in range(1, len(words)):
        # one or two words at the end of somebody's sentence are not said by somebody else: that is the voice detector slipping
        a, w = words[i - 1], words[i]
        if a.get("speaker") != w.get("speaker") and a["text"][-1:] not in ".?!…," and w["t0"] - a["t1"] < 0.25:
            tail = next((k for k in range(i, min(i + 2, len(words))) if words[k]["text"].rstrip("\"'”’)»")[-1:] in ".?!…"), None)
            if tail is not None:
                for k in range(i, tail + 1):
                    words[k]["speaker"] = a.get("speaker")
    out: list[list[dict[str, Any]]] = []
    for w in words:
        if out:
            c = out[-1]
            gap = w["t0"] - c[-1]["t1"]
            last = c[-1]["text"].rstrip("\"'”’)»")[-1:]
            full = last in ".?!…。？！" and (len(c) > 1 or gap > 0.25)
            size = w["t1"] - c[0]["t0"]
            if not (full or gap > pause or w.get("speaker") != c[-1].get("speaker") or size > longest * 1.5 or (size > longest * 0.7 and (last in ",;:" or gap > 0.3))):
                c.append(w)
                continue
        out.append([w])
    # one word like "Da." right before the same person goes on belongs to the next sentence
    merged: list[list[dict[str, Any]]] = []
    for c in out:
        if merged and len(merged[-1]) == 1 and merged[-1][0].get("speaker") == c[0].get("speaker") and c[0]["t0"] - merged[-1][-1]["t1"] < 0.35:
            merged[-1] += c
        else:
            merged.append(c)
    got = [Sentence(c[0]["t0"], c[-1]["t1"], " ".join(w["text"] for w in c), str(c[0].get("speaker") or "")) for c in merged]
    for i, s in enumerate(got):
        later = [q.t0 for q in got[i + 1 :] if q.t0 > s.t0 + 0.2]
        s.limit = max(s.t1, min(later[0] - GAP if later else end, end, s.t1 + 2.5))
        if later and s.limit > later[0] - GAP:  # they talk over each other: that stays so
            s.limit = max(s.t0 + 0.4, min(s.t1, end))
    return got


def speed_for(natural: float, s: Sentence, slack: float = 0.0) -> float:
    """How fast to say a line that takes ``natural`` seconds at normal speed: as long as the original where possible, never slower than SLOWEST."""
    own = max(0.2, s.t1 - s.t0)
    room = max(0.2, s.slot - slack)
    if natural <= own:
        return max(SLOWEST, min(1.0, natural / own))
    return float(np.clip(natural / room, 1.0, NATURAL)) if natural > room else 1.0


def schedule(ss: list[Sentence], seconds: list[float], speeds: list[float]) -> list[Placed]:
    """Where each spoken line goes. A line starts with the original; when the one before runs over, it waits for it."""
    out: list[Placed] = []
    free: dict[str, float] = {}
    for i, (s, d, v) in enumerate(zip(ss, seconds, speeds)):
        # somebody else may be interrupted, as in the original; nobody interrupts himself
        crossing = i > 0 and s.t0 < ss[i - 1].t1 and ss[i - 1].speaker != s.speaker
        busy = free.get(s.speaker, 0.0) if crossing else max(free.values(), default=0.0)
        start = max(s.t0, busy)
        out.append(Placed(round(start, 3), v, d, late=round(max(0.0, start - s.t0), 3), over=round(max(0.0, start + d - s.limit), 3), room=round(s.slot * NATURAL, 2)))
        free[s.speaker] = start + d + GAP
    return out


def characters(seconds: float, text: str, natural: float) -> int:
    """How many characters of this voice fit into ``seconds``, from the pace of the line just measured."""
    return max(8, int(len(text) / max(0.2, natural) * seconds))


# direction from high to deep voices in the space of the speaker model, fitted on 69 synthetic voices of known kind (65 right when their family was left out)
DEEP = np.frombuffer(base64.b85decode(
    "2eG&|EuDobU$#9lKQM|YUNxez`!ZZKh_Dg2N-IaIthH4(<~DpU(XtS@7q`N*4mFLg_Aw_fIW%Z99WjTs)iU-ltu_9(h_&0e$TL7Sk11HW&ojz0Avee>ax_W0+BD=aTPsU2p|{~QH?>l@Y_i_7g)tmB"
    "*f0gSBe)PaUA2<1%OQ^_yDI=Qo3Zk;fwGG<V6OTuqb!}aiz-bokT$I}NvAz9&a?nEIy0)bKQ&#R8@4Pl6*T0pi8(hj0xf@|Lb@C<LbJRvcOIy;J~eW!6|Ty%YpxfrqAIAO@VLV_b~a+TD7DSEQ?|3T"
    ")UCd-EV1)7y|8&X6QVaaJTYgt(YQ-GkT!;~2`-Z~+Nm-$p)^dhG@N#~+AsmL&$EF!#jkoeh&JJ<T{W*R{w^G|G&74kwy<h5yt1Y;S~McJXDT4EMlu1pd$dNY-yG<+PB#>?`Lr#eGCNY1do>8N87r?j"
    "<Q_+{r8sG^$|<=t$}GgR^Qdq*TQaFIYBV@CQMQ^h=c!&TtF0lf60Qq6Pc*4Ct1jQR3@<FLFfF&Xg0hA*(J^f?aVFL|OR@Vc%Bya(tuO#E$uzLA03{!`TcA*}%&$AL-L*Km#xy~)l`TLwVzcftVxiHn"
    "<+$%Lwly5M7oM~%ue<xUH92xA#x#mFZ6D31khVv)"
), np.float16).astype(np.float32)
DEEP_AT = 0.2179


def kind(x: np.ndarray, sr: int = 48000) -> tuple[str | None, float | None, bool]:
    """("male" | "female" | None, pitch in Hz, whether that is clear) of one speaker. Excited voices are high whoever speaks, so the voice print counts too."""
    from scipy.signal import resample_poly

    from ..audio.fx_voice import track_pitch
    from ._speech_speakers import voice_print

    x = x[: sr * 90].astype(np.float32)
    if len(x) < sr // 2 or float(np.abs(x).max()) < 1e-3:
        return None, None, False
    f0, sure, _ = track_pitch(x, sr, 65, 420)
    on = sure > 0.8
    if on.sum() < 60:
        return None, None, False
    low, mid = np.percentile(f0[on], [25, 50])
    deep = float(voice_print(resample_poly(x, 1, sr // 16000).astype(np.float32)) @ DEEP) + DEEP_AT - 1.2 * float(np.log2(low / 150))
    return ("male" if deep > 0 else "female"), float(mid), abs(deep) > 0.2


def settle(heard: dict[str, tuple[str | None, float | None, bool]]) -> dict[str, str | None]:
    """The kind of voice each speaker gets. A doubtful one takes the kind the clear ones leave, so that the two stay easy to tell apart."""
    clear = [k for k, _, sure in heard.values() if k and sure]
    out: dict[str, str | None] = {}
    for name, (k, _, sure) in heard.items():
        if k and not sure and clear and clear.count("male") != clear.count("female"):
            k = "male" if clear.count("male") < clear.count("female") else "female"
        out[name] = k
    return out


def cast(speakers: dict[str, str | None], voices: list[dict[str, Any]], first: dict[str, Any], wanted: dict[str, str] | None = None) -> dict[str, str]:
    """A voice for every speaker: the ones asked for, else of the same kind and all different.
    speakers: name -> male, female or None. voices: best first; ``first`` is the default voice of the language."""
    out = {k: v for k, v in (wanted or {}).items() if k in speakers}
    used = set(out.values())
    ranked = [first, *[v for v in voices if v["id"] != first["id"]]]
    for name, sort in speakers.items():
        if name in out:
            continue
        free = [v for v in ranked if v["id"] not in used] or ranked
        pick = next((v for v in free if sort is None or v["gender"] == sort), free[0])
        out[name] = pick["id"]
        used.add(pick["id"])
    return out


EMPTY = {
    "en": ["really", "very", "just", "actually", "basically", "of course", "you know", "I mean", "sort of", "kind of", "literally", "quite", "right now", "in fact", "as well", "simply", "definitely", "obviously", "certainly", "well", "so", "like"],
    "ro": ["foarte", "chiar", "de fapt", "practic", "desigur", "știi", "adică", "cumva", "pur și simplu", "într-adevăr", "bineînțeles", "de asemenea", "deci", "așadar", "oricum", "efectiv", "propriu-zis", "în mod evident"],
    "es": ["realmente", "muy", "de hecho", "por supuesto", "sabes", "o sea", "también", "simplemente", "pues", "bueno"],
    "fr": ["vraiment", "très", "en fait", "bien sûr", "tu vois", "simplement", "aussi", "donc", "du coup"],
    "de": ["wirklich", "sehr", "eigentlich", "natürlich", "einfach", "auch", "halt", "also", "sozusagen"],
    "it": ["davvero", "molto", "in realtà", "ovviamente", "semplicemente", "anche", "cioè", "insomma"],
}  # fmt: skip


def tighter(text: str, lang: str) -> list[str]:
    """Shorter ways to say the same in the same language, least loss first: empty words out, then asides between commas."""
    lang = lang.split("-")[0].lower()
    out: list[str] = []
    s = text
    for w in sorted(EMPTY.get(lang, []), key=len, reverse=True):
        s = re.sub(r"(?i)(?<![\w-])" + re.escape(w) + r"(?![\w-]),?\s*", "", s)
    s = tidy(s)
    if s != text and len(s.split()) >= 2:
        out.append(s)
    parts = re.split(r",\s+", s)
    if len(parts) >= 3:
        k = min(range(1, len(parts) - 1), key=lambda i: -len(parts[i]))
        out.append(tidy(", ".join(p for i, p in enumerate(parts) if i != k)))
    m = re.search(r"\s*\([^)]*\)", s)
    if m:
        out.append(tidy(s[: m.start()] + s[m.end() :]))
    return list(dict.fromkeys(out))


def tidy(s: str) -> str:
    s = re.sub(r"\s+([,.!?;:])", r"\1", " ".join(s.split()))
    s = re.sub(r"^[,;:\s]+|,(?=[.!?])", "", s)
    s = re.sub(r",\s*,", ",", s)
    return s[:1].upper() + s[1:]


@dataclass
class Dub:
    """One finished line."""

    text: str
    voice: str
    y: np.ndarray
    sr: int
    words: list[dict[str, Any]] = field(default_factory=list)
    natural: float = 0.0  # seconds at normal speed
    speed: float = 1.0
    doubt: list[dict[str, Any]] = field(default_factory=list)
