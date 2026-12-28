"""Reading a transcript the way an editor does: sentences, how they open and end, and what in them makes people listen."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ._speech_text import Words, is_filler, plain

END = ".?!…。？！"
QUOTES = "\"'”’)»] "


@dataclass
class Sentence:
    i: int  # words[i:j]
    j: int
    t0: float
    t1: float
    text: str
    tokens: list[str] = field(default_factory=list)  # lower case, no accents, no punctuation
    speaker: str | None = None
    ends: bool = False  # finished with a full stop, question or exclamation mark
    question: bool = False
    before: float = 9.0  # pause before and after, seconds
    after: float = 9.0


def last_mark(text: str) -> str:
    return text.rstrip(QUOTES)[-1:]


def sentences(words: Words, longest: float = 20.0) -> list[Sentence]:
    """Split at full stops, long pauses and changes of speaker. Without punctuation, at the pauses alone."""
    if not words:
        return []
    marked = sum(last_mark(w["text"]) in END for w in words if w["text"]) > len(words) / 60
    pause = 0.9 if marked else 0.45
    cuts = [0]
    for k in range(1, len(words)):
        a, b = words[k - 1], words[k]
        gap = b["t0"] - a["t1"]
        long = a["t1"] - words[cuts[-1]]["t0"] > longest and (gap > 0.25 or a["text"][-1:] in ",;:")
        trails = a["text"].endswith(("...", "…")) and gap < 0.5 and b["text"][:1].islower()
        if (last_mark(a["text"]) in END and not trails) or gap > pause or long or a.get("speaker") != b.get("speaker"):
            cuts.append(k)
    out = []
    for i, j in zip(cuts, [*cuts[1:], len(words)]):
        ws = words[i:j]
        m = last_mark(ws[-1]["text"])
        out.append(Sentence(i, j, ws[0]["t0"], ws[-1]["t1"], " ".join(w["text"] for w in ws), [t for w in ws for t in plain(w["text"]).split()], ws[0].get("speaker"), m in END if marked else j == len(words) or words[j]["t0"] - ws[-1]["t1"] > 0.7, m in "?？" and bool(m)))
    for a, b in zip(out, out[1:]):
        a.after = b.before = round(b.t0 - a.t1, 3)
    return out


# ---- words that matter, English and Romanian; other languages do without

# a sentence that starts with one of these leans on what was said before it: 1 = cannot stand alone, 0.4 = slightly
LEANS: dict[str, dict[str, float]] = {
    "en": {
        **dict.fromkeys("he she him her his hers they them their its or nor which whom whose because also therefore thus hence besides otherwise instead he's she's they're".split(), 1.0),
        **dict.fromkeys("and it it's then those these that's anyway".split(), 0.7),
        **dict.fromkeys("but that this so there plus yes no yeah exactly right okay ok well".split(), 0.4),
    },
    "ro": {
        **dict.fromkeys("el ea ei ele lui il pe-asta acesta acestia ala acela aceea aceia sau ori ci care caruia careia pentru fiindca deoarece caci totusi altfel".split(), 1.0),
        **dict.fromkeys("si iar asta asta-i asa aceasta acestea astea aia apoi atunci oricum".split(), 0.7),
        **dict.fromkeys("dar insa deci da nu exact bine ok pai".split(), 0.4),
    },
}  # fmt: skip
# openers that need nothing before them although their first word is in the list above
STANDS: dict[str, tuple[str, ...]] = {
    "en": ("this is the", "this is a", "this is how", "this is why", "there is", "there are", "there's", "it's time", "it is time", "it turns out", "it took", "it takes", "no one", "no matter", "well done"),
    "ro": ("pentru a ", "pentru mine", "asta e povestea", "nu exista", "nu poti", "nu stiu", "nu am", "da-mi voie", "si eu", "si tu"),
}
ASK = {
    "en": "why how what who when where which".split(),
    "ro": "de ce|cum|ce|cine|cand|unde|care|cat|cati|cate".split("|"),
}
STRONG = {
    "en": "never always nobody everyone nothing everything secret truth mistake mistakes wrong worst best biggest most first only stop hate love afraid fear scared die died dead kill killed money rich broke fail failed failure lost win won crazy insane shocking surprising surprised impossible dangerous free problem changed change important actually real reason imagine remember listen literally nightmare nightmares danger worth million billion".split(),
    "ro": "niciodata mereu nimeni toti toata nimic totul secret secretul adevar adevarul greseala greseli gresit primul prima singura singurul opriti opreste urasc iubesc frica teama speriat murit mort moarte bani bogat sarac esuat esec pierdut castigat nebun nebunie socant surprins imposibil periculos gratis problema schimbat schimba important motiv motivul imagineaza imaginati asculta cosmar milion milioane miliard miliarde".split(),
}
NUMBERS = {
    "en": "zero two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion half percent".split(),
    "ro": "zero doi doua trei patru cinci sase sapte opt noua zece unsprezece doisprezece treisprezece paisprezece cincisprezece saisprezece saptesprezece optsprezece nouasprezece douazeci treizeci patruzeci cincizeci saizeci saptezeci optzeci nouazeci suta sute mie mii milion milioane miliard miliarde jumatate".split(),
}
YOU = {"en": "you your you're yourself".split(), "ro": "tu tine tie iti te-ai voi voastra vostru dumneavoastra dvs vouă va".split()}
COMMON = {
    "en": "the and to of a in is that it you for on with this are was not be have i we they but he she his her as at by an or if so do did does what who how why when where there here from up out about into than then them their our my me us your just like can could would will should had has been were being all any some no yes well really very also because which one get got go going know think say said thing things want make made it's i'm don't that's you're we're they're there's can't didn't isn't".split(),
    "ro": "si a al ale ai de din la in cu pe un o unui unei ca sa nu este e sunt era erau am ai are avem aveti au fost fi va vor voi as ar ce care cine cum cand unde mai foarte tot toate toti dar sau ori iar deci pentru prin despre dupa pana intre eu tu el ea noi voi ei ele imi iti isi ne va le lui lor meu mea mei mele tau ta sau sa nostru asta acesta aceasta acest aceste asa aici acolo acum atunci doar numai chiar si-a s-a m-am i-a l-a n-am nu-i e-un face fac facut spus zis stiu".split(),
}


class Lang:
    """The word lists of one language, without accents. ``known`` is False when there are none."""

    def __init__(self, code: str | None):
        self.code = (code or "").split("-")[0].lower()
        self.known = self.code in LEANS
        pick = lambda table: {plain(w) for w in table.get(self.code, [])}  # noqa: E731
        self.leans = {plain(k): v for k, v in LEANS.get(self.code, {}).items()}
        self.stands = STANDS.get(self.code, ())
        self.ask, self.strong, self.numbers, self.you, self.common = pick(ASK), pick(STRONG), pick(NUMBERS), pick(YOU), pick(COMMON)

    def number(self, token: str) -> bool:
        return any(c.isdigit() for c in token) or token in self.numbers

    def leaning(self, s: Sentence) -> tuple[float, str]:
        """How much a sentence leans on the one before it, 0..1, and the word that gives it away."""
        t = [q for q in s.tokens if not is_filler(q, self.code)]
        if not t:
            return 1.0, s.text
        line = " ".join(t) + " "
        if line.startswith(self.stands) or (s.question and t[0] in self.ask):
            return 0.0, ""
        first = 0.0
        for w in t[:3]:  # "and so he": the words after the link count too
            if w not in self.leans:
                break
            first = max(first, self.leans[w])
        if s.question and first < 1:
            first *= 0.5
        if not first and s.text[:1].islower():
            return 0.6, s.text.split()[0]
        return first, s.text.split()[0].strip(",.") if first else ""

    def asks(self, s: Sentence) -> bool:
        line = " ".join(s.tokens)
        return s.question or any(line.startswith(a + " ") for a in self.ask) and not s.ends


def tidy_title(text: str, lang: Lang, most: int = 72) -> str:
    """A heading in the speaker's own words: no hesitations or linking words in front, cut at a natural place."""
    ws = [w for w in text.split() if not is_filler(w, lang.code)]
    while len(ws) > 3 and (plain(ws[0]) in lang.leans and lang.leans[plain(ws[0])] < 1 or plain(ws[0]) in ("and", "si", "iar", "then", "apoi")):
        ws.pop(0)
    s = " ".join(ws)
    if len(s) > most:
        head = s[: most + 1]
        at = max((m.start() for m in re.finditer(r"[,;:–—]", head)), default=-1)
        if at >= most * 0.45:
            s = head[:at]
        else:
            ws = head[: head.rfind(" ")].split()
            while len(ws) > 3 and plain(ws[-1]) in lang.common:  # never stop on "of the"
                ws.pop()
            s = " ".join(ws)
    s = s.strip(" ,;:–—-\"“”„«»")
    s = s.rstrip(".…") if last_mark(s) != "?" else s
    return s[:1].upper() + s[1:]
