"""Word-level text work: matching two wordings, fillers, stutters and repeated takes."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

Words = list[dict[str, Any]]


def plain(s: str) -> str:
    """Lower case, no accents, no punctuation."""
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w' ]", "", s).strip("' ")


def sound(s: str) -> str:
    """A rough key of how a word sounds, so that Tom = Thom and Cintra = Sintra."""
    k = plain(s).replace(" ", "").replace("'", "")
    for a, b in (("sch", "sh"), ("ph", "f"), ("th", "t"), ("ck", "k"), ("qu", "kv"), ("x", "ks"), ("w", "v"), ("z", "s"), ("y", "i"), ("gh", "g"), ("dg", "g")):
        k = k.replace(a, b)
    k = re.sub(r"c(?=[eis])", "s", k)
    k = re.sub(r"g(?=[ei])", "j", k)
    k = re.sub(r"c(?!h)", "k", k)
    k = re.sub(r"(?<=[^sc])h", "", k)
    k = re.sub(r"(.)\1+", r"\1", k)
    return re.sub(r"(?<=..)e$", "", k)


def sounds_like(a: str, b: str) -> float:
    return SequenceMatcher(None, sound(a), sound(b), autojunk=False).ratio()


def align(known: list[str], heard: Words, total: float) -> Words:
    """Give the words of a known text the times of the recognized words (same speech, maybe other spelling)."""
    a, b = [plain(k) for k in known], [plain(h["text"]) for h in heard]
    n, m = len(a), len(b)
    if n == 0:
        return []
    INF = 1e9
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j:
                r = SequenceMatcher(None, a[i - 1], b[j - 1]).ratio() if a[i - 1] != b[j - 1] else 1.0
                c = cost[i - 1][j - 1] + (1 - r) * 1.6
                if c < cost[i][j]:
                    cost[i][j], back[i][j] = c, 1
            if i and cost[i - 1][j] + 0.8 < cost[i][j]:
                cost[i][j], back[i][j] = cost[i - 1][j] + 0.8, 2
            if j and cost[i][j - 1] + 0.8 < cost[i][j]:
                cost[i][j], back[i][j] = cost[i][j - 1] + 0.8, 3
    pair: list[int | None] = [None] * n
    i, j = n, m
    while i or j:
        s = back[i][j]
        if s == 1:
            pair[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif s == 2:
            i -= 1
        else:
            j -= 1
    out: Words = []
    i = 0
    while i < n:
        if (p := pair[i]) is not None:
            out.append({"t0": heard[p]["t0"], "t1": heard[p]["t1"], "text": known[i], "conf": heard[p].get("conf", 1.0)})
            i += 1
            continue
        k = i
        while k < n and pair[k] is None:
            k += 1
        # words the recognizer missed or merged: share the time up to the next matched word, by length
        before = pair[i - 1] if i else None
        after = pair[k] if k < n else None
        t0 = out[-1]["t1"] if out else 0.0
        t1 = heard[after]["t0"] if after is not None else (heard[-1]["t1"] if heard else total)
        if t1 - t0 < 0.05 * (k - i) and before is not None and out:
            t0 = out[-1]["t0"]  # merged into the previous word
            sizes = [len(known[i - 1]) + 1] + [len(w) + 1 for w in known[i:k]]
            out[-1]["t1"] = t0 + (max(t1, heard[before]["t1"]) - t0) * sizes[0] / sum(sizes)
            t1 = max(t1, heard[before]["t1"])
            t0 = out[-1]["t1"]
        sizes = [len(w) + 1 for w in known[i:k]]
        t = t0
        for w, z in zip(known[i:k], sizes):
            d = max(0.0, t1 - t0) * z / sum(sizes)
            out.append({"t0": t, "t1": t + d, "text": w, "conf": 0.5})
            t += d
        i = k
    return out


def spread(text: str, t0: float, t1: float, pauses: list[tuple[float, float]] | None = None) -> Words:
    """Word times for a text said between t0 and t1, by length, skipping the pauses inside."""
    ws = text.split()
    if not ws:
        return []
    size = [len(w) + 1.5 + (2.5 if w[-1] in ",;:" else 4 if w[-1] in ".?!" else 0) for w in ws]
    said = [(max(a, t0), min(b, t1)) for a, b in pauses or [] if b > t0 and a < t1]
    live: list[tuple[float, float]] = []
    t = t0
    for a, b in said:
        if a > t:
            live.append((t, a))
        t = max(t, b)
    if t < t1:
        live.append((t, t1))
    span = sum(b - a for a, b in live) or 1e-6

    def at(f: float, end: bool) -> float:
        left = f * span
        for a, b in live:
            if left < b - a or (end and left <= b - a + 1e-9):
                return a + left
            left -= b - a
        return t1

    out, c, z = [], 0.0, sum(size)
    for w, s in zip(ws, size):
        a = at(c / z, False)
        c += s
        out.append({"t0": round(a, 3), "t1": round(max(a + 0.02, at(c / z, True)), 3), "text": w})
    return out


# ---- language of a text, for recognizers that do not say it

COMMON = {
    "en": "the and to of a in is that it you for on with this are was not be have i we they but",
    "ro": "bună azi astăzi cum vă îmi și de în la cu nu că pe un o să din este mai care pentru au fost sunt ce se a am ale lui dar",
    "es": "hoy hola cómo qué está esta este muy yo me mi de la que el en y los del las un por con no una su para es al lo como más pero sus le",
    "fr": "bonjour c'est aujourd'hui de la le et les des en un du une que est pour qui dans par plus pas au sur ne se ce il sont vous je",
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden ich wir",
    "it": "oggi ciao questo questa mi io di e il la che in un a per è una sono con non del si da le dei nel alla più anche gli ma come",
    "pt": "olá hoje eu você está isso de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao você",
    "nl": "de en van het een in is dat op te zijn met voor niet aan er om ook als dan maar bij",
    "pl": "w i na z do się nie to że jest o jak po co ale tak za od przez dla są czy",
    "sv": "och i att det som en på är av för med den till inte har ett om var jag men",
    "da": "og i at det er en til på som af for med den ikke der de et har jeg vi",
    "fi": "ja on ei että se hän oli mutta kun niin ovat joka mitä myös olla",
    "cs": "a je v se na že to s z do o jako ale by jsem pro tak po",
    "sk": "a je v sa na že to s z do o ako ale by som pre tak po",
    "hu": "a az és hogy nem egy is van ez meg de csak mint már",
    "hr": "i je u se na da su za od s kao ali što nije sam to",
    "ru": "и в не на я что он с как это по но они мы из у за то все",
    "uk": "і в не на я що він з як це по але вони ми та у за то є",
    "bg": "и в не на да се от за е са с че по като това ще",
    "el": "και το να του η της με που την από για είναι στο δεν ο",
}


# letters beyond a-z that each language writes; any other accent speaks against it
LETTERS = {"en": "", "ro": "ăâîșțşţ", "es": "áéíóúüñ", "fr": "àâæçéèêëîïôœùûüÿ", "de": "äöüß", "it": "àèéìíòóùú", "pt": "áâãàçéêíóôõúü", "nl": "éëïóö", "pl": "ąćęłńóśźż", "sv": "åäöé", "da": "æøåé", "fi": "äöå", "cs": "áčďéěíňóřšťúůýž", "sk": "áäčďéíĺľňóôŕšťúýž", "hu": "áéíóöőúüű", "hr": "čćđšž"}


def guess_language(text: str) -> tuple[str, float]:
    ws = re.findall(r"[^\W\d_]+", text.lower())
    if not ws:
        return "en", 0.0
    score = {k: sum(w in s for w in ws) / len(ws) for k, v in COMMON.items() for s in [set(v.split())]}
    accents = [c for c in text.lower() if ord(c) > 127 and c.isalpha()]
    if accents:
        for k, own in LETTERS.items():
            fit = sum(c in own for c in accents) / len(accents)
            score[k] += 0.25 * fit - 0.4 * (1 - fit)
    best = sorted(score, key=lambda k: -score[k])
    return best[0], round(min(1.0, (score[best[0]] - score[best[1]]) * 5 + 0.3), 2)


# ---- fillers

# sounds that carry no meaning in any position
SOUNDS = {
    "": "um uh uhm umm uhh hmm hm mhm mm mmm er erm eh ehm ah ahm ähm äh öh öhm hum euh heu ăă îî ăăă ăm îm ââ âm éé eee aaa ah",
    "ro": "ă î â ăă îî ăăă îîî ăm îm âm mă ăhă",
    "fr": "euh heu euhh ben bah hein",
    "es": "eh em este ehm mmm",
    "de": "äh ähm öh hm tja",
    "it": "eh ehm mah beh ehm",
    "pt": "é hã hum ã ahn hmm",
}
# words that are often empty: (phrase, confidence when set off by pauses or commas, confidence otherwise)
HEDGES: dict[str, list[tuple[str, float, float]]] = {
    "en": [("you know", 0.8, 0.45), ("i mean", 0.75, 0.45), ("like", 0.75, 0.2), ("sort of", 0.5, 0.35), ("kind of", 0.5, 0.35), ("basically", 0.65, 0.4), ("actually", 0.45, 0.25), ("literally", 0.5, 0.35), ("so yeah", 0.7, 0.55), ("right", 0.45, 0.1), ("okay so", 0.5, 0.35), ("well", 0.5, 0.15)],
    "ro": [("deci", 0.65, 0.35), ("adică", 0.65, 0.4), ("cumva", 0.55, 0.4), ("practic", 0.6, 0.4), ("gen", 0.7, 0.3), ("știi", 0.6, 0.3), ("să zic așa", 0.75, 0.65), ("ca să zic așa", 0.75, 0.65), ("cum să zic", 0.75, 0.65), ("nu știu", 0.4, 0.15), ("bine", 0.35, 0.1), ("oarecum", 0.45, 0.35), ("na", 0.7, 0.4)],
    "es": [("o sea", 0.75, 0.55), ("bueno", 0.6, 0.25), ("pues", 0.6, 0.3), ("sabes", 0.6, 0.3), ("es decir", 0.45, 0.3), ("digamos", 0.65, 0.45), ("en plan", 0.7, 0.55), ("como que", 0.5, 0.35), ("la verdad", 0.4, 0.2), ("este", 0.55, 0.05)],
    "fr": [("du coup", 0.7, 0.5), ("en fait", 0.65, 0.45), ("genre", 0.7, 0.3), ("tu vois", 0.7, 0.5), ("vous voyez", 0.55, 0.35), ("quoi", 0.55, 0.15), ("voilà", 0.55, 0.3), ("bon", 0.55, 0.15), ("tu sais", 0.65, 0.4), ("je veux dire", 0.6, 0.45), ("disons", 0.6, 0.4)],
    "de": [("also", 0.6, 0.25), ("halt", 0.6, 0.4), ("sozusagen", 0.65, 0.5), ("quasi", 0.55, 0.4), ("weißt du", 0.65, 0.45), ("irgendwie", 0.5, 0.35), ("genau", 0.5, 0.2), ("na ja", 0.65, 0.5), ("eigentlich", 0.4, 0.25), ("ich meine", 0.55, 0.35)],
    "it": [("cioè", 0.75, 0.5), ("allora", 0.55, 0.25), ("diciamo", 0.7, 0.5), ("praticamente", 0.65, 0.45), ("tipo", 0.6, 0.3), ("insomma", 0.65, 0.45), ("sai", 0.5, 0.25), ("niente", 0.4, 0.1), ("in realtà", 0.4, 0.25), ("ecco", 0.55, 0.3)],
    "pt": [("tipo", 0.7, 0.4), ("então", 0.5, 0.2), ("quer dizer", 0.7, 0.5), ("sabe", 0.6, 0.3), ("tipo assim", 0.8, 0.7), ("digamos", 0.6, 0.45), ("na verdade", 0.4, 0.25), ("pronto", 0.5, 0.3), ("bom", 0.5, 0.15), ("né", 0.75, 0.6)],
}  # fmt: skip
# words that are normally said twice, so a repeat is not a stutter
DOUBLES = {"very", "really", "no", "yes", "yeah", "bye", "ha", "so", "nu", "da", "foarte", "hai", "muy", "sí", "non", "si", "oui", "très", "sehr", "ja", "nein", "molto", "sim", "não", "muito", "that", "had", "vous", "nous", "sie", "blah", "bla", "la", "knock", "please", "go", "far", "well", "now", "there", "easy", "ok", "okay"}
# real words that look like a hesitation in some languages
NOT_SOUNDS = {"de": {"um", "er", "ah"}, "nl": {"um", "er"}, "pt": {"um", "é"}, "sv": {"er"}, "da": {"er"}, "es": {"este"}, "fr": {"hein", "bah", "ben"}, "ro": {"mă", "na", "am"}}
UNSURE = {"es": {"este"}, "pt": {"é"}, "fr": {"hein", "bah", "ben"}, "ro": {"mă"}}  # fillers only between two pauses
HELD = re.compile(r"^(u+h*m*|a+h+m*|e+r*m+|h+m+|m{2,}|[ăâîäöe]+h*m*|e+u+h*)$", re.IGNORECASE)


def is_filler(text: str, lang: str) -> bool:
    """A hesitation sound. Accents decide in Romanian: "ă" is one, "a" is a word."""
    low = text.lower().strip(".,!?…;:\"'“”„»«-–— ")
    if not low or low in NOT_SOUNDS.get(lang, ()) or low in ("a", "e", "ea", "eu", "i", "o", "am", "au", "em", "ei"):
        return False
    return low in (SOUNDS[""] + " " + SOUNDS.get(lang, "")).split() or bool(len(low) > 1 and HELD.match(low))


def fillers(words: Words, lang: str, kinds: set[str], long_pause: float, total: float, sensitivity: float) -> list[dict[str, Any]]:
    """Ranges that can go: {t0, t1, text, kind, conf}. Times cover the words and leave the gaps to the caller."""
    lang = lang.split("-")[0]
    low = [w["text"].lower().strip(".,!?…;:\"'“”„»«-–— ") for w in words]
    bare = [plain(w["text"]) for w in words]
    gap = [words[i]["t0"] - words[i - 1]["t1"] if i else 9.0 for i in range(len(words))] + [9.0]
    comma = [bool(w["text"].rstrip("\"'”")[-1:] in ",.;:…?!-") for w in words]
    hit: list[dict[str, Any]] = []
    used = [False] * len(words)

    def add(i: int, j: int, kind: str, conf: float, note: str = "") -> None:
        for k in range(i, j):
            used[k] = True
        d = {"t0": words[i]["t0"], "t1": words[j - 1]["t1"], "text": " ".join(w["text"] for w in words[i:j]), "kind": kind, "conf": round(min(conf, 0.99), 2), "words": [i, j]}
        hit.append(d | ({"note": note} if note else {}))

    n = len(words)
    if "sounds" in kinds:
        for i in range(n):
            if low[i] in UNSURE.get(lang, ()) and gap[i] > 0.15 and gap[i + 1] > 0.15:
                add(i, i + 1, "filler", 0.55)
                continue
            if not is_filler(low[i], lang):
                continue
            alone = gap[i] > 0.12 or gap[i + 1] > 0.12 or comma[i] or (i > 0 and comma[i - 1])
            add(i, i + 1, "filler", 0.97 if alone else 0.88)
    if "hedges" in kinds:
        for phrase, apart, inside in sorted(HEDGES.get(lang, []), key=lambda h: -len(h[0].split())):
            p = [plain(x) for x in phrase.split()]
            for i in range(n - len(p) + 1):
                j = i + len(p)
                if any(used[i:j]) or bare[i:j] != p:
                    continue
                before = gap[i] > 0.18 or (i > 0 and comma[i - 1])
                after = gap[j] > 0.18 or comma[j - 1]
                c = apart if before and after else (apart + inside) / 2 if before or after else inside
                add(i, j, "hedge", c)
    if "stutters" in kinds:
        i = 0
        while i < n:
            done = False
            for size in (4, 3, 2, 1):
                a = [k for k in range(i, min(n, i + size))]
                if len(a) < size or any(used[k] for k in a) or not all(bare[k] for k in a):
                    continue
                j = i + size
                while j < n and used[j] and hit and any(h["words"][0] <= j < h["words"][1] and h["kind"] == "filler" for h in hit):
                    j += 1  # "the, um, the"
                if bare[j : j + size] != bare[i : i + size] or any(gap[k] > 1.2 for k in range(i + 1, j + size)):
                    continue
                if size == 1 and (bare[i] in {plain(d) for d in DOUBLES} or bare[i].isdigit()):
                    continue
                if comma[j - 1] and words[j - 1]["text"][-1] in ".?!" and size > 1:
                    continue
                add(i, i + size, "repeat", 0.9 if size > 1 or len(bare[i]) <= 4 else 0.75, "said again right after")
                i += size
                done = True
                break
            if not done and i + 1 < n and not used[i] and gap[i + 1] < 0.6 and words[i]["text"].rstrip().endswith(("-", "–", "—")) and bare[i] and bare[i + 1].startswith(bare[i][: max(1, len(bare[i]) - 1)]):
                add(i, i + 1, "stutter", 0.85, "cut-off word")
            i += 0 if done else 1
    if "pauses" in kinds and words:
        for i in range(1, n):
            if gap[i] >= long_pause:
                hit.append({"t0": words[i - 1]["t1"], "t1": words[i]["t0"], "text": "", "kind": "pause", "conf": round(min(0.95, 0.6 + 0.15 * gap[i] / long_pause), 2), "words": [i, i]})
        if words[0]["t0"] >= long_pause:
            hit.append({"t0": 0.0, "t1": words[0]["t0"], "text": "", "kind": "pause", "conf": 0.8, "words": [0, 0]})
        if total - words[-1]["t1"] >= long_pause:
            hit.append({"t0": words[-1]["t1"], "t1": total, "text": "", "kind": "pause", "conf": 0.8, "words": [n, n]})
    hit.sort(key=lambda h: (h["t0"], h["t1"]))
    return [h for h in hit if h["conf"] >= sensitivity]


# ---- repeated takes


def phrases(words: Words, gap: float = 0.45) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = 0
    for k in range(1, len(words) + 1):
        if k == len(words) or words[k]["t0"] - words[k - 1]["t1"] > gap or words[k - 1]["text"].rstrip("\"'”")[-1:] in ".?!…":
            out.append((i, k))
            i = k
    return out


def same_start(a: list[str], b: list[str]) -> tuple[float, int]:
    """How well ``a`` matches the beginning of ``b``, and how many words of b it covers."""
    best, cover = 0.0, 0
    for n in range(max(1, len(a) - 3), min(len(b), len(a) + 3) + 1):
        r = SequenceMatcher(None, a, b[:n], autojunk=False).ratio()
        if r > best + 1e-9:
            best, cover = r, n
    return best, cover


def retakes(words: Words, window: float = 45.0, alike: float = 0.72) -> list[dict[str, Any]]:
    """Groups of takes of one line: {takes:[{t0,t1,text,complete}], keep, why, cut:[[t0,t1]]}"""
    spans = phrases(words)
    bare = [plain(w["text"]) for w in words]
    key = [[b for b in bare[i:j] if b] for i, j in spans]
    n = len(spans)
    group = list(range(n))
    score: dict[int, float] = {}
    for q in range(1, n):
        for p in range(q - 1, max(-1, q - 7), -1):
            if words[spans[q][0]]["t0"] - words[spans[p][1] - 1]["t1"] > window or len(key[p]) < 2 or len(key[q]) < 2:
                continue
            a, b = key[p], key[q]
            full = SequenceMatcher(None, a, b, autojunk=False).ratio()
            r, _cover = same_start(a, b) if len(a) <= len(b) else same_start(b, a)
            short = min(len(a), len(b))
            # a false start is a few words said again at the start of the next try
            began = r if short >= 3 or (short == 2 and p == q - 1 and r == 1.0) else 0.0
            m = max(full, began * (1.0 if short >= 4 else 0.95))
            if m >= (alike if short >= 4 else 0.9):
                group[q] = group[p]
                score[q] = m
                break
    out = []
    for g in sorted(set(group)):
        idx = [k for k in range(n) if group[k] == g]
        if len(idx) < 2:
            continue
        # one try can be several phrases ("So the first thing" / "is the light."): a take runs to the next take
        takes = []
        longest = max(len(key[k]) for k in idx)
        for order, k in enumerate(idx):
            i, j = spans[k]
            stop = idx[order + 1] if order + 1 < len(idx) else k + 1
            last = spans[stop - 1][1] if order + 1 < len(idx) else j
            text = " ".join(w["text"] for w in words[i:last])
            ends = words[j - 1]["text"].rstrip("\"'”")[-1:] in ".?!…"
            takes.append({"t0": words[i]["t0"], "t1": words[last - 1]["t1"], "text": text, "complete": bool(len(key[k]) >= longest * 0.8 and (ends or len(key[k]) >= longest)), "conf": round(float(sum(w.get("conf", 1.0) for w in words[i:last]) / (last - i)), 2)})
        good = [k for k, t in enumerate(takes) if t["complete"]]
        keep = good[-1] if good else len(takes) - 1
        why = "last complete take" if good else "no take is complete; the last one is the longest try"
        if good and keep != len(takes) - 1:
            why = "last complete take; the later ones break off"
        out.append({"takes": takes, "keep": keep, "why": why, "conf": round(min(score.get(k, 1.0) for k in idx[1:]), 2), "cut": [[t["t0"], takes[k + 1]["t0"] if k + 1 < len(takes) else t["t1"]] for k, t in enumerate(takes) if k != keep]})
    return out
