"""Private data in text: e-mail addresses, phone, card and bank numbers, personal numbers, keys, addresses, names, and words the caller gives.

Works on lines as a text recogniser returns them, so patterns forgive its usual mistakes, and a value may have its label on the same line,
to its left or above it. Numbers with check digits are checked, which keeps prices, dates and order numbers out.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

KINDS = ("email", "phone", "card", "iban", "id", "key", "address", "name", "word")
Box = tuple[float, float, float, float]


@dataclass
class Line:
    """One line of text on a picture. Boxes are shares of its width and height."""

    text: str
    box: Box
    words: list[tuple[str, Box]] = field(default_factory=list)
    conf: float = 1.0


@dataclass(frozen=True)
class Hit:
    """A private part of a line, as character positions. sure=False: it only looks like one."""

    kind: str
    a: int
    b: int
    sure: bool = True
    why: str = ""


def plain(s: str) -> str:
    """Lower case without accents, same length as the input."""
    out = []
    for c in s:
        d = unicodedata.normalize("NFKD", c)
        out.append(d[0].lower() if d and len(d[0].lower()) == 1 else c)
    return "".join(out)


def squash(s: str) -> str:
    return "".join(c for c in plain(s) if c.isalnum())


@lru_cache(1)
def first_names() -> dict[str, bool]:
    """Name to whether it stands for a person on its own."""
    out: dict[str, bool] = {}
    for ln in (Path(__file__).parent / "names.txt").read_text().splitlines():
        if not ln.startswith("#"):
            for w in ln.split():
                out[w.rstrip("*")] = not w.endswith("*")
    return out


def person(token: str) -> bool | None:
    """True: a first name. False: may be one. None: is not."""
    return first_names().get(plain(token))


# --------------------------------------------------------------------------- numbers with check digits


def luhn(d: str) -> bool:
    s = 0
    for i, c in enumerate(reversed(d)):
        n = int(c) * (1 + i % 2)
        s += n - 9 if n > 9 else n
    return s % 10 == 0


def mod97(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in s)) % 97 == 1


def _cnp_shape(d: str) -> bool:
    return len(d) == 13 and d[0] != "0" and 1 <= int(d[3:5]) <= 12 and 1 <= int(d[5:7]) <= 31 and (1 <= int(d[7:9]) <= 48 or d[7:9] in ("51", "52", "70", "80"))


def cnp_ok(d: str) -> bool:
    if not _cnp_shape(d):
        return False
    r = sum(int(a) * int(b) for a, b in zip(d, "279146358279", strict=False)) % 11
    return (1 if r == 10 else r) == int(d[12])


def cui(d: str) -> bool:
    """Romanian company number, 2 to 10 digits."""
    if not 2 <= len(d) <= 10:
        return False
    r = sum(int(a) * int(b) for a, b in zip(d[:-1].rjust(9, "0"), "753217532", strict=True)) * 10 % 11
    return (0 if r == 10 else r) == int(d[-1])


def ean(d: str) -> bool:
    return len(d) == 13 and (10 - sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(d[:12])) % 10) % 10 == int(d[12])


IBAN_LEN = {
    "AD": 24, "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IS": 26,
    "IT": 27, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24, "RS": 22, "SE": 24, "SI": 19, "SK": 24, "TR": 26, "UA": 29,
}  # fmt: skip
LIKE = str.maketrans("OoQDIl|SsBZz", "000011155822")  # letters read in the place of digits


# --------------------------------------------------------------------------- patterns

EMAIL = re.compile(r"[^\s@<>()\[\]{},;:\"'|]*[^\W_][^\s@<>()\[\]{},;:\"'|]*\s?@\s?[\w-]*(?:\s?[.,]\s?[\w-]{2,})*", re.UNICODE)
EMAIL_BAD = re.compile(r"[\w.+%-]{2,}\s?[©®]\s?[\w-]+\s?\.\s?[a-z]{2,}", re.IGNORECASE)
EMAIL_LOST = re.compile(r"\b[\w+%-]+[._][\w.+%-]+\s?(?:gmail|yahoo|outlook|hotmail|icloud|proton|protonmail)\s?\.\s?(?:com|ro|me|co\.uk)\b", re.IGNORECASE)
HANDLE = re.compile(r"(?:^|\s)@\w")
DIGITS = re.compile(r"(?<![\w])(?:[+(]\s?)?\d(?:[\d\s().\-–/•·]*\d)?(?![\w])")
MONEY = re.compile(r"^\s?(?:lei|ron|eur|euro|usd|gbp|mdl|€|\$|£|%|km|kg|g\b|ml|cm|mm|mp|m²|m2|buc|px|ms|gb|mb|kb|ore|zile|min|sec|people|persoane|vizualiz|views|likes|stele|recenzii|reviews)", re.IGNORECASE)
MONEY_BEFORE = re.compile(r"(?:€|\$|£|lei|ron|eur|usd|gbp)\s?$", re.IGNORECASE)
DATE = re.compile(r"^(?:\d{1,2}[./\-\s]\d{1,2}[./\-\s](?:19|20)?\d{2}|(?:19|20)\d{2}[./\-\s]\d{1,2}[./\-\s]\d{1,2})(?:[\s,–-]+\d{1,2}(?:[:.]\d{2})?)?$")
YEARS = re.compile(r"^(?:19|20)\d{2}\s?[-–/]\s?(?:19|20)?\d{2}$")
SPLIT_MONEY = re.compile(r"^\d{1,3}(?:[. ]\d{3})+$")
IBAN = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2})\s?([0-9OIlSBZ]{2})((?:\s?[A-Z0-9]){6,30})(?![a-z])")
CARD_SET = re.compile(r"(?<![\w-])(?:\d{4}([ \-])\d{4}\1\d{4}\1\d{4}|3[47]\d{2}([ \-])\d{6}\2\d{5})(?![\w-])")
PHONE_SET = re.compile(r"(?<![\w+])(?:(?:\+|00)40[\s.\-]?(?:\(0\)\s?)?[237]\d{2}|0[237]\d{2})(?:([\s.\-]?)\d{3}\1\d{3}|([\s.\-])\d{2}\2\d{2}\2\d{2})(?!\w)")
FOURS = re.compile(r"\d{1,4}(?:[ \-]\d{4}){2,}(?:[ \-]\d{1,4})?")
UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
KEYS = re.compile(
    r"\b(?:sk|pk|rk|ek)[-_](?:live|test|proj|ant|or|svcacct)?[-_]?[A-Za-z0-9_\-…]{6,}|\bgh[pousr]_[A-Za-z0-9…]{4,}|\bgithub_pat_\w+|\bglpat-[\w-]{6,}|\b(?:AKIA|ASIA)[0-9A-Z]{8,}|\bAIza[\w-]{8,}|\bxox[abprs]-[\w-]{6,}"
    r"|\beyJ[\w-]{8,}(?:\.[\w-]+)*|\bSG\.[\w-]{8,}(?:\.[\w-]+)?|\b(?:whsec|napi|rnd|re|npm|shpat|dop_v1|hf|vcp|sbp|sntrys)_[A-Za-z0-9]{8,}|\bya29\.[\w-]{8,}|-----BEGIN [A-Z ]*KEY-----"
)  # fmt: skip
SECRET_NAME = re.compile(r"key|token|secret|pass|pwd|credential|auth|jwt|dsn|private|salt")
BEARER = re.compile(r"\b(?:bearer|basic)\s+([\w\-.~+/=]{10,})", re.IGNORECASE)
IN_URL = re.compile(r"[?&#](?:token|key|api_?key|apikey|secret|sig|signature|access_token|auth|code|password|pwd|session|sid)=([^&\s#]{4,})", re.IGNORECASE)
LOGIN_URL = re.compile(r"\b[a-z][a-z0-9+]*://([^\s:/@]+:[^\s/@]+)@", re.IGNORECASE)
TOKEN = re.compile(r"[A-Za-z0-9_\-+/=.]{20,}")
UP = "A-ZÀ-ÖØ-ÞĂĄĆČĎĐĘĚĞĢİĶŁĻŃŇŅŐŒŘŚŞŠȘŤȚŢŮŰŹŻŽ"
LOW = "a-zß-öø-ÿăąćčďđęěğģıķłļńňņőœřśşšșťțţůűźżž"
CAP = rf"[{UP}][{UP}{LOW}'’\-]+"

STREET_RO = re.compile(
    r"\b(?:str\.?|strada|bd\.?|bdul\.?|b-dul\.?|bvd\.?|bulevardul|blvd\.?|calea|aleea|al\.|sos\.?|soseaua|splaiul|piata|intr\.|intrarea|prelungirea|drumul|fundatura|pasajul)\s+"
    r"(?P<name>[a-z0-9][\w.'’ \-]{1,40}?)(?P<nr>\s*,?\s*(?:(?:nr|numarul|no)\b\.?\s*\d{1,4}\s?[a-z]?\b(?:-\d+)?|\d{1,4}\s?[a-z]?\b(?![.,]?\d)))(?P<rest>(?:\s*,?\s*(?:bl|bloc|blocul|sc|scara|et|etaj|etajul|ap|apt|apartament|apartamentul|sector|sectorul|sect|interfon|parter|cod postal|cp)\b\.?\s*[\w\-/]*)*)"
)  # fmt: skip
UNITS_RO = re.compile(r"\b(?:bl|bloc|sc|scara|et|etaj|ap|apt|apartament)\b\.?\s*[\w\-/]{1,5}")
STREET_EN = re.compile(
    r"\b\d{1,5}[A-Za-z]?\s+(?:[A-Z][\w'’.\-]*\s+){1,4}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Place|Pl|Square|Sq|Terrace|Close|Crescent|Highway|Hwy|Parkway|Pkwy|Gardens|Grove|Mews)\b\.?"
    r"(?:,?\s*(?:Apt|Apartment|Suite|Ste|Unit|Flat|Floor|#)\.?\s*\w+)?"
)
CITY_US = re.compile(r"\b[A-Z][A-Za-z .'\-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
POST_UK = re.compile(r"\b(?:[A-Z]{1,2}\d[A-Z\d]?)\s\d[A-Z]{2}\b")
POST_LINE = re.compile(r"\b\d{5,6}\b|\b(?:sector|sectorul|judet|judetul|jud|localitatea|loc|municipiul|comuna|satul|romania|united kingdom|united states)\b")
SERIES = re.compile(r"\b(?:seria|serie|c\.?i\.?|b\.?i\.?|pasaport(?:ul)?|passport(?: no\.?)?|permis|id card|driving licen[cs]e)\b\W{0,3}(?:seria\s*|nr\.?\s*|no\.?\s*)?([a-z]{0,2}\s?(?:nr\.?\s*|no\.?\s*)?\d{6,9})\b")
SSN = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
POST_RO = re.compile(r"(?<!\d)\d{6}(?!\d)")
REGCOM = re.compile(r"(?<![\w/])(?:[JFC]\s?\d{1,2}|[1Il]?\d{2})\s?/\s?\d{2,7}\s?/\s?(?:\d{2}\.\d{2}\.)?(?:19|20)\d{2}(?![\w/])")
EXPIRY = re.compile(r"(?<!\d)(?:0[1-9]|1[0-2])\s?/\s?(?:20)?\d{2}(?!\d)")

LABELS = {
    "phone": re.compile(r"\b(?:tel|telefon(?:ul)?|phone|mobil(?:e|ul)?|whatsapp|cell|gsm|fax|nr\.? de telefon|numar(?:ul)? de telefon|suna(?:ti)?(?:-ne)?|call)\b"),
    "card": re.compile(r"\b(?:card(?:ul)?(?: number| no)?|numar(?:ul)? cardului|numar card|credit card|debit card)\b"),
    "cvv": re.compile(r"\b(?:cvv2?|cvc2?|csc|cod(?:ul)? de securitate|security code)\b"),
    "expiry": re.compile(r"\b(?:exp|expira|expirare|expiry|expires|expiration|valabil|valid(?: thru| until)?)\b"),
    "iban": re.compile(r"\b(?:iban|cont(?:ul)? bancar|account n(?:o|umber)|sort code)\b"),
    "cnp": re.compile(r"\b(?:cnp|c\.n\.p|cod(?:ul)? numeric personal|personal (?:id|number|code)|ssn|social security)\b"),
    "cui": re.compile(r"\b(?:cui|c\.u\.i|cif|c\.i\.f|cod(?:ul)? (?:fiscal|unic)|cod tva|vat (?:no|number|id)|tax id|nr\.? inregistrare)\b"),
    "key": re.compile(r"\b(?:api[ _-]?key|cheie(?:a)?(?: api| secreta)?|secret(?:[ _-]?key)?|token(?:ul)?|access[ _-]?key|client[ _-]?secret|private[ _-]?key|webhook secret|license key|licence key|recovery code|cod de recuperare)\b"),
    "password": re.compile(r"\b(?:parola|password|passwd|pwd|passcode|pin(?:-ul)?|cod(?:ul)? pin)\b"),
    "otp": re.compile(r"\b(?:cod(?:ul)?(?: tau)?(?: de)? (?:verificare|confirmare|autentificare|sms|unic)|codul tau|verification code|confirmation code|one-time (?:code|password)|otp|security code|2fa|login code|cod de acces|your code)\b"),
    "address": re.compile(r"\b(?:adres[ae](?: de (?:livrare|facturare))?|address|shipping address|billing address|delivery address|livrare la|domiciliul?|ship to|deliver to)\b"),
    "postal": re.compile(r"\b(?:cod(?:ul)? postal|zip(?: code)?|postal code|postcode)\b"),
    "name": re.compile(r"\b(?:nume(?:le)?(?: si prenume(?:le)?| complet)?|prenume(?:le)?|full name|first name|last name|surname|name|name on card|client(?:ul)?|customer|titular(?:ul)?|cardholder|beneficiar(?:ul)?|destinatar(?:ul)?|recipient|account holder|persoana de contact|contact person|agent|vanzator|cumparator|pacient|patient|utilizator|semnatura)\b"),
}  # fmt: skip
LABELS["email"] = re.compile(r"\b(?:e-?mail(?: address)?|adresa de e-?mail|mail)\b")
GREET = re.compile(r"\b(?:salut|buna(?: ziua| seara| dimineata)?|hello|hi|hey|dear|draga|stimate|stimata|welcome(?: back)?|bine ai (?:re)?venit|bun venit|multumim|thanks|thank you|domnul|doamna|domnului|doamnei|dl|dna|d-na|d-ul|mr|mrs|ms|dr)\b[.,!]?\s+")
SURNAME = re.compile(r"(?:escu|eanu|ianu|oianu|aru|oiu|ache|ovici|ovschi)$")
SURNAMES = set("popa pop radu stan stoica dumitru gheorghe rusu munteanu matei marin ciobanu constantin dinu moldovan lungu toma dobre barbu nistor florea suciu ene preda voicu neagu mocanu ursu oprea smith jones brown johnson davis miller wilson taylor clark lewis walker hall allen young king wright hill green baker".split())
# capitalised words that stand beside names on screens but are not part of them
STOP = set(
    """acasa acum adauga adresa aici ajutor alba alege anulare anunt anunturi anunturile aplicatie aproape april august autentificare azi bine bloc bun buna buna-ziua business calea card cart cauta categorii categorie cont contact
    contul contul-meu continua cookies cos cosul cumpara data date decembrie descriere detalii doamna domnul download drumul editeaza favorite februarie februarie filtre finalizeaza firma friday gata home hello hi help hey hub ianuarie iesire
    inapoi incarca inregistrare iulie iunie joi judet judetul livrare login logout luni magazin mai marca marti martie meniu mesaj mesaje mesajele miercuri model monday my new no noiembrie nou noua nu ok ora oras orasul plata plateste
    pasul pentru pagina phone piata plus pret preturi pro produs produse profil profile profilul publica recenzii reduceri salut salveaza sambata saturday saturday save search septembrie send services servicii setari settings shop sign sosea
    splaiul sterge store strada studio sunday sus tel telefon termeni the this thursday toate total trimite tuesday tva urmator user utilizator vanzari vezi vineri view wednesday welcome your zilele aleea bulevardul parcul muntele
    lacul hotel restaurant cafe street road avenue lane drive park city river lake saint san santa los new north south east west university school church bank airport beach hills county motors bike bikes shop app web and or for with
    from to of by de la din catre dupa despre intre expeditor platitor trimis primit cu si sau pe in la un o al ale lui""".split()
)
SURNAMES_PLACES = set("street road avenue lane drive hill park view harbor harbour bay beach square bridge gold silver black white blue red green pro max mini plus studio group srl sa ltd inc llc gmbh".split())
CITIES = set(
    "bucuresti cluj cluj-napoca timisoara iasi constanta craiova brasov galati ploiesti oradea braila arad pitesti sibiu bacau targu-mures baia-mare buzau botosani satu-mare suceava alba-iulia iulia chisinau london londra paris berlin roma madrid york".split()
)


# --------------------------------------------------------------------------- one line


class Add(Protocol):
    def __call__(self, kind: str, a: int, b: int, sure: bool = True, why: str = "") -> None: ...


@dataclass
class Around:
    """What the words before and near a value say about it."""

    line: str  # the same line, plain
    near: str  # labels to the left and above, plain

    def says(self, what: str, upto: int | None = None, reach: int = 40) -> bool:
        pat = LABELS[what]
        here = self.line if upto is None else self.line[:upto]
        m = None
        for m in pat.finditer(here):
            pass
        return bool(m and (upto is None or len(here) - m.end() <= reach)) or bool(pat.search(self.near))


def a_label(low: str) -> bool:
    """Whether a line is the name of a field and nothing else."""
    s = low.strip(" :*")
    return any(p.fullmatch(s) for p in LABELS.values())


def in_line(text: str, near: str = "", kinds: Iterable[str] = KINDS, person_: Callable[[str], bool] | None = None) -> tuple[list[Hit], list[Hit]]:
    """(private parts, parts that may be private and are left open) of one line. person_: tells whether capitalised words are somebody's name."""
    want = set(kinds)
    low = plain(text)
    ctx = Around(low, near)
    hits: list[Hit] = []
    open_: list[Hit] = []

    def free(a: int, b: int) -> bool:
        return not any(h.a < b and a < h.b for h in hits)

    def add(kind: str, a: int, b: int, sure: bool = True, why: str = "") -> None:
        while a < b and text[a].isspace():
            a += 1
        while b > a and (text[b - 1].isspace() or text[b - 1] in ",;"):
            b -= 1
        if kind == "key":  # a longer one takes the place of its pieces
            hits[:] = [h for h in hits if h.kind != kind or not (a <= h.a and h.b <= b)]
        if b > a and free(a, b) and kind in want:
            hits.append(Hit(kind, a, b, sure, why))

    # keys first: they may contain anything else
    for pat in (KEYS,):
        for m in pat.finditer(text):
            add("key", m.start(), m.end())
    for pat in (BEARER, IN_URL, LOGIN_URL):
        for m in pat.finditer(text):
            add("key", m.start(1), m.end(1))
    for pat in (EMAIL, EMAIL_BAD, EMAIL_LOST):
        for m in pat.finditer(text):
            if "@" in m.group() and not _mail_like(m.group()):
                continue
            add("email", m.start(), m.end())
    _ibans(text, ctx, add)
    for m in SSN.finditer(text):
        add("id", m.start(), m.end())
    for m in REGCOM.finditer(text):
        if not DATE.match(m.group()):
            add("id", m.start(), m.end())
    for m in SERIES.finditer(low):
        if re.search(r"\d", m.group(1)):
            add("id", m.start(1), m.end(1), bool(re.match(r"[a-z]{2}", m.group(1))))
    _numbers(text, low, ctx, add, open_)
    if ctx.says("expiry") or ctx.says("cvv") or ctx.says("card"):
        for m in EXPIRY.finditer(text):
            add("card", m.start(), m.end())
    _secrets(text, low, ctx, add)
    _addresses(text, low, ctx, add)
    if "name" in want:
        _names(text, low, ctx, add, open_, person_)
    return sorted(hits, key=lambda h: h.a), [h for h in open_ if h.kind in want and free(h.a, h.b)]


def _mail_like(s: str) -> bool:
    """'ana@firma.ro', and also 'ana@fir…', but not '10 kg @ 5 lei'."""
    a, _, b = s.partition("@")
    a, b = a.strip(), b.strip()
    return len(squash(a)) >= 1 and (bool(re.search(r"[^\W\d_]", a)) or "." in b) and not (s.count(" ") >= 2 and "." not in b)


def _ibans(text: str, ctx: Around, add: Add) -> None:
    for m in IBAN.finditer(text):
        n = IBAN_LEN.get(m.group(1))
        if n is None:
            continue
        pos = [i for i in range(m.start(), m.end()) if not text[i].isspace()]
        s = "".join(text[i] for i in pos)
        full = s[:2] + s[2:4].translate(LIKE) + s[4:]
        if len(full) >= n:
            cut = full[:n]
            good = mod97(cut) or any(mod97(cut[:4] + v) for v in _repairs(cut[4:]))
            if good or len(full) <= n + 2 or ctx.says("iban"):
                add("iban", m.start(), pos[min(n, len(pos)) - 1] + 1 if good else m.end(), good, "" if good else "its check digits do not fit, which may be a reading error")
        elif len(full) >= 10 and (ctx.says("iban") or re.match(r"[A-Z]{2}\d{2}[A-Z]{4}", full)):
            add("iban", m.start(), m.end(), True)


def _repairs(tail: str) -> list[str]:
    """The usual confusions, all of one sort at a time."""
    out = []
    for a, b in (("O", "0"), ("0", "O"), ("I", "1"), ("S", "5"), ("B", "8"), ("Z", "2"), ("G", "6")):
        for i, c in enumerate(tail):
            if c == a:
                out.append(tail[:i] + b + tail[i + 1 :])
        out.append(tail.replace(a, b))
    return out


def _numbers(text: str, low: str, ctx: Around, add: Add, open_: list[Hit]) -> None:
    done: list[tuple[int, int]] = [m.span() for m in UUID.finditer(text)]
    for kind, pat in (("card", CARD_SET), ("phone", PHONE_SET)):  # clear shapes first: another number may stand right beside them
        for m in pat.finditer(text):
            d = re.sub(r"\D", "", m.group())
            if kind == "phone" or luhn(d) or _card(m.group(), d, ctx, m.start()):
                add(kind, m.start(), m.end(), kind == "phone" or luhn(d))
                done.append(m.span())
    masked = "".join(" " if any(x <= i < y for x, y in done) else c for i, c in enumerate(text))
    for m in DIGITS.finditer(masked):
        a, b = m.start(), m.end()
        raw = m.group()
        d = re.sub(r"\D", "", raw)
        n = len(d)
        if n < 3:
            continue
        money = bool(MONEY.match(low[b:]) or MONEY_BEFORE.search(low[:a]))
        dated = bool(DATE.match(raw) or YEARS.match(raw))
        if n in (3, 4) and ctx.says("cvv", a, 12):
            add("card", a, b)
            continue
        if 3 < n <= 8 and ctx.says("otp", a):
            add("key", a, b)
            continue
        if n in (5, 6) and ctx.says("postal", a, 12):
            add("address", a, b)
            continue
        if 13 <= n <= 19 and _card(raw, d, ctx, a):
            add("card", a, b, luhn(d), "" if luhn(d) else "its check digit does not fit")
            continue
        if ctx.says("cnp", a) and 9 <= n <= 14:
            add("id", a, b, cnp_ok(d) or n != 13)
            continue
        if n == 13 and _cnp_shape(d) and (cnp_ok(d) or not ean(d)):
            add("id", a, b, cnp_ok(d), "" if cnp_ok(d) else "looks like a CNP, but its check digit does not fit")
            continue
        if money or dated:
            continue
        pre = low[:a]
        if re.search(r"\bro\s?$", pre) and 5 <= n <= 10 and (cui(d) or ctx.says("cui", a)):
            add("id", re.search(r"ro\s?$", pre).start(), b)  # type: ignore[union-attr]
            continue
        if ctx.says("cui", a) and 4 <= n <= 10:
            add("id", a, b)
            continue
        ph = _phone(raw, d, ctx, a)
        if ph is not None:
            add("phone", a, b, ph)
            continue
        if ctx.says("iban", a) and 6 <= n <= 24:
            add("iban", a, b, n >= 8)
            continue
        if n >= 11 and FOURS.fullmatch(raw):
            add("card", a, b, False, "groups of four digits, perhaps a card or account number that is cut off")
            continue
        if 9 <= n <= 19 and not SPLIT_MONEY.match(raw) and raw.count(".") < 2:
            open_.append(Hit("phone" if n <= 12 else "card", a, b, False, f"a number with {n} digits"))
    for m in re.finditer(r"\bro\s?(\d{5,10})\b", low):  # glued to its prefix, which DIGITS leaves out
        if cui(m.group(1)) or ctx.says("cui"):
            add("id", m.start(), m.end())


def _card(raw: str, d: str, ctx: Around, a: int) -> bool:
    if "." in raw or "/" in raw or "(" in raw:
        return False
    known = bool(re.match(r"4|5[0-8]|2[2-7]|3[47689]|6[0245]", d))
    groups = [len(g) for g in re.split(r"[\s\-–]+", raw.strip())]
    grouped = groups in ([4, 4, 4, 4], [4, 6, 5], [4, 4, 4, 1], [4, 4, 4, 4, 3])
    return known and (luhn(d) or grouped) or grouped and luhn(d) or ctx.says("card", a, 24)


def _phone(raw: str, d: str, ctx: Around, a: int) -> bool | None:
    """Whether the digits are a phone number: True, False = probably, None = no."""
    n = len(d)
    if raw.lstrip("( ").startswith("+") or raw.startswith("00") and 11 <= n <= 15:
        return True if 8 <= n <= 15 else None
    groups = [len(g) for g in re.split(r"\D+", raw.strip("() ")) if g]
    if re.search(r"\+\s?$", ctx.line[:a]) and 8 <= n <= 15:
        return True
    if n == 10 and re.match(r"0[237]\d", d) and max(groups) <= 10 and raw.count("/") <= 1:
        return True
    if n == 11 and d.startswith("40") and re.match(r"40[237]", d):
        return True
    if n == 11 and d.startswith("0") and len(groups) > 1 and re.match(r"0[1237]", d):
        return True
    if groups in ([3, 3, 4], [1, 3, 3, 4]) and n in (10, 11) and (d[-10] not in "01") and not raw.count("/"):
        return True
    if n == 7 and groups == [3, 4] and re.fullmatch(r"\d{3}[-.]\d{4}", raw):
        return ctx.says("phone", a) or None
    if ctx.says("phone", a) and 6 <= n <= 15:
        return True
    if n == 9 and d[0] == "7" and groups in ([3, 3, 3], [9]) and "." not in raw:
        return False
    return None


def _entropy(s: str) -> float:
    return -sum(v / len(s) * math.log2(v / len(s)) for v in Counter(s).values())


def _secrets(text: str, low: str, ctx: Around, add: Add) -> None:
    for what in ("key", "password"):
        m = None
        for m in LABELS[what].finditer(low):
            pass
        rest, at = (text[m.end() :], m.end()) if m else (text, 0) if LABELS[what].search(ctx.near) else ("", 0)
        v = re.match(r"(?:\s*[:=→>\-]\s*|\s+|^)[\"'`]?([^\s\"'`]{4,})[\"'`]?\s*$", rest)
        if v and _secret_like(v.group(1), strict=what == "password" and m is None):
            add("key", at + v.start(1), at + v.end(1))
    for m in re.finditer(r"(?<![\w?&])([A-Za-z][A-Za-z0-9_.\-]{2,})=[\"']?([^\s\"']{6,})", text):  # NAME=value, as in settings files
        if SECRET_NAME.search(plain(m.group(1))) and "://" not in m.group(2):
            add("key", m.start(2), m.end(2))
    for m in re.finditer(r"\S{20,}", text):  # a key that was misread is still no word: capitals, small letters and digits by turns
        s = m.group()
        turns = sum((a.islower(), a.isupper(), a.isdigit()) != (b.islower(), b.isupper(), b.isdigit()) for a, b in zip(s, s[1:], strict=False) if a.isalnum() and b.isalnum())
        if ".eyJ" in s or turns >= 6 and any(c.isdigit() for c in s) and s.count("/") < 2 and "://" not in s and "=" not in s:
            add("key", m.start(), m.end())
    for m in TOKEN.finditer(text):
        s = m.group().strip(".=/-")
        if "=" in s:
            continue
        if re.search(r"^(?:https?:)?//|\.(?:com|ro|org|net|html?|png|jpe?g|mp4|mov|pdf|js|ts|py)\b", s) or s.count("/") > 2:
            continue
        if UUID.fullmatch(s):
            continue  # an id in the interface of some program; with a label it counts
        dig, up, lo = (sum(f(c) for c in s) for f in (str.isdigit, str.isupper, str.islower))
        if re.fullmatch(r"[0-9a-f]{32,}|[0-9A-F]{32,}", s) or (dig >= 3 and up + lo >= 5 and (up >= 2 and lo >= 2 or "-" not in s and "_" not in s) and _entropy(s) >= 3.4):
            add("key", m.start(), m.end())


def _secret_like(s: str, strict: bool) -> bool:
    if re.fullmatch(r"[•●*·.…xX]+", s):
        return False
    mixed = sum(any(f(c) for c in s) for f in (str.isdigit, str.isupper, str.islower, lambda c: not c.isalnum()))
    return mixed >= 3 or (any(c.isdigit() for c in s) and len(s) >= (6 if strict else 4)) or (not strict and mixed >= 2 and len(s) >= 6 and not re.fullmatch(rf"[{UP}]?[{LOW}]+[.,:!?]?", s))


def _addresses(text: str, low: str, ctx: Around, add: Add) -> None:
    for m in STREET_RO.finditer(low):
        if text[m.start("name")].isupper() or text[m.start("name")].isdigit():
            more = re.match(rf"(?:\s*,\s*(?:{CAP}(?:[ \-]{CAP})?|\d{{5,6}}))+", text[m.end() :])  # the town after it
            add("address", m.start(), m.end() + (more.end() if more else 0))
    for m in POST_RO.finditer(low):
        near = re.split(r"[\s,]+", low[max(0, m.start() - 24) : m.end() + 24])
        if any(w in CITIES or w in ("sector", "judet", "jud.", "jud", "romania") for w in near):
            add("address", m.start(), m.end())
    for pat in (STREET_EN, CITY_US, POST_UK):
        for m in pat.finditer(text):
            add("address", m.start(), m.end())
    units = list(UNITS_RO.finditer(low))
    if len(units) >= 2 and any(re.search(r"\d", u.group()) for u in units):
        add("address", units[0].start(), units[-1].end())
    m = LABELS["address"].search(low)
    if m and (v := re.match(r"\s*[:\-]\s*(\S.*)", text[m.end() :])) and re.search(r"\d", v.group(1)):
        add("address", m.end() + v.start(1), len(text))
    elif not m and LABELS["address"].search(ctx.near) and re.search(r"\d", text) and re.search(rf"[{UP}][{LOW}]{{2,}}", text) and len(text) >= 8:
        add("address", 0, len(text), False)


def _names(text: str, low: str, ctx: Around, add: Add, open_: list[Hit], ask: Callable[[str], bool] | None = None) -> None:
    for m in re.finditer(r"\bl[a-z]{3,}", low):  # a capital I read as a small l: lonut
        if text[m.start()] == "l" and person("i" + m.group()[1:]) is not None and person(m.group()) is None:
            text = text[: m.start()] + "I" + text[m.start() + 1 :]
            low = low[: m.start()] + "i" + low[m.start() + 1 :]
    toks = [(m.start(), m.end()) for m in re.finditer(rf"[{UP}][{UP}{LOW}'’\-]*\.?", text)]
    words = [(a, b - (1 if text[b - 1] == "." and b - a > 2 else 0)) for a, b in toks]

    def kin(i: int) -> bool:
        """Can stand beside a first name as part of the name."""
        a, b = words[i]
        w = low[a:b].strip(".")
        return w not in STOP and w not in CITIES and (len(w) > 1 or text[b - 1] == ".") and not (w.isupper() and len(w) <= 3)

    def beside(i: int, j: int) -> bool:
        return re.fullmatch(r"[ ,]{1,2}", text[words[i][1] : words[j][0]]) is not None if i < j else beside(j, i)

    def grown(i: int) -> tuple[int, int]:
        a = b = i
        while b + 1 < len(words) and b - a < 3 and beside(b, b + 1) and kin(b + 1):
            b += 1
        while a > 0 and b - a < 3 and beside(a - 1, a) and kin(a - 1):
            a -= 1
        return a, b

    for i, (a, b) in enumerate(words):
        w = low[a:b].strip(".")
        p = person(w)
        if p is None and "-" in w:
            p = person(w.split("-")[0])
        last = bool(SURNAME.search(w)) and len(w) >= 6 or w in SURNAMES
        if p is None and not (last and len(w) >= 6 and w.endswith(("escu", "eanu"))):
            continue
        if w in STOP:
            continue
        i0, i1 = grown(i)
        if i1 > i0:
            others = [low[words[j][0] : words[j][1]].strip(".") for j in range(i0, i1 + 1) if j != i]
            backed = any(person(o) is not None or SURNAME.search(o) or o in SURNAMES or len(o) == 1 for o in others)
            if p or backed:
                add("name", words[i0][0], words[i1][1], bool(p and backed) or backed or i1 - i0 == 1)
                continue
        if p and squash(text) == squash(w) or p and re.search(GREET.pattern + "$", low[:a]) or p is None:
            add("name", a, b, p is not None)
        elif p and (ctx.says("name", a, 6)):
            add("name", a, b)
        elif p or i1 > i0 and len(words[i0:i1 + 1]) <= 3:
            j0, j1 = (i, i) if p else (i0, i1)
            open_.append(Hit("name", words[j0][0], words[j1][1], False, "a first name on its own" if p else "may be a name"))
    for m in GREET.finditer(low):
        v = re.match(rf"{CAP}(?:[ ]{CAP})?", text[m.end() :])
        if v and not all(plain(t) in STOP for t in v.group().split()):
            first = plain(v.group().split()[0])
            if first not in STOP and (person(first) is not None or re.match(r"\s*[,!.]|\s*$", text[m.end() + v.end() :]) or re.search(r"\b(?:dl|dna|d-na|mr|mrs|ms|dr|domnul|doamna)\b", m.group())):
                add("name", m.end(), m.end() + v.end(), person(first) is not None or text[m.end() + v.end() : m.end() + v.end() + 1] in (",", "!"))
    m = None
    for m in LABELS["name"].finditer(low):
        pass
    if m and (v := re.match(rf"\s*[:\-]\s*({CAP}(?:[ \-]+{CAP}){{0,3}})", text[m.end() :])):
        add("name", m.end() + v.start(1), m.end() + v.end(1))
    elif not m and LABELS["name"].search(ctx.near) and not a_label(low) and (v := re.fullmatch(rf"\s*({CAP}(?:[ \-]+{CAP}){{0,3}})\s*", text)) and not all(plain(t) in STOP for t in v.group(1).split()):
        add("name", v.start(1), v.end(1), len(v.group(1).split()) > 1 or person(v.group(1)) is not None)
    if ask:
        for i in range(len(words)):
            for j in (i + 2, i + 1):
                if j < len(words) and all(kin(k) and low[words[k][0] : words[k][1]] not in SURNAMES_PLACES for k in range(i, j + 1)) and all(text[words[k][1] : words[k + 1][0]] == " " for k in range(i, j)) and ask(text[words[i][0] : words[j][1]]):
                    add("name", words[i][0], words[j][1], True, "reads like a name")
                    break


# --------------------------------------------------------------------------- words the caller gives


def like(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    return 1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def given(text: str, words: Sequence[str]) -> list[Hit]:
    """The caller's own words, small reading errors and missing accents forgiven, also inside longer words such as an address of a page."""
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    sq = [squash(text[a:b]) for a, b in toks]
    out = []
    for w in words:
        want = squash(w)
        if len(want) < 2:
            continue
        fits = []
        for i in range(len(toks)):
            s = ""
            for j in range(i, min(len(toks), i + 8)):
                s += sq[j]
                if len(s) > len(want) + 2 and i != j:
                    break
                g = 1.0 if len(want) >= 4 and i == j and want in s else like(s, want)
                if g >= (0.99 if len(want) < 5 else 0.84):
                    fits.append((g, i, j))
        while fits:
            g, i, j = max(fits, key=lambda q: (q[0], q[1]))
            out.append(Hit("word", toks[i][0], toks[j][1], g > 0.99))
            fits = [q for q in fits if q[2] < i or q[1] > j]
    return merged(out)


def merged(hits: list[Hit]) -> list[Hit]:
    out: list[Hit] = []
    for h in sorted(hits, key=lambda h: (h.a, -h.b)):
        if out and h.a < out[-1].b:
            out[-1] = replace(out[-1], b=max(out[-1].b, h.b), sure=out[-1].sure or h.sure)
        else:
            out.append(h)
    return out


# --------------------------------------------------------------------------- a whole picture


def page(lines: Sequence[Line], aspect: float, kinds: Iterable[str] = KINDS, words: Sequence[str] = (), keep: Sequence[str] = (), known: Sequence[str] = (), values: Sequence[tuple[str, str]] = (), person_: Callable[[str], bool] | None = None) -> list[tuple[int, Hit, bool]]:
    """Private parts of a picture: (line number, part, whether it is left open). aspect = width / height. known: parts of names, and values: whole values, found elsewhere in the same recording."""
    want = [k for k in kinds if k != "word"]
    low = [plain(q.text) for q in lines]
    out: list[tuple[int, Hit, bool]] = []
    for i, q in enumerate(lines):
        got, maybe = in_line(q.text, _labels(lines, low, i, aspect), want, person_)
        got += [h for h in given(q.text, words)]
        if known:
            got += [replace(h, kind="name") for h in _known(q.text, known)]
        if values:
            got += seen_before(q, values)
        got = merged(got)
        out += [(i, h, False) for h in got] + [(i, h, True) for h in maybe if not any(g.a < h.b and h.a < g.b for g in got)]
    for i, h, maybe in list(out):  # an address or a long number that goes on in the next line
        if maybe or h.kind not in ("address", "iban") or h.b < len(lines[i].text.rstrip()) - 1:
            continue
        for _ in range(2):
            j = _below(lines, i, aspect)
            if j is None or any(k == j and not m for k, _, m in out):
                break
            s = lines[j].text
            if h.kind == "address" and (POST_LINE.search(low[j]) or any(w in CITIES for w in re.split(r"[\s,]+", low[j]))) and len(s) < 60 or h.kind == "iban" and re.fullmatch(r"[A-Z0-9]{2,4}(?: [A-Z0-9]{1,4})*", s.strip()) and len(squash(lines[i].text)) < 24:
                out.append((j, Hit(h.kind, 0, len(s), h.sure), False))
                i = j
            else:
                break
    stay = [squash(k) for k in keep if squash(k)]
    return [(i, h, m) for i, h, m in out if not any(k in squash(lines[i].text[h.a : h.b]) or (squash(lines[i].text[h.a : h.b]) in k and h.b - h.a > 2) for k in stay)]


def seen_before(line: Line, values: Sequence[tuple[str, str]]) -> list[Hit]:
    """Values found elsewhere in the same recording, read a little differently or cut by the edge of the picture. values: (kind, squashed)."""
    out = []
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", line.text)]
    sq = [squash(line.text[a:b]) for a, b in toks]
    for kind, v in values:
        fits = []
        for i in range(len(toks)):
            s = ""
            for j in range(i, len(toks)):
                s += sq[j]
                if len(s) > len(v) + 3:
                    break
                if abs(len(s) - len(v)) <= max(1, len(v) // 7) and (g := like(s, v)) >= (0.8 if len(v) >= 12 else 0.88):
                    fits.append((g, i, j))
        while fits:
            _, i, j = max(fits, key=lambda q: (q[0], q[1]))
            out.append(Hit(kind, toks[i][0], toks[j][1]))
            fits = [q for q in fits if q[2] < i or q[1] > j]
        if toks and line.box[0] < 0.008 and any(len(s := "".join(sq[: k + 1])) >= 3 and v.endswith(s) for k in range(len(toks))):
            k = max(k for k in range(len(toks)) if len(s := "".join(sq[: k + 1])) >= 3 and v.endswith(s))
            out.append(Hit(kind, 0, toks[k][1]))
        if toks and line.box[2] > 0.992 and any(len(s := "".join(sq[k:])) >= 3 and v.startswith(s) for k in range(len(toks))):
            k = min(k for k in range(len(toks)) if len(s := "".join(sq[k:])) >= 3 and v.startswith(s))
            out.append(Hit(kind, toks[k][0], toks[-1][1]))
    return out


def _known(text: str, parts: Sequence[str]) -> list[Hit]:
    out = []
    for m in re.finditer(r"[^\s@/,:;()]+", text):
        w = plain(m.group()).strip(".!?\"'")
        if (m.group()[:1].isupper() and any(w == p or like(w, p) > 0.87 and len(p) >= 6 for p in parts)) or (len(parts) > 1 and sum(p in w for p in parts if len(p) >= 4) >= 2):
            rest = re.match(rf"(?: (?:de|van|von|der|den|da|di|la|le|del))* {CAP}", text[m.end() :])
            out.append(Hit("name", m.start(), m.end() + (rest.end() if rest and m.group()[-1].isalpha() and plain(rest.group().split()[-1]) not in STOP else 0)))
    return out


def name_parts(text: str) -> list[str]:
    """The words of a found name that point to the person wherever else they stand."""
    return [w for w in (plain(t).strip(".") for t in re.split(r"[\s\-,]+", text)) if len(w) >= 3 and w not in STOP]


def _labels(lines: Sequence[Line], low: Sequence[str], i: int, aspect: float) -> str:
    """Text that may be the label of line i: to its left in the same row, or right above it with the same left edge."""
    x0, y0, x1, y1 = lines[i].box
    h = max(1e-6, y1 - y0)
    got = []
    for j, q in enumerate(lines):
        if j == i or "@" in q.text or re.search(r"\d{4}", q.text):  # a value, not the label of one
            continue
        a0, b0, a1, b1 = q.box
        row = min(y1, b1) - max(y0, b0) > 0.5 * min(h, b1 - b0)
        if row and a1 <= x0 + 0.01 and (x0 - a1) * aspect < 14 * h and not any(k not in (i, j) and min(y1, r.box[3]) - max(y0, r.box[1]) > 0.5 * h and a1 <= r.box[0] and r.box[2] <= x0 for k, r in enumerate(lines)):
            got.append(low[j])
        elif b1 <= y0 + 0.3 * h and y0 - b1 < 2.0 * max(h, b1 - b0) and abs(a0 - x0) * aspect < 2.2 * h and len(q.text) < 40 and not any(k not in (i, j) and b1 <= r.box[1] + 0.3 * h and r.box[3] <= y0 + 0.3 * h and r.box[0] < x1 and x0 < r.box[2] for k, r in enumerate(lines)):
            got.append(low[j])
    if (k := _column(lines, low, i, aspect)) is not None:
        got.append(low[k])
    return " \n ".join(got)


def _column(lines: Sequence[Line], low: Sequence[str], i: int, aspect: float) -> int | None:
    """The head of the table column a cell is in: a label with other heads in its row, and only cells with the same left edge between."""
    x0, y0, _, y1 = lines[i].box
    h = max(1e-6, y1 - y0)
    same = sorted((k for k, q in enumerate(lines) if q.box[1] < y0 and abs(q.box[0] - x0) * aspect < 0.9 * h), key=lambda k: -lines[k].box[1])
    at = y0
    for k in same:
        b = lines[k].box
        if at - b[3] > 7 * h:
            return None
        at = b[1]
        if a_label(low[k]):
            row = [q for n, q in enumerate(lines) if n != k and min(b[3], q.box[3]) - max(b[1], q.box[1]) > 0.5 * (b[3] - b[1])]
            return k if len(row) >= 2 else None
    return None


def _below(lines: Sequence[Line], i: int, aspect: float) -> int | None:
    x0, _, _, y1 = lines[i].box
    h = y1 - lines[i].box[1]
    best = [(q.box[1], j) for j, q in enumerate(lines) if j != i and -0.4 * h < q.box[1] - y1 < 1.4 * h and abs(q.box[0] - x0) * aspect < 1.5 * h]
    return min(best)[1] if best else None


# --------------------------------------------------------------------------- saying what was found without saying it


def hint(kind: str, s: str) -> str:
    """Enough to know which one is meant, not enough to use it."""
    s = " ".join(s.split())
    if kind == "email" and "@" in s:
        a, _, b = s.partition("@")
        return f"{a[:1]}…@{b[:1]}…{b[b.rfind('.') :] if '.' in b else ''}"
    if len(s) <= 3:
        return "…"
    return f"{s[:2]}…{s[-1:]}" if kind in ("key", "card", "iban", "id", "phone") else " ".join(f"{w[:1]}…" for w in s.split()[:4])


def quiet(x: Any, private: dict[str, Any]) -> Any:
    """Texts as they may be repeated in replies, logs and bundles: every part that a search with these settings covers becomes its hint. Also
    for lists and dicts of texts."""
    if isinstance(x, dict):
        return {k: quiet(v, private) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(quiet(v, private) for v in x)
    if not isinstance(x, str) or not private:
        return x
    many = lambda v: [str(q) for q in ([v] if isinstance(v, str) else v or [])]  # noqa: E731
    stay = [squash(k) for k in many(private.get("keep")) if squash(k)]
    hits = [h for h in in_line(x, kinds=[k for k in many(private.get("what")) if k in KINDS] or KINDS)[0] if h.sure]
    hits = [h for h in [*hits, *given(x, many(private.get("words")))] if not any(k in squash(x[h.a : h.b]) for k in stay)]
    for h in reversed(merged(hits)):
        x = x[: h.a] + hint(h.kind, x[h.a : h.b]) + x[h.b :]
    return x


def made_up(kind: str, s: str, seed: int = 0) -> str:
    """Invented text that looks alike: about the same length, the same groups, clearly nobody's."""
    if kind == "email":
        a, _, b = re.sub("[©®]", "@", s).partition("@")
        dot = b[b.rfind(".") :] if "." in b else ".ro"
        return f"{_near(MAILBOX, max(1, len(a)), seed)}@{'exemplu' if dot == '.ro' else 'example'}{dot}"
    if kind in ("phone", "card", "id", "iban"):
        src = {"phone": "0700000000", "card": "4242424242424242", "iban": "49AAAA1B31007593840000"}.get(kind, "1234567890")
        if kind == "phone" and s.lstrip("( ").startswith("+"):
            src = re.sub(r"\D", "", s)[:2] + "700000000"
        out, k = [], 0
        for i, c in enumerate(s):
            swap = c.isdigit() if kind != "iban" else c.isalnum() and i >= 2
            out.append(src[k % len(src)] if swap else c)
            k += swap
        return "".join(out)
    if kind == "key":
        abc = "x7k2m9q4w8r3t6z1"
        return "".join(abc[(i * 7 + seed) % len(abc)] if c.isalnum() else c for i, c in enumerate(s))
    if kind == "name":
        t = " ".join(_near(FIRST if i == 0 else LAST, len(w), seed) for i, w in enumerate(s.split()))
        return t.upper() if s.isupper() else t
    english = bool(STREET_EN.search(s) or CITY_US.search(s) or POST_UK.search(s))
    out = []
    for i, w in enumerate(s.split(" ")):
        core = w.strip(".,:;")
        if not core or plain(core) in KEPT:
            out.append(w)
        elif core.isdigit():
            out.append(w.replace(core, "1234567890"[: len(core)]))
        elif any(c.isdigit() for c in core):
            out.append(w.replace(core, "".join(str((k + 1) % 10) if c.isdigit() else c for k, c in enumerate(core))))
        else:
            new = _near(ANY_EN if english else ANY_RO, len(core), seed + i)
            out.append(w.replace(core, new if core[:1].isupper() else new.lower()))
    return " ".join(out)


MAILBOX = ("a", "io", "ana", "nume", "model", "nume.a", "ana.pop", "ion.nume", "ana.model", "nume.model", "nume.exempl", "nume.exemplu", "contact.model", "prenume.modele", "prenume.exemplu", "contact.exemplare", "prenume.nume.model")
FIRST = ("Ana", "Ion", "Mara", "Alex", "Elena", "Andrei", "Cristian", "Alexandra", "Constantin")
LAST = ("Pop", "Nume", "Model", "Exempl", "Exemplu", "Persoana", "Oarecare", "Exemplescu", "Demonstrescu")
ANY_RO = ("Ab", "Lac", "Deal", "Lunca", "Florii", "Exemplu", "Castanul", "Trandafir", "Stejarului", "Mesteacanul", "Primaverilor")
ANY_EN = ("Ox", "Elm", "Hill", "Cedar", "Willow", "Example", "Meadows", "Riverbank", "Cottonwood", "Springfield")
KEPT = set("strada str bd bdul b-dul bulevardul calea aleea sos soseaua piata splaiul nr bl sc et ap bloc scara etaj apartament sector sectorul road rd street st lane ln avenue ave drive dr boulevard blvd court ct way place square sq terrace close apt suite unit flat".split())


def _near(pool: Sequence[str], n: int, seed: int) -> str:
    """The word whose length fits best."""
    return min(pool, key=lambda w: (abs(len(w) - n), (sum(map(ord, w)) + seed) % 7))
