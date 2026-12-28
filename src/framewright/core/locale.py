"""Numbers, money, percent and dates as a language writes them, and reading them back from text."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from .errors import UserError

NB, THIN = "\u00a0", "\u202f"
MINUS = "\u2212"


@dataclass(frozen=True)
class Form:
    group: str  # between thousands
    point: str  # before decimals
    short: str  # months, short
    long: str  # months in full
    day: str = "{d} {m}"  # a day of the year
    money: Literal["before", "before_space", "after"] = "after"
    percent: str = "%"  # with the space some languages put before it
    small: bool = True  # four digits get a thousands mark too
    big: tuple[str, str, str] = ("K", "M", "B")  # thousand, million, thousand million


_EN = Form(",", ".", "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec", "January February March April May June July August September October November December", "{m} {d}", "before")
FORMS: dict[str, Form] = {
    "en": _EN,
    "en-gb": Form(",", ".", _EN.short.replace("Sep", "Sept"), _EN.long, "{d} {m}", "before"),
    "ro": Form(".", ",", "ian. feb. mar. apr. mai iun. iul. aug. sept. oct. nov. dec.", "ianuarie februarie martie aprilie mai iunie iulie august septembrie octombrie noiembrie decembrie", big=(NB + "mii", NB + "mil.", NB + "mld.")),
    "de": Form(".", ",", "Jan. Feb. März Apr. Mai Juni Juli Aug. Sept. Okt. Nov. Dez.", "Januar Februar März April Mai Juni Juli August September Oktober November Dezember", "{d}. {m}", percent=NB + "%", big=(NB + "Tsd.", NB + "Mio.", NB + "Mrd.")),
    "fr": Form(THIN, ",", "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.", "janvier février mars avril mai juin juillet août septembre octobre novembre décembre", percent=THIN + "%", big=(NB + "k", NB + "M", NB + "Md")),
    "es": Form(".", ",", "ene feb mar abr may jun jul ago sept oct nov dic", "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre", percent=NB + "%", small=False, big=(NB + "mil", NB + "M", NB + "mil" + NB + "M")),
    "it": Form(".", ",", "gen feb mar apr mag giu lug ago set ott nov dic", "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre", big=(NB + "mila", NB + "Mln", NB + "Mrd")),
    "pt": Form(".", ",", "jan. fev. mar. abr. mai. jun. jul. ago. set. out. nov. dez.", "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro", "{d} de {m}", big=(NB + "mil", NB + "mi", NB + "bi")),
    "nl": Form(".", ",", "jan feb mrt apr mei jun jul aug sep okt nov dec", "januari februari maart april mei juni juli augustus september oktober november december", money="before_space", big=("K", NB + "mln.", NB + "mld.")),
    "pl": Form(NB, ",", "sty lut mar kwi maj cze lip sie wrz paź lis gru", "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia", small=False, big=(NB + "tys.", NB + "mln", NB + "mld")),
    "hu": Form(NB, ",", "jan. febr. márc. ápr. máj. jún. júl. aug. szept. okt. nov. dec.", "január február március április május június július augusztus szeptember október november december", "{m} {d}.", big=(NB + "E", NB + "M", NB + "Mrd")),
}  # fmt: skip

SIGNS = {"EUR": "€", "USD": "$", "GBP": "£", "JPY": "¥", "PLN": "zł", "HUF": "Ft", "CZK": "Kč", "BGN": "лв.", "TRY": "₺", "UAH": "₴"}
WORDS = {"€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "$": "USD", "usd": "USD", "us$": "USD", "dollar": "USD", "dollars": "USD", "dolari": "USD", "£": "GBP", "gbp": "GBP", "lei": "RON", "leu": "RON", "ron": "RON", "¥": "JPY", "jpy": "JPY", "zł": "PLN", "pln": "PLN", "ft": "HUF", "huf": "HUF", "kč": "CZK", "czk": "CZK", "chf": "CHF", "₺": "TRY", "try": "TRY", "₴": "UAH", "uah": "UAH", "bgn": "BGN", "sek": "SEK", "nok": "NOK", "dkk": "DKK"}  # fmt: skip


def language(code: str | None) -> str:
    """The language a code means here: ro-RO is ro, en_GB stays British."""
    s = (code or "en").strip().lower().replace("_", "-")
    if s in FORMS:
        return s
    s = s.split("-")[0]
    if s not in FORMS:
        raise UserError(f"No number and date form for language {code!r}", f"Known: {', '.join(FORMS)}")
    return s


def form(code: str | None) -> Form:
    return FORMS[language(code)]


def currency(name: str) -> str:
    """ISO code of a currency given as code, sign or word."""
    s = name.strip()
    code = WORDS.get(s.lower(), s.upper())
    if not re.fullmatch(r"[A-Z]{3}", code):
        raise UserError(f"Unknown currency {name!r}", "Give its code: RON, EUR, USD, GBP ...")
    return code


def number(v: float, lang: str | None = "en", decimals: int = 0, money: str = "", percent: bool = False, unit: str = "", compact: bool = False, sign: bool = False, power: int = 0) -> str:
    """1299.5 -> 1.299,50 (ro) or 1,299.50 (en); with a currency, a percent sign or a unit in the place the language gives it. compact: 12.9K, with
    one decimal at most. power: written in thousands (1), millions (2) ... with exactly ``decimals``."""
    f = form(lang)
    a, tail, dec = abs(v), "", max(0, decimals)
    if power:
        a, tail, dec = (a / 1000**power, f.big[power - 1], dec) if v else (a, "", 0)
    elif compact and a >= 9999.5:
        n = 3 if a >= 999_500_000 else 2 if a >= 999_500 else 1
        a, tail = a / 1000**n, f.big[n - 1]
        dec = 0 if a >= 99.95 or abs(a - round(a)) < 0.05 else 1
    s = f"{a:.{dec}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3 and (f.small or len(whole) > 4):
        whole = re.sub(r"(?<=\d)(?=(\d{3})+$)", lambda _m: f.group, whole)
    neg = v < 0 and float(s) != 0
    body = whole + (f.point + frac if frac else "") + tail
    lead = MINUS if neg else "+" if sign and float(s) != 0 else ""
    if percent:
        return lead + body + f.percent
    if money:
        code = currency(money)
        shown = "lei" if code == "RON" and language(lang) == "ro" else SIGNS.get(code, code)
        if f.money == "after":
            return lead + body + NB + shown
        gap = NB if f.money == "before_space" or len(shown) > 1 or shown.isalpha() else ""
        return lead + shown + gap + body
    if unit:
        return lead + body + ("" if unit[0] in "°'\"/×x" or unit[0].isspace() else NB) + unit
    return lead + body


# --------------------------------------------------------------------------- dates


def month(m: int, lang: str | None, full: bool = False) -> str:
    f = form(lang)
    return (f.long if full else f.short).split()[m - 1]


def day(d: date, lang: str | None, year: bool = False, full: bool = False) -> str:
    """24 dec. (ro), Dec 24 (en); with the year when asked."""
    f, k = form(lang), language(lang)
    s = f.day.format(d=d.day, m=month(d.month, lang, full))
    if not year:
        return s
    return f"{s}, {d.year}" if k == "en" else f"{d.year}. {s}" if k == "hu" else f"{s} de {d.year}" if k == "pt" else f"{s} {d.year}"


def month_year(d: date, lang: str | None) -> str:
    return f"{d.year}. {month(d.month, lang)}" if language(lang) == "hu" else f"{month(d.month, lang)} {d.year}"


def numeric(d: date, lang: str | None) -> str:
    """24.12.2026 (ro), 12/24/2026 (en), 24/12/2026 (fr)."""
    k = language(lang)
    if k == "en":
        return f"{d.month}/{d.day}/{d.year}"
    if k == "hu":
        return f"{d.year}. {d.month:02d}. {d.day:02d}."
    return f"{d.day:02d}{'/' if k in ('en-gb', 'fr', 'es', 'it', 'pt') else '-' if k == 'nl' else '.'}{d.month:02d}{'/' if k in ('en-gb', 'fr', 'es', 'it', 'pt') else '-' if k == 'nl' else '.'}{d.year}"


@dataclass
class Dates:
    """What a column of written dates holds."""

    days: list[date | None]
    fine: str = "month"  # or "day", when at least one of them names a day
    guess: str = ""  # a date whose day and month could change places, and how it was read


_ISO = re.compile(r"(\d{4})([-/.])(\d{1,2})(?:\2(\d{1,2}))?(?:[T ]\d{2}:\d{2}.*)?")
_DMY = re.compile(r"(\d{1,2})([./-])(\d{1,2})\2(\d{4})(?:[T ,]+\d{1,2}:\d{2}.*)?")


def swaps(s: str) -> bool:
    """Whether a date is written so that some countries put the month first: 03/04/2026."""
    m = _DMY.fullmatch(s.strip())
    return bool(m and m[2] != ".")


def _day(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def read_dates(cells: list[object], lang: str | None = None) -> Dates | None:
    """The dates of one column; None when it holds something else. Whether the day or the month comes first is decided once for all of them:
    13/04/2026 says it for 03/04/2026 too. Where no date says it, the language does, and ``guess`` names one."""
    texts = ["" if blank(v) else str(v).strip() for v in cells]
    if not any(texts):
        return None
    open_ = [m for t in texts if t and (m := _DMY.fullmatch(t)) and m[2] != "."]
    day_first, month_first = any(int(m[1]) > 12 for m in open_), any(int(m[3]) > 12 for m in open_)
    if day_first and month_first:
        return None
    told = day_first or month_first
    if not told:
        month_first = language(lang or "en-gb") == "en"
    out = Dates([])
    for t in texts:
        if not t:
            out.days.append(None)
            continue
        if m := _ISO.fullmatch(t):
            if m[2] != "-" and not m[4]:  # 2026.12 is a number, 2026/12 a code
                return None
            got, day = _day(int(m[1]), int(m[3]), int(m[4] or 1)), bool(m[4])
        elif m := _DMY.fullmatch(t):
            mo, d = (int(m[1]), int(m[3])) if month_first and m[2] != "." else (int(m[3]), int(m[1]))
            got, day = _day(int(m[4]), mo, d), True
        else:
            return None
        if got is None:
            return None
        out.days.append(got)
        out.fine = "day" if day else out.fine
    if not told and (odd := next((m[0] for m in open_ if int(m[1]) != int(m[3])), None)):
        d_ = out.days[texts.index(odd)]
        assert d_
        out.guess = f"{odd} was read as {d_.day} {_EN.long.split()[d_.month - 1]}; written as {d_.isoformat()} a date leaves no doubt"
    return out


def read_date(s: str, lang: str | None = None) -> tuple[date, str] | None:
    """A single date and how fine it is ("day" or "month"): 2026-12-24, 24.12.2026, 12/24/2026, 2026-12."""
    got = read_dates([str(s)], lang)
    return (got.days[0], got.fine) if got and got.days[0] else None


# --------------------------------------------------------------------------- reading numbers

NOTHING = {
    "", "-", "–", "—", "−", "--", "---", "?", "…", "...", "n/a", "na", "n.a.", "n.a", "n. a.", "#n/a", "n/d", "nd", "n.d.", "n.d", "n. d.", "#n/d", "#nv", "k.a.", "k.a", "k. a.", "null", "none", "nil", "nan", "tbd", "tba",
    "missing", "unknown", "lipsă", "lipsa", "lipsește", "necunoscut", "indisponibil", "fără date", "fara date", "unbekannt", "keine angabe", "fehlt",
}  # fmt: skip
_GAPS = " \u00a0\u202f\u2009"
_BODY = re.compile(rf"\d[\d.,'’{_GAPS}]*\d|\d")
_SIGNS = "-+–" + MINUS
_BIG = {
    1e3: "k thousand mii mie tsd tsd. tausend mille mila tys tys. ezer duizend",
    1e6: "mn mio mio. mln mln. million millions milion milioane mil mil. millionen millones milioni milhões miljoen",
    1e9: "bn billion billions mld mld. mrd mrd. md miliard miliarde milliarde milliarden milliard milliards miliardi miljard",
    1e12: "tn trillion trillions bilion bilioane",
}
_TIMES = {w: n for n, ws in _BIG.items() for w in ws.split()}
_TIMES_IN = {"es": {"mil": 1e3}, "pt": {"mil": 1e3, "mi": 1e6, "bi": 1e9}, "de": {"billion": 1e12, "billionen": 1e12}, "fr": {"billion": 1e12, "billions": 1e12}, "hu": {"e": 1e3}}  # the same word is another number there
_PERCENT = {"%", "percent", "per cent", "pct", "pct.", "la sută", "la suta", "procente", "prozent"}
_STUCK = set("km m cm mm dm kg g mg t l ml cl h min s sec ms gb mb kb tb px fps dpi w kw kwh ° °c °f x × mph km/h mp m² km² m³ m2 km2 m3 ha ‰ pp pt \" ' ″ ′".split())  # units people write right behind a number
_UNIT = re.compile(r"(?:[^\W\d_]|[°‰×€$£\"'″′])[^*+~<>=()\[\]{}?!:;#|]*")


def blank(v: object) -> bool:
    """An empty cell, or one of the ways people write that there is no number."""
    return v is None or (isinstance(v, str) and v.strip().lower() in NOTHING) or (isinstance(v, float) and not math.isfinite(v))


@dataclass
class Amount:
    """One written number with what stands around it."""

    body: str  # its digits and the marks between them
    reads: dict[str, float]  # decimal mark -> what the digits then say
    sign: int = 1
    times: float = 1.0  # thousand, million
    money: str = ""
    percent: bool = False
    unit: str = ""

    @property
    def tag(self) -> str:
        return self.money or ("%" if self.percent else self.unit)

    @property
    def open(self) -> bool:
        """1.299: more than a thousand, or a bit more than one."""
        return len(self.reads) == 2 and self.reads["."] != self.reads[","]


def _readings(body: str) -> dict[str, float]:
    """What digits can mean, for each decimal mark. Nothing when they are no amount: 0740 123 456, 1.2.3, 012345."""
    out: dict[str, float] = {}
    for point, group in ((".", ","), (",", ".")):
        whole, mark, frac = body.partition(point)
        if mark and not frac.isdigit():
            continue
        if whole.isdigit():
            if len(whole) > 1 and whole[0] == "0":
                continue
        elif not (m := re.fullmatch(r"[1-9]\d{0,2}(\D)\d{3}(?:\1\d{3})*", whole)) or m[1] not in group + "'’" + _GAPS:
            continue
        out[point] = float(re.sub(r"\D", "", whole) + "." + (frac or "0"))
    return out


def _month_words(lang: str | None) -> set[str]:
    return {w.lower().rstrip(".") for f in (form(lang), _EN) for w in (*f.short.split(), *f.long.split())}


def amount(s: str, lang: str | None = None) -> Amount | None:
    """A number, price, percentage or measure as people write it. None for everything else that has digits in it: names, phone numbers, versions,
    codes, dates, ranges."""
    t, sign = s.strip(), 1
    if t.startswith("(") and t.endswith(")"):  # how accountants write a loss
        t, sign = t[1:-1].strip(), -1
    if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?[eE][-+]\d{1,2}", t):  # how a spreadsheet writes a long number
        n = float(t.replace(",", "."))
        return Amount(t, {".": abs(n), ",": abs(n)}, -1 if n < 0 else 1)
    m = _BODY.search(t)
    if not m:
        return None
    body, lead, tail = m[0], t[: m.start()].strip(), t[m.end() :]
    if lead in (".", ","):
        body, lead = f"0{lead}{body}", ""
    body = re.sub(f"[{_GAPS}]", " ", body)
    plus = False
    for at in (0, -1):  # -€5 and € -5
        if lead and lead[at] in _SIGNS:
            sign, plus = (sign, True) if lead[at] == "+" else (-sign, plus)
            lead = (lead[1:] if at == 0 else lead[:-1]).strip()
            break
    even = re.match(r"[.,]\s?[-–—]+", tail)  # 1.299,- €
    tail = " " + tail[even.end() :] if even else tail
    stuck, tail = tail[:1].strip() != "", tail.strip()
    if (lead and lead.lower() not in WORDS) or (re.search(r"\d", tail) and tail.lower() not in _STUCK) or not (reads := _readings(body)):
        return None
    if even:
        reads = dict.fromkeys(reads, max(reads.values()))
    out = Amount(body, reads, sign, money=WORDS.get(lead.lower(), ""))
    words = tail.split()
    if len(words) > 1 and words[0].lower() == "de":  # 500 de mii, 25 de lei
        words = words[1:]
    own = {b.strip().lower(): 1000.0 ** (i + 1) for i, b in enumerate(form(lang).big) if len(b.strip()) > 1}
    scale = {**_TIMES, **own, **_TIMES_IN.get(language(lang).split("-")[0], {})}
    if words and words[0] in ("M", "B", "m", "b"):  # 3 m are metres, $3 m are millions
        if words[0].isupper() or out.money or " ".join(words[1:]).lower().removeprefix("de ") in WORDS:
            out.times = 1e6 if words[0] in "Mm" else 1e9
    elif words:
        out.times = scale.get(words[0].lower(), 1.0)
    words = words[1:] if out.times != 1 else words
    if len(words) > 1 and words[0].lower() == "de":  # 2 milioane de lei
        words = words[1:]
    rest = " ".join(words)
    if rest.lower() in WORDS:
        out.money = out.money or WORDS[rest.lower()]
    elif rest.lower() in _PERCENT:
        out.percent = True
    elif rest:
        glued = stuck and out.times == 1 and not (rest.lower() in _STUCK or rest[0] in "€$£" or (len(rest) > 2 and rest.islower()))  # 12A and 1st are names
        if glued or len(words) > 3 or len(rest) > 24 or not _UNIT.fullmatch(rest) or rest.lower().rstrip(".") in _month_words(lang):
            return None
        out.unit = rest
    digits = len(re.sub(r"\D", "", body))
    if out.times == 1 and not out.tag and (plus and digits > 8 or body.isdigit() and digits > 10):  # a phone number, an article or personal number
        return None
    return out


@dataclass
class Found:
    """What a column of written numbers holds."""

    values: list[float | None]
    decimals: int = 0
    money: str = ""
    percent: bool = False
    unit: str = ""
    guess: str = ""  # a number whose separator could mean two things, and how it was read
    bad: list[tuple[int, str]] = field(default_factory=list)  # cells that are no number or do not fit with the others, and why
    notes: list[str] = field(default_factory=list)


def read_column(cells: list[object], lang: str | None = None, decimal: str | None = None) -> Found:
    """The numbers of one column, however they are written. Cells without a number stay empty; one that cannot be read is named in ``bad``."""
    out = Found([None] * len(cells))
    got: dict[int, Amount] = {}
    bad: dict[int, str] = {}
    for i, v in enumerate(cells):
        if blank(v):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            r = repr(round(float(v), 4))
            out.decimals = max(out.decimals, 0 if float(v).is_integer() or "e" in r else len(r.partition(".")[2]))
            out.values[i] = float(v)
        elif isinstance(v, str) and (a := amount(v, lang)):
            got[i] = a
        else:
            bad[i] = "is not a number"
    point, out.guess = _decimal(got, cells, lang, decimal, bad)
    for i, a in got.items():
        if i in bad:
            continue
        if point not in a.reads:
            bad[i] = f'does not mark decimals with "{point}"' + ("" if decimal else " as the others do")
            continue
        out.values[i] = round(a.sign * a.reads[point] * a.times, 6)
        if a.times == 1 and "e" not in a.body.lower():
            out.decimals = max(out.decimals, len(a.body.partition(point)[2]))
    _counted(out, {i: a for i, a in got.items() if i not in bad}, bad)
    for i in bad:
        out.values[i] = None
    out.bad = sorted(bad.items())
    out.decimals = min(out.decimals, 4)
    return out


def _decimal(got: dict[int, Amount], cells: list[object], lang: str | None, given: str | None, bad: dict[int, str]) -> tuple[str, str]:
    """The mark before the decimals, one for the whole column, and the number that left room for doubt."""
    if given:
        return given, ""
    sure = [next(iter(a.reads)) for a in got.values() if len(a.reads) == 1]
    if sure:
        return max((".", ","), key=sure.count), ""
    odd = {i: a for i, a in got.items() if a.open}
    point = form(lang).point
    if not odd:
        return point, ""
    i, a = next(iter(odd.items()))
    mark = "," if "," in a.body else "."
    if other := next((j for j, b in odd.items() if mark not in b.body), None):
        bad[other] = f"has another separator than {cells[i]!r}, so one of the two would be read a thousand times too large or too small"
        return point, ""
    if any(b.money for b in odd.values()):  # nobody writes three decimals of money
        point = "." if mark == "," else ","
    return point, f"{a.body} was read as {a.reads[point]:g}"


def _counted(out: Found, got: dict[int, Amount], bad: dict[int, str]) -> None:
    """Money, percent or a unit: the same for all numbers of a column, or they cannot be compared."""
    names = [a.tag for a in got.values() if a.tag]
    if not names:
        return
    main = max(dict.fromkeys(names), key=names.count)
    for i, a in got.items():
        one = abs(out.values[i] or 0) == 1 and a.tag[:2].lower() == main[:2].lower()  # 1 zi, 3 zile
        if a.tag and a.tag != main and not one:
            bad[i] = f"is in {a.tag}, and others are in {main}"
    first = next(a for a in got.values() if a.tag == main)
    out.money, out.percent, out.unit = first.money, first.percent and not first.money, "" if first.money else first.unit
    plain = [i for i, v in enumerate(out.values) if v and i not in bad and not (i in got and got[i].tag)]
    if out.percent:
        bad.update(dict.fromkeys(plain, "has no % as the others do"))
    elif plain:
        out.notes.append(f"{len(plain)} of {len(plain) + len(names)} numbers do not say {'lei' if main == 'RON' else main}; all are shown with it")


def read_numbers(cells: list[object], lang: str | None = None, decimal: str | None = None) -> Found | None:
    """The numbers of one column, or None when it holds anything else."""
    got = read_column(cells, lang, decimal)
    return None if got.bad else got
