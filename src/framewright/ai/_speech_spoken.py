"""How a written text is said aloud: numbers, money, dates, addresses, letters and foreign words, plus the project's own list.

The voice gets the spoken form; captions and transcripts keep the written one. Every written word keeps its own spoken part,
so word times can be measured on what is heard and shown on what was written.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

SEP = "\x1f"  # inside a reading: where the next written word starts


@dataclass
class Said:
    text: str  # as written, one word
    say: str  # what the voice says for it; empty when the word before says it all


# ---- Romanian numbers

RO_UNITS = ["zero", "unu", "doi", "trei", "patru", "cinci", "șase", "șapte", "opt", "nouă", "zece", "unsprezece", "doisprezece", "treisprezece", "paisprezece", "cincisprezece", "șaisprezece", "șaptesprezece", "optsprezece", "nouăsprezece"]
RO_TENS = ["douăzeci", "treizeci", "patruzeci", "cincizeci", "șaizeci", "șaptezeci", "optzeci", "nouăzeci"]
RO_MONTHS = ["ianuarie", "februarie", "martie", "aprilie", "mai", "iunie", "iulie", "august", "septembrie", "octombrie", "noiembrie", "decembrie"]
EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def ro_int(n: int, gender: str = "m") -> str:
    """A whole number in Romanian. gender: m, f or n of the thing counted (it changes 1, 2 and 12)."""
    if n < 0:
        return "minus " + ro_int(-n, gender)
    if n < 20:
        if gender != "m" and n in (2, 12):
            return "două" if n == 2 else "douăsprezece"
        return "una" if n == 1 and gender == "f" else RO_UNITS[n]
    if n < 100:
        return RO_TENS[n // 10 - 2] + (" și " + ro_int(n % 10, gender) if n % 10 else "")
    if n < 1000:
        head = "o sută" if n < 200 else ro_int(n // 100, "f") + " sute"
        return head + (" " + ro_int(n % 100, gender) if n % 100 else "")
    for size, one, many, g in ((10**12, "un trilion", "trilioane", "n"), (10**9, "un miliard", "miliarde", "n"), (10**6, "un milion", "milioane", "n"), (1000, "o mie", "mii", "f")):
        if n >= size:
            k, rest = divmod(n, size)
            head = one if k == 1 else ro_int(k, g) + (" de " if ro_de(k) else " ") + many
            return head + (" " + ro_int(rest, gender) if rest else "")
    raise AssertionError


def ro_de(n: float) -> bool:
    """Whether the counted thing follows with "de": 19 lei, 20 de lei, 101 lei, 120 de lei."""
    return n == int(n) and n >= 20 and (n % 100 == 0 or n % 100 >= 20)


EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
EN_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def en_int(n: int) -> str:
    if n < 0:
        return "minus " + en_int(-n)
    if n < 20:
        return EN_UNITS[n]
    if n < 100:
        return EN_TENS[n // 10 - 2] + ("-" + EN_UNITS[n % 10] if n % 10 else "")
    if n < 1000:
        return EN_UNITS[n // 100] + " hundred" + (" " + en_int(n % 100) if n % 100 else "")
    for size, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            k, rest = divmod(n, size)
            return en_int(k) + " " + name + (" " + en_int(rest) if rest else "")
    raise AssertionError


def en_year(n: int) -> str:
    if 2000 <= n <= 2009 or not 1100 <= n <= 2099 or n % 1000 == 0:
        return en_int(n)
    a, b = divmod(n, 100)
    return en_int(a) + (" hundred" if b == 0 else " oh " + EN_UNITS[b] if b < 10 else " " + en_int(b))


EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def en_ordinal(n: int) -> str:
    head, dash, last = re.match(r"(.*?)([- ]?)(\w+)$", en_int(n)).groups()  # type: ignore[union-attr]
    return head + dash + (EN_ORD.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th"))


# ---- the thing counted

RO_FEM = {"luni", "săptămâni", "ori", "mașini", "poze", "zi", "lună", "oră", "săptămână", "dată", "țări", "culori", "mărimi", "rețete", "părți", "cărți", "rezervări", "camere", "ferestre", "reduceri", "vânzări", "sesiuni", "versiuni", "verificări", "lansări", "livrări", "comenzi", "oferte", "postări", "recenzii", "stele", "șanse", "familii", "vizualizări", "descărcări", "aplicații", "pagini", "știri"}
RO_MASC = {"ani", "lei", "bani", "pași", "oameni", "clienți", "utilizatori", "prieteni", "copii", "bărbați", "euro", "dolari", "kilometri", "metri", "centimetri", "milimetri", "litri", "mililitri", "pixeli", "megapixeli", "wați", "kilowați", "cenți", "abonați", "urmăritori", "angajați", "parteneri", "vânzători", "cumpărători", "developeri", "programatori", "agenți", "roboți", "centi", "grade"} - {"grade"}
RO_COUNTED = {"zile", "ore", "minute", "secunde", "persoane", "teste", "produse", "locuri", "magazine", "anunțuri", "orașe", "gigabaiți", "megabaiți", "terabaiți", "grame", "kilograme", "procente", "puncte", "modele", "proiecte", "fișiere", "filme", "clipuri", "videouri", "articole", "funcții", "utilizări", "site-uri", "produs", "credite", "mesaje", "fotografii", "imagini", "euro", "lei", "oferte", "grade"} | RO_FEM | RO_MASC
RO_LINK = {"și", "sau", "la", "în", "pe", "din", "pentru", "cu", "până", "de", "că", "este", "e", "sunt", "a", "au", "am", "ai", "o", "nu", "mai", "să", "ca", "dar", "iar", "după", "fără", "sub", "peste", "între", "fost"}


def ro_gender(noun: str) -> str:
    w = noun.lower().strip(".,;:!?()\"„”")
    if w in RO_MASC:
        return "m"
    if w in RO_FEM or w.endswith(("ții", "iuni", "ări", "eri", "ăți", "e", "uri", "ele", "ile")):
        return "f"
    return "m"


# ---- units, money, letters

RO_MONEY = {
    "lei": ("leu", "lei", "m", "ban", "bani"), "leu": ("leu", "lei", "m", "ban", "bani"), "ron": ("leu", "lei", "m", "ban", "bani"), "€": ("euro", "euro", "m", "cent", "cenți"), "eur": ("euro", "euro", "m", "cent", "cenți"),
    "euro": ("euro", "euro", "m", "cent", "cenți"), "$": ("dolar", "dolari", "m", "cent", "cenți"), "usd": ("dolar", "dolari", "m", "cent", "cenți"), "£": ("liră", "lire", "f", "penny", "pence"), "gbp": ("liră", "lire", "f", "penny", "pence"),
}  # fmt: skip
EN_MONEY = {
    "lei": ("leu", "lei", "ban", "bani"), "leu": ("leu", "lei", "ban", "bani"), "ron": ("leu", "lei", "ban", "bani"), "€": ("euro", "euros", "cent", "cents"), "eur": ("euro", "euros", "cent", "cents"), "euro": ("euro", "euros", "cent", "cents"),
    "euros": ("euro", "euros", "cent", "cents"), "$": ("dollar", "dollars", "cent", "cents"), "usd": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"), "gbp": ("pound", "pounds", "penny", "pence"),
}  # fmt: skip
# written unit -> (one, many, gender)
RO_UNIT = {
    "kg": ("kilogram", "kilograme", "n"), "g": ("gram", "grame", "n"), "mg": ("miligram", "miligrame", "n"), "km/h": ("kilometru pe oră", "kilometri pe oră", "m"), "km": ("kilometru", "kilometri", "m"), "cm": ("centimetru", "centimetri", "m"),
    "mm": ("milimetru", "milimetri", "m"), "m²": ("metru pătrat", "metri pătrați", "m"), "mp": ("metru pătrat", "metri pătrați", "m"), "m": ("metru", "metri", "m"), "ml": ("mililitru", "mililitri", "m"), "l": ("litru", "litri", "m"),
    "GB": ("gigabait", "gigabaiți", "m"), "MB": ("megabait", "megabaiți", "m"), "TB": ("terabait", "terabaiți", "m"), "KB": ("kilobait", "kilobaiți", "m"), "Mbps": ("megabit pe secundă", "megabiți pe secundă", "m"), "Gbps": ("gigabit pe secundă", "gigabiți pe secundă", "m"),
    "kWh": ("kilovat oră", "kilovați oră", "m"), "kW": ("kilovat", "kilovați", "m"), "W": ("vat", "vați", "m"), "°C": ("grad", "grade", "n"), "°": ("grad", "grade", "n"), "MP": ("megapixel", "megapixeli", "m"), "px": ("pixel", "pixeli", "m"),
    "Hz": ("herț", "herți", "m"), "h": ("oră", "ore", "f"), "min": ("minut", "minute", "n"), "sec": ("secundă", "secunde", "f"), "s": ("secundă", "secunde", "f"), "ms": ("milisecundă", "milisecunde", "f"), "buc": ("bucată", "bucăți", "f"),
}  # fmt: skip
EN_UNIT = {
    "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"), "mg": ("milligram", "milligrams"), "km/h": ("kilometer per hour", "kilometers per hour"), "mph": ("mile per hour", "miles per hour"), "km": ("kilometer", "kilometers"), "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"), "m²": ("square meter", "square meters"), "m": ("meter", "meters"), "ml": ("milliliter", "milliliters"), "l": ("liter", "liters"), "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"), "ft": ("foot", "feet"),
    "GB": ("gigabyte", "gigabytes"), "MB": ("megabyte", "megabytes"), "TB": ("terabyte", "terabytes"), "KB": ("kilobyte", "kilobytes"), "Mbps": ("megabit per second", "megabits per second"), "Gbps": ("gigabit per second", "gigabits per second"),
    "kWh": ("kilowatt hour", "kilowatt hours"), "kW": ("kilowatt", "kilowatts"), "W": ("watt", "watts"), "°C": ("degree", "degrees"), "°F": ("degree", "degrees"), "°": ("degree", "degrees"), "MP": ("megapixel", "megapixels"), "px": ("pixel", "pixels"),
    "Hz": ("hertz", "hertz"), "h": ("hour", "hours"), "min": ("minute", "minutes"), "sec": ("second", "seconds"), "s": ("second", "seconds"), "ms": ("millisecond", "milliseconds"),
}  # fmt: skip
RO_PER = {"lună": "pe lună", "luna": "pe lună", "an": "pe an", "zi": "pe zi", "oră": "pe oră", "ora": "pe oră", "săptămână": "pe săptămână", "buc": "bucata", "buc.": "bucata", "bucată": "bucata", "kg": "kilogramul", "persoană": "de persoană", "mp": "metrul pătrat"}
EN_PER = {"mo": "a month", "month": "a month", "yr": "a year", "year": "a year", "day": "a day", "hour": "an hour", "h": "an hour", "week": "a week", "user": "per user", "kg": "a kilogram"}

RO_LETTERS = {"a": "a", "b": "be", "c": "ce", "d": "de", "e": "e", "f": "ef", "g": "ge", "h": "haș", "i": "i", "j": "je", "k": "ca", "l": "el", "m": "em", "n": "en", "o": "o", "p": "pe", "q": "chiu", "r": "er", "s": "es", "t": "te", "u": "u", "v": "ve", "w": "dublu ve", "x": "ics", "y": "igrec", "z": "zet"}
# letters that are not read by their Romanian names
RO_ACRONYMS = {
    "AI": "ei-ai", "API": "ei-pi-ai", "UI": "iu-ai", "UX": "iu-ex", "IT": "ai-ti", "PC": "pi-si", "CEO": "si-i-ou", "CTO": "si-ti-ou", "CFO": "si-ef-ou", "HR": "eici-ar", "PR": "pi-ar", "VIP": "vip", "SEO": "es-i-ou", "iOS": "ai-ou-es", "GPT": "gi-pi-ti", "SaaS": "sas",
    "B2B": "bi tu bi", "B2C": "bi tu si", "3D": "trei de", "2D": "doi de", "4K": "patru ca", "8K": "opt ca", "HD": "haș-de", "QR": "chiu-ar", "FAQ": "ef-ei-chiu", "DIY": "di-ai-uai", "OK": "ochei", "ok": "ochei", "TVA": "te-ve-a", "UE": "u-e", "SUA": "sua", "IBAN": "iban", "ANAF": "anaf", "WWW": "ve-ve-ve", "URL": "u-er-el", "USB": "iu-es-bi", "GDPR": "ge-de-pe-er", "OTP": "o-te-pe", "CUI": "cui", "ID": "ai-di", "TV": "te-ve", "DJ": "di-gei", "UK": "iu-kei", "USA": "u-se-a",
}  # fmt: skip
EN_ACRONYMS = {"iOS": "eye oh ess", "SaaS": "sass", "B2B": "B to B", "B2C": "B to C", "4K": "four K", "8K": "eight K", "3D": "three D", "2D": "two D", "FAQ": "F A Q", "OK": "okay", "ok": "okay", "ASAP": "A S A P", "VIP": "V I P"}
AS_WORDS = {"NATO", "PIN", "SIM", "RAM", "ROM", "GIF", "JPEG", "WEBP", "LED", "LASER", "NASA", "UNESCO", "UNICEF", "SMART", "COVID", "ASMR"}

# English words of products and ads as they sound to a Romanian reader
RO_ENGLISH = {
    "website": "uebsait", "site": "sait", "online": "onlain", "offline": "oflain", "backend": "bechend", "frontend": "frontend", "update": "apdeit", "upgrade": "apgreid", "feedback": "fidbec", "design": "dizain", "designer": "dizainăr", "software": "softuer", "hardware": "harduer",
    "smartphone": "smartfon", "email": "imeil", "e-mail": "imeil", "gmail": "gimeil", "cashback": "cheșbec", "cash": "cheș", "download": "daunloud", "upload": "aploud", "newsletter": "niuzletăr", "streaming": "striming", "stream": "strim", "shop": "șop", "shopping": "șoping", "cloud": "claud",
    "dashboard": "deșbord", "release": "riliz", "bug": "bag", "bugs": "bagz", "debug": "dibag", "checkout": "cecaut", "check": "cec", "facebook": "feisbuc", "youtube": "iutub", "whatsapp": "uațap", "google": "gugăl", "iphone": "aifon", "ipad": "aiped", "apple": "epăl", "windows": "uindous",
    "laptop": "leptop", "live": "laiv", "free": "fri", "wireless": "uairles", "wi-fi": "uaifai", "wifi": "uaifai", "bluetooth": "blutuf", "smart": "smart", "store": "stor", "screenshot": "scrinșot", "template": "templeit", "startup": "startap", "user": "iuzăr", "username": "iuzărneim",
    "login": "loghin", "black friday": "blec fraidei", "weekend": "uichend", "job": "giob", "joburi": "gioburi", "manager": "menigăr", "chat": "cet", "chatbot": "cetbot", "chatgpt": "cet-gi-pi-ti", "github": "ghithab", "machine learning": "mașin lărning", "open source": "oupăn sors", "pentest": "pentest",
    "deploy": "diploi", "workflow": "uărcflou", "framework": "freimuărc", "browser": "brauzăr", "mobile": "mobail", "app": "ep", "app store": "ep stor", "play store": "plei stor", "google play": "gugăl plei", "marketplace": "marchetpleis", "outfit": "autfit", "gaming": "gheiming", "gamer": "gheimăr",
    "mouse": "maus", "touchscreen": "tacișcrin", "trailer": "treilăr", "trend": "trend", "influencer": "influensăr", "podcast": "podcast", "brand": "brend", "branduri": "brenduri", "sale": "seil", "deal": "dil", "voucher": "vaucăr", "delivery": "delivări", "fashion": "feșăn", "beauty": "biuti", "make-up": "meicap", "skincare": "schincher",
    "low cost": "lou cost", "all inclusive": "ol incluziv", "second hand": "secănd hend", "microsoft": "maicrosoft", "linkedin": "lincdin", "tiktok": "tictoc", "instagram": "instagram", "paypal": "peipal", "netflix": "netflix", "business": "biznis", "team": "tim", "fitness": "fitnăs", "coaching": "coucing", "outdoor": "autdor", "claude": "clod", "code": "coud",
}  # fmt: skip
# ElevenLabs reads English words in a Romanian sentence as English, and spells abbreviations with the English names of the letters. So these stay as
# written; every other abbreviation is spelled out the Romanian way. Not yet checked by a Romanian ear with these voices.
SAID_IN_ENGLISH = {"AI", "API", "UI", "UX", "IT", "PC", "CEO", "CTO", "CFO", "HR", "PR", "SEO", "iOS", "GPT", "SaaS", "B2B", "B2C", "QR", "FAQ", "DIY", "OK", "ok", "ID", "DJ", "UK", "USB"}
RO_ACRONYMS |= {"HTML": "haș-te-em-el", "BMW": "be-em-ve"}
TLD = {"ro": {"com": "com", "ro": "ro", "eu": "eu", "net": "net", "org": "org", "io": "ai-ou", "ai": "ei-ai", "dev": "dev", "co": "co", "me": "mi", "tv": "te-ve"}, "en": {"io": "I O", "ai": "A I", "eu": "E U", "ro": "R O", "tv": "T V", "co": "co", "uk": "U K", "de": "D E"}}


def _digits(s: str, lang: str) -> str:
    names = RO_UNITS if lang == "ro" else EN_UNITS
    return " ".join(names[int(c)] for c in s if c.isdigit())


@dataclass
class _Num:
    value: float
    whole: int
    frac: str  # digits after the decimal mark
    point: str = ""  # the mark as written

    @property
    def plain(self) -> bool:
        return not self.frac


def read_number(s: str, lang: str) -> _Num | None:
    """1.299,99 (Romanian) or 1,299.99 (English); a single mark before exactly three digits groups thousands the way the language does."""
    s = s.replace("\u00a0", "").replace("\u202f", "").replace(" ", "").replace("'", "")
    thou, dec = (".", ",") if lang == "ro" else (",", ".")
    if re.fullmatch(r"\d{1,3}(?:" + re.escape(thou) + r"\d{3})+(?:" + re.escape(dec) + r"\d+)?", s) and not s.startswith("0"):
        a, _, b = s.partition(dec)
        whole = int(a.replace(thou, ""))
        return _Num(float(f"{whole}.{b or 0}"), whole, b, dec if b else "")
    if re.fullmatch(r"\d{1,3}(?:" + re.escape(dec) + r"\d{3}){2,}", s) or (re.fullmatch(r"\d{1,3}(?:" + re.escape(dec) + r"\d{3})+" + re.escape(thou) + r"\d{1,2}", s)):
        a, _, b = s.partition(thou)  # written the other language's way, and clear enough
        whole = int(a.replace(dec, ""))
        return _Num(float(f"{whole}.{b or 0}"), whole, b, thou if b else "")
    m = re.fullmatch(r"(\d+)(?:([.,])(\d+))?", s)
    if not m:
        return None
    return _Num(float(f"{m[1]}.{m[3] or 0}"), int(m[1]), m[3] or "", m[2] or "")


def say_number(n: _Num, lang: str, gender: str = "m", version: bool = False) -> str:
    if lang == "ro":
        out = ro_int(n.whole, gender if not n.frac else "m")
        if n.frac:
            lead = len(n.frac) - len(n.frac.lstrip("0"))
            rest = n.frac.lstrip("0")
            frac = " ".join(["zero"] * lead + ([ro_int(int(rest))] if rest and len(rest) <= 3 else [_digits(rest, "ro")] if rest else []))
            out += (" punct " if version else " virgulă ") + frac
        return out
    return en_int(n.whole) + (" point " + _digits(n.frac, "en") if n.frac else "")


# ---- rules: (pattern, reading). A reading may use SEP to say which part belongs to which written word.

NUM = r"\d+(?:[.,\u00a0\u202f]\d{3})*(?:[.,]\d+)?|\d+(?: \d{3})+(?:,\d+)?"
Reader = Callable[[re.Match[str], str], "str | None"]


def _next_word(text: str, i: int) -> str:
    m = re.match(r"\s+(?:de\s+)?([^\W\d_][\w-]*)", text[i:])
    return m[1] if m else ""


def _prev_word(text: str, i: int) -> str:
    m = re.search(r"([\w#]+)\W*$", text[:i])
    return m[1] if m else ""


def _ro_money(n: _Num, unit: str) -> tuple[str, str]:
    one, many, g, sone, smany = RO_MONEY[unit.lower()]
    cents = int((n.frac + "0")[:2]) if n.frac and len(n.frac) <= 2 else None
    if n.frac and cents is None:
        return say_number(n, "ro"), "de " + many
    head = ("o" if g == "f" else "un") if n.whole == 1 else ro_int(n.whole, g)
    tail = one if n.whole == 1 else ("de " if ro_de(n.whole) else "") + many
    if cents:
        tail += " și " + ("un " + sone if cents == 1 else ro_int(cents, "m") + (" de " if ro_de(cents) else " ") + smany)
        if n.whole == 0:
            return ro_int(cents, "m"), ("de " if ro_de(cents) else "") + smany
    return head, tail


def _en_money(n: _Num, unit: str) -> tuple[str, str]:
    one, many, sone, smany = EN_MONEY[unit.lower()]
    cents = int((n.frac + "0")[:2]) if n.frac and len(n.frac) <= 2 else None
    if n.frac and cents is None:
        return say_number(n, "en"), many
    if cents and n.whole == 0:
        return en_int(cents), sone if cents == 1 else smany
    return en_int(n.whole), (one if n.whole == 1 else many) + (f" and {en_int(cents)} {sone if cents == 1 else smany}" if cents else "")


def _big(word: str, n: _Num, lang: str) -> str:
    """k, mii, mil., milioane, mld. after a number."""
    w = word.strip().lower().rstrip(".")
    if lang == "ro":
        many = {"k": "mii", "mii": "mii", "mil": "milioane", "milioane": "milioane", "milion": "milion", "m": "milioane", "mld": "miliarde", "miliarde": "miliarde", "miliard": "miliard"}[w]
        if n.whole == 1 and n.plain:
            return {"mii": "o mie", "milioane": "un milion", "milion": "un milion", "miliarde": "un miliard", "miliard": "un miliard"}[many]
        return say_number(n, "ro", "f") + (" de " if n.plain and ro_de(n.whole) else " ") + many
    many = {"k": "thousand", "thousand": "thousand", "m": "million", "million": "million", "mil": "million", "b": "billion", "bn": "billion", "billion": "billion"}[w]
    return say_number(n, "en") + " " + many


def _date(d: int, m: int, y: int | None, lang: str) -> str | None:
    if not (1 <= m <= 12 and 1 <= d <= 31):
        return None
    if lang == "ro":
        return ("întâi" if d == 1 else ro_int(d, "m")) + " " + RO_MONTHS[m - 1] + (" " + ro_int(y, "m") if y else "")
    return f"{EN_MONTHS[m - 1]} {en_ordinal(d)}" + (f", {en_year(y)}" if y else "")


def _time(h: int, m: int, lang: str) -> str | None:
    if h > 24 or m > 59:
        return None
    if lang == "ro":
        return _hour_ro(h) + (" și " + ro_int(m, "f") if m else "")
    return en_int(h) + (" o'clock" if m == 0 and h <= 12 else " hundred" if m == 0 else " oh " + EN_UNITS[m] if m < 10 else " " + en_int(m))


def _spell(s: str, lang: str) -> str:
    return "-".join(RO_LETTERS.get(c.lower(), c) for c in s) if lang == "ro" else " ".join(s.upper())


def _host(s: str, lang: str) -> str:
    """bluefoxship.com -> bluefoxship punct com"""
    dot = " punct " if lang == "ro" else " dot "
    parts = [p for p in s.split(".") if p]
    out = [_piece(p, lang) for p in parts[:-1]] + [TLD[lang].get(parts[-1].lower(), parts[-1])]
    return dot.join(out)


def _piece(p: str, lang: str) -> str:
    """One part of an address: digits read, dashes and underscores named, known words respelled."""
    dash, under = (" minus ", " liniuță jos ") if lang == "ro" else (" dash ", " underscore ")
    p = re.sub(r"\d+", lambda m: f" {ro_int(int(m[0])) if lang == 'ro' else en_int(int(m[0]))} " if len(m[0]) < 5 else f" {_digits(m[0], lang)} ", p)
    p = re.sub(r"\s*-\s*", dash, p).replace("_", under)
    return " ".join(p.split())


def _url(m: re.Match[str], lang: str) -> str:
    host, path = m["host"], (m["path"] or "").rstrip("/")
    slash = " slash "
    out = _host(re.sub(r"^www\.", "", host, flags=re.IGNORECASE), lang)
    for part in [p for p in re.split(r"[/?#]", path) if p]:
        out += slash + _piece(part.replace(".", " punct " if lang == "ro" else " dot "), lang)
    return out


def _email(m: re.Match[str], lang: str) -> str:
    dot = " punct " if lang == "ro" else " dot "
    return dot.join(_piece(p, lang) for p in m["user"].split(".")) + (" arond " if lang == "ro" else " at ") + _host(m["host"], lang)


def _ro_rules() -> list[tuple[re.Pattern[str], Reader]]:
    money = "lei|leu|ron|euro|eur|usd|gbp|€|\\$|£"
    unit = "|".join(re.escape(u) for u in sorted(RO_UNIT, key=len, reverse=True))
    months = "|".join(RO_MONTHS) + "|ian|feb|mar|apr|iun|iul|aug|sept|sep|oct|nov|dec"
    plus = lambda s: "peste " + s

    def amount(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None:
            return None
        head, tail = _ro_money(n, m["u"])
        if m["big"]:
            head = _big(m["big"], n, "ro")
            tail = "de " + RO_MONEY[m["u"].lower()][1]
        per = ""
        if m["per"]:
            per = " " + RO_PER[m["per"].lower()]
        head = ("minus " if m["sign"] in ("-", "−") else "plus " if m["sign"] == "+" else "") + head
        head = plus(head) if m["plus"] else head
        if re.search(r"\sde\s", m[0]):
            return head + SEP + "de" + SEP + tail.removeprefix("de ") + per
        spaced = bool(re.search(r"\s", m[0][len(m["sign"] or "") :].strip()))
        return head + (SEP if spaced and not m["big"] else " ") + tail + per

    def amount_first(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None:
            return None
        head, tail = _ro_money(n, m["u"])
        return head + (SEP if " " in m[0] else " ") + tail

    def percent(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None:
            return None
        sign = {"-": "minus ", "−": "minus ", "+": "plus "}.get(m["sign"] or "", "")
        head = "sută" if n.value == 100 and not sign else say_number(n, "ro", "m")
        return sign + head + (SEP if " " in m[0] else " ") + "la sută"

    def date3(m: re.Match[str], t: str) -> str | None:
        y = int(m["y"])
        return _date(int(m["d"]), int(m["m"]), y + 2000 if y < 100 else y, "ro")

    def iso(m: re.Match[str], t: str) -> str | None:
        return _date(int(m["d"]), int(m["m"]), int(m["y"]), "ro")

    def date2(m: re.Match[str], t: str) -> str | None:
        return _date(int(m["d"]), int(m["m"]), None, "ro") if re.fullmatch(r"pe|din|data|până|de", _prev_word(t, m.start()).lower()) and not _next_word(t, m.end()).lower().startswith(("stele", "la")) else None

    def day_month(m: re.Match[str], t: str) -> str | None:
        d = int(m["d"])
        k = next((i for i, x in enumerate(RO_MONTHS) if x.startswith(m["mon"].lower().rstrip(".")[:3])), 0)
        if not 1 <= d <= 31:
            return None
        return ("întâi" if d == 1 else ro_int(d, "m")) + SEP + RO_MONTHS[k] + (SEP + ro_int(int(m["y"]), "m") if m["y"] else "")

    def clock(m: re.Match[str], t: str) -> str | None:
        if m["dot"] == "." and not re.fullmatch(r"ora|orele|de la|la", _prev_word(t, m.start()).lower()):
            return None
        return _time(int(m["h"]), int(m["m"]), "ro")

    def hour(m: re.Match[str], t: str) -> str | None:
        return m["w"] + SEP + (_time(int(m["h"]), 0, "ro") or "") if int(m["h"]) <= 24 else None

    def phone(m: re.Match[str], t: str) -> str | None:
        d = re.sub(r"\D", "", m[0])
        abroad = m[0].startswith("+")
        if len(d) != (11 if abroad else 10):
            return None
        parts = [d[:2], d[2:5], d[5:8], d[8:]] if abroad else [d[:4], d[4:7], d[7:]]
        return ("plus " if abroad else "") + ", ".join(_digits(p, "ro") for p in parts)

    def ordinal(m: re.Match[str], t: str) -> str | None:
        n = int(m["n"])
        if m["art"] and m["art"].lower() == "a":
            w = {1: "prima", 2: "doua", 3: "treia", 4: "patra", 5: "cincea", 6: "șasea", 7: "șaptea", 8: "opta", 9: "noua", 10: "zecea"}.get(n)
            return ("prima" if n == 1 else m["art"] + SEP + (w or ro_int(n, "f") + "a"))
        w = {1: "primul", 2: "doilea", 3: "treilea", 4: "patrulea", 5: "cincilea", 6: "șaselea", 7: "șaptelea", 8: "optulea", 9: "nouălea", 10: "zecelea"}.get(n) or ro_int(n) + "lea"
        return m["art"] + SEP + w if m["art"] else w

    def range_(m: re.Match[str], t: str) -> str | None:
        a, b = read_number(m["a"], "ro"), read_number(m["b"], "ro")
        if not a or not b or a.value >= b.value:
            return None
        g = ro_gender(_next_word(t, m.end()))
        noun = _next_word(t, m.end()).lower()
        de = " de" if ro_de(b.value) and noun in RO_COUNTED and not re.match(r"\s+de\s", t[m.end() :]) else ""
        return f"{say_number(a, 'ro', g)} până la {say_number(b, 'ro', g)}{de}"

    def measure(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None:
            return None
        one, many, g = RO_UNIT[m["u"]]
        if n.value == 1 and n.plain:
            head, tail = ("o" if g == "f" else "un"), one
        else:
            head, tail = say_number(n, "ro", "f" if g == "n" else g), ("de " if ro_de(n.value) else "") + many
        return head + (SEP if " " in m[0] else " ") + tail

    def big(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None or m[0] in ("2K", "4K", "5K", "8K"):  # sizes of a picture
            return None
        s = _big(m["big"], n, "ro")
        noun = _next_word(t, m.end()).lower()
        s = (plus(s) if m["plus"] else s) + (" de" if noun and noun not in RO_LINK and not re.match(r"\s+de\s", t[m.end() :]) and noun in RO_COUNTED else "")
        return s

    def number(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "ro")
        if n is None:
            return _digits(m["n"], "ro")
        noun, before = _next_word(t, m.end()), _prev_word(t, m.start())
        sign = {"-": "minus ", "−": "minus ", "+": "plus "}.get(m["sign"] or "", "")
        if m["n"].startswith("0") and n.plain and len(m["n"]) > 1:
            return sign + _digits(m["n"], "ro")
        version = n.point == "." and bool(before) and (before[:1].isupper() or before.lower() in ("versiunea", "versiune", "v", "ios", "android"))
        has_de = bool(re.match(r"\s+de\s", t[m.end() :]))
        counted = noun.lower() in RO_COUNTED or (has_de and bool(noun)) or (bool(m["plus"]) and bool(noun) and noun.lower() not in RO_LINK)
        s = say_number(n, "ro", ro_gender(noun) if noun and noun.lower() not in RO_LINK else "m", version)
        if n.value == 1 and n.plain and noun and noun.lower() not in RO_LINK and not has_de:
            s = "o" if noun.lower().endswith(("ă", "ție", "a", "are", "ere", "ire", "tate", "une", "zi")) else "un"
        if n.plain and ro_de(n.whole) and counted and not has_de:
            s += " de"
        return sign + (plus(s) if m["plus"] else s)

    def version_(m: re.Match[str], t: str) -> str:
        return " punct ".join(ro_int(int(x)) for x in m[0].lstrip("vV").split("."))

    C = lambda p, f=0: re.compile(p, f)
    I = re.IGNORECASE
    L = r"(?<![\w.,/-])"
    R = r"(?![\w/]|[.,]\d)"
    return [
        (C(L + r"(?P<d>\d{1,2})[./-](?P<m>\d{1,2})[./-](?P<y>\d{4}|\d{2})" + R), date3),
        (C(L + r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})" + R), iso),
        (C(L + r"(?P<d>\d{1,2})\.(?P<m>\d{2})" + R), date2),
        (C(L + r"(?P<d>\d{1,2})\s+(?P<mon>" + months + r")\b\.?(?:\s+(?P<y>\d{4})(?!\d))?", I), day_month),
        (C(L + r"(?:\+40[ .-]?\d{3}|0[237]\d{2})[ .-]?\d{3}[ .-]?\d{3}" + R), phone),
        (C(L + r"24/7" + R), lambda m, t: "douăzeci și patru din șapte"),
        (C(L + r"(?P<h>\d{1,2})(?P<dot>[:.])(?P<m>\d{2})" + R), clock),
        (C(r"\b(?P<w>orele)\s+(?P<a>\d{1,2})\s+(?P<and>și|la)\s+(?P<b>\d{1,2})" + R, I), lambda m, t: SEP.join((m["w"], _hour_ro(int(m["a"])), m["and"], _hour_ro(int(m["b"]))))),
        (C(r"\b(?P<w>ora|orele)\s+(?P<h>\d{1,2})" + R + r"(?!\s*[-–]\s*\d)", I), hour),
        (C(r"(?<=\bora )(?P<a>\d{1,2})\s*[-–]\s*(?P<b>\d{1,2})" + R + r"|(?<=\borele )(?P<a2>\d{1,2})\s*[-–]\s*(?P<b2>\d{1,2})" + R, I), lambda m, t: _hours_ro(m)),
        (C(r"(?<![\w.,])(?P<sign>[-−+])?(?P<n>" + NUM + r")(?P<big>\s?(?:k|mii|mil\.?|milioane|milion|mld\.?|miliarde|miliard))?(?: de)?(?P<plus>\+)?\s?(?P<u>" + money + r")(?![\w])(?:\s?/\s?(?P<per>" + "|".join(re.escape(k) for k in RO_PER) + r")\b)?", I), amount),
        (C(r"(?P<u>[€$£])\s?(?P<n>" + NUM + r")(?![\w])"), amount_first),
        (C(r"(?<![\w.,])(?P<sign>[-−+])?(?P<n>" + NUM + r")\s?%"), percent),
        (C(r"\b(?:(?P<art>al|a)\s+)?(?P<n>\d+)-(?:lea|a)\b", I), ordinal),
        (C(r"\b(?:nr\.?|numărul)\s?(?P<n>\d+)\b", I), lambda m, t: "numărul" + (SEP if " " in m[0] else " ") + ro_int(int(m["n"]))),
        (C(r"(?<!\w)#(?P<n>\d+)\b"), lambda m, t: "numărul " + ro_int(int(m["n"]))),
        (C(L + r"(?P<a>" + NUM + r")\s?[-–]\s?(?P<b>" + NUM + r")" + R), range_),
        (C(r"(?<![\w.,])(?P<n>" + NUM + r")(?P<s>\s?)(?P<u>" + unit + r")(?![\w])"), measure),
        (C(r"(?<![\w.,])(?P<n>" + NUM + r")\s?(?P<big>k|mii|mil\.|milioane|mld\.|miliarde)(?![\w])(?P<plus>\+)?", I), big),
        (C(r"(?<![\w.])[vV]?\d+(?:\.\d+){2,}(?![\w])"), lambda m, t: None if read_number(m[0], "ro") else version_(m, t)),
        (C(r"(?<![\w.,])[vV]\d+(?:\.\d+)*(?![\w])"), version_),
        (C(r"(?<![\w.,])(?P<sign>[-−+])?(?P<n>" + NUM + r")(?P<plus>\+)?(?![\w])"), number),
        (C(r"(?<=\s)&(?=\s)"), lambda m, t: "și"),
        (C(r"(?<=\s)\+(?=\s)"), lambda m, t: "plus"),
        (C(r"(?<=\s)=(?=\s)"), lambda m, t: "egal"),
    ]


def _hour_ro(h: int) -> str:
    return ro_int(h, "f" if h in (2, 12, 22) else "m")


def _hours_ro(m: re.Match[str]) -> str:
    a, b = int(m["a"] or m["a2"]), int(m["b"] or m["b2"])
    return f"{_hour_ro(a)} până la {_hour_ro(b)}"


def _en_rules() -> list[tuple[re.Pattern[str], Reader]]:
    money = "lei|leu|ron|euros|euro|eur|usd|gbp|€|\\$|£"
    unit = "|".join(re.escape(u) for u in sorted(EN_UNIT, key=len, reverse=True))
    months = "|".join(EN_MONTHS) + "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec"
    over = lambda m, s: "more than " + s if m["plus"] else s

    def before(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        if n is None:
            return None
        if m["big"]:
            s = _big(m["big"].strip(), n, "en") + " " + EN_MONEY[m["u"].lower()][1]
        else:
            s = " ".join(_en_money(n, m["u"]))
        s = ("minus " if m["sign"] else "") + over(m, s)
        return s + (" " + EN_PER[m["per"].lower()] if m["per"] else "")

    def after(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        if n is None:
            return None
        a, b = _en_money(n, m["u"])
        return over(m, a) + (SEP if " " in m[0] else " ") + b

    def percent(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        if n is None:
            return None
        return {"-": "minus ", "−": "minus ", "+": "plus "}.get(m["sign"] or "", "") + say_number(n, "en") + " percent"

    def slash(m: re.Match[str], t: str) -> str | None:
        a, b, y = int(m["a"]), int(m["b"]), int(m["y"])
        y = y + 2000 if y < 100 else y
        return _date(b, a, y, "en") if a <= 12 and m["s"] == "/" else _date(a, b, y, "en") or _date(b, a, y, "en")

    def month_day(m: re.Match[str], t: str) -> str:
        k = next(i for i, x in enumerate(EN_MONTHS) if x.lower().startswith(m["mon"].lower().rstrip(".")[:3]))
        return EN_MONTHS[k] + SEP + en_ordinal(int(m["d"])) + (SEP + en_year(int(m["y"])) if m["y"] else "")

    def day_month(m: re.Match[str], t: str) -> str:
        k = next(i for i, x in enumerate(EN_MONTHS) if x.lower().startswith(m["mon"].lower().rstrip(".")[:3]))
        return "the " + en_ordinal(int(m["d"])) + SEP + "of " + EN_MONTHS[k] + (SEP + en_year(int(m["y"])) if m["y"] else "")

    def clock(m: re.Match[str], t: str) -> str | None:
        ap = (m["ap"] or "").replace(".", "").lower()
        h, mi = int(m["h"]), int(m["m"] or 0)
        if h > 24 or mi > 59:
            return None
        s = en_int(h) + ("" if mi == 0 and ap else (_time(h, mi, "en") or "")[len(en_int(h)) :])
        return s + (" " + " ".join(ap.upper()) if ap else "")

    def range_(m: re.Match[str], t: str) -> str | None:
        a, b = read_number(m["a"], "en"), read_number(m["b"], "en")
        return f"{say_number(a, 'en')} to {say_number(b, 'en')}" if a and b and a.value < b.value else None

    def measure(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        if n is None:
            return None
        return say_number(n, "en") + (SEP if " " in m[0] else " ") + EN_UNIT[m["u"]][0 if n.value == 1 else 1]

    def big(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        return over(m, _big(m["big"], n, "en")) if n else None

    def number(m: re.Match[str], t: str) -> str | None:
        n = read_number(m["n"], "en")
        if n is None:
            return _digits(m["n"], "en")
        sign = {"-": "minus ", "−": "minus ", "+": "plus "}.get(m["sign"] or "", "")
        if m["n"].startswith("0") and n.plain and len(m["n"]) > 1:
            return sign + _digits(m["n"], "en")
        word = _prev_word(t, m.start()).lower()
        if n.plain and re.fullmatch(r"(19|20)\d\d", m["n"]) and not m["plus"] and (word in ("in", "since", "of", "by", "until", "from", "for", "year", "to", "©") or word in {x.lower() for x in EN_MONTHS}):
            return en_year(n.whole)
        return sign + over(m, say_number(n, "en"))

    C = lambda p, f=0: re.compile(p, f)
    I = re.IGNORECASE
    L = r"(?<![\w.,/-])"
    R = r"(?![\w/]|[.,]\d)"
    per = r"(?:\s?/\s?(?P<per>" + "|".join(EN_PER) + r")\b)?"
    return [
        (C(L + r"(?P<a>\d{1,2})(?P<s>[./-])(?P<b>\d{1,2})[./-](?P<y>\d{4}|\d{2})" + R), slash),
        (C(L + r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})" + R), lambda m, t: _date(int(m["d"]), int(m["m"]), int(m["y"]), "en")),
        (C(r"\b(?P<mon>" + months + r")\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?\b(?!:)(?:,?\s+(?P<y>\d{4})\b)?"), month_day),
        (C(L + r"(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?P<mon>" + months + r")\b(?:,?\s+(?P<y>\d{4})\b)?"), day_month),
        (C(L + r"24/7" + R), lambda m, t: "twenty-four seven"),
        (C(L + r"(?P<h>\d{1,2}):(?P<m>\d{2})\s?(?P<ap>[ap]\.m\.|[ap]m\b)?" + r"(?![\w:])", I), clock),
        (C(L + r"(?P<h>\d{1,2})(?P<m>)\s?(?P<ap>[ap]\.m\.|[ap]m\b)", I), clock),
        (C(r"(?P<sign>[-−])?(?P<u>[€$£])\s?(?P<n>" + NUM + r")(?P<big>\s?(?:k|m|bn|b|million|billion|thousand))?(?![\w])(?P<plus>\+)?" + per, I), before),
        (C(r"(?<![\w.,])(?P<n>" + NUM + r")(?P<plus>\+)?\s?(?P<u>" + money + r")(?![\w])", I), after),
        (C(r"(?<![\w.,])(?P<sign>[-−+])?(?P<n>" + NUM + r")\s?%"), percent),
        (C(L + r"(?P<n>\d+)(?:st|nd|rd|th)\b", I), lambda m, t: en_ordinal(int(m["n"]))),
        (C(r"\b(?:no|nr)\.\s?(?P<n>\d+)\b", I), lambda m, t: "number" + (SEP if " " in m[0] else " ") + en_int(int(m["n"]))),
        (C(r"(?<!\w)#(?P<n>\d+)\b"), lambda m, t: "number " + en_int(int(m["n"]))),
        (C(L + r"(?P<a>" + NUM + r")\s?[-–]\s?(?P<b>" + NUM + r")" + R), range_),
        (C(r"(?<![\w.,])(?P<n>" + NUM + r")\s?(?P<u>" + unit + r")(?![\w])"), measure),
        (C(r"(?<![\w.,])(?P<n>" + NUM + r")\s?(?P<big>k|K|M|bn|million|billion|thousand)(?![\w])(?P<plus>\+)?"), big),
        (C(r"(?<![\w.])[vV]?\d+(?:\.\d+){2,}(?![\w])"), lambda m, t: " point ".join(en_int(int(x)) for x in m[0].lstrip("vV").split("."))),
        (C(r"(?<![\w.,])[vV]\d+(?:\.\d+)*(?![\w])"), lambda m, t: "version " + " point ".join(en_int(int(x)) for x in m[0][1:].split("."))),
        (C(r"(?<![\w.,])(?P<sign>[-−+])?(?P<n>" + NUM + r")(?P<plus>\+)?(?![\w])"), number),
        (C(r"(?<=\s)&(?=\s)"), lambda m, t: "and"),
        (C(r"(?<=\s)\+(?=\s)"), lambda m, t: "plus"),
    ]


HOST = r"(?P<host>(?:[a-z0-9-]+\.)+[a-z]{2,})"
URL = re.compile(r"(?<![\w@.])(?:https?://)?" + HOST + r"(?::\d+)?(?P<path>/[^\s,;!?\"”)]*)?", re.IGNORECASE)
EMAIL = re.compile(r"(?<![\w.])(?P<user>[a-z0-9._%+-]+)@" + HOST, re.IGNORECASE)
ENDS = {"com", "ro", "net", "org", "eu", "io", "ai", "app", "dev", "shop", "store", "online", "co", "me", "tv", "info", "biz", "md", "de", "fr", "uk", "us", "gov", "edu", "site", "tech", "studio", "agency", "design", "cloud"}
_rules: dict[str, list[tuple[re.Pattern[str], Reader]]] = {}


def _addresses(text: str) -> list[tuple[re.Match[str], Reader]]:
    out: list[tuple[re.Match[str], Reader]] = [(m, _email) for m in EMAIL.finditer(text)]
    for m in URL.finditer(text):
        end = m["host"].rsplit(".", 1)[-1].lower()
        if (end in ENDS or m["path"] or m[0].lower().startswith(("http", "www."))) and not any(m.start() < q.end() and m.end() > q.start() for q, _ in out):
            out.append((m, _url))
    return out


def readings(text: str, lang: str, custom: dict[str, str], full: bool = True) -> list[tuple[int, int, str]]:
    """Every part of ``text`` that is said differently than written: (start, end, spoken), in order, never overlapping.
    full=False leaves numbers, dates and abbreviations to the voice and only follows the person's own list."""
    lang = lang.split("-")[0].lower()
    out: list[tuple[int, int, str]] = []
    free = lambda a, b: all(b <= p or a >= q for p, q, _ in out)
    found = _addresses(text) if lang in ("ro", "en") else []
    addresses = [m.span() for m, _ in found]
    # the person's own list always wins; longer entries first. A name inside an address is replaced when the address is read
    for k in sorted(custom, key=len, reverse=True):
        edge_a, edge_b = r"(?<!\w)" if k[:1].isalnum() else "", r"(?!\w)" if k[-1:].isalnum() else ""
        tail = r"(?P<end>-(?:ul|ului|uri|urile|urilor|lui|le|i|a|ei|s)\b)?" if lang == "ro" and k[-1:].isalnum() else r"(?P<end>['’]s\b)?" if lang == "en" else "(?P<end>)"
        for m in re.finditer(edge_a + re.escape(k).replace(r"\ ", r"\s+") + tail + edge_b, text, 0 if k != k.lower() and len(k) <= 3 else re.IGNORECASE):
            a, b = m.span()
            if free(a, b) and not any(p <= a and b <= q and (a, b) != (p, q) for p, q in addresses):
                out.append((a, b, custom[k] + (m["end"] or "")))
    if lang not in ("ro", "en"):
        return sorted(out)
    for m, read in found:
        if free(*m.span()) and (full or _within(m[0], custom) != m[0]):
            out.append((*m.span(), _within(read(m, lang) or m[0], custom)))
    if not full:
        return sorted(out)
    if lang not in _rules:
        _rules[lang] = _ro_rules() if lang == "ro" else _en_rules()
    for pat, fn in _rules[lang]:
        for m in pat.finditer(text):
            if free(*m.span()) and (s := fn(m, text)) is not None:
                out.append((*m.span(), s))
    shouting = sum(c.isupper() for c in text) > 0.6 * max(1, sum(c.isalpha() for c in text))
    known = {k: v for k, v in RO_ACRONYMS.items() if k not in SAID_IN_ENGLISH} if lang == "ro" else EN_ACRONYMS
    for m in re.finditer(r"(?<![\w@.-])(?P<w>\d?[A-Za-zĂÂÎȘȚ][A-Za-z0-9ĂÂÎȘȚ]{0,5})(?P<end>-(?:ul|ului|uri|urile|urilor|urii|lui|le|i|ii|a|ei|s)|['’]s|s)?(?![\w])", text):
        w = m["w"]
        if not free(*m.span()):
            continue
        end = m["end"] or ""
        if w in known and not (shouting and w.isupper() and len(w) > 2):
            out.append((*m.span(), known[w] + end))
        elif w not in SAID_IN_ENGLISH and not shouting and w.isupper() and w.isalpha() and 2 <= len(w) <= 5 and w not in AS_WORDS and not re.search(r"[AEIOUYĂÂÎ]", w):
            out.append((*m.span(), _spell(w, lang) + end))
    return sorted(out)


def other_reading(written: str, said: str, lang: str) -> str | None:
    """Another way to tell the voice the same word: as it sounds instead of as it is written, or the other way round."""
    if not lang.startswith("ro") or (m := re.match(r"(\W*)([\w-]*?)(-(?:ul|ului|uri|urile|urilor|lui|le|i|a|ei|s))?(\W*)$", written)) is None:
        return None
    word, end = m[2], m[3] or ""
    how = RO_ACRONYMS.get(word) or RO_ENGLISH.get(word.lower()) or (_spell(word, "ro") if word.isupper() and word.isalpha() and 2 <= len(word) <= 5 and word not in AS_WORDS else None)
    if how is None or how == word:
        return None
    return written if how in said else m[1] + how + end + m[4]


def _within(said: str, custom: dict[str, str]) -> str:
    """The person's own list also applies to the names inside an address."""
    for k in sorted(custom, key=len, reverse=True):
        said = re.sub(r"(?<!\w)" + re.escape(k) + r"(?!\w)", lambda _m, v=custom[k]: v, said, flags=re.IGNORECASE)
    return said


def speakable(text: str, lang: str, custom: dict[str, str] | None = None, full: bool = True) -> list[Said]:
    """The words of ``text``, each with what is said for it."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    spans = readings(text, lang, custom or {}, full)
    out: list[Said] = []
    i = 0
    while i < len(words):
        a, b = words[i]
        j = i + 1
        mine = []
        for s in spans:  # a reading that covers several written words ties them together
            if s[0] < b and s[1] > a:
                mine.append(s)
                while j < len(words) and words[j][0] < s[1]:
                    b = words[j][1]
                    j += 1
        said, at = "", a
        for p, q, r in mine:
            said += text[at:p] + r
            at = q
        said += text[at:b]
        written = [text[p:q] for p, q in words[i:j]]
        out += [Said(w, s) for w, s in zip(written, _share(said, written))]
        i = j
    return out


def _share(said: str, written: list[str]) -> list[str]:
    """Give each written word its part of the spoken text."""
    if len(written) == 1:
        return [" ".join(said.replace(SEP, " ").split())]
    parts = [" ".join(p.split()) for p in said.split(SEP)]
    if len(parts) == len(written):
        return parts
    ws = said.replace(SEP, " ").split()
    if len(ws) <= len(written):
        return ws + [""] * (len(written) - len(ws))
    out, k = [], len(written)
    for n in range(k):
        a, b = round(n * len(ws) / k), round((n + 1) * len(ws) / k)
        out.append(" ".join(ws[a:b]))
    return out


def say(text: str, lang: str, custom: dict[str, str] | None = None) -> str:
    return " ".join(s.say for s in speakable(text, lang, custom) if s.say)


def _as_dict(value: Any) -> dict[str, Any]:
    from ..core.errors import UserError

    if not value:
        return {}
    if isinstance(value, str):
        pairs = [re.split(r"\s*(?:->|=>|=|→)\s*", ln.strip(), maxsplit=1) for ln in re.split(r"[\n;]", value) if ln.strip()]
        if any(len(p) != 2 or not all(p) for p in pairs):
            raise UserError("pronounce: could not read the list", 'Give {"written": "spoken"}, or lines like: plyro = pliro')
        return {a: b for a, b in pairs}
    if not isinstance(value, dict):
        raise UserError("pronounce must map written forms to spoken ones", 'Example: {"plyro": "pliro", "ro": {"backend": "bechend"}}')
    return value


def join_books(old: Any, new: Any) -> dict[str, Any]:
    """Two pronunciation lists as one; the new one wins, and an entry set to null or "" goes away."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in _as_dict(old).items()}
    for k, v in _as_dict(new).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = join_books(out[k], v)
        else:
            out[k] = v
    return {k: v for k, v in out.items() if v}


def book(value: Any, lang: str) -> dict[str, str]:
    """A pronunciation list for one language, from {"plyro": "pliro", "ro": {"API": "ei-pi-ai"}, "en": {...}} or lines "written = spoken"."""
    from ..core.errors import UserError

    two = lang.split("-")[0].lower()
    entries = _as_dict(value)
    out: dict[str, str] = {}
    for scope in ("", two, lang.lower()):  # the more exact language wins
        for k, v in entries.items():
            if scope == "" and isinstance(v, str):
                out[str(k)] = v
            elif isinstance(v, dict) and str(k).lower().replace("_", "-") == scope:
                out.update({str(a): str(b) for a, b in v.items() if b})
            elif not isinstance(v, (str, dict)):
                raise UserError(f"pronounce: the spoken form of {k!r} must be text", 'Example: {"plyro": "pliro"}')
    return {k: v for k, v in out.items() if k.strip() and v.strip()}
