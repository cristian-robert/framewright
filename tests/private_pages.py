"""Drawn pages and recordings whose every private word is known, with its place on every frame. All people, numbers and keys are invented."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path as Path_

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from framewright.core.paths import REPO, ffmpeg

FONT = REPO / "assets/fonts/Inter[opsz,wght].ttf"
if not FONT.exists():
    FONT = next(p for p in sorted((REPO / "assets/fonts").glob("Inter*.ttf")) if "Italic" not in p.name and "Tight" not in p.name)


def iban(country: str, body: str) -> str:
    n = 98 - int("".join(str(int(c, 36)) for c in body + country + "00")) % 97
    s = f"{country}{n:02d}{body}"
    return " ".join(s[i : i + 4] for i in range(0, len(s), 4))


def cnp(first12: str) -> str:
    r = sum(int(a) * int(b) for a, b in zip(first12, "279146358279", strict=True)) % 11
    return first12 + str(1 if r == 10 else r)


def cui(body: str) -> str:
    r = sum(int(a) * int(b) for a, b in zip(body.rjust(9, "0"), "753217532", strict=True)) * 10 % 11
    return body + str(0 if r == 10 else r)


def card(first15: str) -> str:
    s = sum(sum(divmod(int(c) * 2, 10)) if i % 2 == 0 else int(c) for i, c in enumerate(first15))
    n = first15 + str(-s % 10)
    return " ".join(n[i : i + 4] for i in range(0, 16, 4))


@dataclass
class Word:
    text: str
    kind: str | None  # None: must stay visible
    box: tuple[float, float, float, float]  # px on the page


@dataclass
class Sheet:
    """A long page. ``put`` writes a line of pieces, each private or not."""

    w: int
    h: int
    bg: str = "#FFFFFF"
    words: list[Word] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.im = Image.new("RGB", (self.w, self.h), self.bg)
        self.d = ImageDraw.Draw(self.im)

    def put(self, x: float, y: float, *pieces: str | tuple[str, str], size: int = 26, color: str = "#1B1B1F", weight: int = 450) -> float:
        f = ImageFont.truetype(str(FONT), size)
        try:
            f.set_variation_by_axes([14, weight])
        except (OSError, TypeError, ValueError):
            pass
        for p in pieces:
            s, kind = p if isinstance(p, tuple) else (p, None)
            self.d.text((x, y), s, font=f, fill=color)
            if s.strip():
                b = self.d.textbbox((x + f.getlength(s[: len(s) - len(s.lstrip())]), y), s.strip(), font=f)
                self.words.append(Word(s.strip(), kind, (b[0], b[1], b[2], b[3])))
            x += f.getlength(s)
        return x

    def array(self) -> np.ndarray:
        return np.asarray(self.im)


def film(path: str, frames: list[np.ndarray], fps: int = 30) -> str:
    h, w = frames[0].shape[:2]
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-vf", "scale=out_color_matrix=bt709", path], input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)  # fmt: skip
    return path


P = lambda s, k: (s, k)  # noqa: E731


def account() -> Sheet:
    """Romanian account page, three screens tall."""
    s = Sheet(720, 3000, "#FAFAFC")
    y = 150
    rows: list[tuple[str, list]] = [
        ("Nume și prenume", [P("Marilena Codrescu", "name")]),
        ("E-mail", [P("marilena.codrescu@exemplu.ro", "email")]),
        ("Telefon", [P("0722 000 136", "phone")]),
        ("CNP", [P(cnp("284071912345"), "id")]),
        ("Adresa de livrare", [P("Strada Plopilor nr. 18, bl. C4, ap. 27", "address")]),
        ("Oraș", ["Cluj-Napoca"]),
        ("IBAN", [P(iban("RO", "TEST0000999912345678"), "iban")]),
        ("Card salvat", [P(card("411111234567890"), "card")]),
        ("Ultima plată", ["1.249,90 lei pe 14.11.2026"]),
        ("Firma", [P("J12/4821/2019", "id"), "  ", P("RO" + cui("3871254"), "id")]),
    ]
    s.put(40, 40, "Contul meu", size=44, weight=700)
    for a, b in rows:
        s.put(40, y, a, size=22, color="#6B6B76")
        s.put(40, y + 34, *b)
        s.d.line((40, y + 92, 680, y + 92), fill="#E3E3EA", width=2)
        y += 116
    s.put(40, y + 10, "Comenzile mele", size=34, weight=700)
    y += 80
    for n, (name, price, when, who, tel) in enumerate([
        ("Bicicletă de oraș 28 inch", "1.850 lei", "03.10.2026", "Dragoș Vintilescu", "+40 733 000 118"), ("Cască reglabilă, mărimea M", "189,99 lei", "21.09.2026", "Ruxandra Obreja", "0744-000-207"),
        ("Lumină spate USB, 120 lm", "74 lei", "12.08.2026", "Ionuț Grigorescu", "021 407 55 63"), ("Lacăt cu cifru", "99 lei", "30.07.2026", "Teodora Pană", "(+40) 751 220 046"),
    ]):  # fmt: skip
        s.put(40, y, name, weight=600)
        s.put(40, y + 38, f"{price}  •  {when}  •  Comanda nr. {48210 + n}", size=22, color="#55555F")
        s.put(40, y + 72, "Vândut de ", P(who, "name"), size=22, color="#55555F")
        s.put(40, y + 104, "Contact: ", P(tel, "phone"), size=22, color="#55555F")
        y += 170
    s.put(40, y, "Mesaje", size=34, weight=700)
    y += 64
    for q in (
        ["Bună ziua, mai este disponibil anunțul?"], ["Da, mă găsiți la ", P("0768 000 902", "phone")], ["Scrieți la ", P("dragos_v@posta-exemplu.com", "email")], ["Ne vedem pe ", P("Bd. Libertății 44", "address")],
        ["Reducere 20 % până pe 24 decembrie"], ["Livrare în 2-3 zile, 24,99 lei"], ["Salut, ", P("Marilena", "name"), "! Mulțumesc."], ["Garanție 24 luni, cod produs 5941234567899"],
    ):  # fmt: skip
        s.put(40, y, *q, size=24)
        y += 52
    s.put(40, y + 20, "Setări aplicație", size=34, weight=700)
    y += 90
    for q in (["Cheie API"], [P("sk_" "live_9fK2mQx7TbW4zR8uYc3L", "key")], ["Versiunea 4.12.0 (20261130)"], ["Notificări: 12 noi"], ["Program: 09:00 - 18:00, luni - vineri"], ["Distanță 12,5 km, 340 m urcare"]):
        s.put(40, y, *q, size=24)
        y += 52
    return s


def crm() -> Sheet:
    """English desktop page with a table."""
    s = Sheet(1440, 900, "#FFFFFF")
    s.put(40, 28, "Customers", size=34, weight=700)
    s.put(1000, 36, "Q4 2026   Revenue $48,120.50", size=20)
    xs = (40, 270, 610, 830, 1200)
    for x, c in zip(xs, ("Name", "Email", "Phone", "Address", "Total"), strict=True):
        s.put(x, 100, c, size=18, color="#77777F", weight=600)
    rows = [
        ("Harriet Quillby", "harriet.quillby@example.com", "(415) 555-0132", "482 Alder Creek Road", "$1,204.00"), ("Tobias Fenwright", "t.fenwright@example.org", "+44 20 7946 0958", "17 Marlow Lane", "$88.10"),
        ("Priya Ranganath", "priya+shop@example.net", "+1 212 555 0187", "9 Lindenhurst Ave", "$3,310.75"), ("Oscar Delacroix", "oscar@example.co.uk", "555-013-4477", "2204 Harbor View Drive", "$640.00"),
        ("Megan Ashdown", "megan_ashdown@example.com", "020 7946 0301", "61B Tillery Street", "$12.99"),
    ]  # fmt: skip
    for i, r in enumerate(rows):
        y = 150 + i * 62
        for x, v, k in zip(xs, r, ("name", "email", "phone", "address", None), strict=True):
            s.put(x, y, P(v, k) if k else v, size=20)
    y = 490
    for q in (
        ["Webhook secret  ", P("whsec_4Tn8Qe2ZpLr6Vx1Bm9Kd", "key")], ["Card on file  ", P(card("555555001234567"), "card"), "   Expires ", P("08/29", "card")], ["IBAN  ", P(iban("DE", "370400440532013000"), "iban")],
        ["SSN  ", P("219-09-4417", "id"), "   Order #100482 shipped 2026-12-02"], ["Plan: Business, 25 seats, renews Jan 14, 2027"], ["Conversion 3.42 %, 18,204 visits, 1080 x 1920 px"], ["Server 10.0.4.12 answered in 182 ms, build 7f3a91c"],
    ):  # fmt: skip
        s.put(40, y, *q, size=20)
        y += 48
    return s


@dataclass
class Film:
    """Frames, and what is written on each: (word, box in px, how visible 0..1)."""

    frames: list[np.ndarray]
    says: list[list[tuple[Word, tuple[float, float, float, float], float]]]


def ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def scrolled(s: Sheet, h: int = 1280, stops: tuple[int, ...] = (700, 1500, 1720), speed: int = 28, bar: int = 0) -> Film:
    """A page that is scrolled, stops, and is scrolled on. bar: a title bar of this height that stays."""
    off = [0] * 15
    for to in stops:
        f0 = off[-1]
        n = int(abs(to - f0) / speed) + 6
        off += [round(f0 + (to - f0) * ease((i + 1) / n)) for i in range(n)] + [to] * 12
    a = s.array()
    out = Film([], [])
    for o in off:
        f = a[o : o + h].copy()
        if bar:
            f[:bar] = (246, 246, 250)
            f[bar - 2 : bar] = (210, 210, 218)
        out.frames.append(f)
        now = []
        for w in s.words:
            x0, y0, x1, y1 = w.box
            c0, c1 = max(bar, y0 - o), min(h, y1 - o)
            if c1 - c0 >= 0.4 * (y1 - y0):
                now.append((w, (x0, c0, x1, c1), 1.0))
        out.says.append(now)
    return out


def session() -> Film:
    """A desktop session: an address is typed, the next page pushes the first one out, a window fades in and out, the view zooms in."""
    W, H = 1440, 900
    mail = "tobias.wexler@example.com"
    out = Film([], [])

    def login(n: int, caret: bool) -> Sheet:
        s = Sheet(W, H, "#F2F4F8")
        s.put(520, 220, "Sign in to Fieldnote", size=36, weight=700)
        s.put(520, 320, "Work email", size=20, color="#66666F")
        s.d.rounded_rectangle((510, 352, 930, 408), 10, fill="#FFFFFF", outline="#C9CCD6", width=2)
        x = s.put(528, 366, *([P(mail[:n], "email")] if n else []), size=24)
        if caret:
            s.d.rectangle((x + 2, 364, x + 4, 396), fill="#2255DD")
        s.d.rounded_rectangle((510, 440, 930, 496), 10, fill="#2255DD")
        s.put(668, 452, "Continue", size=24, color="#FFFFFF", weight=600)
        return s

    def add(a: np.ndarray, words: list[tuple[Word, tuple[float, float, float, float], float]]) -> None:
        out.frames.append(a)
        out.says.append([(w, (max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])), v) for w, b, v in words if min(W, b[2]) - max(0, b[0]) > 0.4 * (b[2] - b[0]) and min(H, b[3]) - max(0, b[1]) > 0.4 * (b[3] - b[1])])

    all_ = lambda s: [(w, w.box, 1.0) for w in s.words]  # noqa: E731
    for i in range(10):
        s = login(0, i // 5 % 2 == 0)
        add(s.array(), all_(s))
    for n in range(1, len(mail) + 1):
        s = login(n, True)
        for _ in range(2 if n % 3 else 3):
            add(s.array(), all_(s))
    first = login(len(mail), False)
    for _ in range(10):
        add(first.array(), all_(first))
    table = crm()
    a, b = first.array(), table.array()
    for i in range(12):
        x = round(W * ease((i + 1) / 13))
        f = np.concatenate([a[:, x:], b[:, :x]], 1)
        add(f, [(w, (q[0] - x, q[1], q[2] - x, q[3]), v) for w, q, v in all_(first)] + [(w, (q[0] + W - x, q[1], q[2] + W - x, q[3]), v) for w, q, v in all_(table)])
    for _ in range(12):
        add(b, all_(table))
    card_ = Sheet(620, 300, "#FFFFFF")
    card_.put(32, 28, "Edit payment", size=28, weight=700)
    card_.put(32, 90, "Cardholder", size=18, color="#77777F")
    card_.put(32, 116, P("Imogen Varga", "name"), size=24)
    card_.put(32, 170, "Card number", size=18, color="#77777F")
    card_.put(32, 196, P(card("402400712345678"), "card"), size=24)
    card_.put(32, 250, "Amount due $129.00", size=20)
    px, py = 410, 300
    for v in [0.16, 0.33, 0.5, 0.66, 0.83] + [1.0] * 14 + [0.7, 0.4, 0.15]:
        f = b.astype(np.float32) * (1 - 0.45 * v)
        f[py : py + 300, px : px + 620] = f[py : py + 300, px : px + 620] * (1 - v) + card_.array() * v
        under = [(w, q, (1 - v) if q[2] > px and q[0] < px + 620 and q[3] > py and q[1] < py + 300 else 1.0) for w, q, _ in all_(table)]
        add(np.clip(f, 0, 255).astype(np.uint8), under + [(w, (q[0] + px, q[1] + py, q[2] + px, q[3] + py), v) for w, q, _ in all_(card_)])
    for i in range(24):
        z = 1 + 0.7 * ease(min(1.0, (i + 1) / 14))
        cx, cy = 420 / W, 250 / H
        w, h = W / z, H / z
        x, y = cx * (W - w), cy * (H - h)
        f = np.asarray(table.im.transform((W, H), Image.Transform.AFFINE, (1 / z, 0, x, 0, 1 / z, y), Image.Resampling.BICUBIC))
        add(f, [(q, ((c[0] - x) * z, (c[1] - y) * z, (c[2] - x) * z, (c[3] - y) * z), 1.0) for q, c, _ in all_(table)])
    return out


def tally(film: Film, boxes: list[list[tuple[float, float, float, float]]], least: float = 0.3) -> tuple[int, dict[tuple[str, str], list[int]], dict[str, list[int]]]:
    """(private words counted over all frames, those that showed and on which frames, harmless words that were covered). boxes: the covers on each frame, in px."""
    n = 0
    miss: dict[tuple[str, str], list[int]] = {}
    wrong: dict[str, list[int]] = {}
    for i, (says, bs) in enumerate(zip(film.says, boxes, strict=True)):
        for w, (x0, y0, x1, y1), v in says:
            m = np.zeros((max(1, round((y1 - y0) * 2)), max(1, round((x1 - x0) * 2))), bool)
            for b in bs:
                m[max(0, round((b[1] - y0) * 2)) : max(0, round((b[3] - y0) * 2)), max(0, round((b[0] - x0) * 2)) : max(0, round((b[2] - x0) * 2))] = True
            if w.kind and v >= least:
                n += 1
                if m.mean() < 0.95:
                    miss.setdefault((w.kind, w.text), []).append(i)
            elif not w.kind and m.mean() > 0.4 and v >= 0.9:
                wrong.setdefault(w.text, []).append(i)
    return n, miss, wrong


def fresh() -> dict[str, Sheet]:
    """Pages in another look than those above: dark, small, other fonts. Written after the search was finished, to count without bias."""
    global FONT
    was = FONT
    out: dict[str, Sheet] = {}
    try:
        FONT = next(p for p in sorted((REPO / "assets/fonts").glob("Roboto*.ttf")) if "Italic" not in p.name and "Mono" not in p.name and "Cond" not in p.name)
        s = Sheet(1206, 2622, "#0E1013")  # a chat on a phone
        s.put(60, 150, P("Sorana Vidrighin", "name"), size=46, color="#FFFFFF", weight=600)
        y = 320
        for me, q in (
            (0, ["Hei, ai primit coletul?"]), (1, ["Da! L-au lăsat la vecin, ap. 12."]), (0, ["Super. Îmi dai adresa ta nouă?"]), (1, [P("Str. Merilor nr. 7A, et. 2, ap. 9", "address")]), (1, [P("400123", "address"), " Cluj-Napoca"]),
            (0, ["Și un număr de telefon pentru curier"]), (1, [P("0756.000.872", "phone")]), (0, ["Trimit banii în contul "]), (1, [P(iban("RO", "DEMO1111222233334444"), "iban")]), (1, ["pe numele ", P("Vidrighin Sorana", "name")]),
            (0, ["175 lei, corect?"]), (1, ["Da, 175,50 cu livrare"]), (0, ["Ne vedem pe 12.01 la 18:30"]), (1, ["Scrie-mi pe ", P("sorana.v@cutie-demo.ro", "email")]), (0, ["Ok, mersi mult!"]),
        ):  # fmt: skip
            s.put(560 if me else 60, y, *q, size=36, color="#E9EBF0" if me else "#B9C0CC")
            y += 132
        out["chat"] = s
        FONT = next(p for p in sorted((REPO / "assets/fonts").glob("OpenSans*.ttf")) if "Italic" not in p.name)
        s = Sheet(1600, 1000, "#FFFFFF")  # an invoice
        s.put(70, 60, "FACTURA FISCALĂ  Seria DMO nr. 004182", size=26, weight=700)
        s.put(70, 110, "Data: 09.12.2026   Scadență: 23.12.2026", size=18)
        for i, q in enumerate((
            ["Furnizor: Atelierul Verde SRL"], ["CUI: ", P("RO" + cui("4418273"), "id")], ["Nr. Reg. Com.: ", P("J40/9921/2021", "id")], ["Sediu: ", P("Bulevardul Unirii 88, sc. B, ap. 41, sector 3", "address")], ["Banca Demo, cont ", P(iban("RO", "BDEM0000555566667777"), "iban")], ["E-mail: ", P("facturi@atelierul-verde.ro", "email")],
        )):  # fmt: skip
            s.put(70, 170 + 34 * i, *q, size=18)
        for i, q in enumerate((["Client: ", P("Horațiu Bărbulescu", "name")], ["CNP: ", P(cnp("189032645678"), "id")], ["Adresa: ", P("Aleea Teilor 3, bl. 14, ap. 6, Oradea", "address")], ["Telefon: ", P("+40 359 410 226", "phone")])):
            s.put(860, 170 + 34 * i, *q, size=18)
        for i, q in enumerate(("Denumire            Cant.     Preț unitar     Valoare", "Ghiveci ceramic 24 cm     3     45,00     135,00", "Plantă Monstera, 80 cm     1     189,90     189,90", "Transport     1     24,99     24,99", "Total de plată: 349,89 RON, din care TVA 60,72 RON")):
            s.put(70, 460 + 40 * i, q, size=18)
        out["invoice"] = s
        FONT = next(p for p in sorted((REPO / "assets/fonts").glob("JetBrainsMono*.ttf")) if "Italic" not in p.name)
        s = Sheet(1440, 900, "#1E1E2A")  # settings of a program and a terminal
        for i, q in enumerate((
            ["$ cat .env.local"], ["APP_NAME=fieldnote"], ["PORT=3000"], ["DATABASE_URL=postgres://", P("app:Zeb7ra-Quill9", "key"), "@db.internal:5432/notes"], ["STRIPE_SECRET_KEY=", P("sk_" "test_Hq28LmZx40PvTbRw91Nc", "key")], ["OPENAI_API_KEY=", P("sk-proj-aB3dE6fG9hJ2kL5mN8pQ1rS4tU7v", "key")],
            ["GITHUB_TOKEN=", P("ghp_Rk29VxTq81LmZw47PbNc63YdHs05Jf", "key")], ["JWT=", P("eyJhbGciOiJIUzI1NiJ9.eyJ1aWQiOjQyfQ.kT5v", "key")], ["LOG_LEVEL=debug"], ["$ git log --oneline -3"], ["4c3b0e0 fix: header on small screens"], ["bd73777 feat: export as CSV"], ["$ curl -H \"Authorization: Bearer ", P("d41c9f02aa7e4b10b3f8", "key"), "\""],
        )):  # fmt: skip
            s.put(50, 60 + 44 * i, *q, size=20, color="#D7DAE8")
        out["terminal"] = s
        FONT = Path_("/System/Library/Fonts/Helvetica.ttc")
        s = Sheet(1280, 800, "#F7F7F5")  # an English mail program
        s.put(60, 40, "Inbox", size=30)
        for i, (who, what, when) in enumerate(((("Kelechi Obiora", "name"), "Re: Quote for the workshop", "9:14 AM"), (("Fenna de Wit", "name"), "Photos from Saturday", "Yesterday"), (("Rashid Karimov", "name"), "Your order has shipped", "Dec 20"))):
            s.put(60, 110 + 60 * i, P(*who), size=20)
            s.put(300, 110 + 60 * i, what, size=20)
            s.put(1080, 110 + 60 * i, when, size=20)
        for i, q in enumerate((
            ["From: ", P("Kelechi Obiora", "name"), " <", P("kelechi@obiora-studio.example.com", "email"), ">"], ["Hi ", P("Fenna", "name"), ", thanks for the call. The total is $2,450.00 for 14 people."], ["You can reach me at ", P("(628) 555-0147", "phone"), " until 6 PM."], ["Venue: ", P("730 Larkspur Terrace, Unit 5", "address")], [P("Bellwood, OR 97035", "address")],
            ["Room code 4 floors up, bring 2 chairs."], ["Best regards"],
        )):  # fmt: skip
            s.put(60, 340 + 44 * i, *q, size=20)
        out["mail"] = s
    finally:
        FONT = was
    return out


def fresh_film() -> Film:
    """A dark phone app at 60 pictures a second: a list flicked fast, a sheet that slides up over it, a code that is typed. Also written after the search was finished."""
    global FONT
    was = FONT
    try:
        FONT = next(p for p in sorted((REPO / "assets/fonts").glob("Nunito*.ttf")) if "Italic" not in p.name)
        W, H = 780, 1688
        s = Sheet(W, 5200, "#15171C")
        s.put(48, 90, "Contacte", size=56, color="#FFFFFF", weight=800)
        people = (
            ("Bogdan Țurcanu", "0721 000 184"), ("Celestina Marcu", "0745 000 617"), ("Dorin Hâncu", "0766 000 093"), ("Emese Balázs", "+40 752 000 411"), ("Florica Neamțu", "0734 000 860"), ("Giovanna Sartori", "+39 345 000 2290"),
            ("Haralambie Dobre", "0799 000 556"), ("Ilinca Stănescu", "0723 000 312"), ("Jasper Lindqvist", "+46 70 174 06 05"), ("Katalin Szőcs", "0741 000 029"), ("Leontina Ghiță", "0758 000 774"), ("Mircea Olănescu", "0726 000 235"),
            ("Nadia Ferhat", "+33 6 39 98 14 27"), ("Octavian Pelin", "0733 000 908"),
        )  # fmt: skip
        y = 220
        for i, (who, tel) in enumerate(people):
            s.put(48, y, P(who, "name"), size=36, color="#F1F2F5", weight=700)
            s.put(48, y + 50, P(tel, "phone"), size=28, color="#9BA1AD")
            s.put(560, y + 50, f"{i + 2} apeluri", size=26, color="#6F7580")
            y += 150
            if i % 5 == 4:
                s.put(48, y, ("Oferta lunii: 49,99 lei", "Memorie folosită 12,4 GB")[i // 5 % 2], size=30, color="#7BD88F")
                y += 90
        for q in ("Sincronizat 24.12.2026 21:05", "Versiunea 7.3.1", "Ajutor și asistență", "Despre aplicație"):
            s.put(48, y, q, size=28, color="#9BA1AD")
            y += 80
        f = scrolled(s, H, stops=(900, 1300, 420), speed=70)
        base = s.array()[420 : 420 + H]
        under = f.says[-1]

        def sheet(n: int) -> Sheet:
            q = Sheet(W, 760, "#23262E")
            q.put(48, 50, "Confirmă plata", size=42, color="#FFFFFF", weight=800)
            q.put(48, 140, "Card  ", P("•••• 4417", "") if False else "•••• 4417", size=30, color="#C6CAD3")
            q.put(48, 200, "Către ", P("Celestina Marcu", "name"), size=30, color="#C6CAD3")
            q.put(48, 260, "Cont ", P(iban("RO", "PROB4444333322221111"), "iban"), size=28, color="#C6CAD3")
            q.put(48, 320, "Suma 230,00 lei", size=30, color="#C6CAD3")
            q.put(48, 420, "Cod de verificare", size=28, color="#9BA1AD")
            if n:
                q.put(48, 464, P("830 265"[:n], "key"), size=44, color="#FFFFFF", weight=700)
            return q

        def over(q: Sheet, up: int) -> None:
            im = (base * 0.55).astype(np.uint8)
            im[H - up :] = q.array()[:up]
            says = [(w, b, v) for w, b, v in under if b[3] <= H - up]
            says += [(w, (b[0], b[1] + H - up, b[2], b[3] + H - up), 1.0) for w, b in ((w, w.box) for w in q.words) if b[3] + H - up <= H + 0.5 * (b[3] - b[1])]
            f.frames.append(im)
            f.says.append([(w, (b[0], b[1], b[2], min(H, b[3])), v) for w, b, v in says])

        for i in range(16):
            over(sheet(0), round(760 * ease((i + 1) / 16)))
        for _ in range(12):
            over(sheet(0), 760)
        for n in range(1, 8):
            for _ in range(9):
                over(sheet(n), 760)
        return f
    finally:
        FONT = was
