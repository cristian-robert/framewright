"""One film in several languages: every text of a project in one file per language, and translated files back as sequences of their own."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape, unescape
from pathlib import Path
from typing import Any

from ..core import locale
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.anim import EvalCtx, num
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Word, new_id
from ..core.timecode import fmt
from ..ops import retitle

Say = Callable[["Text"], str]
COLUMNS = ("id", "source", "translation", "state", "room", "where")
HOW = (
    "Write the translation of each text into 'translation'; leave id and source as they are. room: about how many characters fit; longer ones are made smaller and, past that, named. "
    "Keep line breaks, {fields} and the numbers; state auto = numbers, dates, names and links that were filled in already, correct them where needed; changed = the original is new, earlier shows what it was."
)
LETTERS = re.compile(r"[^\W\d_]")
KEEP = re.compile(r"(?i)(https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.\w+|@[\w.]+|#\w+|[\w-]+(\.[\w-]+)*\.(com|ro|io|app|dev|eu|org|net|de|fr|it|es|hu|pl|co|ai|uk)(/\S*)?|[A-Z0-9]*\d[A-Z0-9]*)")
LEAST = 0.72  # a translated text may shrink to this share of its size


@dataclass
class Text:
    """One place in the film where words stand."""

    text: str
    place: str
    where: str
    room: int | None = None


def key(s: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", s.strip()).encode()).hexdigest()[:10]


# --------------------------------------------------------------------------- walking through every text


@dataclass
class Walk:
    """Visits all texts of a sequence and puts in what ``say`` returns."""

    doc: Project
    seq: Sequence
    say: Say
    to: str | None = None  # the language that is written; None: only looking
    problems: list[str] = field(default_factory=list)
    out_of_reach: list[str] = field(default_factory=list)
    untold: set[str] = field(default_factory=set)  # places without a translation: they keep the original words
    speech: dict[str, list[tuple[float, float, str, bool]]] = field(default_factory=dict)  # lines per file: from, to, words, and whether these are translated

    def run(self) -> None:
        done: set[str] = set()
        for g in retitle.groups(self.doc, self.seq):
            done |= {c.id for c in [*g.clips, *self._title(g)]}
        for tr in list(self.seq.tracks):
            for c in sorted(tr.clips, key=lambda q: q.start):
                if c.id not in done:
                    self._clip(c)
        for m in self.seq.markers:
            if m.kind == "chapter" and m.name:
                m.name = self._ask(m.name, f"marker/{m.id}", f"chapter at {fmt(m.t)}")

    def _ask(self, text: str, place: str, where: str, room: int | None = None) -> str:
        if not text or not text.strip():
            return text
        got = self.say(Text(text, f"{self.seq.id}/{place}", f"{self.seq.id} {where}" if self.seq.id != "main" else where, room))
        return got if got else text

    def _title(self, g: retitle.Group) -> list[Clip]:
        c = g.clips[0]
        at = f'{fmt(c.start)} title {g.made["title"]}'
        text = retitle.swap(g.fields, lambda s, k: self._ask(s, f"{c.group}/{k}", f"{at}, {k}"))
        if text == g.fields or self.to is None:
            return []
        was = retitle.smallest(g.clips)
        try:
            new = retitle.remake(self.doc, self.seq, g, text)
        except UserError as e:
            self.problems.append(f'{at}: {e.message}')
            return []
        now = retitle.smallest(new)
        if was and now < was * LEAST and now * 1080 / min(self.seq.width, self.seq.height) < 40:
            longest = max(retitle.pieces(text), key=len)
            self.problems.append(f'too long: "{_cut(longest)}" ({at}) makes its text {now / was:.0%} of the original size; about {int(len(longest) * now / was / LEAST)} characters fit')
        return new

    def _clip(self, c: Clip) -> None:
        at = fmt(c.start)
        name = f' "{c.name}"' if c.name and c.kind != "text" else ""
        if c.text:
            self._text(c, at)
        elif c.captions:
            self._captions(c, at)
        elif c.chart:
            self._chart(c, at + name)
        elif c.slide:
            self._slide(c, at)
        elif c.compare:
            for side, q in (("before", c.compare.before), ("after", c.compare.after)):
                q.label = self._ask(q.label, f"{c.id}/{side}", f"{at} label of the {side} picture", 18)
        elif c.html:
            self._html(c, at + name)
        elif c.device and c.device.address and self.to is None:
            pass  # an address stays what it is

    # ---- single kinds

    def _text(self, c: Clip, at: str) -> None:
        t = c.text
        assert t
        old = c.model_copy(deep=True)
        own = t.text.strip() not in ("", "{n}") and not (t.counter and "{n}" not in t.text)
        if own:
            t.text = self._ask(t.text, f"{c.id}/text", f"{at} text" + (f" ({c.name})" if c.name and c.name != "Title" else ""), room_for(self.seq, c) if self.to is None else None)
        for i, s in enumerate(t.spans):
            if s.match:
                s.match = self._ask(s.match, f"{c.id}/span{i}", f'{at} highlighted words in "{_cut(old.text.text if old.text else "", 24)}", to be found again in its translation')
                if self.to and s.match.lower() not in t.text.lower():
                    self.problems.append(f'"{_cut(s.match)}" is to be highlighted ({at}), but does not occur in "{_cut(t.text)}"')
        if self.to and own and any(s.match is None for s in t.spans) and old.text and t.text != old.text.text:
            t.spans = [s for s in t.spans if s.match]
            self.problems.append(f'{at} "{_cut(t.text)}": parts were coloured by letter positions, which do not hold in another language; colour them again with spans=[{{"match":...}}]')
        if t.counter:
            for k in ("prefix", "suffix"):
                if t.counter.get(k):
                    t.counter[k] = self._ask(str(t.counter[k]), f"{c.id}/{k}", f"{at} {k} of a number that counts")
            if self.to and (t.counter.get("sep", ",") or int(t.counter.get("decimals", 0))):
                f = locale.form(self.to)
                t.counter |= {"point": f.point, **({"sep": f.group} if t.counter.get("sep", ",") else {})}
        if self.to and own and old.text and t.text != old.text.text and (why := settle(self.seq, old, c)):
            self.problems.append(f"{why} ({at})")

    def _captions(self, c: Clip, at: str) -> None:
        s = c.captions
        assert s
        for what in ("cues", "words"):
            ws: list[Word] = getattr(s, what)
            if not ws or s.source != what:
                continue
            lines = [[w] for w in ws] if what == "cues" else _grouped(ws)
            new: list[Word] = []
            for i, ln in enumerate(lines):
                said = " ".join(w.text for w in ln)
                got = self._ask(said, f"{c.id}/{what}{i}", f"{fmt(ln[0].t0)} caption")
                line = Word(t0=ln[0].t0, t1=ln[-1].t1, text=got, speaker=ln[0].speaker)
                new += ln if got == said else [line] if what == "cues" else _spread([line])
            setattr(s, what, new)
        if s.source == "timeline" and s.lang is None:
            for aid, lines in self._heard(c).items():
                name = self.doc.assets[aid].name
                for a, b, t in lines:
                    place = f"speech/{aid}/{a:.2f}"
                    got = self._ask(t, place, f"speech in {name} at {fmt(a)} (caption)")
                    if self.to:
                        self.speech.setdefault(aid, []).append((a, b, got, f"{self.seq.id}/{place}" not in self.untold))
            if self.to:
                s.lang = self.to
        s.keywords = [self._ask(k, f"{c.id}/keyword{i}", f"{at} word emphasised in the captions, as it stands in their translation") for i, k in enumerate(s.keywords)]
        if self.to and (s.keep or s.breaks):
            s.keep = []

    def _heard(self, cap: Clip) -> dict[str, list[tuple[float, float, str]]]:
        """Lines of speech under a caption clip, per file, in the file's time."""
        assert cap.captions
        want = cap.captions.tracks
        out: dict[str, list[tuple[float, float, str]]] = {}
        for tr in self.seq.tracks:
            if tr.muted or (want and tr.id not in want and tr.name not in want):
                continue
            for c in tr.clips:
                if c.kind not in ("video", "audio") or not c.asset or c.audio.mute or not c.enabled or c.start >= cap.end or c.end <= cap.start or not (t := tx.load(self.doc, c.asset)):
                    continue
                lo, hi = tl.source_range(c)
                for q in tx.text_lines(t["words"]):
                    line = (float(q["t0"]), float(q["t1"]), str(q["text"]))
                    if q["t1"] > lo and q["t0"] < hi and line not in out.setdefault(c.asset, []):
                        out[c.asset].append(line)
        return {k: sorted(v) for k, v in out.items() if v}

    def _chart(self, c: Clip, at: str) -> None:
        s = c.chart
        assert s
        base = s.lang
        for k, what in (("title", "title of the chart"), ("note", "line under the chart's title"), ("source", "source of the chart"), ("goal_label", "name of the chart's goal"), ("versus", "words after the change")):
            if v := getattr(s, k):
                setattr(s, k, self._ask(v, f"{c.id}/{k}", f"{at} {what}"))
        seen: dict[str, str] = {}
        shown = [q for q in s.columns if s.type in ("table", "race") or len(s.columns) > 2] if s.type not in ("donut", "progress") else []
        if s.type == "table" and s.columns[:1] == ["name"]:
            shown = shown[1:]
        elif s.type != "table":
            shown = shown[1:]
        names = [str(r[0]) for r in s.rows] if s.type != "number" else []
        cells = [v for r in s.rows for v in r[1:] if isinstance(v, str)] if s.type == "table" else []
        for q in dict.fromkeys([*shown, *names, *cells]):
            if not q or q in s.words and self.to is None and not s.words[q] or locale.read_date(q, base) or not LETTERS.search(q):
                continue
            cur = s.words.get(q, q)
            got = self._ask(cur, f"{c.id}/word/{q}", f"{at} name in the chart", 22)
            if got != q:
                seen[q] = got
        words = lambda f: bool(f.get("unit")) and len(str(f["unit"])) > 2 and bool(LETTERS.search(str(f["unit"])))  # noqa: E731
        for f, where in [(s.format, ""), *((v, k) for k, v in s.format.items() if isinstance(v, dict))]:
            if words(f):
                f["unit"] = self._ask(str(f["unit"]), f"{c.id}/unit/{where}", f"{at} unit of the numbers", 12)
        kinds = {"money", "percent", "unit"}
        for k, f in s.formats.items():  # what the data says stays as it is, for the day its file is read again
            own = s.format.get(k) if isinstance(s.format.get(k), dict) else {}
            if words(f) and not kinds & (s.format.keys() | own.keys()) and (got := self._ask(str(f["unit"]), f"{c.id}/unit/{k}", f"{at} unit of the numbers", 12)) != f["unit"]:
                s.format = {**s.format, k: {**own, "unit": got}}
        if self.to:
            s.words = {**s.words, **seen}
            s.lang = locale.language(self.to) if self.to.split("-")[0] in locale.FORMS else s.lang

    def _slide(self, c: Clip, at: str) -> None:
        s = c.slide
        assert s
        for k in ("kicker", "heading", "text", "number", "author"):
            if v := getattr(s, k):
                setattr(s, k, self._ask(v, f"{c.id}/{k}", f"{at} {k} of a slide"))
        one = lambda v, i: [self._ask(str(q), f"{c.id}/item{i}.{j}", f"{at} point {i + 1} of a slide") for j, q in enumerate(v)] if isinstance(v, (list, tuple)) else self._ask(str(v), f"{c.id}/item{i}", f"{at} point {i + 1} of a slide")  # noqa: E731
        s.items = [one(v, i) for i, v in enumerate(s.items)]
        for j, col in enumerate(s.columns):
            if col.get("heading"):
                col["heading"] = self._ask(str(col["heading"]), f"{c.id}/col{j}", f"{at} column heading of a slide")
            ask = lambda q, i, j=j: self._ask(str(q), f"{c.id}/col{j}.{i}", f"{at} column {j + 1} of a slide")  # noqa: E731
            col["items"] = [[ask(q, f"{i}.{n}") for n, q in enumerate(v)] if isinstance(v, (list, tuple)) else ask(v, i) for i, v in enumerate(col.get("items") or [])]
        if self.to:
            from ..render.slides import plan

            if notes := plan(s, self.seq.width, self.seq.height, min(self.seq.width, self.seq.height) / 1080).notes:
                self.problems.append(f'too long: slide "{_cut(s.heading or s.text)}" ({at}): {notes[0]}')

    def _html(self, c: Clip, at: str) -> None:
        h = c.html
        assert h
        for k, v in list(h.vars.items()):
            if isinstance(v, str) and LETTERS.search(v) and not v.startswith("#"):
                h.vars[k] = self._ask(v, f"{c.id}/var/{k}", f"{at} value {k} of the page")
        if h.lottie and isinstance(h.lottie.get("text"), dict):
            h.lottie["text"] = {k: self._ask(str(v), f"{c.id}/lottie/{k}", f"{at} layer {k} of the animation") for k, v in h.lottie["text"].items()}
            return
        if h.scene:
            for i, o in enumerate(h.scene.get("objects") or []):
                if o.get("text"):
                    o["text"] = self._ask(str(o["text"]), f"{c.id}/3d/{i}", f"{at} 3D text")
            return
        if h.url:
            self.out_of_reach.append(f"{at}: the page {h.url} is not ours to change; give its language version as another url")
            return
        page = h.html if h.html is not None else Path(h.path).expanduser().read_text(encoding="utf-8", errors="replace") if h.path and Path(h.path).expanduser().is_file() else None
        if page is None:
            return
        found: list[str] = []

        def change(s: str) -> str:
            found.append(s)
            return self._ask(s, f"{c.id}/html/{len(found)}", f"{at} text on the page")

        new = page_words(page, change)
        if new != page:
            if h.path and h.html is None:  # its pictures and scripts are still found beside the original
                base = f'<base href="{Path(h.path).expanduser().resolve().parent.as_uri()}/">'
                new = re.sub(r"(?i)(<head[^>]*>)", lambda m: m[1] + base, new, count=1) if re.search(r"(?i)<head[^>]*>", new) else base + new
                h.path = None
            h.html = new
        if self.to is None:
            self._made_by_script(c, found, at)

    def _made_by_script(self, c: Clip, found: list[str], at: str) -> None:
        from ..render.html import page_text

        try:
            seen = {str(q[0]).strip() for _, items in page_text(c, self.seq, self.doc) for q in items}
        except (OSError, UserError, ValueError):
            return
        flat = " ".join(re.sub(r"\s+", " ", f) for f in found).lower()
        lost = sorted({s for s in seen if LETTERS.search(s) and re.sub(r"\s+", " ", s).lower() not in flat})
        if lost:
            self.out_of_reach.append(f'{at}: written by the page\'s script, not in its text: {", ".join(repr(_cut(s, 40)) for s in lost[:6])}. Put these into html.vars and read FW.vars, or change the script in the language version with op edit_html')


def _cut(s: str, n: int = 48) -> str:
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _grouped(ws: list[Word]) -> list[list[Word]]:
    out: list[list[Word]] = []
    for w in ws:
        if out and w.t0 - out[-1][-1].t1 < 0.35 and out[-1][-1].text[-1:] not in ".?!" and w.t1 - out[-1][0].t0 < 7:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def _spread(cues: list[Word]) -> list[Word]:
    from .subtitles import words_from_cues

    return words_from_cues(cues)


_SKIP = re.compile(r"(?is)<(script|style|svg|noscript|template)\b.*?</\1\s*>|<!--.*?-->|<[^>]+>")


def page_words(page: str, change: Callable[[str], str]) -> str:
    """The page with every visible piece of text passed through ``change``. Tags, scripts and styles stay as they are."""
    out, at = [], 0

    def one(s: str) -> str:
        m = re.match(r"(?s)(\s*)(.*?)(\s*)$", s)
        assert m
        if not LETTERS.search(unescape(m[2])):
            return s
        clean = re.sub(r"\s+", " ", unescape(m[2]))
        got = change(clean)
        return s if got == clean else m[1] + escape(got, quote=False) + m[3]

    def tag(s: str) -> str:
        return re.sub(r'(?i)\b(placeholder|alt|title|aria-label)="([^"]*[^\W\d_][^"]*)"', lambda m: m[0] if m[1].lower() != "placeholder" else f'{m[1]}="{escape(change(unescape(m[2])))}"', s)

    for m in _SKIP.finditer(page):
        out += [one(page[at : m.start()]), tag(m[0]) if not m[1] else m[0]]
        at = m.end()
    return "".join([*out, one(page[at:])])


# --------------------------------------------------------------------------- room


def _measure(seq: Sequence, c: Clip) -> tuple[Any, EvalCtx] | None:
    from ..render.text import layout_text

    t = c.text
    if t is None or isinstance(t.size, (dict, str)) or isinstance(t.max_width, dict) or t.curve or t.path:
        return None
    ctx = EvalCtx(t=0, dur=c.duration, w=seq.width, h=seq.height)
    return layout_text(t, ctx), ctx


def room_for(seq: Sequence, c: Clip) -> int | None:
    """About how many characters fit in a text's place without shrinking it noticeably."""
    got = _measure(seq, c)
    if not got or not c.text:
        return None
    lay, ctx = got
    if not lay.clusters:
        return None
    n = len(c.text.text.replace("\n", ""))
    wide = num(c.text.max_width, ctx, seq.width) if c.text.max_width is not None else max(lay.w, seq.width * 0.9)
    used = sum(b.x1 - b.x0 for b in lay.lines)
    return max(n, int(n * wide * len(lay.lines) * 0.92 / max(1.0, used) * 1.12))


def settle(seq: Sequence, old: Clip, new: Clip) -> str | None:
    """Fit a translated text into the place of the original: same width, at most one line more where nothing stands around it."""
    was = _measure(seq, old)
    if was is None or new.text is None or old.text is None:
        return None
    lay, _ = was
    t = new.text
    lines = max(1, len(lay.lines))
    boxed = bool(old.group) or old.text.max_height is not None
    t.fit = True
    if t.max_width is None:
        t.max_width = round(max(lay.w, min(seq.width * 0.9, lay.w * 1.3)), 1)
    if t.max_height is None:
        t.max_height = round(lay.h * (1 if boxed else (lines + 1) / lines) + 2, 1)
    now = _measure(seq, new)
    if now is None:
        return None
    k = now[0].size / max(1.0, lay.size)
    scale = new.transform.scale if isinstance(new.transform.scale, (int, float)) else 1.0
    px = now[0].size * scale * 1080 / min(seq.width, seq.height)
    if k >= LEAST and (px >= 28 or k > 0.98):
        return None
    n = len(t.text)
    fits = int(n * (k / LEAST) ** (2 if len(now[0].lines) > 1 else 1))
    return f'too long: "{_cut(t.text)}" has {n} characters and is drawn at {k:.0%} of the original size; about {fits} fit'


# --------------------------------------------------------------------------- numbers and dates


def by_itself(s: str, a: str, b: str) -> str | None:
    """The other language's form of a text that needs no translator: a number, a price, a date, a link, a name of two letters."""
    t = s.strip()
    if a.split("-")[0] in locale.FORMS and b.split("-")[0] in locale.FORMS:
        d = locale.read_date(t, a)
        if d and d[1] == "day" and not re.match(r"\d{4}", t):
            return locale.numeric(d[0], b)
        n = locale.amount(t, a)
        if n and n.times == 1 and not n.unit and (n.money or _at_home(n, a)):
            got = locale.read_column([t], a)
            return locale.number(got.values[0] or 0.0, b, got.decimals, n.money, n.percent, sign=t[0] == "+")
    return s if not LETTERS.search(t) or KEEP.fullmatch(t) else None


def _at_home(n: locale.Amount, lang: str) -> bool:
    """Whether a bare number is written the way its language writes one: 10.30 in a Romanian film is a time or a version."""
    f = locale.form(lang)
    marks = set(re.sub(r"\d", "", n.body))
    if not marks and not n.percent or f.point not in n.reads or " " in marks and len(re.sub(r"\D", "", n.body)) > 8:  # 600 123 456 is a phone number
        return False
    return marks <= {f.point, " " if f.group.isspace() else f.group}


def figures(s: str) -> Counter[str]:
    """The numbers in a text by their digits, whatever separates them."""
    return Counter(re.sub(r"\D", "", m) for m in re.findall(r"\d(?:[\d.,\u00a0\u202f]*\d)?", s))


# --------------------------------------------------------------------------- files


def _scenes(doc: Project, s: Sequence) -> list[Sequence]:
    """The sequences nested in one, at any depth."""
    out: list[Sequence] = []
    todo = [s]
    while todo:
        for c in [c for t in todo.pop().tracks for c in t.clips]:
            q = doc.sequences.get(c.sequence or "")
            if q and q is not s and q not in out:
                out.append(q)
                todo.append(q)
    return out


def _originals(doc: Project, only: str | None) -> list[Sequence]:
    """The films to translate; one that is named comes with the scenes nested in it."""
    if only:
        s = doc.seq(only)
        if s.version_of:
            raise UserError(f"{s.id} is itself a language version of {s.version_of['sequence']}", f"sequence={s.version_of['sequence']!r}")
        return [s, *(q for q in _scenes(doc, s) if not q.version_of)]
    return [s for s in doc.sequences.values() if not s.version_of and s.end() > 0]


def _language(doc: Project, seqs: list[Sequence]) -> str:
    from ..ops.charts import spoken_here
    from ..ops.registry import Ed

    for s in seqs:
        for t in s.tracks:
            for c in t.clips:
                if c.asset and (got := (tx.load(doc, c.asset) or {}).get("lang")):
                    return str(got)
    return spoken_here(Ed(doc, seqs[0])) if seqs else "en"


def gather(doc: Project, only: str | None = None) -> tuple[list[Text], list[str]]:
    """Every text once per place, in the order of the film, and what cannot be reached."""
    found: list[Text] = []
    lost: list[str] = []
    copy = doc.model_copy(deep=True)
    for s in _originals(copy, only):
        def note(t: Text) -> str:
            found.append(t)
            return t.text

        w = Walk(copy, s, note)
        w.run()
        lost += w.out_of_reach
    return found, lost


@dataclass
class Known:
    """What earlier rounds left: translations by text, and which text stood where."""

    done: dict[str, tuple[str, str]] = field(default_factory=dict)  # key -> source, translation
    places: dict[str, str] = field(default_factory=dict)  # place -> key


def _known(doc: Project, lang: str, files: list[Path]) -> Known:
    out = Known()
    for s in doc.sequences.values():
        v = s.version_of or {}
        if v.get("lang") == lang:
            out.done |= {k: (q[0], q[1]) for k, q in v.get("texts", {}).items() if q[1]}
            out.places |= v.get("places", {})
    for f in sorted((f for f in files if f.exists()), key=lambda q: q.stat().st_mtime):
        try:
            rows = read_file(f)[1]
        except UserError:
            continue
        for r in rows:
            k = key(r["source"])
            if r.get("translation"):
                out.done[k] = (r["source"], r["translation"])
            out.places |= dict.fromkeys(r.get("places") or [], k)
    return out


def _names(doc: Project, folder: Path, lang: str) -> tuple[Path, Path]:
    return folder / f"{doc.id}.{lang}.json", folder / f"{doc.id}.{lang}.csv"


def write(doc: Project, folder: Path, langs: list[str], only: str | None = None, base: str | None = None) -> dict[str, Any]:
    """One file per language (JSON, and the same as CSV for a spreadsheet). Translations that exist already are kept."""
    if folder.suffix.lower() in (".json", ".csv"):
        raise UserError("Texts are written into a folder, one file per language", f'path="{folder.parent}"')
    langs = [q.strip() for q in ([langs] if isinstance(langs, str) else langs) if str(q).strip()]
    if not langs:
        raise UserError("Name the languages", 'options={"texts": ["en", "de"]}')
    seqs = _originals(doc, only)
    base = base or _language(doc, seqs)
    if same := [q for q in langs if q.lower() == base.lower()]:
        raise UserError(f"The film is in {same[0]!r} already", f'options={{"texts": [...], "from": "<its language>"}} if {same[0]!r} is wrong')
    found, lost = gather(doc, only)
    if not found:
        raise UserError("There is no text in this project", "Titles, captions, charts and pages with text are written out")
    groups: dict[str, list[Text]] = {}
    for t in found:
        groups.setdefault(key(t.text), []).append(t)
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    for lang in langs:
        files = _names(doc, folder, lang)
        old = _known(doc, lang, list(files))
        rows, new, changed = [], [], []
        for k, ts in groups.items():
            src = ts[0].text
            r: dict[str, Any] = {"id": k, "source": src, "translation": "", "state": "new"}
            before = next((old.places[t.place] for t in ts if t.place in old.places and old.places[t.place] != k), None)
            if k in old.done:
                r |= {"translation": old.done[k][1], "state": "done"}
            elif (heard := _said(doc, ts, lang)) is not None:
                r |= {"translation": heard, "state": "done"}
            elif (own := by_itself(src, base, lang)) is not None:
                r |= {"translation": own, "state": "auto"}
            elif before and before in old.done:
                r |= {"state": "changed", "earlier": {"source": old.done[before][0], "translation": old.done[before][1]}}
                changed.append(f'"{_cut(old.done[before][0])}" is now "{_cut(src)}"')
            else:
                new.append(_cut(src))
            if rooms := [t.room for t in ts if t.room]:
                r["room"] = min(rooms)
            r["where"] = "; ".join(dict.fromkeys(t.where for t in ts[:6])) + (f"; and {len(ts) - 6} more" if len(ts) > 6 else "")
            r["places"] = [t.place for t in ts]
            rows.append(r)
        gone = [{"source": s, "translation": t} for k, (s, t) in old.done.items() if k not in groups]
        head = {"project": doc.id, "language": lang, "from": base, "how": HOW, "texts": rows, **({"no_longer_in_the_film": gone} if gone else {})}
        files[0].write_text(json.dumps(head, ensure_ascii=False, indent=1), encoding="utf-8")
        with files[1].open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for r in rows:
                w.writerow([r["id"], r["source"], r["translation"], r["state"], r.get("room", ""), r["where"]])
        count = Counter(r["state"] for r in rows)
        report[lang] = {
            "json": str(files[0]), "csv": str(files[1]), "to_translate": count["new"] + count["changed"], **{k: count[k] for k in ("done", "auto") if count[k]},
            **({"changed": changed[:20]} if changed else {}), **({"new": new[:30] + ([f"and {len(new) - 30} more"] if len(new) > 30 else [])} if new and (count["done"] or len(new) <= 30) else {}), **({"dropped": len(gone)} if gone else {}),
        }  # fmt: skip
    return {
        "from": base, "texts": len(groups), "places": len(found), "languages": report, **({"not_reached": lost[:12]} if lost else {}),
        "next": f'fill in "translation" in the json or the csv, then interchange(action="import", path="{folder}", options={{"texts": true}})',
    }  # fmt: skip


def _said(doc: Project, ts: list[Text], lang: str) -> str | None:
    """Speech that was translated before with transcript_edit or translate_transcript."""
    for t in ts:
        m = re.search(r"/speech/([^/]+)/([\d.]+)$", t.place)
        if not m or not (got := tx.load(doc, m[1], lang)):
            continue
        lines = tx.text_lines((tx.load(doc, m[1]) or {"words": []})["words"])
        q = next((q for q in lines if abs(q["t0"] - float(m[2])) < 0.02), None)
        if q and (ws := [w["text"] for w in _between(got["words"], q["t0"], q["t1"])]) and key(" ".join(ws)) != key(t.text):  # the original words stand in where a translation was missing
            return " ".join(ws)
    return None


def _between(words: list[dict[str, Any]], a: float, b: float) -> list[dict[str, Any]]:
    return [w for w in words if a - 0.05 <= (w["t0"] + w["t1"]) / 2 <= b + 0.05]


def _spoken(have: dict[str, Any] | None, lines: list[tuple[float, float, str, bool]]) -> list[dict[str, Any]] | None:
    """A translated transcript with these lines put in. All others stay, and so does a line that says the same already or has no translation here. None: nothing is new."""
    words, new = list(have["words"]) if have else [], False
    for a, b, text, told in lines:
        old = _between(words, a, b)
        if old and (not told or key(" ".join(w["text"] for w in old)) == key(text)):
            continue
        words = [w for w in words if w not in old] + [w.model_dump(exclude_none=True) for w in _spread([Word(t0=a, t1=b, text=text)])]
        new = True
    return sorted(words, key=lambda w: w["t0"]) if new else None


def read_file(f: Path) -> tuple[str, list[dict[str, Any]]]:
    """Language and rows of a translated file."""
    from ..library.chart_data import read_text

    text = read_text(f)
    if f.suffix.lower() == ".json":
        try:
            d = json.loads(text)
        except json.JSONDecodeError as e:
            raise UserError(f"{f.name} is not valid JSON: {e}") from None
        if not isinstance(d, dict) or not isinstance(d.get("texts"), list):
            raise UserError(f"{f.name} is not a file of texts", 'interchange(action="export", path="<folder>", options={"texts":["en"]}) writes one')
        rows, lang = d["texts"], str(d.get("language") or "")
    else:
        head = text.splitlines()[0] if text.strip() else ""
        ch = max(",;\t", key=head.count)
        rows = [dict(r) for r in csv.DictReader(io.StringIO(text), delimiter=ch)]
        lang = ""
        if not rows or not {"source", "translation"} <= {str(k).strip().lower() for k in rows[0]}:
            raise UserError(f"{f.name} has no columns source and translation", f"Columns: {', '.join(COLUMNS)}")
        rows = [{str(k).strip().lower(): v or "" for k, v in r.items() if k} for r in rows]
    lang = lang or (f.stem.split(".")[-1] if "." in f.stem else "")
    if not re.fullmatch(r"[a-z]{2,3}(-[A-Za-z0-9]+)?", lang):
        raise UserError(f"{f.name} does not say its language", "Name it like film.en.csv")
    for r in rows:
        if not isinstance(r, dict) or "source" not in r:
            raise UserError(f"{f.name}: every text needs source and translation")
        r["translation"] = str(r.get("translation") or "").strip("\ufeff")
    return lang, rows


def _incoming(p: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """Translations per language. JSON and CSV of one language count together; where both say something, the later file wins."""
    if not p.exists():
        raise UserError(f"Nothing at {p}")
    files = [p] if p.is_file() else sorted((q for q in p.iterdir() if q.suffix.lower() in (".json", ".csv") and re.search(r"\.[a-z]{2,3}(-\w+)?$", q.stem)), key=lambda q: q.stat().st_mtime)
    if not files:
        raise UserError(f"No files of texts in {p}", "They are named like film.en.json or film.en.csv")
    out: dict[str, dict[str, tuple[str, str]]] = {}
    for f in files:
        lang, rows = read_file(f)
        mine = out.setdefault(lang, {})
        for r in rows:
            k = key(r["source"])
            if r["translation"].strip() or k not in mine:
                mine[k] = (r["source"], r["translation"])
    return out


# --------------------------------------------------------------------------- back into the film


def _stamp(s: Sequence) -> str:
    return hashlib.sha1(s.model_dump_json(exclude={"version_of", "name"}).encode()).hexdigest()[:16]


def read(st: Any, p: Path, only: str | None = None, into: str | None = None, replace: bool = False) -> dict[str, Any]:
    """Each language becomes a sequence of its own beside each original. into: change this sequence itself instead, for example a dubbed one."""
    incoming = _incoming(p)
    if into and len(incoming) > 1:
        raise UserError(f"{len(incoming)} languages cannot go into one sequence", "Name one file as path")
    made: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    problems: dict[str, list[str]] = {}
    kept: list[str] = []
    speech: dict[str, dict[str, list[tuple[float, float, str, bool]]]] = {}
    voices = False
    with st.edit(f"languages: {', '.join(incoming)}") as doc:
        for lang, words in incoming.items():
            before = _known(doc, lang, []).done  # what the file does not translate keeps the translation it has
            words = {**before, **{k: v for k, v in words.items() if v[1].strip() or k not in before}}
            todo = [doc.seq(into)] if into else _originals(doc, only)
            base = _language(doc, todo)
            names = {s.id: s.id if into else f"{s.id}-{lang}" for s in todo}
            for s in todo:
                old = doc.sequences.get(names[s.id]) if not into else None
                if old and not old.version_of:
                    raise UserError(f"There is a sequence {old.id!r} that is not a language version", "Rename or remove it, or put the texts into it with options.into")
                if old and old.version_of and not replace and _stamp(old) != old.version_of.get("stamp"):
                    kept.append(old.id)
                    continue
                w, gaps = _version(doc, s, names, lang, base, words, old, bool(into))
                missing.setdefault(lang, []).extend(q for q in gaps if q not in missing.get(lang, []))
                problems.setdefault(lang, []).extend(w.problems)
                for aid, lines in w.speech.items():
                    speech.setdefault(lang, {}).setdefault(aid, []).extend(lines)
                if into and (inner := _scenes(doc, s)):
                    problems[lang].append(f"{', '.join(q.id for q in inner)} inside {s.id} keeps its language: other films may show the same scene. Import without into makes versions of the scenes too")
                made.append({"sequence": w.seq.id, "language": lang, "of": s.id, **({"rebuilt": True} if old else {})})
                voices = voices or any(c.asset and tx.path_for(doc, c.asset).exists() for t in w.seq.tracks for c in t.clips if c.kind in ("video", "audio") and not c.audio.mute)
        if bad := tl.validate(doc):
            raise UserError(f"The language version is inconsistent: {'; '.join(bad[:3])}")
        for lang, files in speech.items():
            for aid, lines in files.items():
                have = tx.load(doc, aid, lang)
                if (ws := _spoken(have, lines)) is not None:
                    st.beside(tx.path_for(doc, aid, lang))
                    tx.save(doc, aid, {**(have or {}), "lang": lang, "words": ws}, lang)
        for s in doc.sequences.values():
            if s.version_of and s.id in {m["sequence"] for m in made}:
                s.version_of["stamp"] = _stamp(s)
    if not made and kept:
        raise UserError(f"{', '.join(kept)} was changed by hand after it was made, and making it again would lose that", 'options={"texts": true, "replace": true} makes it again; options={"texts": true, "into": "' + kept[0] + '"} only puts words in where the original ones still stand')
    return {
        "made": made, **({"missing": {k: [_cut(q) for q in v[:30]] for k, v in missing.items() if v}} if any(missing.values()) else {}), **({"look_at": {k: list(dict.fromkeys(v))[:30] for k, v in problems.items() if v}} if any(problems.values()) else {}),
        **({"left_alone": f"{', '.join(kept)}: changed by hand after it was made; replace=true makes it again"} if kept else {}), **({"speech": "the voice still speaks the original language: dub(project, to=..., plan_only=true) shows what another one costs"} if voices else {}),
        "next": 'view(sequence=...) of each, then export(versions="languages")',
    }  # fmt: skip


def _version(doc: Project, s: Sequence, names: dict[str, str], lang: str, base: str, words: dict[str, tuple[str, str]], old: Sequence | None, inside: bool) -> tuple[Walk, list[str]]:
    gaps: list[str] = []
    problems: list[str] = []
    places: dict[str, str] = {}
    before = _stamp(s)

    def say(t: Text) -> str:
        k = key(t.text)
        places[t.place.replace(f"{seq.id}/", f"{s.id}/", 1)] = k
        got = words.get(k, ("", ""))[1]
        if not got.strip():
            own = _said(doc, [t], lang) or by_itself(t.text, base, lang)
            if own is None:
                gaps.append(t.text)
                w.untold.add(t.place)
                return t.text
            return own
        if figures(t.text) != figures(got):
            problems.append(f'other numbers: "{_cut(t.text)}" became "{_cut(got)}"')
        if got.strip() != got and t.text.strip() == t.text:
            got = got.strip()
        return got

    if inside:
        seq = s
    else:
        seq = s.model_copy(deep=True)
        seq.id, seq.name = names[s.id], f"{s.name} ({lang})"
    w = Walk(doc, seq, say, lang)
    w.run()
    w.problems = [*w.problems, *dict.fromkeys(problems)]
    if inside:
        return w, list(dict.fromkeys(gaps))
    ids = dict((old.version_of or {}).get("ids", {})) if old else {}
    raw = seq.model_dump_json()
    fresh = {c.id: ids.get(c.id) or new_id("c") for t in seq.tracks for c in t.clips}  # the same clips keep the ids they had in the last round
    for a, b in fresh.items():
        raw = raw.replace(f'"{a}"', f'"{b}"')
    seq = Sequence.model_validate_json(raw)
    for t in seq.tracks:
        for c in t.clips:
            if c.sequence in names:
                c.sequence = names[c.sequence]
    seq.version_of = {"sequence": s.id, "lang": lang, "base": before, "ids": fresh, "texts": {k: list(words[k]) for k in dict.fromkeys(places.values()) if k in words and words[k][1]}, "places": places}
    doc.sequences[seq.id] = seq
    w.seq = seq
    return w, list(dict.fromkeys(gaps))


def review(doc: Project, seq: Sequence, add: Any) -> None:
    """What op check says about a language version."""
    v = seq.version_of
    if v and (s := doc.sequences.get(v["sequence"])) and _stamp(s) != v.get("base"):
        add("warning", f"{s.id} was changed after this {v['lang']} version was made from it", None, None, f'interchange(action="export", path=..., options={{"texts":["{v["lang"]}"]}}) names what is new; import it again')


def run(eng: Any, project: str, action: str, path: str, sequence: str | None, o: dict[str, Any]) -> dict[str, Any]:
    st = eng.store(project)
    p = Path(path).expanduser()
    known = {"export": {"texts", "from"}, "import": {"texts", "into", "replace"}}[action]
    if bad := set(o) - known:
        raise UserError(f"Unknown option {', '.join(sorted(map(repr, bad)))} for texts", f"Options: {', '.join(sorted(known))}")
    if action == "export":
        langs = o.get("texts")
        return write(st.doc, p, langs if isinstance(langs, (list, str)) else [], sequence, o.get("from"))  # type: ignore[arg-type]
    r = read(st, p, sequence, o.get("into"), bool(o.get("replace")))
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return r


def is_texts(action: str, path: str, o: dict[str, Any]) -> bool:
    """Whether a call of interchange is about texts: it says so, or the file does."""
    if o.get("texts"):
        return True
    p = Path(path).expanduser()
    if action != "import" or p.suffix.lower() not in (".json", ".csv") or not p.is_file():
        return False
    try:
        read_file(p)
        return True
    except UserError:
        return p.suffix.lower() == ".json"

