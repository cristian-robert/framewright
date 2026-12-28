"""Rows for charts: from the call, a .csv or a .json file, with column names, and with numbers in any notation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import locale
from ..core.errors import UserError
from ..core.model import ChartSpec

SHAPES = 'data is a .csv or .json path, {"Mon":12,"Tue":15}, [["Mon",12],["Tue",15]] or [{"day":"Mon","orders":12}, ...]'
MOST = 5000  # rows; a film shows a few dozen at best


@dataclass
class Table:
    columns: list[str]
    rows: list[list[Any]]
    formats: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def read_text(p: Path) -> str:
    """Spreadsheets save UTF-8, UTF-16 or, on Romanian Windows, cp1250."""
    b = p.read_bytes()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16")
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        return b.decode("cp1250", "replace").translate(str.maketrans("şţŞŢ", "șțȘȚ"))  # that page has only the letters with a cedilla


def stamp(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()[:16]


def _valued(q: Any, among: bool) -> bool:
    """Whether a cell of a first row is a value and not the name of a column. among: the rows below hold written values too, "3 km" and not 3."""
    if locale.blank(q) or isinstance(q, (int, float)):
        return True
    a = locale.amount(str(q))
    return bool(a and (among or not a.unit)) or bool(re.match(r"\s*[~≈<>±]\s*\d", str(q)))


def _is_header(rows: list[list[Any]]) -> bool:
    """Whether the first row names the columns: with words, or with years over other numbers."""
    first, rest = rows[0], rows[1:]
    said = [q for q in first[1:] if not locale.blank(q)]
    if not rest or not said or not (first[0] is None or isinstance(first[0], str)):
        return False
    if _years(said):
        return (all(isinstance(q, str) for q in said) or len(said) > 1) and not any(_years([q for q in r[1:] if not locale.blank(q)]) for r in rest)
    return not all(_valued(q, any(isinstance(v, str) for r in rest for v in r[1:])) for q in said)


def _csv(text: str, name: str) -> tuple[list[str], list[list[Any]], bool]:
    lines = [q for q in text.splitlines() if q.strip()]
    if len(lines) < 2:
        raise UserError(f"{name} has no rows under its header line")

    def cut(ch: str) -> list[list[str]]:
        return [r for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=ch) if any(q.strip() for q in r)]

    def even(ch: str) -> tuple[bool, int]:
        n = [len(r) for r in cut(ch)[:50]]
        return min(n) == max(n) and n[0] > 1, n[0]

    ch = max(";\t,|", key=even)
    got = [[q.strip() for q in r] for r in cut(ch)]
    said = [q for q in got[0][1:] if q]
    named = not said or _years(said) or not all(_valued(q, True) for q in said)  # a file nearly always names its columns
    head = [q or (f"column {i + 1}" if i else "name") for i, q in enumerate(got[0])] if named else _heads(len(got[0]))
    if not named:
        got = [head, *got]
    long = next((i for i, r in enumerate(got[1:], 2) if len(r) > len(head)), None)
    if long:
        raise UserError(f"{name}, line {long}: {len(got[long - 1])} fields under {len(head)} column names", f"Fields are separated by {ch!r}. Put quotes around a field that holds one")
    return head, [r + [""] * (len(head) - len(r)) for r in got[1:]], named


def _heads(n: int) -> list[str]:
    return ["name", *(["value"] if n == 2 else [f"value {i}" for i in range(1, n)])]


def _json(v: Any, name: str) -> tuple[list[str], list[list[Any]], bool]:
    """Column names, rows, and whether the data itself names its columns: if not, the first one holds the names of the rows."""
    if isinstance(v, dict) and len(v) == 1 and isinstance(next(iter(v.values())), list):  # {"items": [...]}
        v = next(iter(v.values()))
    if isinstance(v, dict) and isinstance(v.get("columns"), list) and isinstance(v.get("rows"), list):
        n = len(v["columns"])
        for i, r in enumerate(v["rows"], 1):
            if not isinstance(r, (list, tuple)) or len(r) > n:
                raise UserError(f"{name}, row {i}: {r!r} does not fit under {n} columns", f"Columns: {', '.join(map(str, v['columns']))}")
        return [str(c) for c in v["columns"]], [[*r, *[None] * (n - len(r))] for r in v["rows"]], True
    if isinstance(v, dict) and v and all(isinstance(q, dict) for q in v.values()):  # {"Mon": {"orders": 1}}
        cols = list(dict.fromkeys(k for q in v.values() for k in q))
        return ["name", *map(str, cols)], [[str(k), *[q.get(c) for c in cols]] for k, q in v.items()], False
    if isinstance(v, dict) and v and not any(isinstance(q, (list, dict)) for q in v.values()):
        return ["name", "value"], [[str(k), q] for k, q in v.items()], False
    if isinstance(v, list) and v and all(isinstance(q, dict) for q in v):
        cols = list(dict.fromkeys(k for q in v for k in q))
        return [str(c) for c in cols], [[q.get(c) for c in cols] for q in v], True
    if isinstance(v, list) and v and all(isinstance(q, list) for q in v):
        n = max(len(q) for q in v)
        if n < 2:
            raise UserError(f"{name}: every row needs a name and a number", SHAPES)
        rows = [list(q) + [None] * (n - len(q)) for q in v]
        if len(v[0]) == n and _is_header(rows):
            return [str(q) if q not in (None, "") else f"column {i + 1}" if i else "name" for i, q in enumerate(rows[0])], rows[1:], True
        return _heads(n), rows, False
    if isinstance(v, list) and v and not any(isinstance(q, (list, dict)) for q in v):  # plain values, or "Mon=12"
        if all(isinstance(q, str) and "=" in q for q in v):
            return ["name", "value"], [[p.strip() for p in q.rsplit("=", 1)] for q in v], False
        return ["name", "value"], [[str(i + 1), q] for i, q in enumerate(v)], False
    raise UserError(f"{name} does not hold rows", SHAPES)


def _pick(columns: list[str], want: str) -> str:
    hit = next((c for c in columns if c == want), None) or next((c for c in columns if c.strip().lower() == str(want).strip().lower()), None)
    if hit is None:
        raise UserError(f"No column {want!r}", f"Columns: {', '.join(columns)}")
    return hit


# --------------------------------------------------------------------------- what a column holds

NAMES = re.compile(r"(?i)name|names|nume|label|labels|bezeichnung")
YEARS = re.compile(r"(?i)\b(year|an|anul|jahr|année|año|anno)\b")
MOMENTS = re.compile(r"(?i)\b(date|data|datum|day|days|zi|ziua|zile|tag|week|weeks|săptămâna|săptămână|saptamana|sapt|woche|kw|month|months|luna|lună|luni|monat|quarter|trimestru|trimestrul|quartal|hour|ora|oră|stunde)\b")
DATES = re.compile(r"(?i)\b(date|data|datum|zi|ziua|day|tag)\b")
_CODE = r"(id|iban|cod|code|sku|ean|gtin|isbn|barcode|cui|cif|cnp|plz|zip|zipcode|postcode|postleitzahl|awb|imei)"
CODES = re.compile(rf"(?i)\s*({_CODE}\b\W*(\w+\W*)?|(\w+\W+)?{_CODE}|(nr|no|#)\.?\s*(crt\.?)?)\s*")  # "order id", "cod produs", "Nr. crt."; not "promo code uses"
PHONES = re.compile(r"(?i)\b(phone|telephone|telefon|tel|fax|mobil|mobile|handy)\b")


def _years(cells: list[Any]) -> bool:
    return bool(cells) and all((isinstance(q, int) and not isinstance(q, bool) or isinstance(q, str) and re.fullmatch(r"\s*\d{4}\s*", q)) and 1900 <= int(q) <= 2100 for q in cells)


@dataclass
class Column:
    """What the cells of a column are: numbers that can be drawn, or words, dates, years and codes, which stay as they are written."""

    kind: str  # number | mixed (numbers and cells that cannot be read) | words | date | year | code | empty
    found: locale.Found
    dates: locale.Dates | None = None


def _column(name: str, cells: list[Any], lang: str, decimal: str | None) -> Column:
    said = [q for q in cells if not locale.blank(q)]
    f = locale.read_column(cells, lang, decimal)
    if not said:
        return Column("empty", f)
    if (d := locale.read_dates(cells, lang)) and len(d.days) == len(cells):
        return Column("date", f, d)
    texts = [str(q).strip() for q in said]
    whole = all(re.fullmatch(r"\d+", q) for q in texts)
    if _years(said) and (YEARS.search(name) or (len(said) > 2 and len({int(b) - int(a) for a, b in zip(said, said[1:])} & {1, -1}) == 1 and abs(int(said[-1]) - int(said[0])) == len(said) - 1)):
        return Column("year", f)
    if whole and (CODES.fullmatch(name) or PHONES.search(name) and all(len(q) > 8 for q in texts)) or re.search(r"(?i)\b(version|versiun)", name):
        return Column("code", f)
    if DATES.search(name) and all(re.fullmatch(r"(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.?", q) for q in texts):  # 24.12, a day without its year
        return Column("words", f)
    good = len(said) - len(f.bad)
    if not f.bad:
        return Column("number", f)
    read = [q if isinstance(q, (int, float)) else locale.amount(str(q), lang) for q in said]
    if None not in read and any(isinstance(q, locale.Amount) and (q.money or q.percent) for q in read):  # lei and euro in one column
        return Column("mixed", f)
    coded = all(re.fullmatch(r"[\d.]+", q) for q in texts) and any(re.fullmatch(r"0\d+|\d+(\.\d+){2,}", q) for q in texts)  # 010101 among 400123, 1.2.3 among 1.3
    return Column("mixed" if good > len(f.bad) and not coded else "words", f)


SAID = {"words": "words", "date": "dates", "year": "years", "code": "codes", "mixed": "numbers and words"}


def _refuse(name: str, c: str, col: Column, names: list[str], cells: list[Any]) -> UserError:
    if not col.found.bad:
        return UserError(f"{name}, column {c!r} holds {SAID.get(col.kind, 'no numbers')}, not amounts", "Choose the numbers with values=[...]")
    i, why = col.found.bad[0]
    more = f", and {len(col.found.bad) - 1} more like it" if len(col.found.bad) > 1 else ""
    return UserError(
        f"{name}, column {c!r}, row {i + 1} ({names[i]}): {cells[i]!r} {why}{more}",
        'Write such a cell as a plain number (1299.5, "1.299,50 lei", "12%"), or leave it empty or "n.a." when there is none: it is then shown as missing. All numbers of a column have the same unit',
    )


def _label(columns: list[str], kinds: dict[str, Column], named: bool) -> str:
    """The column that names the rows: dates, else words, else years or other moments, else the first one."""
    if not named or NAMES.fullmatch(columns[0].strip()):
        return columns[0]
    for kind in ("date", "words"):
        if hit := next((c for c in columns if kinds[c].kind == kind), None):
            return hit
    if hit := next((c for c in columns if kinds[c].kind == "year"), None):
        return hit
    if kinds[columns[0]].kind == "mixed":  # sizes: 36, 38, XL
        return columns[0]
    return next((c for c in columns if kinds[c].kind == "number" and MOMENTS.search(c)), None) or next((c for c in columns if kinds[c].kind != "empty"), columns[0])


def _moments(kind: Column, cells: list[Any]) -> list[Any] | None:
    """What the rows can be put in order by."""
    if kind.kind == "date" and kind.dates:
        return list(kind.dates.days)
    return [None if locale.blank(q) else int(q) for q in cells] if kind.kind == "year" else None


_COUNTED = re.compile(r"(?i)(w|wk|week|s|s[ăa]pt\w*|kw|woche|q|t|trim\w*|quarter|quartal|luna|month|monat|day|ziua|zi|tag)?[\W_]*")


def _backwards(names: list[str]) -> bool:
    """w52, w51, w50"""
    got = [re.fullmatch(r"(\D*)(\d{1,3})(\D*)", q) for q in names]
    if len(got) < 2 or not all(got):
        return False
    return len({(m[1], m[3]) for m in got if m}) == 1 and bool(got[0] and _COUNTED.fullmatch(got[0][1])) and all(int(a[2]) - int(b[2]) == 1 for a, b in zip(got, got[1:]) if a and b)


def table(data: Any, label: str | None = None, values: str | list[str] | None = None, last: int | None = None, decimal: str | None = None, lang: str = "en", words: bool = False) -> Table:
    """One column of names and the number columns, the oldest row first. words: for a table; every column is kept, in the order of the file, and what is no amount stays as it is written."""
    if decimal not in (None, ".", ","):
        raise UserError('decimal is "." or ","')
    name = "data"
    if isinstance(data, (str, Path)):
        p = Path(data).expanduser()
        name = p.name
        if not p.is_file():
            raise UserError(f"No file {p}", SHAPES)
        if p.suffix.lower() == ".json":
            try:
                raw = json.loads(read_text(p))
            except json.JSONDecodeError as e:
                raise UserError(f"{name} is not valid JSON: {e}") from None
            columns, rows, named = _json(raw, name)
        elif p.suffix.lower() in (".csv", ".tsv", ".txt"):
            columns, rows, named = _csv(read_text(p), name)
        else:
            raise UserError(f"{name}: only .csv and .json can be read", "Save the spreadsheet as CSV")
    else:
        columns, rows, named = _json([data] if isinstance(data, (int, float)) else data, name)
    if len(rows) > MOST:
        raise UserError(f"{name} has {len(rows)} rows", f"Take part of them: last=30, or a file with fewer. At most {MOST}")
    if len(set(columns)) < len(columns):
        twice = next(c for c in columns if columns.count(c) > 1)
        raise UserError(f"{name} has two columns named {twice!r}", "Give each column its own name")
    rows = [[None if isinstance(q, str) and not q.strip() else q for q in r] for r in rows]
    rows = [r for r in rows if any(q is not None for q in r)]
    if last is not None and last < 1:
        raise UserError("last is the number of rows to keep, counted from the newest, 1 or more")
    if not rows:
        raise UserError(f"{name} has no rows")
    look = lambda rs: {c: _column(c, [r[i] for r in rs], lang, decimal) for i, c in enumerate(columns)}  # noqa: E731
    kinds, notes = look(rows), []
    own = label is None
    label = _label(columns, kinds, named) if label is None else _pick(columns, label)
    at = columns.index(label)
    if isinstance(data, (str, Path)) and not named and Path(data).suffix.lower() != ".json":
        notes.append(f"{name} has no line with the names of its columns; its first line was read as data")
    if own and kinds[label].kind == "mixed":
        i, _ = kinds[label].found.bad[0]
        notes.append(f"the names of the rows come from {label!r}, because {rows[i][at]!r} in it is not a number; label=... names another column")
    rows, kinds[label] = _in_time(rows, at, kinds[label], last, words, notes)
    kinds = {**look(rows), label: kinds[label]}  # the rows are fewer now, or in another order
    names = [_name(r[at]) for r in rows]
    if kinds[label].dates and kinds[label].dates.guess:
        notes.append(f"{label}: {kinds[label].dates.guess}")
    want = _wanted(columns, label, values, kinds, words, name, names, rows, notes)
    out = Table([label, *want], [[q] for q in names], notes=notes)
    for c in want:
        cells, f = [r[columns.index(c)] for r in rows], kinds[c].found
        if words and kinds[c].kind != "number":
            for i, v in enumerate(cells):
                out.rows[i].append("" if v is None else _name(v))
            if kinds[c].kind == "mixed":
                notes.append(f"{c} is shown as it is written: {cells[f.bad[0][0]]!r} {f.bad[0][1]}")
            continue
        for i, n in enumerate(f.values):
            out.rows[i].append(int(n) if n is not None and n.is_integer() else n)
        out.formats[c] = {k: v for k, v in (("decimals", f.decimals), ("money", f.money), ("percent", f.percent), ("unit", f.unit)) if v}
        notes += [f"{c}: {q}" for q in ([f"{f.guess}; decimal=\",\" or \".\" says otherwise"] if f.guess else []) + f.notes]
    if any(all(q is None for q in r[1:]) for r in out.rows):
        notes.append(f"rows without a number: {', '.join(r[0] for r in out.rows if all(q is None for q in r[1:]))}")
    if twice := next((q for q in names if q and names.count(q) > 1), None):
        notes.append(f"{names.count(twice)} rows are called {twice!r}")
    return out


def _name(v: Any) -> str:
    return "" if v is None else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def _in_time(rows: list[list[Any]], at: int, kind: Column, last: int | None, words: bool, notes: list[str]) -> tuple[list[list[Any]], Column]:
    """The oldest row first, so that the last one is the newest whatever order the file has, and of these the ``last`` ones."""
    when = _moments(kind, [r[at] for r in rows])
    order = list(range(len(rows)))
    if when and None not in when and when != sorted(when):
        order.sort(key=lambda i: when[i])
        if not words:
            notes.append("the rows were not in the order of time; the oldest now comes first")
    elif not when and _backwards([_name(r[at]) for r in rows]):
        notes.append(f"the rows run backwards, from {rows[0][at]} to {rows[-1][at]}, and the last one counts as the newest; give the oldest first if that is wrong")
    if last is not None:
        order = order[-last:]
    if words:  # a table may well begin with the newest
        order.sort()
    days = kind.dates
    if days and kind.kind == "date":  # 03/04/2026 would change its month in another language
        rows = [[*r[:at], d.isoformat(), *r[at + 1 :]] if d and locale.swaps(str(r[at])) else r for r, d in zip(rows, days.days)]
        days = locale.Dates([days.days[i] for i in order], days.fine, days.guess)
    return [rows[i] for i in order], Column(kind.kind, kind.found, days)


def _wanted(columns: list[str], label: str, values: str | list[str] | None, kinds: dict[str, Column], words: bool, name: str, names: list[str], rows: list[list[Any]], notes: list[str]) -> list[str]:
    """The columns that are drawn. One that was meant to hold numbers and cannot be read is refused; others that are left out are named."""
    cells = lambda c: [r[columns.index(c)] for r in rows]  # noqa: E731
    if values:
        want = [_pick(columns, v) for v in ([values] if isinstance(values, str) else values)]
        for c in want:
            if not words and (kinds[c].found.bad or kinds[c].kind == "date"):
                raise _refuse(name, c, kinds[c], names, cells(c))
        return want
    rest = [c for c in columns if c != label and kinds[c].kind != "empty"]
    if words:
        want = rest
    else:
        for c in rest:
            if kinds[c].kind == "mixed":
                raise _refuse(name, c, kinds[c], names, cells(c))
        want = [c for c in rest if kinds[c].kind == "number"]
        if len(rest) == 1 and kinds[rest[0]].kind == "year" and not YEARS.search(rest[0]):
            want = rest
        if want and (out := [f"{c!r} ({SAID[kinds[c].kind]})" for c in rest if c not in want]):
            notes.append(f"not shown: {', '.join(out)}; values=[...] chooses the columns")
    if not want:
        if odd := next((c for c in rest if kinds[c].found.bad and any(re.match(r"\s*[~≈<>±+\-−(]?\s*\D?\d", str(q)) for q in cells(c) if q is not None)), None):
            raise _refuse(name, odd, kinds[odd], names, cells(odd))
        raise UserError(f"{name} has no column of numbers beside {label!r}", f"Columns: {', '.join(columns)}" + (f". values={rest[0]!r} shows its {SAID[kinds[rest[0]].kind]} as numbers" if rest and kinds[rest[0]].kind in ("year", "code") else ""))
    return want


def fill(spec: ChartSpec, t: Table) -> None:
    """New rows in a chart. What was decided about its look and its number format stays."""
    spec.columns, spec.rows, spec.formats = t.columns, t.rows, t.formats


def reread(spec: ChartSpec) -> tuple[Table, str]:
    """The rows of a chart's file as it is now, out of the same columns, and the file's stamp."""
    f = spec.file or {}
    p = Path(f.get("path", ""))
    if not p.is_file():
        raise UserError(f"The chart's file is gone: {p}", 'Give the numbers again: {"op":"chart","clip":"...","data":...}')
    return table(p, f.get("label") or (spec.columns or [None])[0], f.get("values") or spec.columns[1:] or None, f.get("last"), f.get("decimal"), f.get("lang") or spec.lang, spec.type == "table"), stamp(p)


def stale(spec: ChartSpec) -> str | None:
    """Why the chart no longer says what its file says, or None."""
    f = spec.file
    if not f:
        return None
    p = Path(f["path"])
    if not p.is_file():
        return f"its file {p.name} is gone"
    if stamp(p) == f.get("stamp"):
        return None
    try:
        t, _ = reread(spec)
    except UserError as e:
        return f"{p.name} changed and can no longer be read: {e.message}"
    if t.rows != spec.rows or t.columns != spec.columns:
        return f"{p.name} has other numbers now"
    return f"{p.name} counts in something else now: {', '.join(new)}" if (new := _counts(spec.formats, t.formats)) else None


def _counts(old: dict[str, dict[str, Any]], new: dict[str, dict[str, Any]]) -> list[str]:
    """Columns whose currency or unit differs."""
    what = lambda f: f.get("money") or ("%" if f.get("percent") else f.get("unit")) or "plain numbers"  # noqa: E731
    return [f"{c}: {what(old[c])} > {what(f)}" for c, f in new.items() if c in old and what(old[c]) != what(f)]


def changes(old: ChartSpec, new: ChartSpec) -> list[str]:
    """What differs between two states of the same chart, value by value."""
    a, b = ({(str(r[0]), c): v for r in s.rows for c, v in zip(s.columns[1:], r[1:])} for s in (old, new))
    one = len(new.columns) == 2
    out = [f"{r}{'' if one else f' {c}'}: {'new' if (r, c) not in a else a[r, c]} > {v}" for (r, c), v in b.items() if a.get((r, c), ...) != v]
    out += [f"{r}{'' if one else f' {c}'}: {v} > gone" for (r, c), v in a.items() if (r, c) not in b]
    return out + _counts(old.formats, new.formats)
