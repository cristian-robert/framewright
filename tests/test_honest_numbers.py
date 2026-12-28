"""A chart shows its data or says why it cannot: how people write numbers in Romanian, English and German, and everything with digits in it that is no amount."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from framewright.core import locale
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import ChartSpec
from framewright.library import chart_data as cd
from framewright.render import charts as rc

TEXT, NONE = "text", None

CELLS = {
    "ro": [
        ("1.299,50 lei", 1299.5), ("1.299 lei", 1299), ("12.50 lei", 12.5), ("25 de lei", 25), ("1299,5 RON", 1299.5), ("-3,2", -3.2), ("−3,2", -3.2), ("12,5%", 12.5), ("12 la sută", 12), ("500 mii", 5e5), ("500 de mii", 5e5),
        ("2 milioane", 2e6), ("1,2 mil. lei", 1.2e6), ("1,2 milioane de lei", 1.2e6), ("800mii lei", 8e5), ("2 mld. €", 2e9), ("1,5 miliarde", 1.5e9), ("12 500", 12500), ("0,5", 0.5), ("120 mp", 120), ("5 comenzi", 5), ("3 zile", 3), ("12 lei/lună", 12),
        ("n.a.", NONE), ("–", NONE), ("lipsă", NONE), ("0740 123 456", TEXT), ("0740123456", TEXT), ("+40 740 123 456", TEXT), ("021.123.4567", TEXT), ("RO49AAAA1B31007593840000", TEXT), ("RO12345678", TEXT), ("1960229123456", TEXT), ("010101", TEXT),
        ("24.12.2026", TEXT), ("24.12.26", TEXT), ("24 dec.", TEXT), ("12 ian. 2026", TEXT), ("10–20", TEXT), ("~100", TEXT), ("140*", TEXT), ("Produs 4", TEXT), ("2024 2025", TEXT),
    ],
    "en": [
        ("1,299.50", 1299.5), ("$1,299", 1299), ("€1,299.50", 1299.5), ("-€5", -5), ("€ -5", -5), ("(1,250.00)", -1250), ("$1.2M", 1.2e6), ("$3m", 3e6), ("3 m", 3), ("3m", 3), ("12K", 12000), ("3.4M", 3.4e6), ("1.2 million", 1.2e6), ("900,000", 9e5),
        ("1.5bn", 1.5e9), ("5%", 5), (".5", 0.5), ("0.125", 0.125), ("12GB", 12), ("120 m2", 120), ("12 orders", 12), ("1,234,567", 1234567), ("4.07E+10", 4.07e10), ("US$ 5", 5), ("+7", 7), ("N/A", NONE), ("-", NONE), ("tbd", NONE),
        ("1.2.3", TEXT), ("v2.1", TEXT), ("Q4", TEXT), ("12A", TEXT), ("1st", TEXT), ("3XL", TEXT), ("12:30", TEXT), ("16:9", TEXT), ("1/2", TEXT), ("3-5", TEXT), ("+44 20 7946 0958", TEXT), ("020 7946 0958", TEXT), ("555 123 4567", TEXT), ("SW1A 1AA", TEXT),
        ("GB29 NWBK 6016 1331", TEXT), ("24 Dec", TEXT), ("12/24/2026", TEXT), ("2026-12-24", TEXT), ("SKU-1204", TEXT), ("#1204", TEXT), ("5941234567890", TEXT), ("1,00,000", TEXT), ("10,000+", TEXT), ("007", TEXT),
    ],
    "de": [
        ("1.299,50 €", 1299.5), ("1.299,- €", 1299), ("1.299,– €", 1299), ("3,4 Mio. €", 3.4e6), ("5 Tsd.", 5000), ("2,5 Milliarden Euro", 2.5e9), ("2 Mrd.", 2e9), ("1 Billion", 1e12), ("12,5 %", 12.5), ("7 Tage", 7), ("1'299.50", 1299.5), ("k. A.", NONE), ("fehlt", NONE),
        ("D-80331", TEXT), ("080331", TEXT), ("030 12345678", TEXT), ("089/1234567", TEXT), ("DE89 3704 0044 0532 0130 00", TEXT), ("30. Mai", TEXT), ("24.12.", TEXT), ("KW 51", TEXT), ("1.", TEXT),
    ],
}  # fmt: skip


@pytest.mark.parametrize(("lang", "cell", "want"), [(k, c, w) for k, rows in CELLS.items() for c, w in rows])
def test_what_a_written_cell_means(lang, cell, want):
    f = locale.read_column([cell], lang)
    got = TEXT if f.bad else f.values[0]
    assert got == want if want in (TEXT, NONE) else got == pytest.approx(want), (cell, got)
    if want not in (TEXT, NONE):  # and what we write ourselves is read back
        assert locale.read_numbers([locale.number(want, lang, 2)], lang).values == [pytest.approx(want, abs=0.01)]


def test_there_are_enough_of_them():
    assert sum(map(len, CELLS.values())) >= 110 and all(sum(w == TEXT for _, w in rows) >= 9 for rows in CELLS.values())


@pytest.mark.parametrize(("cells", "lang", "why"), [
    (["12.5", "3,5"], "en", "does not mark decimals"), (["1.299", "1,450"], "en", "another separator"), (["12%", "0.15"], "en", "has no %"), (["1200 lei", "340 EUR", "5 lei"], "ro", "is in EUR"), (["5 km", "3 kg"], "en", "is in kg"),
    (["12", "abc"], "en", "is not a number"), (["12.5"], "en", None),
])  # fmt: skip
def test_a_column_is_one_kind_of_number(cells, lang, why):
    f = locale.read_column(cells, lang)
    assert (why in f.bad[0][1]) if why else not f.bad
    assert (locale.read_numbers(cells, lang) is None) == bool(why)


def test_what_was_open_is_said():
    assert locale.read_column(["1.299 lei", "15 lei"], "en").values == [1299, 15] and "1.299 was read as 1299" in locale.read_column(["1.299 lei"], "en").guess  # nobody writes three decimals of money
    f = locale.read_column(["100 lei", "200", "0"], "ro")
    assert f.values == [100, 200, 0] and f.money == "RON" and "1 of 2 numbers do not say lei" in f.notes[0]
    assert locale.read_column(["1 zi", "3 zile", "5 zile"], "ro").unit == "zile" and locale.read_column(["25 de comenzi", "5 comenzi"], "ro").unit == "comenzi"
    assert locale.read_column(["12,5"], "en", ".").bad and locale.read_column(["1,299"], "ro", ".").values == [1299]


# --------------------------------------------------------------------------- dates


def test_day_or_month_first_is_decided_for_the_whole_column():
    iso = lambda cells, lang: [d.isoformat() for d in locale.read_dates(cells, lang).days]  # noqa: E731
    assert iso(["10/12/2026", "13/12/2026"], "en") == ["2026-12-10", "2026-12-13"] and iso(["12/10/2026", "12/13/2026"], "ro") == ["2026-12-10", "2026-12-13"]
    d = locale.read_dates(["10/12/2026", "11/12/2026"], "en")
    assert d.days[0].month == 10 and "10/12/2026 was read as 12 October" in d.guess
    assert not locale.read_dates(["13/12/2026", "10/12/2026"], "en").guess and not locale.read_dates(["12/12/2026"], "en").guess and not locale.read_dates(["24.12.2026"], "en").guess
    assert locale.read_dates(["13/12/2026", "12/13/2026"], "en") is None and locale.read_dates(["", "n.a."], "en") is None and locale.read_dates(["2026.12"], "en") is None


def test_dates_keep_their_day_in_another_language():
    t = cd.table([["day", "n"], ["10/12/2026", 1], ["13/12/2026", 2]], lang="en")
    assert [r[0] for r in t.rows] == ["2026-12-10", "2026-12-13"] and not t.notes
    s = ChartSpec(type="line", lang="en")
    cd.fill(s, t)
    assert rc.data_of(s).shown == ["Dec 10", "Dec 13"] and rc.find(rc.data_of(s), "13/12/2026") == 1 and rc.find(rc.data_of(s), "Dec 10") == 0


# --------------------------------------------------------------------------- columns


def rows(text, tmp_path, **k):
    f = tmp_path / "t.csv"
    f.write_text(text)
    return cd.table(str(f), **k)


def test_a_missing_number_never_makes_the_years_the_data(tmp_path):
    t = rows("year,revenue,cost\n2023,n.a.,10\n2024,120,20\n2025,140,30\n", tmp_path)
    assert t.columns == ["year", "revenue", "cost"] and t.rows[0] == ["2023", None, 10]
    for bad in ("~100", "140*", "many"):
        with pytest.raises(UserError, match=r"column 'revenue', row 1 \(2023\)"):
            rows(f"year,revenue\n2023,{bad}\n2024,120\n2025,140\n", tmp_path)
    assert rows("orders,year\n120,2023\n140,2024\n", tmp_path).rows == [["2023", 120], ["2024", 140]]
    t = rows("month,year,orders\nJan,2025,10\nFeb,2025,12\n", tmp_path)
    assert t.columns == ["month", "orders"] and "'year' (years)" in t.notes[0]


def test_the_empty_the_coded_and_the_other_columns(tmp_path):
    t = rows("product,orders,\nA,12,\nB,15,\n", tmp_path)
    assert t.rows == [["A", 12], ["B", 15]] and not t.notes
    t = rows("id,shop,phone,plz,orders\n1,Iași,0740 123 456,80331,12\n2,Cluj,0740 123 457,80333,15\n", tmp_path)
    assert t.columns == ["shop", "orders"] and all(q in t.notes[0] for q in ("'id' (codes)", "'phone' (words)", "'plz' (codes)"))
    with pytest.raises(UserError, match="'340 EUR' is in EUR"):
        rows("day,orders,revenue\nMon,12,1200 lei\nTue,15,340 EUR\n", tmp_path)
    t = rows("size,orders\n36,12\n38,15\nXL,9\n", tmp_path)
    assert [r[0] for r in t.rows] == ["36", "38", "XL"] and "'XL' in it is not a number" in t.notes[0]
    assert rows("start,end,n\n01.12.2026,07.12.2026,10\n08.12.2026,14.12.2026,12\n", tmp_path, lang="ro").columns == ["start", "n"]
    assert cd.table({"Ana": 2010, "Ion": 2012}).rows == [["Ana", 2010], ["Ion", 2012]] and cd.table({"120": 2023, "140": 2024}).rows == [["120", 2023], ["140", 2024]]


def test_a_table_leaves_text_as_text(tmp_path):
    t = rows("app,version,year,phone,code,revenue\nA,1.2.3,2024,0740 123 456,010101,\"1.299,50 lei\"\nB,1.2.10,2025,0740 123 457,400123,n.a.\n", tmp_path, words=True, lang="ro")
    assert t.rows == [["A", "1.2.3", "2024", "0740 123 456", "010101", 1299.5], ["B", "1.2.10", "2025", "0740 123 457", "400123", None]]
    t = rows("shop,n\nA,12\nB,~15\nC,9\n", tmp_path, words=True)
    assert [r[1] for r in t.rows] == ["12", "~15", "9"] and "'~15' is not a number" in t.notes[0]


def test_the_first_row_is_a_header_only_when_it_is_one(tmp_path):
    t = cd.table([["Mon", "-"], ["Tue", 12], ["Wed", 13]])
    assert t.rows == [["Mon", None], ["Tue", 12], ["Wed", 13]] and cd.table([["Mon", "12"], ["Tue", 15]]).rows[0] == ["Mon", 12] and cd.table([["Mon", "3 km"], ["Tue", "5 km"]]).rows[0] == ["Mon", 3]
    t = cd.table([["", "2023", "2024"], ["Sales", "12", "15"], ["Cost", "5", "6"]])
    assert t.columns == ["name", "2023", "2024"] and t.rows == [["Sales", 12, 15], ["Cost", 5, 6]]
    assert cd.table([["plan", "7 days", "30 days"], ["A", 1, 2]]).columns == ["plan", "7 days", "30 days"]
    t = rows("Mon,12\nTue,15\n", tmp_path)
    assert t.rows == [["Mon", 12], ["Tue", 15]] and "no line with the names" in t.notes[0]
    assert cd.table({"columns": ["d", "a", "b"], "rows": [["x", 1], ["y", 2, 3]]}).rows == [["x", 1, None], ["y", 2, 3]]
    with pytest.raises(UserError, match="row 1: .* does not fit under 2 columns"):
        cd.table({"columns": ["d", "a"], "rows": [["x", 1, 9]]})


def test_the_newest_row_is_the_last_whatever_the_file_says(tmp_path):
    down = "week,orders\n2026-12-21,180\n2026-12-14,150\n2026-12-07,100\n"
    t = rows(down, tmp_path)
    assert t.rows == [["2026-12-07", 100], ["2026-12-14", 150], ["2026-12-21", 180]] and "the oldest now comes first" in t.notes[0]
    assert [r[1] for r in rows(down, tmp_path, last=2).rows] == [150, 180] and [r[1] for r in rows(down, tmp_path, last=2, words=True).rows] == [180, 150]
    assert [r[1] for r in rows("an,n\n2025,3\n2024,2\n2023,1\n", tmp_path, last=2).rows] == [2, 3]
    assert "run backwards, from w52 to w50" in rows("week,n\nw52,3\nw51,2\nw50,1\n", tmp_path).notes[0] and not rows("name,n\nTop 3,3\nTop 2,2\nTop 1,1\n", tmp_path).notes


def test_a_file_whose_columns_changed_does_not_change_what_a_chart_shows(tmp_path):
    f = tmp_path / "w.csv"
    f.write_text("week,orders\n1,10\n2,20\n")
    s = ChartSpec(type="column", file={"path": str(f), "stamp": cd.stamp(f)})
    cd.fill(s, cd.table(str(f)))
    f.write_text("week,returns,orders\n1,3,10\n2,4,20\n")
    assert cd.reread(s)[0].rows == s.rows and cd.stale(s) is None
    f.write_text("week,orders\n1,10 lei\n2,20 lei\n")
    assert "plain numbers > RON" in cd.stale(s)
    f.write_text("week,sales\n1,10\n2,20\n")
    assert "No column 'orders'" in cd.stale(s)


# --------------------------------------------------------------------------- drawn


def spec(kind, data, **k):
    s = ChartSpec(type=kind, intro=0, **k)
    cd.fill(s, cd.table(data, lang=s.lang, words=kind == "table"))
    return s


def test_every_number_of_an_axis_is_exact():
    for lo, hi in ((100100, 100900), (100000, 110900), (0.25, 0.95), (0, 12000), (980000, 1020000), (1.2e9, 1.9e9), (1.195, 1.205), (-15000, 20000), (0, 9000), (12345, 12399)):
        for most in (3, 4, 6):
            ts = rc.ticks(lo, hi, most)
            power, dec = rc.axis_form(ts)
            said = [locale.number(t, "en", dec, power=power) for t in ts]
            assert locale.read_numbers(said, "en", ".").values == [pytest.approx(t) for t in ts] and len(set(said)) == len(ts), said


def test_the_change_is_against_the_row_right_before():
    d = lambda *v: rc.data_of(spec("number", [["w", "orders", "sales"], *[[f"w{i}", q, 1] for i, q in enumerate(v)]]))  # noqa: E731
    assert rc.change(d(100, 150), 0) == (50, "+50%") and rc.change(d(100, None, 150), 0) is None and rc.change(d(100, 150, None), 0) is None
    p = rc.plan(spec("number", [["w", "orders", "sales"], ["w1", 100, 5], ["w2", None, 6]]), 900, 900, 1)
    assert "no number for w2, the newest row: orders" in p.notes[0]


def _names_at(s, t, dur=6.0):
    """Places of the bars of a race from top to bottom, and their widths, by colour."""
    a, *_ = rc.render_chart(s, EvalCtx(t=t, dur=dur, w=1080, h=1080), 0.5, 900, 800, 1)
    out = []
    for c in s.colors:
        rgb = [int(c[i : i + 2], 16) for i in (1, 3, 5)]
        ys, xs = np.nonzero((abs(a[..., :3].astype(int) - rgb).max(2) < 6) & (a[..., 3] > 250))
        out.append((ys.min(), ys.max(), xs.max() - xs.min()) if len(ys) else None)
    return out


def test_a_late_overtaking_ends_in_order():
    s = spec("race", [["m", "Ana", "Ion", "Dan"], ["Jan", 100, 80, 40], ["Feb", 130, 100, 50], ["Mar", 140, 145, 60]], colors=["#FF2020", "#20C020", "#3060FF"])
    ana, ion, dan = _names_at(s, 5.99)
    assert ion[1] < ana[0] and ana[1] < dan[0] and ion[2] > ana[2] > dan[2]


def test_a_missing_number_is_not_zero():
    data = [["m", "A", "B"], ["Jan", 100, 80], ["Feb", 120, None], ["Mar", 140, 150]]
    s = spec("race", data, colors=["#FF2020", "#20C020"])
    assert all(_names_at(s, 0.4)) and _names_at(s, 2.7)[1] is None and all(_names_at(s, 5.9))  # B has no bar in the middle
    assert "Feb (B)" in rc.plan(s, 900, 800, 1).notes[0]
    s = spec("area", [*data, ["Apr", 100, 100], ["May", 100, 100]], colors=["#FF2020", "#20C020"])
    a, *_ = rc.render_chart(s, EvalCtx(t=4, dur=6, w=1080, h=1080), 0.5, 900, 800, 1)
    rgb = a[..., :3].astype(int)
    filled = ((rgb.max(2) - rgb.min(2) > 60) & (a[..., 3] > 150)).sum(0)
    x = np.flatnonzero(filled > 40)
    assert np.diff(x).max() > 0.3 * (x.max() - x.min()) or x.min() > 0.4 * a.shape[1]  # nothing is drawn towards February
    assert "Feb (B)" in rc.plan(s, 900, 800, 1).notes[0]
    assert "Feb (B)" in rc.plan(spec("column", data, stacked=True), 900, 800, 1).notes[0]


def test_nothing_is_cut_off_without_a_word():
    s = spec("bar", [["shop", "2025", "2026"], ["Iași", -12400, 15200], ["Cluj", 9800, -7100], ["Brașov", 4300, 11900]], format={"unit": "comenzi"}, title="Față de plan", lang="ro")
    assert "too much in it for this size" in rc.plan(s, 475, 475, 1).notes[0] and not rc.plan(s, 950, 860, 1).notes
    words = ["Mon", "Săptămâna", "Încălțăminte sport", "Q4 2026", "Donaudampfschifffahrtsgesellschaft", "Produse pentru casă și grădină", "A"]
    r = random.Random(7)
    seen = 0
    for _ in range(170):
        kind = r.choice(["bar", "column", "line", "area", "donut", "progress", "number", "race"])
        m, n, mag = 1 if kind in ("donut", "progress") else r.choice([1, 2, 3, 4]), r.choice([2, 3, 5, 12, 24]), r.choice([1, 100, 1e4, 1e6])
        low = -mag if kind in ("bar", "column", "line") and r.random() < 0.3 else 0
        s = ChartSpec(
            type=kind, columns=["name", *[f"{r.choice(words)} {j}" for j in range(m)]], rows=[[f"{r.choice(words)} {i}", *[round(r.uniform(low, mag), 1) if r.random() > 0.08 else None for _ in range(m)]] for i in range(n)], intro=0,
            title=r.choice(["", "Vânzări pe săptămâni și pe magazine"]), source=r.choice(["", "Sursa: magazinul propriu, 24 decembrie 2026"]), goal=mag * 0.5 if kind == "progress" else None, lang=r.choice(["ro", "en"]), highlight=r.choice([None, "max"]) if kind != "race" else None,
            format=r.choice([{}, {"money": "RON"}, {"unit": "comenzi"}]),
        )  # fmt: skip
        W, H = r.choice([(1080, 1920), (1920, 1080), (1080, 1080)])
        w, room = rc.place_of(r.choice([None, ["44%", "40%"], ["90%", "30%"]]), W, H, EvalCtx(w=W, h=H, dur=5))
        try:
            p = rc.plan(s, w, room, 1)
        except UserError:  # said out loud
            continue
        a, _, _, pad = rc.render_chart(s, EvalCtx(t=4.9, dur=5, w=W, h=H), 0.3, w, room, 1)
        side, end = int((pad - 6) * 0.3), max(1, int((pad - 6 - p.text * 0.4) * 0.3))  # tails of letters may hang out
        al = a[..., 3]
        assert max(al[:, :side].max(), al[:, -side:].max(), al[:end].max(), al[-end:].max()) < 60, (kind, m, n, W, H, s.rows[:2])
        seen += 1
    assert seen > 140


# --------------------------------------------------------------------------- through the operations


@pytest.fixture
def film(run, request):
    return run("project_create", name=request.node.name[:40], format="1080x1080", fps=30).data["project"]


def one(engine, p, seq="main"):
    return next(c for t in engine.store(p).doc.sequences[seq].tracks for c in t.clips if c.chart)


def test_set_cannot_write_what_the_chart_cannot_draw(run, engine, film):
    run("edit", project=film, ops=[{"op": "chart", "type": "column", "data": {"a": 10, "b": 20}, "name": "ch", "duration": 3}])
    for fields, why in (({"rows": [["a", "1.200 lei"]]}, "'1.200 lei' is not a number"), ({"rows": [["a", 1, 2]]}, "3 cells under 2 column names"), ({"chart.base": 9}, "always starts at zero"), ({"chart.type": "race"}, "one row per moment"), ({"chart.highlight": "z"}, "called 'z'")):
        with pytest.raises(UserError, match=why):
            run("edit", project=film, ops=[{"op": "set", "clip": "ch", **fields}])
    run("edit", project=film, ops=[{"op": "set", "clip": "ch", "rows": [["a", 5], ["b", None]], "title": "New"}])
    with engine.store(film).edit("as an older version left it") as doc:
        one(engine, film).chart.rows = [["a", "abc"]]
        assert doc
    with pytest.raises(UserError, match=r"clip ch \(c_\w+\) holds a value that cannot be used.*'abc'"):
        run("export", project=film, preset="draft")
    run("edit", project=film, ops=[{"op": "set", "clip": "ch", "x": "40%"}])  # an old mistake does not stop other work


def test_the_earlier_figure_moves_on_with_new_numbers(run, engine, film, tmp_path):
    run("edit", project=film, ops=[{"op": "chart", "type": "number", "data": {"Orders": 150}, "previous": 120, "versus": "vs last week", "name": "n"}])
    shown = lambda: rc.change(rc.data_of(one(engine, film).chart), 0)[1]  # noqa: E731
    assert shown() == "+25%"
    r = run("edit", project=film, ops=[{"op": "chart", "clip": "n", "data": {"Orders": 180}}]).data
    assert shown() == "+20%" and any("measured against 150" in q for q in r["warnings"])
    run("edit", project=film, ops=[{"op": "chart", "clip": "n", "data": {"Orders": 200}, "previous": 100}])
    assert shown() == "+100%"
    r = run("edit", project=film, ops=[{"op": "chart", "clip": "n", "data": [["w", "Orders"], ["w1", 80], ["w2", 100]]}]).data
    assert shown() == "+25%" and one(engine, film).chart.previous is None and any("previous=100" in q for q in r["warnings"])
    with pytest.raises(UserError, match="no number for the newest row, w3"):
        run("edit", project=film, ops=[{"op": "chart", "clip": "n", "data": [["w", "Orders"], ["w2", 100], ["w3", "n.a."]]}])


def test_a_template_says_how_it_read_a_doubtful_number(run, engine, film):
    run("edit", project=film, ops=[{"op": "chart", "type": "column", "data": {"Luni": 10, "Marți": 20}, "name": "sales", "lang": "ro"}, {"op": "save_template", "name": "doubt"}])
    try:
        r = run("edit", project=film, ops=[{"op": "apply_template", "name": "doubt", "rows": [{"name": "r1", "sales": "1,299;950"}]}]).data
        assert "1,299 was read as 1.299" in json.dumps(r) and one(engine, film, "r1").chart.rows == [["Luni", 1.299], ["Marți", 950]]
        with pytest.raises(UserError, match="goal: 'many' is not a number"):
            run("edit", project=film, ops=[{"op": "apply_template", "name": "doubt", "charts": {"sales.goal": "many"}}])
    finally:
        run("edit", project=film, ops=[{"op": "remove_template", "name": "doubt"}])
