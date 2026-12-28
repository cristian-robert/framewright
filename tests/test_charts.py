"""A chart is one clip whose picture is worked out from its numbers: measured in pixels, in every shape, after every kind of change."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from framewright.core import locale
from framewright.core.errors import UserError
from framewright.library import chart_colors as cc
from framewright.library import chart_data as cd

RED = "#FF2020"
DAYS = {"Mon": 100, "Tue": 250, "Wed": 400}


@pytest.fixture
def film(run, request):
    return run("project_create", name=request.node.name[:40], format="1080x1920", fps=30).data["project"]


def add(run, p, seq=None, **k):
    ops = [{"op": "chart", "panel": False, "theme": "dark", "colors": [RED], "duration": 4, **k}]
    return run("edit", project=p, ops=ops, **({"sequence": seq} if seq else {})).data["results"]


def spec(engine, p, cid):
    return next(c.chart for s in engine.store(p).doc.sequences.values() for t in s.tracks for c in t.clips if c.id == cid)


def red(engine, p, t=3.5, seq="main", width=1080):
    f = engine.frames(engine.store(p).doc, seq, [t], width)[0].astype(int)
    return (f[..., 0] > 170) & (f[..., 1] < 90) & (f[..., 2] < 90)


def runs(line):
    """Lengths of the unbroken stretches in a row of booleans."""
    e = np.flatnonzero(np.diff(np.concatenate([[0], line.astype(int), [0]])))
    return [int(b - a) for a, b in zip(e[::2], e[1::2]) if b - a > 5]


def bars_in(mask):
    """Length of every horizontal bar, top to bottom."""
    out = []
    for a, b in _bands(mask.any(1)):
        out.append(max(runs(mask[(a + b) // 2]), default=0))
    return out


def columns_in(mask):
    return bars_in(mask.T)


def _bands(on):
    e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a > 8]


def assert_like(got, vals, tol=0.012):
    assert len(got) == len(vals), (got, vals)
    k = max(got) / max(vals)
    for g, v in zip(got, vals):
        assert abs(g - v * k) <= max(3, tol * max(got)), (got, vals)


# --------------------------------------------------------------------------- numbers and dates


def test_numbers_in_romanian_and_english():
    n = locale.number
    assert n(1299.5, "ro", 2) == "1.299,50" and n(1299.5, "en", 2) == "1,299.50"
    assert n(1299.5, "ro", 2, "RON") == "1.299,50\u00a0lei" and n(1299.5, "en", 2, "EUR") == "€1,299.50" and n(-3.25, "ro", 2, "€") == "−3,25\u00a0€"
    assert n(12.5, "ro", 1, percent=True) == "12,5%" and n(12.5, "de", 1, percent=True) == "12,5\u00a0%" and n(4, "en", percent=True, sign=True) == "+4%"
    assert n(1234567, "en", compact=True) == "1.2M" and n(12900, "ro", compact=True) == "12,9\u00a0mii" and n(9500, "en", compact=True) == "9,500" and n(999999, "en", compact=True) == "1M"
    assert n(-0.004, "en", 2) == "0.00" and n(20.5, "ro", 1, unit="°C") == "20,5°C" and n(5, "ro", unit="km") == "5\u00a0km"
    with pytest.raises(UserError, match="Unknown currency"):
        n(1, "ro", money="galbeni")


def test_dates_follow_the_language():
    d = date(2026, 12, 24)
    assert locale.day(d, "ro") == "24 dec." and locale.day(d, "en") == "Dec 24" and locale.day(d, "de", True) == "24. Dez. 2026" and locale.numeric(d, "ro") == "24.12.2026"
    assert locale.read_date("24.12.2026") == (d, "day") and locale.read_date("12/24/2026") == (d, "day") and locale.read_date("2026-12") == (date(2026, 12, 1), "month")
    assert locale.read_date("2026-13-01") is None and locale.read_date("Q4") is None
    for f in locale.FORMS.values():
        assert len(f.short.split()) == len(f.long.split()) == 12


@pytest.mark.parametrize(("cells", "lang", "want", "kind"), [
    (["1.299,50 lei", "12 lei"], "en", [1299.5, 12], {"money": "RON", "decimals": 2}), (["€1,299.50", "€3"], "ro", [1299.5, 3], {"money": "EUR"}),
    (["12%", "", "3,5%"], "ro", [12, None, 3.5], {"percent": True}), (["12K", "3.4M"], "en", [12000, 3.4e6], {}), (["(5)", "−2,5", "+7"], "ro", [-5, -2.5, 7], {}),
    (["1 299,5", "2 000"], "ro", [1299.5, 2000], {}), (["0.125", "1.5"], "ro", [0.125, 1.5], {}), ([1, 2.5, None], "en", [1, 2.5, None], {"decimals": 1}),
])  # fmt: skip
def test_numbers_are_read_however_they_are_written(cells, lang, want, kind):
    f = locale.read_numbers(cells, lang)
    assert f and f.values == want and not f.guess
    assert all(getattr(f, k) == v for k, v in kind.items())


def test_a_doubtful_number_is_named_and_names_are_not_numbers():
    f = locale.read_numbers(["1.299", "2.500"], "ro")
    assert f and f.values == [1299, 2500] and "1.299 was read as 1299" in f.guess
    assert locale.read_numbers(["1.299"], "en").values == [1.299] and locale.read_numbers(["1.299"], "en", ",").values == [1299]
    assert locale.read_numbers(["Q1", "Q2"]) is None and locale.read_numbers(["Product 4"]) is None and locale.read_numbers(["5 km", "3 kg"]) is None


# --------------------------------------------------------------------------- data


def test_tables_from_files_and_calls(tmp_path):
    f = tmp_path / "w.csv"
    f.write_bytes("Săptămâna;Comenzi;Venit;Observaţii\n2026-11-02;120;1.299,50 lei;bine\n2026-11-09;1.150;980,00 lei;\n".encode("cp1250"))
    t = cd.table(str(f), lang="ro")
    assert t.columns == ["Săptămâna", "Comenzi", "Venit"] and t.rows == [["2026-11-02", 120, 1299.5], ["2026-11-09", 1150, 980]] and t.formats["Venit"] == {"decimals": 2, "money": "RON"}
    assert cd.table(str(f), "săptămâna", "comenzi", last=1, lang="ro").rows == [["2026-11-09", 1150]]
    g = tmp_path / "w.json"
    for v in ({"Mon": 1, "Tue": 2}, [["Mon", 1], ["Tue", 2]], [{"day": "Mon", "n": 1}, {"day": "Tue", "n": 2}], {"items": [{"day": "Mon", "n": 1}, {"day": "Tue", "n": 2}]}, ["Mon=1", "Tue=2"], [["day", "2025"], ["Mon", 1], ["Tue", 2]]):
        g.write_text(json.dumps(v))
        assert cd.table(str(g)).rows == [["Mon", 1], ["Tue", 2]] == cd.table(v).rows, v


def test_wrong_data_says_where(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("day,orders\nMon,12\nTue,many\n")
    with pytest.raises(UserError, match=r"column 'orders', row 2 \(Tue\): 'many'"):
        cd.table(str(f), values="orders")
    with pytest.raises(UserError, match="No column 'sales'"):
        cd.table(str(f), values="sales")
    f.write_text("day,orders\nMon,1,299\n")
    with pytest.raises(UserError, match="line 2: 3 fields under 2"):
        cd.table(str(f))
    with pytest.raises(UserError, match="No file"):
        cd.table(str(tmp_path / "gone.csv"))


# --------------------------------------------------------------------------- pictures


@pytest.mark.parametrize("fmt", ["1080x1920", "1920x1080", "1080x1080"])
def test_bars_are_as_long_as_their_numbers(run, engine, request, fmt):
    p = run("project_create", name=request.node.name[:40], format=fmt, fps=30).data["project"]
    r = add(run, p, type="bar", data=DAYS, title="Orders")
    m = red(engine, p, width=int(fmt.split("x")[0]))
    assert_like(bars_in(m), list(DAYS.values()))
    r2 = add(run, p, type="column", data=DAYS, at=5)
    m = red(engine, p, t=8.5, width=int(fmt.split("x")[0]))
    assert_like(columns_in(m), list(DAYS.values()))
    assert r["text_px"] >= 32 and r2["text_px"] >= 32


def test_negative_numbers_start_at_the_same_zero(run, engine, film):
    add(run, film, type="bar", data={"a": 40, "b": -20, "c": 10})
    m = red(engine, film)
    rows = [m[(a + b) // 2] for a, b in _bands(m.any(1))]
    x = [np.flatnonzero(r) for r in rows]
    assert abs(x[0].min() - x[1].max()) <= 6 and abs(x[2].min() - x[0].min()) <= 3
    assert_like(bars_in(m), [40, 20, 10])


def test_a_line_and_an_area_stand_where_the_axis_says(run, engine, film):
    from framewright.core.model import ChartSpec
    from framewright.render.charts import ticks

    add(run, film, type="line", data={str(i): v for i, v in enumerate([10, 40, 20, 50])})
    m = red(engine, film)
    cols = np.flatnonzero(m.any(0))
    ys = [np.flatnonzero(m[:, cols.min() + round((cols.max() - 14 - cols.min()) * i / 3) + (3 if i == 0 else 0)]).mean() for i in range(4)]
    k = (ys[0] - ys[1]) / 30
    assert abs((ys[1] - ys[2]) + 20 * k) < 8 and abs((ys[2] - ys[3]) - 30 * k) < 10
    assert ticks(0, 97, 5) == [0, 25, 50, 75, 100] and ticks(-3, 8, 4)[0] <= -3 and ChartSpec().type == "bar"


def test_days_lie_as_far_apart_as_they_are(run, engine, film):
    add(run, film, type="line", data=[["d", "v"], ["2026-01-01", 0], ["2026-01-02", 100], ["2026-01-11", 0]])
    m = red(engine, film)
    peak = np.flatnonzero(m[np.flatnonzero(m.any(1)).min() + 6]).mean()
    cols = np.flatnonzero(m.any(0))
    assert (peak - cols.min()) / (cols.max() - cols.min()) == pytest.approx(0.1, abs=0.03)


def test_donut_shares_add_up_and_rest_is_named(run, engine, film):
    from framewright.render.charts import data_of, parts_of, shares

    r = add(run, film, type="donut", data={"A": 50, "B": 25, "C": 25}, format={"percent": True}, highlight="A")
    m = red(engine, film)
    ys, xs = np.nonzero(m)
    big = ys < ys.min() + (xs.max() - xs.min()) * 2.2  # the ring, not its swatch in the list
    f = engine.frames(engine.store(film).doc, "main", [3.5], 1080)[0][..., :3].astype(int).sum(2)
    ring = big.sum()
    grey = ((f > 150) & (f < 420) & ~m).sum()
    assert 0.8 < ring / grey < 1.25, (ring, grey)  # half and half
    assert sum(shares([1, 1, 1], 3)) == 100 and shares([999, 1], 1000) == [100, 0]
    s = spec(engine, film, r["clip"])
    s = s.model_copy(update={"rows": [["A", 30], ["B", 20]], "lang": "ro"})
    got, total = parts_of(data_of(s))
    assert total == 100 and got[-1][:2] == ("Rest", 50)
    many = s.model_copy(update={"rows": [[f"p{i}", 20 - i] for i in range(9)], "format": {}})
    got, total = parts_of(data_of(many))
    assert len(got) == 6 and got[-1][0] == "Altele" and sum(q[1] for q in got) == total == sum(20 - i for i in range(9))


def test_progress_and_what_lies_beyond_the_goal(run, engine, film):
    add(run, film, type="progress", data=[["what", "now", "goal"], ["a", 50, 100], ["b", 150, 100]])
    m = red(engine, film)
    a, b = (int(m[(q + w) // 2].sum()) for q, w in _bands(m.any(1)))
    assert b / a == pytest.approx(3, abs=0.06)  # the mark at 100 % covers a few pixels


def test_the_change_is_measured_against_the_row_before(run, engine, film):
    from framewright.render.charts import change, data_of

    r = add(run, film, type="number", data={"w1": 80, "w2": 100}, versus="vs last week", good="up")
    s = spec(engine, film, r["clip"])
    assert change(data_of(s), 0) == (25, "+25%")
    assert change(data_of(s.model_copy(update={"format": {"percent": True}, "lang": "ro"})), 0)[1] == "+20\u00a0p.p."  # percent of percent would mislead
    assert change(data_of(s.model_copy(update={"rows": [["a", 0], ["b", 5]]})), 0)[1] == "+5" and change(data_of(s.model_copy(update={"previous": 200.0})), 0)[1] == "−50%"


def test_a_race_is_right_at_every_moment(run, engine, film):
    add(run, film, type="race", data=[["y", "A", "B"], ["1", 100, 20], ["2", 100, 100], ["3", 50, 100]], duration=6, highlight="B")
    end = red(engine, film, 5.9)
    start = red(engine, film, 0.7)
    a, b = bars_in(start), bars_in(end)
    assert len(a) == len(b) == 1 and b[0] > 3.2 * a[0]
    assert _bands(start.any(1))[0][0] > _bands(end.any(1))[0][0] + 60  # B climbed to the first place


def test_it_draws_itself_and_the_number_goes_with_the_bar(run, engine, film):
    add(run, film, type="bar", data={"a": 100}, intro=2)
    at = [max(bars_in(red(engine, film, t)), default=0) for t in (0.0, 0.6, 1.2, 2.5, 3.9)]
    assert at[0] == 0 and 0 < at[1] < at[2] <= at[3] == at[4]


def test_what_does_not_fit_is_said_and_never_cut_off(run, engine, film):
    r = add(run, film, type="bar", data={f"Orașul cu numărul {i}": 100 - i for i in range(40)})
    assert "40 rows, and" in r["notes"][0]
    r = add(run, film, type="column", data={"Livrare gratuită la comenzi de peste 200 de lei": 62, "Recomandarea unui prieten": 31, "Preț mai mic decât la concurență": 20, "Altceva": 3}, at=5)
    assert "drawn as bars" in r["notes"][0] and r["text_px"] >= 32
    r = add(run, film, type="table", data=[["Plan", *[f"Coloana lungă {i}" for i in range(9)]], *[[f"rând {j}", *range(9)] for j in range(4)]], at=10)
    assert "columns have no room" in r["notes"][0]
    r = add(run, film, type="bar", data=DAYS, size=[200, 120], at=15)
    assert "too much in it for this size" in r["notes"][0]
    for t in (3.5, 8.5, 13.5):
        a = engine.frames(engine.store(film).doc, "main", [t], 1080)[0][..., :3].astype(int).sum(2)
        assert a[:, :8].max() < 40 and a[:, -8:].max() < 40


def test_every_form_in_every_shape(engine):
    """All forms in five shapes, with one value, many values, gaps and long names: they draw, inside their box."""
    from framewright.core.anim import EvalCtx
    from framewright.core.model import ChartSpec
    from framewright.render.charts import place_of, render_chart

    sets = [{"a": 5}, {f"Un nume foarte lung {i}": i * 1000.5 for i in range(1, 15)}, [["d", "x", "y"], *[[f"2026-{i:02d}", i * 3, None if i == 4 else i] for i in range(1, 13)]]]
    for kind in ("bar", "column", "line", "area", "donut", "progress", "number", "table", "race"):
        for data in sets:
            s = ChartSpec(type=kind, title="Titlu destul de lung ca să meargă pe două rânduri", note="ceva", source="Sursa: un fișier", lang="ro", goal=20000 if kind == "progress" else None, panel="#15171C")
            cd.fill(s, cd.table(data, lang="ro"))
            for W, H in ((1080, 1920), (1920, 1080), (1080, 1080), (1080, 1350), (640, 360)):
                ctx = EvalCtx(t=2, dur=4, w=W, h=H)
                w, room = place_of(None, W, H, ctx)
                a, w2, h, pad = render_chart(s, ctx, 0.25, w, room, min(W, H) / 1080)
                assert a[..., 3].any() and h <= room + 1 and w2 == w, (kind, W, H, h, room)


# --------------------------------------------------------------------------- colours


def test_colours_can_be_told_apart():
    for look in cc.LOOKS.values():
        assert cc.clash(list(look.series)) is None
        for given in ([], ["#7C3AED"], ["#FFD60A"], ["#E11D48", "#0EA5E9"]):
            got = cc.series(4, given, look)
            assert got[: len(given)] == given and len(set(got)) == 4 and cc.clash(got[max(0, len(given) - 1) :]) is None
    assert cc.contrast("#000000", "#FFFFFF") == pytest.approx(21) and cc.contrast(cc.seen("#101040", "#15171C"), "#15171C") >= 3
    assert cc.clash(["#FF0000", "#FE0202"]) == (0, 1)


def test_brand_language_and_card(run, engine, project):
    p, a, _ = project
    run("project_history", project=p, action="brand", value={"colors": {"primary": "#12B76A"}, "fonts": {"heading": "Archivo", "body": "Inter"}})
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    r = run("edit", project=p, ops=[{"op": "chart", "type": "bar", "data": {"Luni": 3, "Marți": 4.5}, "title": "Comenzi", "at": 1}]).data["results"]
    s = spec(engine, p, r["clip"])
    assert s.colors[0] == "#12B76A" and s.head_font == "Archivo" and s.panel and s.lang == "ro" and r["numbers_like"] == "4,5"
    q = run("project_create", name="plain", format="1080x1080").data["project"]
    r = run("edit", project=q, ops=[{"op": "add", "color": "#FFFFFF", "duration": 5}, {"op": "chart", "type": "bar", "data": DAYS}]).data["results"][1]
    s = spec(engine, q, r["clip"])
    assert s.panel is None and s.theme == "light" and s.ground == "#FFFFFF" and s.lang == "en"


# --------------------------------------------------------------------------- changing


def test_changed_with_one_call_and_from_the_file(run, engine, film, tmp_path):
    f = tmp_path / "week.csv"
    f.write_text("day,orders,returns\nMon,100,1\nTue,250,2\nWed,400,3\n")
    cid = add(run, film, type="bar", data=str(f), values="orders", title="Orders", name="orders")["clip"]
    r = run("edit", project=film, ops=[{"op": "chart", "clip": cid, "data": [400, 100, 200]}]).data["results"]
    assert r["numbers"] == ["Mon: 100 > 400", "Tue: 250 > 100", "Wed: 400 > 200"] and spec(engine, film, cid).title == "Orders"
    assert_like(bars_in(red(engine, film)), [400, 100, 200])
    run("edit", project=film, ops=[{"op": "chart", "clip": cid, "data": str(f), "values": "orders"}, {"op": "add_sequence", "name": "Wide", "id": "wide", "copy_of": "main"}])
    run("edit", project=film, sequence="wide", ops=[{"op": "resize", "width": 1920, "height": 1080}])
    f.write_text("day,orders,returns\nMon,300,1\nTue,150,2\nWed,400,3\n")
    issues = run("check", project=film).data["issues"]
    assert any("week.csv has other numbers now" in q["what"] for q in issues)
    r = run("edit", project=film, ops=[{"op": "update_charts"}]).data["results"]
    assert [q["sequence"] for q in r["updated"]] == ["main", "wide"] and r["updated"][0]["numbers"] == ["Mon: 100 > 300", "Tue: 250 > 150"]
    assert_like(bars_in(red(engine, film)), [300, 150, 400])
    wide = red(engine, film, seq="wide", width=1920)
    assert_like(bars_in(wide), [300, 150, 400])
    assert wide.shape == (1080, 1920) and max(bars_in(wide)) > 900  # it took the new width, not a scaled picture
    f.write_text("day,returns\nMon,1\n")
    with pytest.raises(UserError, match="No column 'orders'"):
        run("edit", project=film, ops=[{"op": "update_charts"}])


def test_words_and_format_change_without_the_data(run, engine, film):
    cid = add(run, film, type="column", data={"a": 1, "b": 2})["clip"]
    run("edit", project=film, ops=[{"op": "chart", "clip": cid, "format": {"money": "EUR", "decimals": 2}, "lang": "ro", "highlight": "b"}, {"op": "set", "clip": cid, "title": "Nou", "chart.goal": 3}])
    s = spec(engine, film, cid)
    assert s.title == "Nou" and s.goal == 3 and s.highlight == "b" and s.rows == [["a", 1], ["b", 2]]
    r = run("edit", project=film, ops=[{"op": "chart", "clip": cid, "format": {"percent": True}}]).data["results"]
    assert "money" not in spec(engine, film, cid).format and r["numbers_like"] == "2,00%"
    line = next(q for q in str(run("project_get", project=film).data).replace("\\n", "\n").splitlines() if cid in q)
    assert "chart" in line and "column" in line and "2 rows" in line


def test_a_template_takes_new_numbers_and_the_bars_follow(run, engine, film, tmp_path):
    add(run, film, type="bar", data=DAYS, name="sales", title="Sales")
    r = run("edit", project=film, ops=[{"op": "save_template", "name": "weekly chart"}]).data["results"]
    assert list(r["chart_slots"]) == ["sales"]
    try:
        (tmp_path / "north.csv").write_text("day,n\nMon,10\nTue,90\nWed,50\n")
        rows = tmp_path / "shops.csv"
        rows.write_text('name,sales,sales.title,sales.Tue\nSouth,300;200;100,Sud,\nNorth,north.csv,Nord,\nEast,"Mon=5;Tue=10",Est,20\n')
        run("edit", project=film, ops=[{"op": "apply_template", "name": "weekly chart", "rows": str(rows)}])
        assert_like(bars_in(red(engine, film, seq="south")), [300, 200, 100])
        assert_like(bars_in(red(engine, film, seq="north")), [10, 90, 50])
        assert_like(bars_in(red(engine, film, seq="east")), [5, 20])
        titles = {s.name: c.chart.title for s in engine.store(film).doc.sequences.values() for t in s.tracks for c in t.clips if c.chart}
        assert titles["South"] == "Sud" and titles["Main"] == "Sales"
        with pytest.raises(UserError, match="2 values for 3 rows"):
            run("edit", project=film, ops=[{"op": "apply_template", "name": "weekly chart", "charts": {"sales": [1, 2]}}])
        with pytest.raises(UserError, match="no row 'Sat'"):
            run("edit", project=film, ops=[{"op": "apply_template", "name": "weekly chart", "charts": {"sales.Sat": 2}}])
    finally:
        run("edit", project=film, ops=[{"op": "remove_template", "name": "weekly chart"}])


def test_the_old_chart_titles_make_charts_and_old_projects_keep_theirs(run, engine, film):
    r = run("edit", project=film, ops=[{"op": "title", "template": "bar_chart", "text": {"title": "Bikes", "items": ["Mon=420", "Tue=840"]}, "colors": [RED], "duration": 4}]).data["results"]
    s = spec(engine, film, r["clip"])
    assert s.type == "bar" and s.highlight == "max" and s.title == "Bikes"
    run("edit", project=film, ops=[{"op": "chart", "clip": r["clip"], "data": {"Mon": 840, "Tue": 420}}])
    assert bars_in(red(engine, film))
    for name, text in (("line_chart", None), ("comparison_bars", None)):
        assert "clip" in run("edit", project=film, ops=[{"op": "title", "template": name, "text": text, "at": 5}]).data["results"]
        run("project_history", project=film, action="undo")
    # clips as an older version wrote them
    from framewright.library.titles import build
    from framewright.ops.fields import tidy

    st = engine.store(film)
    clips, info = build("bar_chart", st.doc, st.doc.seq("main"))
    ops = [{"op": "add", "kind": c["kind"], "at": 6, "duration": 4, "group": info["group"], **{k: v for k, v in tidy(c, 30, 6).items() if k not in ("kind", "layer", "start", "duration", "group")}} for c in clips]
    q = run("edit", project=film, ops=[*ops, {"op": "save_template", "name": "loose chart"}])
    run("edit", project=film, ops=[{"op": "remove_template", "name": "loose chart"}])
    assert "drawn from loose shapes" in json.dumps(q.data)
    assert engine.frames(st.doc, "main", [9.5], 270)[0][..., :3].max() > 150


def test_the_target_line_hides_no_number(run, engine, film):
    """The same columns with and without a target: every pixel of the red columns is still there, but for the thin line."""
    add(run, film, type="column", data={"a": 420, "b": 510, "c": 780, "d": 390}, goal=400)
    m = red(engine, film)
    cols = [m[:, a:b].any(0).sum() for a, b in _bands(m.any(0))]
    assert len(cols) == 4
    rows = [np.flatnonzero(m[:, (a + b) // 2]) for a, b in _bands(m.any(0))]
    k = (len(rows[2]) + 6) / 780
    assert all(abs(len(r) - v * k) < 14 for r, v in zip(rows, (420, 510, 780, 390)))


def test_good_news_per_figure_and_figures_that_never_touch(run, engine, film):
    from framewright.core.model import ChartSpec
    from framewright.render.charts import Clock, plan
    from framewright.render.skutil import Raster

    rows = [["w", "Sales", "Orders", "Returns"], ["1", "38127.75 lei", 815, "4.4%"], ["2", "45980.20 lei", 963, "3.2%"]]
    s = ChartSpec(type="number", good={"Sales": "up", "Returns": "down"}, title="Week")
    cd.fill(s, cd.table(rows))
    p = plan(s, 1600, 860, 1)
    for t in np.linspace(0.05, 1, 24):  # also while they count, when some numbers are wider than in the end
        r = Raster(1600, int(p.h) + 1)
        p.draw(r.canvas, Clock(float(t), 1.0, 5.0))
        a = r.done().astype(int)
        band = a[int(p.h * 0.42) : int(p.h * 0.7), :, 3] > 60
        gaps = [int(q) for q in np.diff(np.flatnonzero(band.any(0))) if q > 30]
        assert len(gaps) >= 2, (t, gaps)
    green = (a[..., 1] > 150) & (a[..., 0] < 130)
    assert green[:, :900].any() and green[:, 1200:].any() and not ((a[..., 0] > 200) & (a[..., 1] < 140)).any()
    with pytest.raises(UserError, match="good: no column"):
        add(run, film, type="number", data=rows, good={"Sale": "up"})


def test_a_ring_title_follows_its_number_in_a_template(run, engine, film):
    run("edit", project=film, ops=[{"op": "title", "template": "percent_ring", "text": {"value": "25%", "label": "Done"}, "colors": [RED], "duration": 4}])
    slots = run("edit", project=film, ops=[{"op": "save_template", "name": "ring"}]).data["results"]["text_slots"]
    k = next(k for k, v in slots.items() if v == "25%")
    try:
        run("edit", project=film, ops=[{"op": "apply_template", "name": "ring", "text": {k: "75%"}, "sequence": "Three"}])
    finally:
        run("edit", project=film, ops=[{"op": "remove_template", "name": "ring"}])
    a, b = (int(red(engine, film, 3, s).sum()) for s in ("main", "three"))
    assert 2.3 < b / a < 3.6


@pytest.mark.parametrize(("args", "why"), [
    ({"type": "bar", "data": DAYS, "base": 50}, "always starts at zero"), ({"type": "donut", "data": {"a": 60, "b": 70}, "format": {"percent": True}}, "more than a whole"), ({"type": "donut", "data": {"a": 5, "b": -1}}, "cannot be negative"),
    ({"type": "progress", "data": {"a": 5}}, "Progress towards what"), ({"type": "race", "data": DAYS}, "one row per moment"), ({"type": "bar", "data": DAYS, "highlight": "Sun"}, "Nothing in the data is called 'Sun'"),
    ({"type": "bar"}, "needs type and data"), ({"type": "line", "data": {"a": 1}}, "at least two rows"), ({"type": "bar", "data": DAYS, "format": {"munny": 1}}, "neither a column nor"), ({"type": "table", "data": DAYS, "goal": 5}, "goal is not shown"),
])  # fmt: skip
def test_a_chart_that_would_mislead_is_refused(run, film, args, why):
    with pytest.raises(UserError, match=why):
        run("edit", project=film, ops=[{"op": "chart", **args}])


def test_a_chart_title_never_draws_numbers_nobody_gave(run):
    """Values that cannot be read were once taken from the names of the points, and a template's own numbers went out unnoticed."""
    p = run("project_create", name="truth").data["project"]
    for template, text in (("line_chart", {"title": "x", "values": ["a", "b"]}), ("bar_chart", {"title": "x", "items": ["W48=120", "W49 180"]}), ("bar_chart", {"title": "x", "items": ["W48=120", "W49=many"]})):
        with pytest.raises(UserError, match="not a number|two parts"):
            run("edit", project=p, ops=[{"op": "title", "template": template, "text": text}])
    r = run("edit", project=p, ops=[{"op": "title", "template": "bar_chart"}]).data
    assert any("sample" in w for w in r["warnings"])
    found = lambda: any("sample numbers" in str(q) for q in run("check", project=p).data["issues"])  # noqa: E731
    assert found()
    run("edit", project=p, ops=[{"op": "chart", "clip": r["results"]["clip"], "data": {"Mon": 3, "Tue": 5}}])
    assert not found()
