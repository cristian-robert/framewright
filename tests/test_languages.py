"""Every text of a film goes out once and comes back as a sequence per language; a second round asks only for what is new."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from framewright.core import transcript as tx
from framewright.core.errors import UserError
from framewright.interchange import languages as lg
from framewright.ops import retitle

EN = {
    "Comenzi pe zile": "Orders per day", "Luni": "Monday", "Marți": "Tuesday", "Sursa: magazin": "Source: shop", "Ana Pop": "Ana Pop", "Bucătar": "Head chef and founder", "O săptămână bună": "A good week",
    "bună": "good", "Cumpără acum": "Buy now", "Capitolul unu": "Chapter one", "Înainte": "Before", "După": "After", "Livrare în două zile": "Delivery in two days", "Salut": "Hello", "și bun venit": "and welcome",
}  # fmt: skip


@pytest.fixture
def film(run, request, media, tmp_path):
    p = run("project_create", name=request.node.name[:40], format="1080x1920", fps=30).data["project"]
    a = run("media_import", project=p, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "duration": 10},
        {"op": "chart", "type": "bar", "data": {"Luni": 1299.5, "Marți": 800}, "title": "Comenzi pe zile", "source": "Sursa: magazin", "lang": "ro", "format": {"money": "RON"}, "highlight": "Luni", "at": 0, "duration": 4, "name": "orders"},
        {"op": "title", "template": "lt_boxed", "text": {"name": "Ana Pop", "role": "Bucătar"}, "at": 4, "duration": 3},
        {"op": "add", "text": {"text": "O săptămână bună", "size": 90, "spans": [{"match": "bună", "color": "#FF0000"}]}, "at": 7, "duration": 3, "name": "headline"},
        {"op": "add", "text": "1.299,50 lei", "at": 7, "duration": 3, "y": "70%", "name": "price"}, {"op": "add", "text": "24.12.2026", "at": 7, "duration": 3, "y": "75%"}, {"op": "add", "text": "exemplu.ro", "at": 7, "duration": 3, "y": "80%"},
        {"op": "add", "html": "<div><style>.a{color:red}</style><h1 class=\"a\">Cumpără acum</h1><p>Livrare în două zile</p><script>var x='Nu atinge';</script></div>", "at": 8, "duration": 1},
        {"op": "marker", "at": 1, "name": "Capitolul unu", "kind": "chapter"},
        {"op": "captions", "cues": [[0, 1.5, "Salut"], [2, 3, "și bun venit"]], "style": "clean"},
    ])  # fmt: skip
    return p, tmp_path / "texts"


def out(run, p, d, langs=("en",)):
    return run("interchange", project=p, action="export", path=str(d), options={"texts": list(langs)}).data


def fill(f, words=EN):
    d = json.loads(f.read_text())
    for r in d["texts"]:
        if not r["translation"] and r["source"] in words:
            r["translation"] = words[r["source"]]
    f.write_text(json.dumps(d, ensure_ascii=False))
    return d


def back(run, p, d, **o):
    return run("interchange", project=p, action="import", path=str(d), options={"texts": True, **o}).data


def clips(engine, p, s):
    return [c for t in engine.store(p).doc.sequences[s].tracks for c in t.clips]


def test_every_text_goes_out_once_and_numbers_translate_themselves(run, film):
    p, d = film
    run("edit", project=p, ops=[{"op": "add_sequence", "name": "Wide", "id": "wide", "copy_of": "main"}])
    r = out(run, p, d, ("en", "de"))
    assert r["from"] == "ro" and set(r["languages"]) == {"en", "de"}
    rows = {q["source"]: q for q in json.loads((d / f"{p}.en.json").read_text())["texts"]}
    assert set(EN) - {"Înainte", "După"} <= set(rows) and "Nu atinge" not in rows
    assert rows["1.299,50 lei"]["translation"] == "RON\u00a01,299.50" and rows["24.12.2026"]["translation"] == "12/24/2026" and rows["exemplu.ro"]["translation"] == "exemplu.ro"
    assert {rows[k]["state"] for k in ("1.299,50 lei", "24.12.2026", "exemplu.ro")} == {"auto"} and rows["O săptămână bună"]["state"] == "new" and rows["O săptămână bună"]["room"] >= 16
    assert "wide" in rows["Luni"]["where"] and len(rows["Luni"]["places"]) == 2
    with (d / f"{p}.de.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    assert [q["source"] for q in table] == list(rows) and next(q for q in table if q["source"] == "1.299,50 lei")["translation"] == "1.299,50\u00a0RON"


def test_it_comes_back_as_a_film_of_its_own(run, engine, film):
    p, d = film
    out(run, p, d)
    fill(d / f"{p}.en.json")
    r = back(run, p, d)
    assert r["made"] == [{"sequence": "main-en", "language": "en", "of": "main"}] and "missing" not in r
    cs = clips(engine, p, "main-en")
    chart = next(c.chart for c in cs if c.chart)
    assert chart.title == "Orders per day" and chart.words == {"Luni": "Monday", "Marți": "Tuesday"} and chart.lang == "en" and chart.rows == [["Luni", 1299.5], ["Marți", 800]] and chart.highlight == "Luni"
    from framewright.render.charts import data_of, find

    q = data_of(chart)
    assert q.shown == ["Monday", "Tuesday"] and q.say(1299.5) == "RON\u00a01,299.50" and find(q, "Luni") == 0
    said = [c.text.text for c in cs if c.text]
    assert "Head chef and founder" in " ".join(said) and "RON\u00a01,299.50" in said and "A good week" in said
    head = next(c for c in cs if c.name == "headline")
    assert head.text.spans[0].match == "good"
    page = next(c for c in cs if c.html).html.html
    assert "Buy now" in page and "Delivery in two days" in page and "Nu atinge" in page and ".a{color:red}" in page and "Cumpără" not in page
    cap = next(c for c in cs if c.captions).captions
    assert [w.text for w in cap.words or cap.cues] == ["Hello", "and", "welcome"] and (cap.words or cap.cues)[1].t0 == 2
    s = engine.store(p).doc.sequences["main-en"]
    assert next(m.name for m in s.markers if m.kind == "chapter") == "Chapter one"
    assert engine.store(p).doc.sequences["main"].markers[0].name == "Capitolul unu" and not set(c.id for c in cs) & set(c.id for c in clips(engine, p, "main"))
    assert not np.array_equal(engine.frames(engine.store(p).doc, "main-en", [3], 270)[0], engine.frames(engine.store(p).doc, "main", [3], 270)[0])


def test_a_title_is_made_again_so_its_box_fits_the_new_words(run, engine, film):
    p, d = film
    out(run, p, d)
    fill(d / f"{p}.en.json")
    back(run, p, d)
    doc = engine.store(p).doc
    a, b = (next(g for g in retitle.groups(doc, doc.sequences[s])) for s in ("main", "main-en"))
    width = lambda g: max(c.shape.w if isinstance(c.shape.w, (int, float)) else max(k["v"] for k in c.shape.w["kf"]) for c in g.clips if c.shape)  # noqa: E731
    assert b.fields["role"] == "Head chef and founder" and width(b) > width(a) + 60
    assert [c.start for c in a.clips] == [c.start for c in b.clips] and len({c.group for c in b.clips}) == 1


def test_the_second_round_asks_only_for_what_is_new(run, engine, film):
    p, d = film
    out(run, p, d)
    fill(d / f"{p}.en.json")
    back(run, p, d)
    head = next(c.id for c in clips(engine, p, "main") if c.name == "headline")
    twin = next(c.id for c in clips(engine, p, "main-en") if c.name == "headline")
    run("edit", project=p, ops=[{"op": "set", "clip": head, "text.text": "O săptămână foarte bună"}, {"op": "add", "text": "Text nou", "at": 5, "duration": 1}, {"op": "set", "clip": "orders", "title": "Comenzi"}])
    assert any("changed after this en version" in q["what"] for q in run("check", project=p, sequence="main-en").data["issues"])
    r = out(run, p, d)["languages"]["en"]
    assert r["to_translate"] == 3 and r["new"] == ["Text nou"] and any("O săptămână foarte bună" in q for q in r["changed"]) and r["dropped"] == 2
    rows = {q["source"]: q for q in json.loads((d / f"{p}.en.json").read_text())["texts"]}
    assert rows["O săptămână foarte bună"]["earlier"] == {"source": "O săptămână bună", "translation": "A good week"} and rows["Luni"]["translation"] == "Monday"
    fill(d / f"{p}.en.json", {"O săptămână foarte bună": "A very good week", "Text nou": "New text"})
    r = back(run, p, d)
    assert r["made"][0]["rebuilt"] and r["missing"] == {"en": ["Comenzi"]}
    cs = clips(engine, p, "main-en")
    assert next(c for c in cs if c.name == "headline").id == twin and next(c for c in cs if c.name == "headline").text.text == "A very good week"
    for f in d.iterdir():  # the files are lost: the project itself remembers
        f.unlink()
    assert out(run, p, d)["languages"]["en"]["to_translate"] == 1


def test_a_version_changed_by_hand_is_left_alone(run, engine, film):
    p, d = film
    out(run, p, d)
    fill(d / f"{p}.en.json")
    back(run, p, d)
    run("edit", project=p, sequence="main-en", ops=[{"op": "set", "clip": "headline", "y": "30%"}])
    with pytest.raises(UserError, match="changed by hand"):
        back(run, p, d)
    back(run, p, d, replace=True)
    assert next(c for c in clips(engine, p, "main-en") if c.name == "headline").transform.y == "50%"


def test_missing_long_and_wrong_texts_are_named(run, engine, film):
    p, d = film
    out(run, p, d)
    f = d / f"{p}.en.csv"
    rows = list(csv.reader(f.open(encoding="utf-8-sig", newline="")))
    for r in rows[1:]:
        if r[1] == "O săptămână bună":
            r[2] = "A week that was really very fine for everybody who works here with us and for all of our customers in every single city of the country as well"
        elif r[1] == "24.12.2026":
            r[2] = "12/25/2026"
        elif r[1] != "Cumpără acum" and not r[2]:
            r[2] = EN[r[1]]
    (d / f"{p}.en.json").unlink()
    with f.open("w", encoding="cp1250", errors="replace", newline="") as g:  # as Excel writes it on a Romanian Windows
        csv.writer(g, delimiter=";").writerows(rows)
    text = f.read_bytes().decode("cp1250")
    f.write_text(text.replace("S?pt", "Săpt"), encoding="utf-8")
    keep = {lg.key(r[1]): r for r in rows[1:]}
    table = list(csv.reader(f.open(encoding="utf-8", newline=""), delimiter=";"))
    for r in table[1:]:
        r[1] = keep[r[0]][1]
    with f.open("w", encoding="utf-8", newline="") as g:
        csv.writer(g, delimiter=";").writerows(table)
    r = back(run, p, d)
    assert r["missing"] == {"en": ["Cumpără acum"]}
    look = " | ".join(r["look_at"]["en"])
    assert "too long" in look and "characters and is drawn at" in look and 'other numbers: "24.12.2026" became "12/25/2026"' in look and '"good" is to be highlighted' in look


def test_speech_is_captioned_in_the_other_language(run, engine, film, request):
    p, d = film
    doc = engine.store(p).doc
    a = next(iter(doc.assets))
    said = "Bună ziua tuturor. Astăzi vindem flori.".split()
    tx.save(doc, a, {"lang": "ro", "words": [{"t0": i * 0.6, "t1": i * 0.6 + 0.5, "text": w} for i, w in enumerate(said)]})
    run("edit", project=p, ops=[{"op": "add_sequence", "name": "Talk", "id": "talk"}])
    run("edit", project=p, sequence="talk", ops=[{"op": "add", "asset": a, "duration": 5}, {"op": "captions", "style": "clean", "keywords": ["flori"]}])
    r = run("interchange", project=p, action="export", path=str(d), sequence="talk", options={"texts": ["en"]}).data
    assert r["from"] == "ro"
    rows = json.loads((d / f"{p}.en.json").read_text())["texts"]
    lines = [q["source"] for q in rows if "speech in" in q["where"]]
    assert " ".join(lines) == " ".join(said)
    fill(d / f"{p}.en.json", {**dict(zip(lines, ["Good day everyone. Today we sell flowers."] if len(lines) == 1 else ["Good day everyone.", "Today we sell flowers."])), "flori": "flowers"})
    r = run("interchange", project=p, action="import", path=str(d), sequence="talk", options={"texts": True}).data
    assert "speech" in r
    from framewright.library.captions import pages_for

    s = engine.store(p).doc.sequences["talk-en"]
    c = next(c for t in s.tracks for c in t.clips if c.captions)
    pages, _ = pages_for(engine.store(p).doc, s, c)
    assert " ".join(w.text for q in pages for w in q.words) == "Good day everyone. Today we sell flowers." and c.captions.keywords == ["flowers"]
    assert out(run, p, d)["languages"]["en"].get("done")


def test_all_languages_export_in_one_job(run, engine, film):
    p, d = film
    with pytest.raises(UserError, match="no language versions yet"):
        run("export", project=p, versions="languages")
    out(run, p, d, ("en", "de"))
    fill(d / f"{p}.en.json")
    back(run, p, d)
    q = engine.store(p).doc
    assert {"main-en", "main-de"} <= set(q.sequences)
    from framewright.server import tools

    seen = []
    old, tools._export_one = tools._export_one, lambda eng, doc, plan, tell, j: seen.append(plan["dest"].split("/")[-1]) or {"path": plan["dest"]}
    try:
        run("export", project=p, versions="languages", preset="draft")
    finally:
        tools._export_one = old
    assert len(seen) == 3 and sum("-en-" in s for s in seen) == 1 and sum("-de-" in s for s in seen) == 1


def test_what_goes_without_a_translator():
    f = lg.by_itself
    assert f("1.299,50 lei", "ro", "en") == "RON\u00a01,299.50" and f("€1,299.50", "en", "ro") == "1.299,50\u00a0€" and f("12,5%", "ro", "en") == "12.5%" and f("+3,5%", "ro", "en") == "+3.5%"
    assert f("24.12.2026", "ro", "en") == "12/24/2026" and f("2026", "ro", "en") == "2026" and f("09:41", "ro", "en") == "09:41" and f("exemplu.ro/oferte", "ro", "en") == "exemplu.ro/oferte" and f("SAVE20", "ro", "en") == "SAVE20"
    assert f("Bună", "ro", "en") is None and f("3 kg de mere", "ro", "en") is None
    assert lg.figures("1.299,50 lei în 24.12") == lg.figures("RON 1,299.50 on 24.12") != lg.figures("1.399,50 lei în 24.12")
    page = '<head><title>x</title></head><p>Unu &amp; doi</p><img alt="poză"><input placeholder="Caută">'
    assert lg.page_words(page, lambda s: s.upper()) == '<head><title>X</title></head><p>UNU &amp; DOI</p><img alt="poză"><input placeholder="CAUTĂ">'
    with pytest.raises(UserError, match="does not say its language"):
        from pathlib import Path
        import tempfile

        q = Path(tempfile.mkdtemp()) / "a.csv"
        q.write_text("source,translation\na,b\n")
        lg.read_file(q)


def test_counting_numbers_and_an_existing_sequence(run, engine, film):
    from framewright.core.anim import EvalCtx
    from framewright.render.text import current_text

    p, d = film
    run("edit", project=p, ops=[{"op": "add", "text": {"text": "", "counter": {"from": 0, "to": 1299.5, "duration": 1, "decimals": 2, "sep": ".", "suffix": " de comenzi"}}, "at": 7, "duration": 2, "name": "count", "y": "20%"}])
    c = next(c for c in clips(engine, p, "main") if c.name == "count")
    assert current_text(c.text, EvalCtx(t=1.5, dur=2)) == "1.299,50 de comenzi"
    out(run, p, d)
    fill(d / f"{p}.en.json", {**EN, " de comenzi": " orders", "de comenzi": "orders"})
    run("edit", project=p, ops=[{"op": "add_sequence", "name": "Dubbed", "id": "dubbed", "copy_of": "main"}])
    r = back(run, p, d / f"{p}.en.json", into="dubbed")
    assert r["made"][0]["sequence"] == "dubbed"
    c = next(c for c in clips(engine, p, "dubbed") if c.name == "count")
    assert current_text(c.text, EvalCtx(t=1.5, dur=2)) == "1,299.50 orders"


def test_a_page_from_a_file_still_finds_its_pictures(run, engine, film, tmp_path):
    p, d = film
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<html><head></head><body><h1>Cumpără acum</h1><img src='logo.png'></body></html>")
    run("edit", project=p, ops=[{"op": "add", "html": str(tmp_path / "web" / "index.html"), "at": 2, "duration": 1, "name": "page"}])
    out(run, p, d)
    fill(d / f"{p}.en.json")
    back(run, p, d)
    h = next(c for c in clips(engine, p, "main-en") if c.name == "page").html
    assert h.path is None and "Buy now" in h.html and f'<base href="{(tmp_path / "web").resolve().as_uri()}/">' in h.html
    assert "Cumpără" in (tmp_path / "web" / "index.html").read_text()


# --------------------------------------------------------------------------- nothing is lost


LINES = {"Bine ai venit la noi.": "Welcome to our shop.", "Livrare în două zile.": "Delivery in two days.", "Sună acum la noi.": "Call us right now."}


def spoken(t0, text):
    return [{"t0": round(t0 + i * 0.3, 2), "t1": round(t0 + i * 0.3 + 0.25, 2), "text": w} for i, w in enumerate(text.split())]


@pytest.fixture
def talk(run, engine, media, request, tmp_path):
    """Two films cut from one recording: main shows its beginning, teaser its end."""
    p = run("project_create", name=request.node.name[:40], format="360x640", fps=30).data["project"]
    a = run("media_import", project=p, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    tx.save(engine.store(p).doc, a, {"lang": "ro", "words": [w for t, s in zip((0.2, 2.6, 7), LINES) for w in spoken(t, s)]})
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 5}, {"op": "captions", "style": "clean"}, {"op": "add_sequence", "name": "Teaser", "id": "teaser"}])
    run("edit", project=p, sequence="teaser", ops=[{"op": "add", "asset": a, "src_in": 6.5, "src_out": 9.5}, {"op": "captions", "style": "clean"}])
    return p, a, tmp_path / "texts"


def heard(engine, p, a):
    got = tx.load(engine.store(p).doc, a, "en")
    return " ".join(w["text"] for w in got["words"]) if got else None


def captioned(engine, p, s):
    doc = engine.store(p).doc
    return " ".join(w.text for w in tx.timeline_words(doc, doc.seq(s), None, "en"))


def test_films_from_one_recording_keep_their_own_captions(run, engine, talk):
    p, a, d = talk
    out(run, p, d)
    fill(d / f"{p}.en.json", LINES)
    back(run, p, d)
    assert captioned(engine, p, "main-en") == "Welcome to our shop. Delivery in two days." and captioned(engine, p, "teaser-en") == "Call us right now."


def test_an_import_replaces_only_what_it_translates_and_undo_brings_all_back(run, engine, talk):
    p, a, d = talk
    mine = [w for t, s in zip((0.2, 2.6, 7), ("Welcome, friends.", "Two days, no more.", "Call us.")) for w in spoken(t, s)]
    run("transcript_edit", project=p, asset=a, translation={"language": "en", "lines": [[0.2, 1.7, "Welcome, friends."], [2.6, 3.8, "Two days, no more."], [7, 8.2, "Call us."]]})
    before = heard(engine, p, a)
    assert before == " ".join(w["text"] for w in mine)
    out(run, p, d)
    f = d / f"{p}.en.json"
    q = json.loads(f.read_text())
    for r in q["texts"]:
        r["translation"] = "Call us right now." if r["source"].startswith("Sună") else ""
    f.write_text(json.dumps(q))
    (d / f"{p}.en.csv").unlink()
    r = back(run, p, d)
    assert "missing" not in r and heard(engine, p, a) == "Welcome, friends. Two days, no more. Call us right now."
    run("project_history", project=p, action="undo")
    assert heard(engine, p, a) == before and "main-en" not in engine.store(p).doc.sequences
    run("project_history", project=p, action="redo")
    assert heard(engine, p, a) == "Welcome, friends. Two days, no more. Call us right now." and "main-en" in engine.store(p).doc.sequences
    run("transcript_edit", project=p, asset=a, translation={"language": "en", "lines": [[0.2, 1.7, "Written afterwards."]]})
    r = run("project_history", project=p, action="undo").data
    assert "stays" in r["undo"][0] and heard(engine, p, a) == "Written afterwards."


def test_a_missing_line_is_asked_for_again(run, engine, talk):
    p, a, d = talk
    out(run, p, d)
    fill(d / f"{p}.en.json", {k: v for k, v in LINES.items() if not k.startswith("Livrare")})
    assert back(run, p, d)["missing"] == {"en": ["Livrare în două zile."]}
    assert "Livrare" in captioned(engine, p, "main-en")  # better the original words than none
    for f in d.iterdir():
        f.unlink()
    assert out(run, p, d)["languages"]["en"]["new"] == ["Livrare în două zile."]
    fill(d / f"{p}.en.json", {"Livrare în două zile.": "Delivery in two days."})
    back(run, p, d)
    assert captioned(engine, p, "main-en") == "Welcome to our shop. Delivery in two days."


def test_an_import_that_fails_leaves_the_transcript(run, engine, talk, monkeypatch):
    p, a, d = talk
    out(run, p, d)
    fill(d / f"{p}.en.json", LINES)
    monkeypatch.setattr(lg, "_stamp", lambda s, n=[0]: n.append(0) or (1 / 0 if len(n) > 3 else "x"))
    with pytest.raises(ZeroDivisionError):
        lg.read(engine.store(p), d)
    assert heard(engine, p, a) is None and "main-en" not in engine.store(p).doc.sequences


def test_scenes_inside_a_film_come_along(run, engine, film):
    p, d = film
    run("edit", project=p, ops=[{"op": "add", "text": "Interior", "at": 5, "duration": 1, "name": "in"}])
    run("edit", project=p, ops=[{"op": "nest", "clip": "in", "name": "Scene"}])
    run("interchange", project=p, action="export", path=str(d), sequence="main", options={"texts": ["en"]})
    fill(d / f"{p}.en.json", {**EN, "Interior": "Inside"})
    r = run("interchange", project=p, action="import", path=str(d), sequence="main", options={"texts": True}).data
    assert len(r["made"]) == 2
    inner = next(c.sequence for c in clips(engine, p, "main-en") if c.sequence)
    assert [c.text.text for c in clips(engine, p, inner)] == ["Inside"] and inner != next(c.sequence for c in clips(engine, p, "main") if c.sequence)
    r = back(run, p, d / f"{p}.en.json", into="main")
    assert any("keeps its language" in q for q in r["look_at"]["en"])


def test_text_with_digits_is_not_made_an_amount():
    f = lg.by_itself
    for s in ("0740 123 456", "+40 740 123 456", "021.123.4567", "1.2.3", "2024 2025", "10 11 12", "10.30", "2026", "24/7", "010101", "1960229123456"):
        assert f(s, "ro", "en") == s, s
    assert f("12 500", "ro", "en") == "12 500" and f("12.500", "ro", "en") == "12,500" and f("1,299", "en", "de") == "1.299" and f("1.299 lei", "ro", "en") == "RON\u00a01,299" and f("600 123 456", "pl", "en") == "600 123 456"


def test_counting_numbers_and_units_survive_a_language(run, engine, film):
    p, d = film
    run("edit", project=p, ops=[
        {"op": "title", "template": "counter", "text": "4,8|nota", "at": 0, "duration": 3}, {"op": "chart", "type": "column", "data": {"Luni": "12 comenzi", "Marți": "15 comenzi"}, "at": 4, "duration": 2, "name": "units", "lang": "ro"},
        {"op": "slides", "at": 8, "slides": [{"heading": "Bună", "columns": [{"heading": "Vechi", "items": [["Viteză", "trei zile"]]}, {"heading": "Nou", "items": [["Viteză", "o zi"], "Simplu"]}], "duration": 2}]},
    ])  # fmt: skip
    out(run, p, d)
    fill(d / f"{p}.en.json", {**EN, "nota": "rating", "comenzi": "orders", "Bună": "Good", "Vechi": "Old", "Nou": "New", "Viteză": "Speed", "trei zile": "three days", "o zi": "one day", "Simplu": "Simple"})
    r = back(run, p, d)
    assert "missing" not in r
    cs = clips(engine, p, "main-en")
    chart = next(c.chart for c in cs if c.name == "units")
    from framewright.render.charts import data_of

    assert data_of(chart).say(12) == "12\u00a0orders" and chart.formats["value"]["unit"] == "comenzi"
    assert next(c.slide for c in cs if c.slide).columns[1]["items"] == [["Speed", "one day"], "Simple"]
    assert any(c.text and c.text.counter and c.text.counter.get("point", ".") == "." for c in cs) and any(c.text and c.text.counter and c.text.counter.get("point") == "," for c in clips(engine, p, "main"))
    from framewright.server.tools import _blame

    _blame(engine, {"project": p})  # what export asks first: no clip holds a value that cannot be used
