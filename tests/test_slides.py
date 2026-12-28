"""Slides fit their words to every shape, go on over a second slide when there are too many, and stay one object."""

from __future__ import annotations

import json

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.model import SlideSpec
from framewright.render import slides as sl

LONG = "Clienții care au cumpărat o dată de la noi revin în medie de trei ori pe an și recomandă magazinul prietenilor lor"
SHAPES = [(1080, 1920), (1080, 1350), (1080, 1080), (1920, 1080)]
SET = [
    {"heading": "Cinci lucruri pe care *clienții* le întreabă", "text": "Și cum răspunzi", "kicker": "Ghid"}, {"heading": "De ce revin", "items": ["Flori proaspete", ["Livrare", "în aceeași zi"]], "numbered": True},
    {"text": LONG, "author": "Ana Pop"}, {"number": "3 din 4", "text": "vin prin prieteni"}, {"heading": "Programul", "items": [["09:00", "Deschidere"], ["10:30", "Atelier"]]},
    {"heading": "Înainte și acum", "columns": [{"heading": "Înainte", "items": ["Pe hârtie", "A doua zi"]}, {"heading": "Acum", "items": ["În aplicație", "În zece minute"]}]}, {"heading": "Povestea", "text": LONG + ".\n" + LONG + "."},
]  # fmt: skip


@pytest.fixture
def film(run, request):
    return run("project_create", name=request.node.name[:40], format="1080x1350", fps=30).data["project"]


def add(run, p, slides, **k):
    r = run("edit", project=p, ops=[{"op": "slides", "slides": slides, **k}])
    return r.data["results"], r.data.get("warnings", [])


def ink(engine, p, t, seq="main", width=540):
    """Rows and columns that hold text on a dark ground, as shares of the picture."""
    f = engine.frames(engine.store(p).doc, seq, [t], width)[0][..., :3].astype(int)
    on = np.abs(f - f[2, 2]).max(2) > 60
    ys, xs = np.nonzero(on)
    return (ys.min() / f.shape[0], ys.max() / f.shape[0], xs.min() / f.shape[1], xs.max() / f.shape[1]) if len(ys) else None


def test_the_layout_follows_from_what_is_given(run, engine, film):
    r, w = add(run, film, SET, pages=True)
    assert [q["layout"] for q in r["slides"]] == ["title", "points", "quote", "number", "agenda", "compare", "text"] and not w
    starts = [q["start"] for q in r["slides"]]
    assert starts == sorted(starts) and all(q["text_px"] >= 40 and "notes" not in q for q in r["slides"])
    pages = [c.slide.page for t in engine.store(film).doc.sequences["main"].tracks for c in t.clips if c.slide]
    assert pages[0] == "1/7" and pages[-1] == "7/7"
    assert all(ink(engine, film, q["still"]) for q in r["slides"])
    again, _ = add(run, film, {"heading": "Later"})
    assert again["slides"][0]["start"] == r["end"]  # a further set goes behind what is there


@pytest.mark.parametrize(("w", "h"), SHAPES)
def test_nothing_leaves_the_margins_whatever_the_length(w, h):
    from framewright.core.anim import EvalCtx
    from framewright.ops.slides import _spec

    base = {"colors": [], "ground": "#101114"}
    texts = [*SET, {"heading": LONG, "items": [LONG] * 5}, {"text": LONG * 6, "author": LONG}, {"number": "1.299.450,75 lei", "text": LONG}, {"heading": "Donaudampfschifffahrtsgesellschaft", "text": "x"}, {"heading": LONG, "columns": [{"heading": LONG[:40], "items": [LONG] * 3}] * 2}]
    for d in texts:
        s = _spec({**base, **d}, d, 1)
        a = sl.render_slide(s, EvalCtx(t=9, dur=10, w=w, h=h), 0.25, w, h, min(w, h) / 1080)[..., :3].astype(int)
        on = np.abs(a - a[1, 1]).max(2) > 60
        ys, xs = np.nonzero(on)
        ml, mt, mr, mb = (q * 0.25 for q in sl.margins(w, h))
        assert ys.min() >= mt - 4 and ys.max() <= a.shape[0] - mb * 0.4 and xs.min() >= ml - 4 and xs.max() <= a.shape[1] - mr + 5, (d, ys.min(), ys.max(), xs.min(), xs.max())


def test_long_lists_and_texts_go_on_over_more_slides(run, engine, film):
    r, w = add(run, film, [{"heading": "Ce spun clienții", "items": [f"{i}. {LONG}" for i in range(9)]}])
    cs = [c.slide for t in engine.store(film).doc.sequences["main"].tracks for c in t.clips if c.slide]
    assert len(cs) == len(r["slides"]) >= 2 and [i for c in cs for i in c.items] == [f"{i}. {LONG}" for i in range(9)] and "goes on over" in w[0]
    assert all(q["text_px"] >= 34 for q in r["slides"])
    r, _ = add(run, film, [{"heading": "Ce spun clienții", "items": [f"{i}. {LONG}" for i in range(9)]}], split=False)
    assert len(r["slides"]) == 1 and "px high" in r["slides"][0]["notes"][0]
    assert any("px high" in q["what"] for q in run("check", project=film).data["issues"])


def test_marked_words_take_the_main_colour(run, engine, film):
    r, _ = add(run, film, {"heading": "Un *cuvânt* aici"}, colors=["#FF3030"])
    f = engine.frames(engine.store(film).doc, "main", [r["slides"][0]["still"]], 540)[0][..., :3].astype(int)
    red, white = (f[..., 0] > 180) & (f[..., 1] < 110), f.min(2) > 200
    assert red.sum() > 500 and white.sum() > 500 and not (f[..., 2] > 250).all()
    assert sl.plan(SlideSpec(heading="2 * 3 = 6", layout="title"), 1080, 1080, 1).text  # a lone star is only a star


def test_points_come_one_by_one_and_on_words(run, engine, project):
    from framewright.core import transcript as tx

    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 8}])
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": [{"t0": 2.0, "t1": 2.4, "text": "fresh"}, {"t0": 5.0, "t1": 5.4, "text": "delivery"}]})
    r, _ = add(run, p, [{"items": ["Fresh", "Delivery"], "duration": 8, "reveal": ["@fresh", "@delivery"]}], at=0, track="v2")
    c = r["slides"][0]["clip"]
    low = lambda t: (ink(engine, p, t, width=320) or (0, 0))[1]  # noqa: E731
    s = engine.store(p).doc.seq("main").find(c)[1]
    assert s.slide.reveal == [2, 5] and {"slide.reveal.0", "slide.reveal.1"} <= set(s.ties)
    assert ink(engine, p, 1.5, width=320) is None and low(4.5) < low(6)
    add(run, p, [{"items": ["A", "B", "C"], "duration": 6}], reveal="one_by_one", at=10, track="v2")
    q = [c for t in engine.store(p).doc.sequences["main"].tracks for c in t.clips if c.slide][-1]
    assert len(q.slide.reveal) == 3 and q.slide.reveal == sorted(q.slide.reveal) and q.slide.reveal[-1] < 5


def test_changed_resized_translated_and_in_a_template(run, engine, film, tmp_path):
    r, _ = add(run, film, [{"heading": "De ce revin", "items": ["Unu", "Doi"], "name": "why"}])
    cid = r["slides"][0]["clip"]
    run("edit", project=film, ops=[{"op": "slides", "clip": cid, "slides": {"items": ["Unu", "Doi", "Trei"]}, "theme": "light", "ground": "#FFFFFF"}, {"op": "set", "clip": cid, "heading": "De ce se întorc"}])
    s = engine.store(film).doc.seq("main").find(cid)[1].slide
    assert s.items == ["Unu", "Doi", "Trei"] and s.heading == "De ce se întorc" and s.theme == "light"
    run("edit", project=film, ops=[{"op": "add_sequence", "name": "Wide", "id": "wide", "copy_of": "main"}])
    run("edit", project=film, sequence="wide", ops=[{"op": "resize", "width": 1920, "height": 1080}])
    a, b = ink(engine, film, 2), ink(engine, film, 2, "wide", 960)
    assert a[2] == pytest.approx(0.085, abs=0.01) and b[2] == pytest.approx(0.09, abs=0.01) and b[1] < 0.9
    d = tmp_path / "t"
    run("interchange", project=film, action="export", path=str(d), options={"texts": ["en"], "from": "ro"})
    f = d / f"{film}.en.json"
    q = json.loads(f.read_text())
    en = {"De ce se întorc": "Why they come back", "Unu": "One", "Doi": "Two", "Trei": "Three"}
    for x in q["texts"]:
        x["translation"] = en[x["source"]]
    f.write_text(json.dumps(q))
    run("interchange", project=film, action="import", path=str(d), options={"texts": True})
    s = next(c.slide for t in engine.store(film).doc.sequences["wide-en"].tracks for c in t.clips if c.slide)
    assert s.heading == "Why they come back" and s.items == ["One", "Two", "Three"]
    got = run("edit", project=film, ops=[{"op": "save_template", "name": "slide set"}]).data["results"]["text_slots"]
    assert set(got) == {"why.heading", "why.items"}
    try:
        run("edit", project=film, ops=[{"op": "apply_template", "name": "slide set", "text": {"why.heading": "Altceva", "why.items": "Patru | Cinci = cu detaliu"}, "sequence": "Alt"}])
        s = next(c.slide for t in engine.store(film).doc.sequences["alt"].tracks for c in t.clips if c.slide)
        assert s.heading == "Altceva" and s.items == ["Patru", ["Cinci", "cu detaliu"]]
    finally:
        run("edit", project=film, ops=[{"op": "remove_template", "name": "slide set"}])


@pytest.mark.parametrize(("slide", "why"), [
    ({"headline": "x"}, "no field 'headline'"), ({"layout": "points", "heading": "x"}, "needs items"), ({"heading": "x", "columns": [{"heading": "a"}]}, "two or three columns"), ({"layout": "agenda", "items": ["x"]}, "items are pairs"),
    ({"items": ["a", "b"], "reveal": [1]}, "1 moments for 2 items"),
])  # fmt: skip
def test_what_is_wrong_with_a_slide_is_said(run, film, slide, why):
    with pytest.raises(UserError, match=why):
        add(run, film, [slide])


def test_a_comparison_shows_the_details_of_its_points():
    from framewright.core.model import SlideSpec
    from framewright.render.slides import plan, render_slide
    from framewright.core.anim import EvalCtx

    draw = lambda *items, **k: render_slide(SlideSpec(layout="compare", intro=0, columns=[{"heading": "A", "items": list(items)}, {"heading": "B", "items": ["x"]}], **k), EvalCtx(t=3, dur=4), 0.3, 1080, 1080, 1).astype(int)  # noqa: E731
    assert (abs(draw(["Speed", "3 days to ship"]) - draw(["Speed", ""])).max(2) > 80).sum() > 60
    numbered = lambda n: render_slide(SlideSpec(layout="points", intro=0, items=["One", "Two"], numbered=n, align="center"), EvalCtx(t=3, dur=4), 0.3, 1080, 1080, 1).astype(int)  # noqa: E731
    assert (abs(numbered(True) - numbered(False)).max(2) > 80).sum() > 30
    assert plan(SlideSpec(layout="compare", columns=[{"heading": "A", "items": [["Speed", "3 days"]]}, {"heading": "B", "items": []}]), 1080, 1080, 1).text > 0
