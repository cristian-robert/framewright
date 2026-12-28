"""Private data: what counts as private, whether every frame of a recording is covered, that a cover holds nothing of what is below it, and that it stays through editing."""

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

import private_pages as pp
from framewright.ai import _vision_cover as cv
from framewright.ai import _vision_private as rd
from framewright.core import private as pv
from framewright.core.errors import UserError
from framewright.core.model import Cover
from framewright.core.paths import projects_dir
from framewright.media.probe import probe
from framewright.render import covers

IBAN = pp.iban("RO", "TEST0000999912345678")
CNP = pp.cnp("284071912345")
CARD = pp.card("411111234567890")

YES = [
    ("marilena.codrescu@exemplu.ro", "email"), ("Scrie la office @ exemplu.ro", "email"), ("contact: ana_b+x@posta-exemplu.co.uk.", "email"), ("dan©exemplu.ro", "email"),
    ("0722 000 136", "phone"), ("0722000136", "phone"), ("Tel. 021.123.45.67", "phone"), ("+40 (0) 733 000 118", "phone"), ("0040733000118", "phone"), ("(415) 555-0132", "phone"), ("+44 20 7946 0958", "phone"),
    ("Sună la 0744-000-207 sau 0733 000 118", "phone"), (CARD, "card"), ("Card " + CARD.replace(" ", ""), "card"), ("CVV: 482", "card"), ("Expiră 08/29", "card"), (CARD + " 08/29", "card"),
    (IBAN, "iban"), (IBAN.replace(" ", ""), "iban"), ("IBAN: " + IBAN.replace("0", "O", 3), "iban"), (pp.iban("DE", "370400440532013000"), "iban"),
    (CNP, "id"), ("CNP 2840719123455", "id"), ("CUI: " + pp.cui("3871254"), "id"), ("RO" + pp.cui("3871254"), "id"), ("J12/4821/2019", "id"), ("CI seria KX nr. 482913", "id"), ("219-09-4417", "id"),
    ("sk_" "live_9fK2mQx7TbW4zR8uYc3L", "key"), ("ghp_4Tn8Qe2ZpLr6Vx1Bm9KdWs3Y", "key"), ("Parola: Castan!4821", "key"), ("https://a.exemplu.ro/r?token=9fK2mQx7Tb&x=1", "key"), ("Codul tău de verificare este 482913", "key"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc", "key"), ("a3f9c2e17b604d58a3f9c2e17b604d58", "key"),
    ("Strada Plopilor nr. 18, bl. C4, ap. 27", "address"), ("Bd. Libertății 44", "address"), ("Șos. Olteniței 112, sector 4", "address"), ("482 Alder Creek Road", "address"), ("Fairview, TX 75069", "address"),
    ("Marilena Codrescu", "name"), ("CODRESCU MARILENA", "name"), ("Vândut de Dragoș Vintilescu", "name"), ("Salut, Teodora!", "name"), ("lonuț Grigorescu", "name"), ("Dear Harriet,", "name"), ("Nume: Zaharel Brad", "name"),
]  # fmt: skip
NO = [
    "1.249,90 lei", "24.12.2026", "2026-12-24 18:30", "2024-2026", "Comanda nr. 48210", "@fieldnote", "3 kg @ 5 lei", "Versiunea 4.12.0 (20261130)", "192.168.1.20", "10:30 - 12:45", "1.234.567 vizualizări", "$48,120.50", "TVA 21 %",
    "Contul meu", "Mark all as read", "Rose Gold", "Dacia Logan 2019", "Alba Iulia", "Bine ai venit", "Calea lactee", "iPhone 17 Pro Max 256 GB", "Garanție 24 luni", "Livrare în 2-3 zile, 24,99 lei", "Parola", "Password ••••••••", "Email", "Name",
    "1080 x 1920 px", "https://www.exemplu.ro/anunturi/biciclete/oras", "Plan: Business, 25 seats", "build 7f3a91c", "Reducere 20 % până pe 24 decembrie", "0,5 l", "Rating 4.8 (1.204)", "ISO 27001:2022", "24/7", "5941234567890" + " EAN",
]  # fmt: skip


def test_what_is_private():
    for s, kind in YES:
        got, _ = pv.in_line(s)
        assert kind in [h.kind for h in got], (s, got)
    for s in NO:
        got, _ = pv.in_line(s)
        assert not got, (s, [(h.kind, s[h.a : h.b]) for h in got])
    assert len(YES) + len(NO) >= 80


def test_labels_beside_and_above_and_own_words():
    ln = lambda s, x, y, w=0.2: pv.Line(s, (x, y, x + w, y + 0.02))  # noqa: E731
    page = [ln("Parola", 0.1, 0.10), ln("castan-4821", 0.1, 0.13), ln("CVV", 0.1, 0.3, 0.05), ln("482", 0.2, 0.3, 0.05), ln("Preț", 0.1, 0.4), ln("482", 0.1, 0.43), ln("Raport pentru Ăcme Grup", 0.1, 0.6, 0.5)]
    got = {(i, h.kind) for i, h, maybe in pv.page(page, 0.5, words=["Acme"]) if not maybe}
    assert got == {(1, "key"), (3, "card"), (6, "word")}
    table = [ln("Name", 0.05, 0.1), ln("City", 0.4, 0.1), ln("Total", 0.7, 0.1), ln("Zorbek Halvi", 0.05, 0.14), ln("Leeds", 0.4, 0.14), ln("Quill Ombra", 0.05, 0.18), ln("York", 0.4, 0.18)]
    assert {i for i, h, m in pv.page(table, 1.6) if h.kind == "name" and not m} == {3, 5}
    mail = [ln("ana.brad@exemplu.ro", 0.1, 0.1), ln("office@exemplu.ro", 0.1, 0.2)]
    assert [i for i, _, _ in pv.page(mail, 0.5, keep=["office@exemplu.ro"])] == [0]


def test_invented_text_and_hints_give_nothing_away():
    for s, kind in YES:
        h = next(h for h in pv.in_line(s)[0] if h.kind == kind)
        real = s[h.a : h.b]
        fake, hint = pv.made_up(kind, real), pv.hint(kind, real)
        assert fake != real and abs(len(fake) - len(real)) <= max(7, len(real) // 2), (real, fake)
        assert sum(c.isalnum() for c in hint) <= 9 and pv.squash(real) not in pv.squash(hint), (real, hint)
        if kind in ("phone", "card"):
            assert [c.isdigit() for c in fake] == [c.isdigit() for c in real] and fake not in (CARD,)


# --------------------------------------------------------------------------- whole recordings


def boxes(cs: list[Cover], times: list[float], w: int, h: int) -> list[list[tuple[float, float, float, float]]]:
    return [[(b[0] * w, b[1] * h, b[2] * w, b[3] * h) for c in cs for b in covers.places(c, t)] for t in times]


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    d = tmp_path_factory.mktemp("films")
    out = {}
    for name, f in (("scroll", pp.scrolled(pp.account())), ("session", pp.session()), ("bar", pp.scrolled(pp.account(), stops=(900,), bar=110, speed=60)), ("app", pp.fresh_film())):
        out[name] = (f, pp.film(str(d / f"{name}.mp4"), f.frames, 60 if name == "app" else 30))
    return out


@pytest.mark.parametrize("name,most", [("scroll", 20), ("session", 40), ("bar", 26), ("app", 28)])
def test_no_frame_shows_anything_private(films, name, most):
    """Scrolling, a bar the text slides under, typing letter by letter, a page that pushes the other out, a window that fades in, a zoom, a sheet that slides up."""
    f, path = films[name]
    r = rd.read_all(probe(path), 0, None, lambda a, b: None)
    assert len(r.times) == len(f.frames) and len(r.looks) <= most  # of 129, 148, about 50 and 189 pictures
    places, _ = cv.find(rd.Reading.load(json.loads(json.dumps(r.dump(), default=float))), pv.KINDS, [], [])
    cs = [Cover(**c) for c in cv.store(places, r, "blur", None)]
    h, w = f.frames[0].shape[:2]
    n, miss, wrong = pp.tally(f, boxes(cs, r.times, w, h))
    assert n > 300 and not miss, miss
    shown = sum(1 for s in f.says for q, _, v in s if not q.kind and v >= 0.9)
    assert sum(map(len, wrong.values())) < 0.02 * shown, wrong


def test_a_cover_holds_nothing_of_what_is_below(run, engine, tmp_path):
    """Two pages that differ only in the private words give the same picture, to the last pixel, in every style, on the graphics card and off it."""
    a = pp.crm()
    b = pp.crm()
    r = np.random.default_rng(3)
    x = a.array().copy()
    y = b.array().copy()
    for q in a.words:
        if q.kind:
            x0, y0, x1, y1 = (int(v) for v in q.box)
            y[y0 : y1 + 1, x0 : x1 + 1] = r.integers(0, 255, (y1 + 1 - y0, x1 + 1 - x0, 3), np.uint8)
    img = lambda p: np.ascontiguousarray(np.dstack([p[..., ::-1], np.full(p.shape[:2], 255, np.uint8)]))  # noqa: E731
    rr = rd.read_still(img(x))
    places, _ = cv.find(rr, pv.KINDS, [], [])
    assert len(places) == 25
    for n, im in (("x", x), ("y", y)):
        Image.fromarray(im).save(tmp_path / f"{n}.png")
    p = run("project_create", name="same", format="1440x900", fps=30).data["project"]
    ids = [q.split()[0] for q in run("media_import", project=p, paths=[str(tmp_path / "x.png"), str(tmp_path / "y.png")]).data["assets"]]
    run("edit", project=p, ops=[{"op": "add", "asset": ids[0], "duration": 1}, {"op": "add", "asset": ids[1], "duration": 1}])
    st = engine.store(p)
    for style in ("blur", "pixels", "bar", "text"):
        made = cv.store(places, rr, style, None, True)
        with st.edit("covers") as doc:
            for i in ids:
                doc.assets[i].covers = [Cover(**c, id=f"pv_{k}") for k, c in enumerate(made)]
        cs = st.doc.assets[ids[0]].covers
        u, v = (covers.paint(q, cs) for q in (x, y))
        assert np.array_equal(u, v), style
        g, h = engine.frames(st.doc, None, [0.5, 1.5])
        assert np.abs(g[..., :3].astype(int) - h[..., :3]).max() <= 1, style
        assert np.abs(g[..., :3].astype(int) - u).mean() < 1.5, style  # both ways of drawing agree
        # and what is not private is as it was
        for q in a.words:
            if not q.kind:
                x0, y0, x1, y1 = (int(t) for t in q.box)
                assert np.abs(g[y0:y1, x0:x1, :3].astype(int) - x[y0:y1, x0:x1]).mean() < 6, (style, q.text)


def test_only_the_searched_part_is_covered(run, engine, films):
    _, path = films["bar"]
    p = run("project_create", name="part", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("media_tool", project=p, tool="hide_private", asset=a, params={"start": 0, "end": 0.4, "what": "email"})
    c = engine.store(p).doc.assets[a].covers[0]
    assert covers.places(c, 0.1) and not covers.places(c, 0.6)
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    said = [q for q in run("check", project=p).data["issues"] if "searched for private" in q["what"]]
    assert said and "0.0-0.4" in said[0]["what"]


def words_of(f: pp.Film, i: int) -> list[tuple[float, float, float, float]]:
    return [b for q, b, v in f.says[i] if q.kind and v > 0.5]


def test_covers_stay_through_cuts_speed_zoom_and_devices(run, engine, films):
    f, path = films["scroll"]
    p = run("project_create", name="stay", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    r = run("media_tool", project=p, tool="hide_private", asset=a, params={"style": "bar", "color": "#00FF00"}).data
    assert r["count"] >= 21 and r["cost"]["pictures"] == len(f.frames) and r["cost"]["read"] <= 20
    assert "marilena" not in json.dumps(r).lower() and "0722 481" not in json.dumps(r)
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_in": 0.2, "src_out": 1.2}, {"op": "add", "asset": a, "src_in": 1.2, "src_out": 3.2}, {"op": "speed", "clip": "$1", "speed": 2}, {"op": "add", "asset": a, "src_in": 0.0, "src_out": 0.4},
        {"op": "zoom", "clip": "$3", "to": 2, "start": 0, "end": 0.4, "focus": [0.4, 0.3]},
    ])  # fmt: skip
    d = engine.store(p).doc
    ts = [0.0, 0.5, 0.8, 1.1, 1.4, 1.8]
    for t, img in zip(ts, engine.frames(d, None, ts), strict=True):
        src = 0.2 + t if t < 1 else 1.2 + (t - 1) * 2
        i = round(src * 30)
        for x0, y0, x1, y1 in words_of(f, i):
            part = img[int(y0) + 1 : int(y1) - 1, int(x0) + 1 : int(x1) - 1, :3].astype(int)
            assert (np.abs(part - [0, 255, 0]).max(-1) < 60).mean() > 0.97, (t, i)
    # zoomed in: the green is twice as large, and there is no dark letter left where a name was
    big = engine.frames(d, None, [2.2])[0][..., :3].astype(int)
    assert (np.abs(big - [0, 255, 0]).max(-1) < 60).sum() > 20000
    run("edit", project=p, ops=[{"op": "device", "clip": d.seq().tracks[0].clips[0].id, "size": "large"}])
    phone = engine.frames(engine.store(p).doc, None, [0.5])[0][..., :3].astype(int)
    assert (np.abs(phone - [0, 255, 0]).max(-1) < 60).sum() > 8000


def test_changing_covers_by_hand(run, engine, films):
    _, path = films["bar"]
    p = run("project_create", name="hand", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "app"}])
    look = lambda: [q for q in run("check", project=p).data["issues"] if "private data" in q["what"]]  # noqa: E731
    assert look() and look()[0]["level"] == "warning" and "hide_private" in look()[0]["fix"]
    run("media_tool", project=p, tool="hide_private", asset=a, params={"what": ["email", "phone"], "keep": ["0722 000 136"], "add": [{"box": [0.05, 0.8, 0.3, 0.84], "t": 0.1}, {"box": [0.8, 0.9, 1, 1], "start": 0.5, "end": 0.7}]})
    assert not look()  # it was searched; what stays open is a decision
    cs = lambda: engine.store(p).doc.assets[a].covers  # noqa: E731
    assert {c.what for c in cs()} == {"email", "phone", "place"} and not any(c.hint.startswith("07") and c.hint.endswith("6") for c in cs())
    moving, still = [c for c in cs() if c.what == "place"]
    y = [covers.places(moving, t)[0][1] for t in (0.1, 0.7)]
    assert y[0] == pytest.approx(0.8, abs=0.002) and y[1] < 0.75  # it went up with its page
    assert not covers.places(still, 0.4) and covers.places(still, 0.6)
    mail = next(c.id for c in cs() if c.what == "email")
    r = run("edit", project=p, ops=[{"op": "cover", "clip": "app", "only": [mail], "style": "text"}, {"op": "cover", "clip": "app", "remove": "phone"}, {"op": "cover", "asset": a, "add": [{"box": [0, 0, 0.2, 0.05]}], "color": "#000000"}]).data
    assert r["warnings"] and {c.what for c in cs()} == {"email", "place"} and next(c for c in cs() if c.id == mail).style == "text" and cs()[-1].style == "bar"
    for bad, why in (({"remove": ["pv_none"]}, "no cover"), ({"add": [{"box": [0.5, 0.5, 0.4, 0.6]}]}, "not understood"), ({"add": [{"box": [0, 0, 0.1, 0.1], "t": 1}]}, "follows its page")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "cover", "clip": "app", **bad}])
    with pytest.raises(UserError, match="not a kind"):
        run("media_tool", project=p, tool="hide_private", asset=a, params={"what": ["colour"]})


def test_other_programs_get_covered_files(run, engine, films, tmp_path):
    _, path = films["bar"]
    p = run("project_create", name="out", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 0.3}])
    with engine.store(p).edit("cover") as doc:
        doc.assets[a].covers = [Cover(style="bar", color="#00FF00", paths=[[[-1, 0, 0, 1, 1], [9e4, 0, 0, 1, 1]]])]
    r = run("interchange", project=p, action="export", path=str(tmp_path / "x.fcpxml")).data
    text = (tmp_path / "x.fcpxml").read_text()
    assert r["flattened"] and "private" in r and path not in text and r["flattened"][0]["file"].split("/")[-1] in text
    px = subprocess.run([__import__("framewright.core.paths", fromlist=["ffmpeg"]).ffmpeg(), "-v", "error", "-i", r["flattened"][0]["file"], "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    assert np.abs(np.frombuffer(px, np.uint8).reshape(-1, 3).astype(int) - [0, 255, 0]).max(-1).mean() < 25
    z = run("interchange", project=p, action="export", path=str(tmp_path / "x.zip")).data
    assert "original files" in z["private"]


def test_copies_share_covers_only_where_everything_stayed_in_its_place(films):
    _, path = films["bar"]
    from framewright.core.model import Project
    from framewright.media.shown import covers_for, doubt, mark, shown

    a = probe(path)
    copy = lambda i, **k: a.model_copy(deep=True, update={"id": i, "path": f"/gone/{i}.mp4", "derived_from": a.id, **k})  # noqa: E731
    up, moved, old = copy("a_up", width=a.width * 2, height=a.height * 2, same_view=True), copy("a_steady", same_view=False), copy("a_old", tags=["upscale"])
    unknown = copy("a_x")
    a.covers = [Cover(id="pv_1", paths=[[[0, 0, 0, 1, 1]]])]
    doc = Project(id="p", name="p", assets={q.id: q for q in (a, up, moved, old, unknown)})
    assert [len(covers_for(doc, q)) for q in (up, old, moved, unknown)] == [1, 1, 0, 0]
    for q in (moved, unknown):  # it shows the same things, and nobody knows where: not shown, and never as if it were covered
        assert doubt(doc, q)
        with pytest.raises(UserError, match="not shown"):
            shown(doc, q)
    moved.drawn = [mark(a.covers[0])]  # made from the covered picture
    assert not doubt(doc, moved) and shown(doc, moved).covers == []
    a.covers = [*a.covers, Cover(id="pv_2", what="email", paths=[[[0, 0.5, 0.5, 1, 1]]])]  # one more since then
    assert doubt(doc, moved)
    moved.private = {"range": [0.0, moved.duration]}  # searched itself
    assert not doubt(doc, moved)
    a.covers.append(Cover(id="pv_3", paths=[[[0, 0.2, 0.2, 0.3, 0.3]]]))  # by hand: no search finds that one
    assert doubt(doc, moved)
    moved.covers = [Cover(paths=[[[0, 0.1, 0.1, 0.3, 0.3]]])]
    assert not doubt(doc, moved)
    up.covers, a.covers = a.covers, []  # found in the copy: the recording it was made from is covered as well
    assert len(covers_for(doc, a)) == 3


def test_photos_and_faces(run, tmp_path):
    s = pp.Sheet(900, 700, "#101418")
    s.put(60, 60, pp.P("Teodora Vintilescu", "name"), size=40, color="#FFFFFF")
    s.put(60, 140, "Total 1.249,90 lei", size=40, color="#FFFFFF")
    s.put(60, 220, pp.P("0733 000 118", "phone"), size=40, color="#9FD0FF")
    s.im.save(tmp_path / "s.png")
    r = run("photo", input=str(tmp_path / "s.png"), output=str(tmp_path / "o.png"), edits=[{"do": "hide_private", "style": "bar"}]).data
    assert "1 name" in r["edits"][0] and "1 phone" in r["edits"][0]
    a, b = s.array().astype(int), np.asarray(Image.open(tmp_path / "o.png").convert("RGB")).astype(int)
    for q in s.words:
        x0, y0, x1, y1 = (int(v) for v in q.box)
        if q.kind:
            assert np.abs(b[y0:y1, x0:x1] - [16, 20, 24]).max() <= 2  # the page's own colour
        else:
            assert np.abs(b[y0:y1, x0:x1] - a[y0:y1, x0:x1]).max() <= 1
    # a face keeps at most six patches of colour across
    img = np.random.default_rng(1).integers(0, 255, (400, 400, 4), np.uint8)
    img[..., 3] = 255
    out = covers.paint(img, [Cover(what="face", style="pixels", paths=[[[0, 0.1, 0.1, 0.7, 0.9]]])])
    assert len({tuple(v) for v in out[200, 60:260, :3]}) <= 7


def test_a_new_take_is_searched_again(run, engine, tmp_path):
    from framewright.capture import log

    def film(name, y, mail):
        f = []
        for i in range(30):
            s = pp.Sheet(480, 800)
            s.put(30, 60, "Contul meu", size=34)
            s.put(30, y, pp.P(mail, "email"), size=26)
            f.append(s.array())
        return pp.film(str(tmp_path / f"{name}.mp4"), f)

    p = run("project_create", name="again", format="480x800", fps=30).data["project"]
    a, b = (q.split()[0] for q in run("media_import", project=p, paths=[film("one", 300, "dan.brad@exemplu.ro"), film("two", 560, "dan.brad@exemplu.ro")]).data["assets"])
    st = engine.store(p)
    lg = {"pointer": "touch", "size": [480, 800], "clicks": [{"t": 0.5, "x": 0.5, "y": 0.1, "label": "go"}], "actions": []}
    with st.edit("log") as doc:
        for i, q in ((a, {"what": "web"}), (b, {"what": "web", "take_of": a})):
            log.save(st.folder, doc, doc.assets[i], lg, q)
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    run("media_tool", project=p, tool="hide_private", asset=a, params={"style": "pixels", "add": [{"box": [0.8, 0.9, 1, 1]}]})
    r = run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data
    cs = st.doc.assets[b].covers
    mail = next(c for c in cs if c.what == "email")
    box = covers.places(mail, 0.5)[0]
    assert r["results"]["private_places_covered"] == 2 and mail.style == "pixels" and box[1] * 800 < 562 and box[3] * 800 > 585 and any("by hand" in w for w in r["warnings"])
    assert (projects_dir() / p).exists()


def test_other_looks_languages_and_fonts():
    """A dark chat, an invoice, a terminal and a mail program: 31 private values, 61 harmless pieces."""
    n = m = 0
    missed, wrong = [], []
    for s in pp.fresh().values():
        a = s.array()
        h, w = a.shape[:2]
        r = rd.read_still(np.ascontiguousarray(np.dstack([a[..., ::-1], np.full((h, w), 255, np.uint8)])))
        places, _ = cv.find(r, pv.KINDS, [], [])
        k, miss, bad = pp.tally(pp.Film([a], [[(q, q.box, 1.0) for q in s.words]]), [[tuple(p.at[0] * [w, h, w, h]) for p in places]])
        n, m = n + k, m + sum(1 for q in s.words if not q.kind and len(q.text) > 1)
        missed += miss
        wrong += [q for q in bad if len(q) > 1]
    assert n == 31 and m > 55 and not missed and len(wrong) <= 1, (missed, wrong)  # "JWT=" goes with its key, which is read as one word


@pytest.mark.parametrize("alpha", [0, 128, 255])
def test_nothing_shows_through_on_a_see_through_page(run, engine, tmp_path, alpha):
    """Stills of single elements have no background. A cover laid over them, and not put in their place, left every word readable."""
    from PIL import ImageDraw, ImageFont

    font = ImageFont.load_default(52)
    p = run("project_create", name="clear", kind="photo", format="1200x800", background="#ffffff").data["project"]
    st, ids = engine.store(p), {}
    for word in ("ana@acme.ro", "bob@zeta.ro"):
        im = Image.new("RGBA", (1200, 800), (255, 255, 255, alpha))
        ImageDraw.Draw(im).text((150, 95), word, fill=(17, 17, 17, 255), font=font)
        im.save(tmp_path / f"{word}.png")
        ids[word] = run("media_import", project=p, paths=[str(tmp_path / f"{word}.png")]).data["assets"][0].split()[0]
    for style, color in (("blur", None), ("pixels", None), ("text", None), ("bar", None), ("bar", "#FF000020")):
        seen = []
        for word, a in ids.items():
            for t in st.doc.seq(None).tracks:
                t.clips.clear()
            c = run("edit", project=p, ops=[{"op": "add", "asset": a}]).data["changes"]["added"][0]
            st.doc.asset(a).covers = [Cover(id="pv_same", style=style, color=color, paths=[[[0.0, 0.1, 0.1, 0.45, 0.2]]])]
            seen.append((engine.frames(st.doc, None, [0])[0], covers.paint(np.asarray(Image.open(tmp_path / f"{word}.png")), st.doc.asset(a).covers)))
            assert c
        for one, two in zip(*seen, strict=True):  # drawn by the graphics card, and without it
            assert np.array_equal(one[82:158, 125:535], two[82:158, 125:535]), (style, color)


def test_what_was_read_is_for_the_owner_only_and_not_kept_for_good(tmp_path, monkeypatch):
    import os
    import time
    from pathlib import Path

    from framewright.core.model import Asset
    from framewright.core import paths
    from framewright.core.paths import cache_dir
    from framewright.server import privacy, smalltext

    im = tmp_path / "p.png"
    Image.new("RGB", (400, 200), "white").save(im)
    monkeypatch.setattr(rd, "read_still", lambda img: rd.Reading((400, 200), [0.0], [], [], 0.0, 0))
    a = Asset(kind="image", path=str(im), width=400, height=200)
    old = cache_dir("read") / "old.json"
    old.write_text("ana@acme.ro")
    os.utime(old, (time.time() - 8 * 86400,) * 2)
    os.chmod(cache_dir(), 0o755)  # as earlier versions made it
    monkeypatch.setattr(paths, "_swept", 0.0)
    assert all("write_text" not in Path(m.__file__).read_text() for m in (rd, privacy, smalltext))
    assert rd.reading(a, 0, None, lambda *q: None)[1] is False and rd.reading(a, 0, None, lambda *q: None)[1] is True
    kept = list(cache_dir("read").glob("*"))
    assert not old.exists() and kept and all(f.stat().st_mode & 0o077 == 0 for f in kept) and cache_dir().stat().st_mode & 0o077 == 0


# --------------------------------------------------------------------------- covers stay until somebody takes them away by name


def screen(path, mail, y=300, extra=None):
    s = pp.Sheet(480, 800)
    s.put(30, 60, "Contul meu", size=34)
    s.put(30, y, pp.P(mail, "email"), size=26)
    if extra:
        s.put(30, 620, pp.P(extra, "phone"), size=26)
    s.im.save(path)
    return str(path)


def test_a_second_search_takes_nothing_away(run, engine, tmp_path):
    p = run("project_create", name="twice", format="480x800", fps=30).data["project"]
    a = run("media_import", project=p, paths=[screen(tmp_path / "s.png", "dan.brad@exemplu.ro", extra="0722 000 136")]).data["assets"][0].split()[0]
    hide = lambda **q: run("media_tool", project=p, tool="hide_private", asset=a, params=q).data  # noqa: E731
    cs = lambda: engine.store(p).doc.assets[a].covers  # noqa: E731
    hide(add=[{"box": [0.7, 0.9, 1, 1]}], style="bar")
    ids = {c.what: c.id for c in cs()}
    assert set(ids) == {"email", "phone", "place"}
    r = hide(what=["phone"], words=["Contul"])  # looks for less than before, and for one word more
    assert {c.what for c in cs()} == {"email", "phone", "place", "word"} and len(cs()) == 4
    assert {c.what: c.id for c in cs() if c.what in ids} == ids and next(c for c in cs() if c.what == "phone").style == "bar"  # the same place keeps its name and look
    assert len(r["still_covered_from_before"]) == 2 and "open_again" not in r and "contul" not in json.dumps(r).lower()
    assert engine.store(p).doc.assets[a].private["words"] == ["Contul"]
    r = hide(keep=["0722 000 136"])  # named: may be seen
    assert {c.what for c in cs()} == {"email", "place", "word"} and [q.split()[1] for q in r["open_again"]] == ["phone"] and "0722" not in json.dumps(r)
    r = run("edit", project=p, ops=[{"op": "cover", "asset": a, "style": "pixels"}]).data  # a new look opens nothing
    assert len(cs()) == 3 and {c.style for c in cs()} == {"pixels"} and "open_again" not in json.dumps(r)
    r = run("edit", project=p, ops=[{"op": "cover", "asset": a, "remove": ["email"]}]).data
    assert "open_again" in r["results"] and any("can be seen again" in w for w in r["warnings"])
    r = run("project_history", project=p, action="undo").data
    assert len(cs()) == 3 and "open_again" not in r
    r = run("project_history", project=p, action="undo", steps=2).data  # back to before the keep: covered again; one more would open places, and says so
    r = run("project_history", project=p, action="undo", steps=2).data
    assert not cs() and len(r["open_again"]) >= 3 and "dan.brad" not in json.dumps(r)


def test_an_older_state_brings_nothing_back_to_light(run, engine, tmp_path):
    p = run("project_create", name="older", format="480x800", fps=30).data["project"]
    a = run("media_import", project=p, paths=[screen(tmp_path / "s.png", "dan.brad@exemplu.ro")]).data["assets"][0].split()[0]
    run("project_history", project=p, action="snapshot", name="before")
    run("edit", project=p, ops=[{"op": "cover", "asset": a, "add": [{"box": [0, 0.3, 1, 0.5]}]}])
    r = run("project_history", project=p, action="restore", name="before").data
    assert len(engine.store(p).doc.assets[a].covers) == 1 and r["kept_covered"]


def test_a_steadied_copy_is_not_shown_until_it_was_searched_too(run, engine, films, tmp_path):
    _, path = films["bar"]
    p = run("project_create", name="copies", format="720x1280", fps=30).data["project"]
    a = run("media_import", project=p, paths=[path]).data["assets"][0].split()[0]
    b = run("media_tool", project=p, tool="stabilize", asset=a, params={"end": 0.5}).data["new_assets"][0]["asset"]
    run("edit", project=p, ops=[{"op": "add", "asset": b}])
    r = run("edit", project=p, ops=[{"op": "cover", "asset": a, "add": [{"box": [0.1, 0.1, 0.5, 0.2]}]}]).data
    assert any(b in q for q in r["results"]["not_shown_until_settled"])
    for way in (lambda: run("view", project=p), lambda: run("media_view", project=p, assets=[b]), lambda: run("export", project=p, path=str(tmp_path / "x.mp4")), lambda: run("interchange", project=p, action="export", path=str(tmp_path / "x.zip")),
                lambda: run("interchange", project=p, action="export", path=str(tmp_path / "x.fcpxml"))):  # fmt: skip
        with pytest.raises(UserError, match="not shown"):
            way()
    said = [q for q in run("check", project=p).data["issues"] if "not shown" in q["what"]]
    assert said and said[0]["level"] == "error" and b in said[0]["fix"]
    run("edit", project=p, ops=[{"op": "cover", "asset": b, "add": [{"box": [0.1, 0.1, 0.5, 0.2]}]}])
    assert run("view", project=p).images and not [q for q in run("check", project=p).data["issues"] if "not shown" in q["what"]]
    again = run("media_tool", project=p, tool="stabilize", asset=a, params={"end": 0.5}).data["new_assets"][0]["asset"]  # made from the covered picture: fine as it is
    assert again != b and run("media_view", project=p, assets=[again]).images


def test_a_still_taken_again_is_searched_again(run, engine, tmp_path):
    from framewright.capture import log
    from framewright.capture.run import _import

    p = run("project_create", name="retake", format="480x800", fps=30).data["project"]
    st = engine.store(p)
    shot = lambda f: ({"on": "web", "size": "phone"}, log.Shot("Account", b"", (480, 800), [], 1.0), f)  # noqa: E731
    one, two, three = tmp_path / "1.png", tmp_path / "2.png", tmp_path / "3.png"
    screen(one, "dan.brad@exemplu.ro")
    screen(two, "dan.brad@exemplu.ro", y=560)
    three.write_bytes(one.read_bytes())
    a = _import(engine, st, [shot(one)], "set", True, None, True)[0].split()[0]
    run("media_tool", project=p, tool="hide_private", asset=a, params={"add": [{"box": [0.8, 0.9, 1, 1]}]})
    said: list[str] = []
    assert _import(engine, st, [shot(two)], "set", True, None, True, said)[0].split()[0] == a
    cs = st.doc.assets[a].covers
    box = covers.places(next(c for c in cs if c.what == "email"), 0)[0]
    assert {c.what for c in cs} == {"email", "place"} and box[1] * 800 < 562 and box[3] * 800 > 585 and any("searched again" in q for q in said) and "dan.brad" not in str(said)
    from framewright.ops import private as op

    was, op.search = op.search, lambda *_: (_ for _ in ()).throw(RuntimeError("no text recognition here"))
    try:
        said = []
        _import(engine, st, [shot(three)], "set", True, None, True, said)
    finally:
        op.search = was
    assert covers.holds(st.doc.assets[a].covers, Cover(paths=[[[0, 0, 0, 1, 1]]])) and "covered whole" in said[0]


def test_covers_do_not_go_with_the_file_they_were_found_in(run, engine, tmp_path):
    from framewright.media.shown import shown

    p = run("project_create", name="gone", format="480x800", fps=30).data["project"]
    f = screen(tmp_path / "s.png", "dan.brad@exemplu.ro")
    a = run("media_import", project=p, paths=[f]).data["assets"][0].split()[0]
    st = engine.store(p)
    with st.edit("copy") as doc:
        doc.assets["a_copy"] = doc.assets[a].model_copy(deep=True, update={"id": "a_copy", "path": screen(tmp_path / "c.png", "dan.brad@exemplu.ro"), "derived_from": a, "same_view": True})
        doc.assets[a].covers = [Cover(id="pv_1", what="email", paths=[[[0, 0, 0.3, 1, 0.5]]])]
    run("edit", project=p, ops=[{"op": "remove_asset", "asset": a}])
    assert [c.id for c in shown(st.doc, st.doc.assets["a_copy"]).covers] == ["pv_1"]


def test_another_take_is_not_shown_before_it_was_searched(run, engine, tmp_path):
    p = run("project_create", name="take two", format="480x800", fps=30).data["project"]
    a, b = (q.split()[0] for q in run("media_import", project=p, paths=[screen(tmp_path / "a.png", "dan.brad@exemplu.ro"), screen(tmp_path / "b.png", "dan.brad@exemplu.ro", y=560)]).data["assets"])
    with engine.store(p).edit("take") as doc:  # as record(what="again") leaves it
        doc.assets[b].take_of = a
    run("media_tool", project=p, tool="hide_private", asset=a, params={"words": ["Contul"]})
    with pytest.raises(UserError, match="not shown") as e:
        run("media_view", project=p, assets=[b])
    assert "hide_private" in str(e.value) and "contul" not in str(e.value).lower()
    r = run("media_view", project=p, assets=[a, b])  # one of several: its place in the sheet stays empty, the reply says why
    assert r.images and any(b in q or "b.png" in q for q in r.data["not_shown"])
    run("media_tool", project=p, tool="hide_private", asset=b, params={})  # looks for the words of the first take by itself
    assert {c.what for c in engine.store(p).doc.assets[b].covers} == {"email", "word"} and run("media_view", project=p, assets=[b]).images


def test_the_original_file_says_that_it_is_the_original(run, engine, tmp_path):
    import os

    p = run("project_create", name="by path", format="480x800", fps=30).data["project"]
    f = screen(tmp_path / "s.png", "dan.brad@exemplu.ro")
    a = run("media_import", project=p, paths=[f]).data["assets"][0].split()[0]
    crop = lambda: run("photo", input=f, output=str(tmp_path / "o.png"), edits=[{"do": "resize", "width": 200}]).data  # noqa: E731
    assert "private" not in crop()
    run("media_tool", project=p, tool="hide_private", asset=a)
    assert "original file" in crop()["private"]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 1}])
    changed = lambda: [q for q in run("check", project=p).data["issues"] if "changed on the disk" in q["what"]]  # noqa: E731
    assert not changed()
    screen(f, "dan.brad@exemplu.ro", y=500)
    os.utime(f, (os.path.getmtime(f) + 60,) * 2)
    assert changed()[0]["level"] == "error"


def test_letters_inside_a_drawing_are_told(run, tmp_path):
    p = run("project_create", name="drawing", format="600x200", fps=30).data["project"]
    (tmp_path / "c.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 200"><rect width="600" height="200" fill="#fff"/><text x="30" y="60">Contact us</text><text x="30" y="120">dan.brad@<tspan>exemplu.ro</tspan></text></svg>')
    a = run("media_import", project=p, paths=[str(tmp_path / "c.svg")]).data["assets"][0].split()[0]
    r = run("media_tool", project=p, tool="hide_private", asset=a).data
    assert "email" in r["in_the_file"] and "dan.brad" not in json.dumps(r)


def test_a_matte_keeps_its_edges(engine, tmp_path):
    from framewright.core.model import Project
    from framewright.media.shown import mark, shown

    Image.fromarray(np.zeros((40, 40, 3), np.uint8)).save(tmp_path / "m.png")
    a, m = probe(tmp_path / "m.png"), probe(tmp_path / "m.png").model_copy(update={"id": "a_m", "path": str(tmp_path / "other.png"), "tags": ["matte", "remove_background"], "same_view": True})
    m.derived_from = a.id
    a.covers = [Cover(id="pv_1", what="email", style="bar", color="#FF0000", paths=[[[0, 0.1, 0.1, 0.5, 0.5]]])]
    doc = Project(id="p", name="p", assets={a.id: a, m.id: m})
    assert [(c.style, c.color) for c in shown(doc, m).covers] == [("blur", None)] and shown(doc, a).covers[0].style == "bar"
    m.drawn = [mark(a.covers[0])]  # made from the covered picture: nothing is left to hide
    assert not shown(doc, m).covers


def test_words_read_before_go_with_the_search(run, engine, tmp_path):
    p = run("project_create", name="read before", format="480x800", fps=30).data["project"]
    a, b = (q.split()[0] for q in run("media_import", project=p, paths=[screen(tmp_path / "a.png", "dan.brad@exemplu.ro"), screen(tmp_path / "b.png", "dan.brad@exemplu.ro", y=500)]).data["assets"])
    st = engine.store(p)
    with st.edit("take") as doc:
        doc.assets[b].take_of = a
    for i in (a, b):
        run("media_tool", project=p, tool="ocr", asset=i, params={})
    texts = lambda: "".join(f.read_text() for f in (st.folder / "analysis").rglob("*.json")).lower()  # noqa: E731
    assert "dan.brad" in texts()
    run("media_tool", project=p, tool="hide_private", asset=a)
    assert "dan.brad" not in texts()


@pytest.mark.parametrize(("body", "said"), [
    ('<text x="9" y="40">dan.brad@acme.ro</text>', ["email"]),
    ('<text x="9" y="40">nothing here</text>', []),
    ('<text x="9" y="40">dan.brad@acme.ro', None),  # cut off
])  # fmt: skip
def test_a_drawing_that_cannot_be_read_is_not_called_clean(tmp_path, body, said):
    from framewright.ai.tools_private import _in_the_drawing
    from framewright.core.model import Asset

    f = tmp_path / "a.svg"
    f.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="80">{body}' + ("</svg>" if said is not None else ""))
    assert _in_the_drawing(Asset(kind="svg", path=str(f)), list(pv.KINDS), [], []) == said


def test_a_drawing_made_to_blow_up_is_refused_and_illustrators_names_are_read(tmp_path):
    from framewright.ai.tools_private import _in_the_drawing
    from framewright.core.model import Asset

    look = lambda head, text: ((tmp_path / "a.svg").write_text(f'<!DOCTYPE svg [{head}]><svg xmlns="http://www.w3.org/2000/svg"><text>{text}</text></svg>'), _in_the_drawing(Asset(kind="svg", path=str(tmp_path / "a.svg")), list(pv.KINDS), [], []))[1]  # noqa: E731
    bomb = '<!ENTITY a "lol">' + "".join(f'<!ENTITY {b} "{f"&{a};" * 10}">' for a, b in zip("abcdefgh", "bcdefghi"))
    assert look(bomb, "&i;") is None
    assert look('<!ENTITY x SYSTEM "file:///etc/hosts">', "&x;") is None
    assert look('<!ENTITY who "dan.brad@acme.ro">', "&who;") == ["email"]  # a short name of Illustrator is written out first
