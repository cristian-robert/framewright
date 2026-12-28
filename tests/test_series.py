"""Many stills from one design, the same design in other shapes, and PDF files with several pages."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from framewright.core.errors import UserError
from framewright.media.images import load_image
from framewright.stills import layout


def photo(path, color, w=800, h=600):
    a = np.zeros((h, w, 3), np.uint8)
    a[...] = color
    a[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 250
    Image.fromarray(a).save(path)
    return str(path)


@pytest.fixture
def card(run, tmp_path):
    """Words on the left, a picture from edge to edge on the right, a button of two parts."""
    p = run("project_create", name="cards", format="1200x630", kind="photo", background="#F4EFE6").data["project"]
    run("media_import", project=p, paths=[photo(tmp_path / "red.png", (200, 40, 40)), photo(tmp_path / "blue.png", (40, 60, 200))])
    run("edit", project=p, ops=[
        {"op": "add", "asset": "red.png", "size": [520, 630], "fit": "cover", "x": 940, "y": 315, "name": "pic"},
        {"op": "add", "text": "Bike routes for quiet mornings", "font": "Playfair Display", "weight": 700, "size": 74, "color": "#1B2A6B", "align": "left", "x": 60, "y": 230, "anchor": [0, 0.5], "max_width": 560, "name": "headline"},
        {"op": "add", "text": "Twelve loops around the canals", "font": "Inter", "weight": 500, "size": 28, "color": "#444444", "align": "left", "x": 60, "y": 420, "anchor": [0, 0.5], "name": "line"},
        {"op": "add", "shape": "rect", "x": 160, "y": 530, "w": 200, "h": 64, "radius": 32, "color": "#E4572E", "group": "btn"}, {"op": "add", "text": "Open map", "size": 28, "color": "#FFFFFF", "x": 160, "y": 530, "group": "btn", "name": "button"},
    ])  # fmt: skip
    return p


def test_other_shapes_keep_everything_readable(run, engine, card):
    doc = engine.store(card).doc.model_copy(deep=True)
    src = doc.seq()
    for w, h in ((1080, 1440), (1080, 1920), (920, 430), (462, 174), (3840, 2160), (748, 896), (1080, 1080)):
        layout.relay(doc, src.id, w, h, f"s{w}x{h}", 0)
        s = doc.sequences[f"s{w}x{h}"]
        assert (s.width, s.height) == (w, h)
        gs = layout.scene(doc, s, 0).groups
        words = [g for g in gs if g.words]
        assert len(words) == 3, (w, h)  # nothing lies on something it was apart from
        for g in words:
            x0, y0, x1, y1 = g.box
            assert x0 >= -1 and y0 >= -1 and x1 <= w + 1 and y1 <= h + 1, (w, h, g.box)
        pic = next(g for g in gs if g.band).box
        assert abs(pic[2] - w) < 2 and abs(pic[3] - h) < 2 and (pic[0] > 0.3 * w or pic[1] > 0.3 * h), (w, h, pic)  # still from edge to edge, beside or below
        btn = next(g for g in words if len(g.items) == 2)
        (a, b) = (layout._middle(i.box) for i in btn.items)
        assert abs(a[0] - b[0]) < 2 and abs(a[1] - b[1]) < 2  # the label is still in the middle of its button
        size = {g.items[0].clip.name: g.items[0].box[3] - g.items[0].box[1] for g in words}
        assert size["headline"] > size["line"]
    assert doc.seq().model_dump() == src.model_dump()


def test_words_below_a_picture_go_beside_it(run, engine, tmp_path):
    p = run("project_create", name="post", format="1080x1350", kind="photo").data["project"]
    run("media_import", project=p, paths=[photo(tmp_path / "p.png", (200, 40, 40))])
    run("edit", project=p, ops=[{"op": "add", "asset": "p.png", "size": [1080, 780], "fit": "cover", "x": 540, "y": 390}, {"op": "add", "text": "I ride before anyone is awake", "size": 92, "x": 540, "y": 980, "max_width": 920}, {"op": "add", "text": "Mara", "size": 36, "x": 540, "y": 1190}])
    doc = engine.store(p).doc.model_copy(deep=True)
    said = layout.relay(doc, doc.seq().id, 1200, 630, "og", 0)
    gs = layout.scene(doc, doc.sequences["og"], 0).groups
    pic, words = next(g for g in gs if g.band), [g for g in gs if g.words]
    assert any("beside" in s for s in said) and pic.box[1] < 1 and pic.box[3] > 629 and all(g.box[2] < pic.box[0] for g in words)


def test_series_names_sizes_and_weight(run, card, tmp_path):
    run("edit", project=card, ops=[{"op": "add_sequence", "copy_of": "main", "name": "Second", "id": "two"}])
    r = run("export_still", project=card, sequences="all", sizes=["og_image", "instagram_grid", "youtube_thumbnail", "640x480"], path=str(tmp_path / "out")).data
    got = {f["path"].split("/out/")[1]: f["size"] for f in r["files"]}
    assert got["instagram_grid/Second.png"] == "1080x1440" and got["youtube_thumbnail/cards.jpg"] == "3840x2160" and got["640x480/Second.png"] == "640x480" and len(got) == 8
    assert Image.open(tmp_path / "out/instagram_grid/Second.png").size == (1080, 1440)
    r = run("export_still", project=card, sequences=["main", "two"], path=str(tmp_path / "b/{nn}-{name}-{w}.webp")).data
    assert [f["path"].rsplit("/", 1)[1] for f in r["files"]] == ["01-cards-1200.webp", "02-Second-1200.webp"]
    with pytest.raises(UserError, match="used for several pictures"):
        run("export_still", project=card, sequences="all", path=str(tmp_path / "c/same.png"))
    with pytest.raises(UserError, match="unknown field {lang}"):
        run("export_still", project=card, sequences="all", path=str(tmp_path / "c/{lang}.png"))
    f = run("export_still", project=card, path=str(tmp_path / "small.png"), max_mb=0.03).data["files"][0]
    assert f["path"].endswith(".jpg") and f["kb"] <= 30 and "JPEG" in f["note"]
    assert "over the 0.001 MB" in run("export_still", project=card, path=str(tmp_path / "tiny.png"), max_mb=0.001).data["files"][0]["too_large"]
    assert run("project_get", project=card, detail="timeline").data["other_sequences"] == ['two "Second" 1200x630 4.0s']  # the project got no new sequences


def test_one_still_per_row(run, card, tmp_path):
    run("edit", project=card, ops=[{"op": "save_template", "name": "card test"}])
    (tmp_path / "rows.csv").write_text("name,lang,pic,headline,line\nCanal,en,red.png,Quiet mornings,Twelve loops\nCanal,ro,blue.png,Dimineți liniștite și răcoare,Douăsprezece trasee\n", encoding="utf-8")
    with pytest.raises(UserError, match="no slot 'lang'"):  # a column that is no slot is a mistake in the table
        run("export_still", project=card, template="card test", rows=str(tmp_path / "rows.csv"), path=str(tmp_path / "x"))
    r = run("export_still", project=card, template="card test", rows=str(tmp_path / "rows.csv"), path=str(tmp_path / "x/{lang}/{name}.png")).data  # unless the file name asks for it
    assert [f["path"].rsplit("/", 2)[1:] for f in r["files"]] == [["en", "Canal.png"], ["ro", "Canal.png"]]
    rows = [{"name": "Canal en", "pic": "red.png", "headline": "Quiet mornings", "line": "Twelve loops"}, {"name": "Canal ro", "pic": "blue.png", "headline": "Dimineți liniștite", "line": "Douăsprezece trasee"}]
    r = run("export_still", project=card, template="card test", rows=rows, sizes=["1200x630", "instagram_grid"], path=str(tmp_path / "o/{size}/{name}.png")).data
    assert r["pictures"] == 4 and len(list((tmp_path / "o").rglob("*.png"))) == 4
    a, b = (np.asarray(Image.open(tmp_path / f"o/1200x630/Canal {q}.png")).astype(int) for q in ("en", "ro"))
    assert a[20, 1100, 0] > 150 and b[20, 1100, 2] > 150 and np.abs(a[:, :600] - b[:, :600]).mean() > 1
    run("edit", project=card, ops=[{"op": "remove_template", "name": "card test"}])


def pdf_facts(path):
    """Pages, their size in points and the text, as Apple's own reader sees them."""
    js = f'ObjC.import("PDFKit");var d=$.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath("{path}"));var b=d.pageAtIndex(0).boundsForBox(0);[d.pageCount,b.size.width,b.size.height,ObjC.unwrap(d.string)].join("|")'
    n, w, h, text = subprocess.run(["osascript", "-l", "JavaScript", "-e", js], capture_output=True, text=True, check=True).stdout.split("|", 3)
    return int(n), float(w), float(h), " ".join(text.split())


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the file with PDFKit")
def test_pdf_with_real_text(run, card, tmp_path):
    run("edit", project=card, ops=[{"op": "add_sequence", "copy_of": "main", "name": "Second", "id": "two"}])
    run("edit", project=card, sequence="two", ops=[{"op": "set", "clip": "headline", "text.text": "Fără hârtii și fără așteptare"}, {"op": "set", "clip": "line", "text.shadows": [{"blur": 12}]}])
    f = tmp_path / "carousel.pdf"
    r = run("export_still", project=card, sequences="all", path=str(f))
    n, w, h, text = pdf_facts(f)
    assert (n, w, h) == (2, 1200, 630) and r.data["pages"] == 2
    assert "Bike routes" in text and "Fără hârtii" in text and "așteptare" in text and text.count("Open map") == 2 and text.count("Twelve loops") == 2
    assert "all 6 texts" in r.data["text"] and "5 of them" in r.data["text"]  # the one with a shadow stays a picture, with its words below it
    # the page looks like the still
    subprocess.run(["sips", "-s", "format", "png", str(f), "--out", str(tmp_path / "page.png")], capture_output=True, check=True)
    run("export_still", project=card, path=str(tmp_path / "still.png"))
    a, b = (np.asarray(Image.fromarray((load_image(str(tmp_path / q))[..., :3] * 255).astype(np.uint8)).resize((400, 210), Image.Resampling.BOX)).astype(int) for q in ("page.png", "still.png"))  # with their colour profiles
    assert np.abs(a - b).mean() < 2


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the file with PDFKit")
def test_pdf_from_pictures_and_its_weight(run, card, tmp_path):
    rng = np.random.default_rng(3)
    files = []
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (125, 100, 3), np.uint8)).resize((1000, 1250), Image.Resampling.BICUBIC).save(tmp_path / f"p{i}.png")
        files.append(str(tmp_path / f"p{i}.png"))
    big = run("export_still", project=card, pictures=files, path=str(tmp_path / "a.pdf")).data
    limit = big["mb"] / 3
    small = run("export_still", project=card, pictures=files, path=str(tmp_path / "b.pdf"), max_mb=limit).data
    assert small["mb"] <= limit and "compressed" in small and pdf_facts(tmp_path / "b.pdf")[0] == 3
    photo(tmp_path / "wide.png", (9, 9, 9))
    r = run("export_still", project=card, pictures=[files[0], str(tmp_path / "wide.png")], path=str(tmp_path / "c.pdf")).data
    assert "different sizes" in r["warnings"][0]
    with pytest.raises(UserError, match="pages of a PDF"):
        run("export_still", project=card, pictures=files, path=str(tmp_path / "d"))
