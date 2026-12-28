"""Files of the owner stay as they are: only a name the caller gave, or a file of ours, is written over."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from framewright.core.errors import UserError
from framewright.core.written import free, key, ours, remember

THEIRS = b"the owner's own file"


def noise(path, size=(900, 700), seed=1):
    a = np.random.default_rng(seed).integers(0, 255, (size[1] // 4, size[0] // 4, 3), np.uint8)
    Image.fromarray(a).resize(size, Image.Resampling.BICUBIC).save(path)
    return str(path)


def test_free_names(tmp_path):
    f = tmp_path / "a.jpg"
    assert free(f) == f and free(f, {key(tmp_path / "A.JPG")}).name == "a-2.jpg"
    f.write_bytes(THEIRS)
    assert free(f).name == "a-2.jpg"
    remember(f)
    assert ours(f) and free(f) == f
    f.write_bytes(THEIRS + b"!")  # changed since
    assert not ours(f) and free(f).name == "a-2.jpg"


def test_cull_keeps_what_lies_in_the_folder(run, tmp_path):
    (tmp_path / "in").mkdir()
    for i in range(3):
        noise(tmp_path / "in" / f"p{i}.jpg", seed=i)
    out = tmp_path / "out"
    out.mkdir()
    (out / "contact-sheet.jpg").write_bytes(THEIRS)
    (out / "culling.json").write_bytes(THEIRS)
    go = lambda: run("photo", input=str(tmp_path / "in"), output=str(out), edits=[{"do": "cull"}]).data  # noqa: E731
    d = go()
    assert (out / "contact-sheet.jpg").read_bytes() == THEIRS and (out / "culling.json").read_bytes() == THEIRS
    assert d["contact_sheet"].endswith("contact-sheet-2.jpg") and d["details"].endswith("culling-2.json") and json.loads((out / "culling-2.json").read_text())
    assert any("contact-sheet-2.jpg" in n for n in d["notes"]) and any("culling-2.json" in n for n in d["notes"])
    assert go()["contact_sheet"] == d["contact_sheet"]  # our own sheet is renewed, not piled up


def test_a_still_that_becomes_a_jpeg_spares_the_photo_of_that_name(run, tmp_path):
    p = run("project_create", name="shoe", format="900x700", kind="photo").data["project"]
    run("media_import", project=p, paths=[noise(tmp_path / "in.png")])
    run("edit", project=p, ops=[{"op": "add", "asset": "in.png"}])
    out = tmp_path / "out"
    out.mkdir()
    for n in ("shoe.jpg", "shoe.png"):
        (out / n).write_bytes(THEIRS)
    go = lambda **k: run("export_still", project=p, path=str(out / "shoe.png"), **k).data["files"][0]  # noqa: E731
    d = go(max_mb=0.2)
    assert (out / "shoe.jpg").read_bytes() == THEIRS and (out / "shoe.png").read_bytes() == THEIRS  # the named one was not used after all
    assert d["path"] == str(out / "shoe-2.jpg") and Image.open(d["path"]).format == "JPEG" and "shoe.jpg was already there" in d["note"]
    assert go(max_mb=0.2)["path"] == str(out / "shoe-2.jpg")  # our own file is renewed
    assert go(max_mb=50)["path"] == str(out / "shoe.png") and Image.open(out / "shoe.png").size == (900, 700)  # a name the caller gave may be written over
    assert sorted(q.name for q in out.iterdir()) == ["shoe-2.jpg", "shoe.jpg", "shoe.png"]


def test_names_made_up_by_us_are_free_ones(run, tmp_path):
    p = run("project_create", name="cards", format="300x200", kind="photo").data["project"]
    run("edit", project=p, ops=[{"op": "add", "text": "Hi"}, {"op": "add_sequence", "copy_of": "main", "name": "Card", "id": "a"}, {"op": "add_sequence", "copy_of": "main", "name": "card", "id": "b"}])
    out = tmp_path / "out"
    out.mkdir()
    (out / "Card.png").write_bytes(THEIRS)
    go = lambda q, path: [f["path"].rsplit("/", 1)[1] for f in run("export_still", project=p, sequences=q, path=path).data["files"]]  # noqa: E731
    assert go(["a"], str(out)) == ["Card-2.png"] == go(["a"], str(out)) and go(["a"], str(out / "{name}.png")) == ["Card-2.png"]
    assert (out / "Card.png").read_bytes() == THEIRS
    with pytest.raises(UserError, match="used for several pictures"):  # one file on this Mac's disk, not two
        go(["a", "b"], str(tmp_path / "both"))


@pytest.fixture
def shop(run, tmp_path):
    p = run("project_create", name="shop", format="9:16").data["project"]
    run("media_import", project=p, paths=[noise(tmp_path / "screen.png", (603, 1311))])
    return p, [{"shot": "screen.png", "name": f"s{i}", "title": {"en": f"Screen {i}", "ro": f"Ecranul {i}"}} for i in range(3)]


def pictures(out: Path) -> list[Path]:
    return [f for f in out.rglob("*") if f.suffix in (".png", ".jpg") and f.name != "contact-sheet.jpg"]


def test_sheets_of_others_are_guarded(run, shop, tmp_path):
    p, screens = shop
    out = tmp_path / "store"
    out.mkdir()
    (out / "contact-sheet.jpg").write_bytes(THEIRS)
    go = lambda **k: run("store", what="screenshots", project=p, screens=screens[:1], languages=["en"], sizes=["app_store_iphone"], output=str(out), **k).data  # noqa: E731
    with pytest.raises(UserError, match="not from Framewright.*contact-sheet.jpg"):
        go()
    assert (out / "contact-sheet.jpg").read_bytes() == THEIRS and not pictures(out)
    go(options={"replace": True})
    assert Image.open(out / "contact-sheet.jpg").format == "JPEG" and go()["pictures"] == 1  # from now on it is ours
    (out / "screenshots/en-US/iphone_6.9_01_s0.jpg").write_bytes(THEIRS)  # a neighbour we never write to is no reason to refuse
    assert go()["pictures"] == 1
    (tmp_path / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><circle cx="4" cy="4" r="4" fill="#0E8F63"/></svg>')
    icons = tmp_path / "icons"
    icons.mkdir()
    (icons / "preview.png").write_bytes(THEIRS)
    with pytest.raises(UserError, match="preview.png"):
        run("store", what="icons", mark=str(tmp_path / "logo.svg"), output=str(icons), options={"for": "play"})
    assert (icons / "preview.png").read_bytes() == THEIRS and not (icons / "play").exists()


@pytest.mark.parametrize("how", ["cancelled", "failed"])
def test_after_a_stop_our_own_files_are_known_again(engine, run, shop, tmp_path, monkeypatch, how):
    from framewright.stills import designs, store

    p, screens = shop
    out = tmp_path / "store"
    asked = iter([False, False, True])
    go = lambda stop: store.make(engine.store(p).doc, out, screens, "clean", None, ["app_store_iphone", "play_phone"], {}, lambda f: None, lambda f, m: None, stop)  # noqa: E731
    if how == "cancelled":
        with pytest.raises(UserError, match="Cancelled"):
            go(lambda: next(asked))
    else:
        real, n = designs.DESIGNS["clean"], iter(range(9))
        monkeypatch.setitem(designs.DESIGNS, "clean", designs.Design("clean", "", "", "", lambda s: real.draw(s) if next(n) < 2 else 1 / 0))
        with pytest.raises(ZeroDivisionError):
            go(lambda: False)
        monkeypatch.undo()
    left = pictures(out)
    assert left and {str(f.relative_to(out)) for f in left} == set(json.loads((out / ".framewright.json").read_text())["files"])
    d = go(lambda: False)
    assert d["pictures"] == 12 == len(pictures(out))


def test_icons_after_an_error_are_known_again(tmp_path, monkeypatch):
    from framewright.stills import icons

    (tmp_path / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><circle cx="4" cy="4" r="4" fill="#0E8F63"/></svg>')
    real = icons._ico
    monkeypatch.setattr(icons, "_ico", lambda pics, f: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        icons.make(tmp_path / "logo.svg", tmp_path / "o", {"for": ["play", "web"]})
    assert (tmp_path / "o/play/icon-512.png").exists()
    monkeypatch.setattr(icons, "_ico", real)
    assert icons.make(tmp_path / "logo.svg", tmp_path / "o", {"for": ["play", "web"]})["files"] == 10


def test_languages_that_share_a_folder(run, shop, tmp_path):
    p, screens = shop
    two = [{**screens[0], "title": {"en": "Plan", "en-US": "Plan it", "en-GB": "Plan, please"}}]
    go = lambda s, langs, sizes, o: run("store", what="screenshots", project=p, screens=s, languages=langs, sizes=sizes, output=str(tmp_path / o)).data  # noqa: E731
    for sizes in (["app_store_iphone"], ["play_phone"]):
        with pytest.raises(UserError, match="'en' and 'en-US' are the same language") as e:
            go(two, None, sizes, "no")
        assert "en-GB" in str(e.value)
    assert not (tmp_path / "no").exists()
    d = go(two, None, ["og_image"], "own")  # no store decides here, so each has a folder of its own
    assert d["pictures"] == 3 == len(pictures(tmp_path / "own"))
    assert go(two, ["en", "en-GB"], ["app_store_iphone"], "a")["pictures"] == 2 == len(pictures(tmp_path / "a"))
    d = go(screens[:1], ["en", "EN", "ro", "en"], ["app_store_iphone", "1320x2868", "iphone"], "b")  # the same thing said twice
    assert d["languages"] == ["en", "ro"] and d["pictures"] == 2 == len(pictures(tmp_path / "b"))
    with pytest.raises(UserError, match="write the same files"):
        go(screens[:1], ["en"], ["app_store_iphone", "2868x1320"], "c")


@pytest.fixture
def film(run, media, tmp_path):
    import shutil

    own = tmp_path / "holiday.mp4"
    shutil.copy(media["v30"], own)
    p = run("project_create", name="holiday", format="320x180").data["project"]
    a = run("media_import", project=p, paths=[str(own)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 0.3}])
    return p, own


def test_a_film_is_never_written_over_its_own_footage(run, film, tmp_path):
    """The renderer read the file it was writing, and the original was gone."""
    p, own = film
    was = own.read_bytes()
    with pytest.raises(UserError, match="would destroy the original"):
        run("export", project=p, path=str(own), preset="draft", wait=60)
    assert own.read_bytes() == was
    with pytest.raises(UserError, match="would destroy the original"):  # the same file under another name
        (tmp_path / "link.mp4").symlink_to(own)
        run("export", project=p, path=str(tmp_path / "link.mp4"), preset="draft", wait=60)
    assert own.read_bytes() == was


def test_a_changed_extension_spares_the_film_of_that_name(run, film, tmp_path):
    p, _ = film
    (tmp_path / "ad.mp4").write_bytes(b"an older ad")
    r = run("export", project=p, path=str(tmp_path / "ad.mov"), preset="draft", wait=60).data
    assert (tmp_path / "ad.mp4").read_bytes() == b"an older ad" and r["path"].endswith("ad-2.mp4") and any("already there" in w for w in r["warnings"])
    assert run("export", project=p, path=str(tmp_path / "ad.mov"), preset="draft", wait=60).data["path"].endswith("ad-2.mp4")  # our own may be written again


def test_a_still_never_replaces_its_picture(run, tmp_path):
    own = tmp_path / "shoe.png"
    Image.new("RGB", (64, 64), "red").save(own)
    was = own.read_bytes()
    p = run("project_create", name="shoe", kind="photo", format="64x64").data["project"]
    a = run("media_import", project=p, paths=[str(own)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "scale": 0.5}])
    for more in ({}, {"max_mb": 1}):
        with pytest.raises(UserError, match="would destroy the original"):
            run("export_still", project=p, path=str(own), **more)
    assert own.read_bytes() == was
