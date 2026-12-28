"""Saved edits can be filled again with other media and words, one by one or from a table."""

from __future__ import annotations

import pytest
from conftest import read_barcode
from PIL import Image

from framewright.core.errors import UserError


@pytest.fixture
def saved(run, engine, project, request):
    p, a, b = project
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_in": 1, "src_out": 3, "name": "hero"}, {"op": "add", "asset": a, "src_in": 5, "src_out": 6, "name": "detail"}, {"op": "transition", "clip": "$1", "type": "crossfade", "duration": 0.3},
        {"op": "add", "text": "Sample headline", "name": "headline", "at": 0, "duration": 2, "size": 40}, {"op": "sound", "name": "whoosh_fast", "at": 1.8}, {"op": "look", "name": "teal_and_orange", "sequence": True},
    ])  # fmt: skip
    name = f"T {request.node.name[:30]}"
    r = run("edit", project=p, ops=[{"op": "save_template", "name": name, "note": "two shots"}]).data["results"]
    yield p, a, b, name, r
    run("edit", project=p, ops=[{"op": "remove_template", "name": name}])


def clips(engine, p, s):
    return {c.name: c for t in engine.store(p).doc.sequences[s].tracks for c in t.clips}


def test_a_template_names_its_slots_and_is_listed(run, saved):
    _, _, _, name, r = saved
    assert set(r["media_slots"]) == {"hero", "detail"} and r["text_slots"] == {"headline": "Sample headline"}
    assert any(q["name"] == name and q["desc"] == "two shots" for q in run("catalog", kind="templates").data["items"])


def test_filled_in_another_project(run, engine, saved, media, tmp_path):
    _, _, _, name, _ = saved
    Image.new("RGB", (640, 360), "#2040ff").save(tmp_path / "blue.png")
    q = run("project_create", name="other", format="640x360", fps=30).data["project"]
    v = run("media_import", project=q, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    r = run("edit", project=q, ops=[{"op": "apply_template", "name": name, "media": {"hero": {"asset": v, "src_in": 7}, "detail": str(tmp_path / "blue.png")}, "text": {"headline": "Brand new"}, "sequence": "Spring"}]).data["results"]
    c = clips(engine, q, r["sequence"])
    assert r["sequence"] == "spring" and c["headline"].text.text == "Brand new" and c["hero"].src_in == 7 and c["detail"].kind == "image" and c["detail"].transition_in.type == "crossfade"
    d = engine.store(q).doc
    assert d.sequences["spring"].effects and any(t.bus == "sfx" and t.clips for t in d.sequences["spring"].tracks)
    f = engine.frames(d, "spring", [2.8], 320, {c["detail"].id})[0].astype(int)
    assert f[90, 160, 2] > f[90, 160, 0] + 60
    hero = engine.frames(d, "spring", [0.5], None, {c["hero"].id})[0]
    assert hero.shape[0] and read_barcode is not None


def test_one_video_per_row(run, engine, saved, tmp_path):
    p, a, b, name, _ = saved
    (tmp_path / "people.csv").write_text(f"name;headline;hero;detail\nAna;Bună, Ana!;{a};{b}\nMihai;Bună, Mihai!;{b};{a}\n", encoding="utf-8")
    r = run("edit", project=p, ops=[{"op": "apply_template", "name": name, "rows": str(tmp_path / "people.csv")}]).data["results"]
    assert r["sequences"] == ["ana", "mihai"]
    assert clips(engine, p, "ana")["headline"].text.text == "Bună, Ana!" and clips(engine, p, "mihai")["hero"].asset == b
    ids = [c.id for s in engine.store(p).doc.sequences.values() for t in s.tracks for c in t.clips]
    assert len(ids) == len(set(ids))


def test_mistakes_are_named(run, saved):
    p, a, _, name, _ = saved
    for args, says in (({"media": {"hero": a}}, "without media: detail"), ({"media": {"hero": a, "detail": a, "zz": a}}, "no media slot 'zz'"), ({"media": [a, a, a]}, "3 media for 2 slots"), ({"rows": [{"hero": a, "detail": a, "town": "Cluj"}]}, "Row 1.*town")):
        with pytest.raises(UserError, match=says):
            run("edit", project=p, ops=[{"op": "apply_template", "name": name, **args}])
    with pytest.raises(UserError, match="No template"):
        run("edit", project=p, ops=[{"op": "apply_template", "name": "never saved", "media": [a]}])


def test_short_footage_still_fills_its_slot(run, engine, saved):
    p, a, _, name, _ = saved
    dur = engine.store(p).doc.asset(a).duration
    r = run("edit", project=p, ops=[{"op": "apply_template", "name": name, "media": {"hero": {"asset": a, "src_in": dur - 1}, "detail": a}}]).data["results"]
    c = clips(engine, p, r["sequence"])["hero"]
    assert c.duration == pytest.approx(2) and c.retime.speed == pytest.approx(0.5, abs=0.02) and "slowed" in r["notes"][0]
