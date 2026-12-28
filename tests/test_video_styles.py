"""Whole looks: their steps run as they are written, their pieces keep to the spoken words, and the help leads to them."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from framewright.core import transcript as tx
from framewright.core.errors import UserError
from framewright.core.model import VIDEO_FONT, Project, Sequence
from framewright.library.captions import pages_for, resolve_style
from framewright.library.titles import TEMPLATES
from framewright.library.video_styles import STYLES, page
from framewright.ops.registry import all_ops
from framewright.server import craft, guide, qa, style_demo
from framewright.server.tools import TOOLS

SAID = ["Most", "people", "edit", "for", "five", "days", "and", "it", "used", "to", "cost", "300", "euros"]
SOFT = "will look soft"  # the example films are small on purpose


@pytest.fixture
def talk(run, engine, media):
    """Six seconds of a tall film with a word every 0.4 s, and a face in the middle of the picture."""
    p = run("project_create", name="style talk", format="1080x1920").data["project"]
    a = run("media_import", project=p, paths=[str(media["v24"])]).data["assets"][0].split()[0]
    st = engine.store(p)
    tx.save(st.doc, a, {"lang": "en", "words": [{"t0": 0.4 + i * 0.4, "t1": 0.7 + i * 0.4, "text": w} for i, w in enumerate(SAID)], "text": " ".join(SAID)})
    with st.edit("face") as d:
        d.tracks_data["mt_1"] = {"name": "face1", "kind": "face", "asset": a, "ref_t": 0.0, "t": [0.0, 6.0], "x": [0.5, 0.5], "y": [0.4, 0.4], "w": [0.12, 0.12], "h": [0.3, 0.3], "scale": [1, 1], "rotation": [0, 0]}
    return p, a


def clips(engine, p, **want):
    return [c for t in engine.store(p).doc.seq().tracks for c in t.clips if all(getattr(c, k) == v for k, v in want.items())]


def edit(run, p, *ops):
    return run("edit", project=p, ops=list(ops)).data


def frame(engine, doc, t, size=480):
    return engine.frames(doc, doc.seq().id, [t], size)[0][..., :3].astype(np.float32)


# ---- the styles


@pytest.mark.parametrize("sid", STYLES)
def test_the_steps_of_a_style_run_as_they_are_written(engine, sid):
    doc, notes = style_demo.play(engine, sid)
    try:
        assert not [n for n in notes if SOFT not in n and "transition shortened" not in n], notes
        issues = qa.check(engine, doc, doc.seq())["issues"]
        still = ("stands still", "Nothing moves", "still picture", SOFT)  # it is made of photographs
        bad = [i for i in issues if i["level"] != "info" and not any(s in i["what"] for s in still)]
        assert not bad and not [i for i in issues if "after its word" in i["what"] or "changes size" in i["what"] or "in a row" in i["what"]], bad
        assert doc.seq().fps == style_demo.FPS
    finally:
        style_demo.forget(doc)


def test_no_style_or_recipe_sets_a_frame_rate():
    told = [json.dumps(o) for s in STYLES.values() for q in s.steps for o in q.ops] + [c for s in STYLES.values() for q in s.steps for c in q.calls] + list(guide.recipes().values())
    assert not [t for t in told if re.search(r'"?fps"?\s*[=:]\s*\d', t)]


@pytest.mark.parametrize("sid", STYLES)
def test_the_page_of_a_style_has_everything_and_its_steps_can_be_copied(sid):
    text = guide.get(f"style:{sid}")
    assert text == page(sid) and all(w in text for w in ("LOOKS LIKE", "TAKE IT WHEN", "NEEDS", "STEPS", "RULES", "TYPICAL MISTAKES"))
    batches = re.findall(r"edit ops=(\[\n.*?\}\])", text, re.DOTALL)
    ops = [o for b in batches for o in json.loads(b)]
    assert len(ops) == sum(len(q.ops) for q in STYLES[sid].steps) and all(o["op"] in all_ops() for o in ops)
    assert all(o["template"] in TEMPLATES for o in ops if o["op"] == "title") and len(text) < 6500


def test_the_catalogue_shows_every_style_and_leaves_nothing_behind(run, engine):
    r = run("catalog", kind="video_styles", preview=True)
    assert [x["id"] for x in r.data["items"]] == list(STYLES) and len(r.images) == len(STYLES)
    assert all(x["shape"] and x["needs"] and x["next"] == f'help("style:{x["id"]}")' for x in r.data["items"])
    assert not list(engine.library.root.glob("_demo*"))
    with pytest.raises(UserError, match="plate, editorial, glass"):
        guide.get("style:baroque")


# ---- what the help says


def test_the_page_about_making_names_only_things_that_exist():
    from framewright.server.catalog import KINDS

    for text in (guide.MAKE, guide.get("styles")):
        for topic in re.findall(r'help\("([^"]+)"\)', text):
            assert guide.get(topic), topic
        assert not set(re.findall(r'kind="(\w+)"', text)) - set(KINDS)
    assert all(f"style:{s}" in guide.MAKE for s in STYLES) and len(guide.MAKE) < 3200
    assert all(w in guide.MAKE for w in ("ELEVENLABS CREDITS", "models-and-disclosure.md", "clip-quality.md", "SeedVR2", "Muse, Omni, Veo or Higgsfield"))


def test_what_sits_in_every_session_leads_there_and_stays_short():
    from pathlib import Path

    from framewright.server.daemon import INSTRUCTIONS

    skill = (Path(guide.__file__).parents[3] / "skills/framewright/SKILL.md").read_text()
    head = skill.split("---")[1]
    assert 'help("make")' in INSTRUCTIONS and 'help("styles")' in INSTRUCTIONS and len(INSTRUCTIONS) < 1000
    assert "generate" in head and len(head) < 650 and 'help("make")' in skill and 'help("styles")' in skill
    assert "style:<id>" in TOOLS["help"].doc and "video_styles" in TOOLS["catalog"].doc and "styles" in TOOLS["edit"].doc
    assert 'help("make")' in TOOLS["media_tool"].doc and 'help("make")' in TOOLS["project_create"].doc


# ---- words that arrive on their moment


def test_each_word_of_a_title_stands_when_it_is_said_and_follows_a_new_cut(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "plate", "at": "@edit", "duration": 2, "text": {"top": "edit for", "low": "five days"}})
    assert r["results"][1]["words_at"] == {"edit": 1.2, "for": 1.6, "five": 2.0, "days": 2.4}

    def late():
        doc = engine.store(p).doc
        said = {w.text: w.t0 for w in tx.timeline_words(doc, doc.seq())}
        return {c.text.text: c.start + craft.settled(c.anim_in) - said[c.text.text] for c in clips(engine, p, kind="text")}

    first = late()
    assert set(first) == {"edit", "for", "five", "days"} and all(-0.36 < v < 1.5 / 24 for v in first.values()), first
    run("edit", project=p, ops=[{"op": "cut_words", "phrase": "Most people"}])
    assert all(abs(v - first[k]) < 1.5 / 24 for k, v in late().items())


def test_a_title_does_not_begin_over_the_shot_before(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a, "src_out": "@five -0.05"}, {"op": "add", "asset": a, "src_in": 4, "src_out": 6}, {"op": "remove", "clip": "last"},
         {"op": "add", "asset": a, "src_in": "@five -0.05", "name": "two"}, {"op": "set", "clip": "two", "scale": 1.7},
         {"op": "title", "template": "huge_word", "at": "@five", "duration": 1.5, "text": {"lead": "five", "word": "days"}})  # fmt: skip
    cut = clips(engine, p, name="two")[0].start
    assert min(c.start for c in clips(engine, p, kind="text")) >= cut - 1e-6


def test_a_typed_line_takes_as_long_as_the_voice(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "type_on", "at": "@Most", "duration": 3, "text": "Most people edit for five days"})
    t = next(c for c in clips(engine, p, kind="text") if c.text.typewriter)
    assert t.start + t.text.typewriter["start"] + len(t.text.text) / t.text.typewriter["cps"] == pytest.approx(2.7, abs=0.1)


def test_words_nobody_says_come_along_and_can_be_timed_by_hand(run, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "plate", "at": "@edit", "duration": 2, "text": {"top": "edit for", "low": "ages"}})["results"][1]
    assert "ages" in r["not_said_there"]
    with pytest.raises(UserError, match="one moment for each of the 3 words"):
        edit(run, p, {"op": "title", "template": "plate", "at": 1, "text": {"top": "edit for", "low": "ages"}, "params": {"when": [1]}})


def test_a_number_rolls_and_ends_as_plain_digits(run, engine, talk):
    p, _ = talk
    base = {"op": "add", "x": "50%", "y": "50%", "at": 0, "duration": 2}
    edit(run, p, {**base, "text": {"text": "{n}", "size": 200, "counter": {"from": 300, "to": 90, "duration": 1, "roll": True}}, "name": "roll"},
         {**base, "text": {"text": "{n}", "size": 200, "counter": {"from": 300, "to": 90, "duration": 1}}, "name": "plain"})  # fmt: skip
    doc = engine.store(p).doc

    def only(name, t):
        d = doc.model_copy(deep=True)
        for tr in d.seq().tracks:
            tr.clips = [c for c in tr.clips if c.name == name]
        return frame(engine, d, t)

    assert np.abs(only("roll", 0.4) - only("plain", 0.4)).max() > 80  # on their way: wheels, not other digits
    assert np.abs(only("roll", 1.6) - only("plain", 1.6)).mean() < 0.6


# ---- captions


def lines(engine, p):
    d = engine.store(p).doc
    c = clips(engine, p, kind="captions")[0]
    return [" ".join(w.text for w in q.words) for q in pages_for(d, d.seq(), c)[0]]


def test_words_in_a_title_are_not_in_the_captions_too(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "plate", "at": "@edit", "duration": 1.6, "text": {"top": "edit for", "low": "five days"}},
         {"op": "title", "template": "rolling_number", "at": "@cost", "duration": 1, "text": {"from": "500", "to": "300"}, "params": {"when": ["@cost", "@300"]}}, {"op": "captions", "style": "beside_face"})  # fmt: skip
    got = lines(engine, p)
    assert not {"edit", "for", "five", "days", "300"} & set(" ".join(got).split()) and got[0] == "Most people" and got[1].startswith("and it")
    edit(run, p, {"op": "captions", "style": "clean"})
    assert "five days" in " ".join(lines(engine, p))  # other looks say everything


def test_captions_stand_beside_the_face_or_under_the_chin(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "captions", "style": "beside_face"})
    st = engine.store(p)

    def ink(x, w=0.12):
        with st.edit("face") as d:
            d.tracks_data["mt_1"] |= {"x": [x, x], "w": [w, w]}
            for t in d.seq().tracks:
                for c in t.clips:
                    if c.kind == "video":
                        c.opacity = 0.0
        f = frame(engine, st.doc, 1.0, 960).mean(2)
        ys, xs = np.nonzero(f > 150)
        return xs.mean() / f.shape[1], ys.mean() / f.shape[0]

    left, middle, right = ink(0.4), ink(0.5, 0.6), ink(0.6)
    assert left[0] > 0.55 and right[0] < 0.4 and abs(middle[0] - 0.5) < 0.12, (left, middle, right)
    assert middle[1] > left[1] + 0.05


def test_a_key_word_turns_into_its_colour_when_it_is_said(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a, "opacity": 0}, {"op": "captions", "style": "spread", "keywords": ["days"], "overrides": {"mode": "static"}})
    yellow = lambda t: float(((f := frame(engine, engine.store(p).doc, t, 960))[..., 0] - f[..., 2] > 90).mean())
    assert yellow(2.2) == 0 and yellow(2.75) > 0.0005


def test_export_notices_that_the_face_moved(run, engine, talk):
    from framewright.render.export import fingerprint

    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "captions", "style": "beside_face"})
    st = engine.store(p)
    key = lambda: fingerprint(st.doc, st.doc.seq(), 0, 2, None, "")
    was = key()
    with st.edit("face") as d:
        d.tracks_data["mt_1"]["x"] = [0.3, 0.3]
    assert key() != was
    edit(run, p, {"op": "captions", "style": "clean"})
    was = key()
    with st.edit("face") as d:
        d.tracks_data["mt_1"]["x"] = [0.6, 0.6]
    assert key() == was


def test_a_line_leaves_when_a_page_comes_and_a_gap_ends_a_line(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "huge_word", "at": "@five -0.05", "duration": 1.2, "text": {"word": "five", "soft": "days"}, "params": {"page": True}}, {"op": "captions", "style": "spread"})
    d = engine.store(p).doc
    pages = pages_for(d, d.seq(), clips(engine, p, kind="captions")[0])[0]
    said = [[w.text for w in q.words] for q in pages]
    assert "five" not in str(said) and not [q for q in said if "for" in q and "it" in q]
    assert max(q.end for q in pages if q.words[-1].t0 < 1.9) <= clips(engine, p, name="Page")[0].start + 1e-6


# ---- frames


def test_a_face_is_framed_where_it_is_wanted_and_steps_are_measured(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a, "src_out": 2, "name": "one"}, {"op": "add", "asset": a, "src_in": 2, "src_out": 4, "name": "two"}, {"op": "add", "asset": a, "src_in": 4, "name": "three"},
             {"op": "frame_face", "clip": ["one"], "y": 0.5, "width": 0.5}, {"op": "frame_face", "clip": ["two", "three"], "width": 0.6})  # fmt: skip
    one = r["results"][3]["framed"][0]
    assert one["face"][0] == pytest.approx(0.5, abs=0.01) and one["face"][1] == pytest.approx(0.5, abs=0.02) and one["face_width"] == pytest.approx(0.5, abs=0.01)
    r = edit(run, p, {"op": "frame_face", "clip": ["one", "two"], "width": 0.5}, {"op": "frame_face", "clip": "two", "width": 0.65}, {"op": "frame_face", "clip": ["one", "two"], "width": 0.5})
    assert not [w for w in r["warnings"] if "reads as a mistake" in w] and [w for w in r["warnings"] if SOFT in w]
    edit(run, p, {"op": "frame_face", "clip": "two", "width": 0.65})
    said = [i["what"] for i in run("check", project=p, deep=False).data["issues"]] if "deep" in TOOLS["check"].schema()["properties"] else [i["what"] for i in run("check", project=p).data["issues"]]
    assert [w for w in said if "changes size 1.2" in w or "changes size 1.3" in w]


def test_a_picture_goes_on_above_its_border_in_the_same_colours(run, engine, talk):
    p, a = talk
    with engine.store(p).edit("face") as d:
        d.tracks_data["mt_1"] |= {"y": [0.25, 0.25]}
    r = edit(run, p, {"op": "add", "asset": a}, {"op": "frame_face", "clip": "main", "y": 0.38, "push": 0}, {"op": "add_effect", "clip": "main", "effect": "basic_correction", "params": {"exposure": -1}})
    room = r["results"][1]["framed"][0]["room_above"]
    f = frame(engine, engine.store(p).doc, 1.0, 960).mean(2)
    edge = round(room / 1920 * f.shape[0])
    above, below = f[max(0, edge - 12) : edge - 4].mean(), f[edge + 4 : edge + 12].mean()
    assert room > 60 and f[2:6].mean() > 5 and abs(above - below) < 12, (room, above, below)
    edit(run, p, {"op": "frame_face", "clip": "main", "y": 0.38, "room": False})
    assert clips(engine, p, kind="video")[0].background is None


def test_glass_goes_on_and_off(run, engine, talk):
    p, a = talk
    with pytest.raises(UserError, match="no footage"):
        edit(run, p, {"op": "add", "text": "Hi", "at": 0, "name": "t"}, {"op": "glass", "clip": "t"})
    edit(run, p, {"op": "add", "asset": a, "src_out": 2, "name": "one"}, {"op": "add", "asset": a, "src_in": 3, "name": "two"}, {"op": "glass", "clip": ["one", "two"], "ratio": 1.6})
    one, two = clips(engine, p, name="one")[0], clips(engine, p, name="two")[0]
    assert one.border and one.radius > 0 and one.background and one.background.type == "blur" and one.anim_in and not two.anim_in  # the first of a run lands, the next are cuts
    f = frame(engine, engine.store(p).doc, 1.0, 960).mean(2)
    assert f[4:20].mean() < 90 < f[int(0.44 * f.shape[0]) - 20 : int(0.44 * f.shape[0]) + 20].mean() + 40
    edit(run, p, {"op": "glass", "clip": "main", "off": True})
    c = clips(engine, p, name="one")[0]
    assert not (c.border or c.background or c.effects or c.view or c.radius or c.size)


def test_glass_over_a_grid_floor_has_no_light_of_its_own(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "generator": {"type": "grid_floor"}, "track": "v1", "at": 0, "duration": 3}, {"op": "add", "asset": a, "track": "v2", "at": 0, "duration": 3, "name": "one"}, {"op": "glass", "clip": "one"})
    assert clips(engine, p, name="one")[0].background is None
    f = frame(engine, engine.store(p).doc, 1.0, 960)
    assert f[int(0.9 * f.shape[0]) :].max() > 60 and f[:40].mean() < 30  # lines on the floor, a dark room above


def test_a_speaker_makes_room_in_a_window_and_comes_back(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a, "name": "main one"}, {"op": "window", "at": "@five", "until": "@used", "clip": "main one"})["results"][1]
    x, y, w, h = r["window"]
    doc = engine.store(p).doc
    assert len(clips(engine, p, kind="video")) == 3 and doc.seq().end() == pytest.approx(6.0, abs=0.05)
    cut = clips(engine, p, id=r["clip"])[0]
    from framewright.ops.clips import picture_box
    from framewright.ops.registry import Ed

    ed = Ed(doc, doc.seq())
    assert picture_box(ed, cut, 0.0)[2] == pytest.approx(picture_box(ed, clips(engine, p, name="main one")[0], 1.0)[2], rel=0.01)  # it starts from what was there
    f = frame(engine, doc, 2.6, 960).mean(2) * 1.0
    k = f.shape[0] / 1920
    assert f[int((y + h) * k) + 30 :].std() < f[int(y * k) + 10 : int((y + h) * k) - 10, int(x * k) + 10 : int((x + w) * k) - 10].std() / 2  # around it only a dark blur
    first = min(clips(engine, p, kind="video"), key=lambda c: c.start).id
    with pytest.raises(UserError, match="open for only"):
        edit(run, p, {"op": "window", "at": 0.2, "until": 0.3, "clip": first})
    with pytest.raises(UserError, match="in a frame already"):
        edit(run, p, {"op": "glass", "clip": first}, {"op": "window", "at": 0.6, "clip": first})


def test_a_list_waits_for_the_window_and_the_captions_stay_inside_it(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a, "name": "one"}, {"op": "window", "at": "@five", "clip": "one"}, {"op": "title", "template": "opening_list", "at": "@five", "duration": "end", "text": {"items": ["Five days", "It used"]}},
             {"op": "captions", "style": "beside_face"})["results"]  # fmt: skip
    win = clips(engine, p, id=r[1]["clip"])[0]
    stands = win.start + win.transform.scale["kf"][1]["t"]
    assert stands == pytest.approx(2.0, abs=0.05) and min(c.start for c in clips(engine, p, group=r[2]["group"])) > win.start + 0.35
    assert not {"five", "days", "used"} & set(" ".join(lines(engine, p)).split())  # a short item that came on its word is read there
    st = engine.store(p)
    with st.edit("only captions") as d:
        for t in d.seq().tracks:
            t.clips = [c for c in t.clips if c.kind in ("captions", "video")]
            for c in t.clips:
                c.opacity = 0.0 if c.kind == "video" else 1.0
    f = frame(engine, st.doc, 2.95, 960).mean(2)
    ys = np.nonzero(f.max(1) > 150)[0]
    assert len(ys) and ys.max() / f.shape[0] * 1920 < r[1]["window"][1] + r[1]["window"][3]


def test_shots_framed_together_get_one_size(run, engine, talk):
    p, a = talk
    with engine.store(p).edit("face") as d:
        d.tracks_data["mt_1"] |= {"t": [0.0, 2.9, 3.1, 6.0], "x": [0.5] * 4, "y": [0.4] * 4, "w": [0.12, 0.12, 0.14, 0.14], "h": [0.3] * 4}
    r = edit(run, p, {"op": "add", "asset": a, "src_out": 2.8, "name": "one"}, {"op": "add", "asset": a, "src_in": 3.2, "name": "two"}, {"op": "frame_face", "clip": ["one", "two"]})
    one, two = r["results"][2]["framed"]
    assert one["face_width"] == pytest.approx(two["face_width"], rel=0.01) and "reads as a mistake" not in str(r.get("warnings"))


def test_a_length_that_says_end_reaches_the_end(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "add", "text": "Bye", "at": 4, "duration": "end", "name": "t"}, {"op": "add", "text": "Bye", "at": 4, "duration": "end-0.5", "name": "u"})
    assert clips(engine, p, name="t")[0].end == pytest.approx(6.0, abs=0.05) and clips(engine, p, name="u")[0].end == pytest.approx(5.5, abs=0.05)
    with pytest.raises(UserError, match="before the clip starts"):
        edit(run, p, {"op": "add", "text": "Bye", "at": 5.8, "duration": "end-1"})


def test_a_window_without_time_to_open_stays_until_the_cut(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a, "src_out": 3, "name": "one"}, {"op": "window", "at": 1, "until": 2.9, "clip": "one"})["results"][1]
    c = clips(engine, p, id=r["clip"])[0]
    ks = [k["t"] for k in c.transform.scale["kf"]]
    assert c.end == pytest.approx(3.0, abs=0.05) and ks == sorted(ks) and max(ks) <= c.duration + 1e-3


# ---- what stands behind a person


def test_a_title_goes_behind_a_person_over_two_shots_also_on_an_enlarged_copy(run, engine, talk, media, tmp_path):
    import subprocess

    from framewright.core.paths import ffmpeg

    p, a = talk
    big, mat = tmp_path / "hd.mp4", tmp_path / "matte.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(media["v24"]), "-vf", "scale=640:360", "-c:v", "libx264", "-crf", "18", "-c:a", "aac", str(big)], check=True)
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=24:d=6", "-vf", "drawbox=x=130:y=60:w=60:h=120:color=white:t=fill", "-pix_fmt", "yuv420p", str(mat)], check=True)
    new, m = (q.split()[0] for q in run("media_import", project=p, paths=[str(big), str(mat)]).data["assets"])
    with engine.store(p).edit("matte") as d:
        d.assets[m].tags, d.assets[m].derived_from = ["matte", "remove_background"], a
    edit(run, p, {"op": "add", "asset": a, "src_out": "@five -0.05", "name": "one"}, {"op": "add", "asset": a, "src_in": "@five -0.05", "name": "two"}, {"op": "replace", "clip": f"asset:{a}", "asset": new})
    r = edit(run, p, {"op": "title", "template": "plate", "at": "@edit", "duration": 2, "text": {"top": "edit for", "low": "five days"}, "behind": True})["results"]
    assert len(r["behind"]["cutout"]) == 2 and engine.store(p).doc.assets[new].info["copy_of"] == a
    assert r["placed"]["letters_hidden"] <= 0.2


# ---- the font of new videos


def test_words_in_a_new_video_are_tiktok_sans_unless_somebody_chooses(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "add", "text": "Plain", "at": 0, "name": "plain"}, {"op": "add", "text": {"text": "Own", "font": "Anton"}, "at": 0, "name": "own"}, {"op": "title", "template": "lt_clean", "text": "Ana|Chef", "at": 1},
         {"op": "captions", "style": "clean"}, {"op": "chart", "type": "number", "data": {"Orders": 963}, "at": 0})  # fmt: skip
    doc = engine.store(p).doc
    assert doc.font == VIDEO_FONT == "TikTok Sans" and clips(engine, p, name="plain")[0].text.font == VIDEO_FONT and clips(engine, p, name="own")[0].text.font == "Anton"
    spec = clips(engine, p, kind="captions")[0].captions
    assert resolve_style(spec, doc)["font"] == VIDEO_FONT and resolve_style(spec.model_copy(update={"style": "hormozi"}), doc)["font"] == "Montserrat"
    assert clips(engine, p, kind="chart")[0].chart.font == VIDEO_FONT
    run("project_history", project=p, action="brand", value={"fonts": {"heading": "Anton", "body": "Inter"}}) if "value" in TOOLS["project_history"].schema()["properties"] else None


def test_older_videos_and_photos_keep_their_font(run, engine):
    old = Project.model_validate({"id": "old", "name": "old", "active": "s", "sequences": {"s": Sequence(id="s").model_dump(mode="json")}})
    from framewright.core.model import CaptionSpec
    from framewright.library.titles import build

    assert old.font is None and resolve_style(CaptionSpec(style="clean"), old)["font"] == "Inter"
    made, _ = build("lt_clean", old, old.seq(), "Ana|Chef", None, None, None, 1.0, {})
    assert {c["text"]["font"] for c in made if c["kind"] == "text"} == set(TEMPLATES["lt_clean"].fonts)
    p = run("project_create", name="a photo", format="1080x1080", kind="photo").data["project"]
    edit(run, p, {"op": "add", "text": "Hi", "at": 0})
    assert engine.store(p).doc.font is None and clips(engine, p, kind="text")[0].text.font == "Inter"


def test_every_font_of_a_style_has_the_letters_of_its_languages():
    from framewright.render.fonts import get_font

    used = {VIDEO_FONT, "Montserrat", "Inter"} | {f for s in STYLES.values() for q in s.steps for o in q.ops if o["op"] == "title" for f in TEMPLATES[o["template"]].fonts}
    lacking = {f: [c for c in "ăâîșțĂÂÎȘȚßẞçÇñÑäöüÄÖÜéèêàùœ¿¡€„”" if not get_font(f, 700).has(ord(c))] for f in used}
    assert len(used) >= 5 and not {f: v for f, v in lacking.items() if v}


# ---- craft that can be measured


def test_check_names_what_comes_late_jumps_or_repeats(run, engine, talk):
    p, a = talk
    edit(run, p, *({"op": "add", "asset": a, "src_in": i * 1.5, "src_out": i * 1.5 + 1.5, "name": f"s{i}"} for i in range(4)), {"op": "set", "clip": "s1", "scale": 1.25}, {"op": "set", "clip": "s2", "scale": 1.25},
         {"op": "set", "clip": "s3", "scale": 2.1}, {"op": "transition", "type": "whip_pan", "clip": "s2"}, {"op": "transition", "type": "whip_pan", "clip": "s3"},
         {"op": "add", "text": "edit", "at": "@edit", "duration": 1, "anim_in": {"type": "fade", "duration": 0.6}}, {"op": "add", "text": "days", "at": "@days -0.3", "duration": 1, "anim_in": {"type": "fade", "duration": 0.3}})  # fmt: skip
    got = [i["what"] for i in run("check", project=p).data["issues"]]
    late = [w for w in got if "after its word" in w]
    assert len(late) == 1 and '"edit"' in late[0]
    assert [w for w in got if "changes size 1.25 times at a cut" in w and "more" not in w] and [w for w in got if "whip_pan comes 2 times in a row" in w]


def test_a_long_push_on_a_person_is_named_and_a_slow_one_is_not(run, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "zoom", "clip": "main", "style": "ken_burns", "to": 1.3})
    assert "grows 1.3" in str(run("check", project=p).data["issues"])
    edit(run, p, {"op": "set", "clip": "main", "scale": {"from": 1, "to": 1.05}})
    assert "grows" not in str(run("check", project=p).data["issues"])


def test_auto_zoom_steps_far_enough_or_pushes_slowly(run, engine, talk):
    p, a = talk
    edit(run, p, *({"op": "add", "asset": a, "src_in": i, "src_out": i + 1} for i in range(5)), {"op": "auto_zoom", "every": "cut"})
    biggest = max(max(k["v"] if not isinstance(k["v"], list) else k["v"][0] for k in c.transform.scale["kf"]) for c in clips(engine, p, kind="video") if isinstance(c.transform.scale, dict))
    assert biggest == pytest.approx(1.06, abs=0.005)  # 320 pixels on 1080: nothing to step into


# ---- what a review and a first user found


@pytest.mark.parametrize("line", ["într-o zi", "peut-être demain", "step-by-step plan", "今日はいい", "오늘 날씨가", "הדבר הזה"])
def test_a_title_shows_every_word_as_it_is_written(line):
    from framewright.library.titles import build

    d = Project(id="d", name="d", active="s", sequences={"s": Sequence(id="s", width=1080, height=1920)})
    for field in ("top", "low"):
        made, _ = build("plate", d, d.seq(), {"top": "x", "low": "y", field: line}, 2, None, None, 1.0, {})
        shown = [c["text"]["text"] for c in made if c["kind"] == "text" and c["text"]["text"] not in ("x", "y")]
        assert "".join(shown) == line.replace(" ", ""), (field, shown)


def test_the_tail_of_a_letter_touches_neither_the_next_line_nor_leaves_its_plate():
    from framewright.library.titles import TEMPLATES as T
    from framewright.library.titles import _fields, _fonts, _palette
    from framewright.library.titles import Kit
    from framewright.library.spoken_titles import marks

    d = Project(id="d", name="d", active="s", sequences={"s": Sequence(id="s", width=1080, height=1920)})

    def nodes(name, text):
        t = T[name]
        k = Kit(t, 1080, 1920, _fields(t, text), 3, _palette(t, d, None), _fonts(t, d, {}), 1.0, dict(t.params))
        t.make(k)
        return k, {n.d["name"]: n for n in k.nodes}

    k, n = nodes("huge_word", {"word": "prețul", "lead": "răspundeți cu", "soft": "vostru"})
    big, soft = next(v for q, v in n.items() if q not in ("Lead-in", "Soft half")), n["Soft half"]
    assert soft.y0 > big.last + marks(k, big)[1]
    k, n = nodes("plate", {"top": "creatori de", "low": "conținut"})
    word, plate = n["Plate word 1"], n["Plate"]
    assert plate.y1 >= word.last + marks(k, word)[1]


def test_signs_between_words_and_empty_items_are_no_words(run, engine, talk):
    p, a = talk
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": [{"t0": 1 + i * 0.4, "t1": 1.3 + i * 0.4, "text": w} for i, w in enumerate(["Tom", "&", "Jerry", "run"])], "text": "Tom & Jerry run"})
    r = edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "plate", "at": "@Tom", "duration": 2, "text": {"top": "Tom & Jerry", "low": "run"}},
             {"op": "title", "template": "opening_list", "at": "@Tom", "duration": 2, "text": {"items": ["Tom", "", "Jerry"]}})["results"]  # fmt: skip
    assert r[1]["words_at"]["Jerry"] == 1.8 and "not_said_there" not in r[1] and len(r[2]["clips"]) >= 4


def test_an_old_number_stands_before_the_new_one_also_when_it_is_said_later(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "rolling_number", "at": 0, "duration": 5.8, "text": {"from": "500", "to": "300"}, "params": {"when": ["@euros", "@five"]}})
    known, new = clips(engine, p, name="Known number")[0], clips(engine, p, name="Number")[0]
    assert known.start < new.start and known.end <= new.start + 0.05


def test_checking_never_stops_an_export(run, engine, talk, monkeypatch):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "add", "text": "Logo", "at": 0, "duration": 6, "name": "logo"}, {"op": "set", "clip": "main", "scale": {"expr": 'clip("logo").scale', "value": 1}})
    doc = engine.store(p).doc
    assert qa.before_export(engine, doc, doc.seq()) == [] and run("check", project=p).data["issues"] is not None
    monkeypatch.setattr(qa, "check", lambda *a, **k: 1 / 0)
    assert "Could not be checked" in qa.before_export(engine, doc, doc.seq())[0]["what"]


def test_a_cut_out_and_a_shade_are_no_cut_and_no_graphic(run, engine, talk, media):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "add", "asset": a, "track": "v2", "at": 1.3, "src_in": 1.3, "src_out": 3, "audio": {"mute": True}})
    assert "inside the word" not in str(run("check", project=p).data["issues"])


def test_a_new_look_for_a_part_keeps_both_languages_and_the_free_width(run, engine, talk):
    p, a = talk
    st = engine.store(p)
    tx.save(st.doc, a, {"lang": "ro", "words": [{"t0": 0.4 + i * 0.4, "t1": 0.7 + i * 0.4, "text": f"ro{i}"} for i in range(13)]}, "ro")
    edit(run, p, {"op": "add", "asset": a}, {"op": "captions", "style": "hormozi"}, {"op": "captions", "lang": "ro", "track": "Romanian", "style": "clean"}, {"op": "captions", "style": "news", "start": 2, "end": 4})
    caps = clips(engine, p, kind="captions")
    assert sorted(c.captions.lang or "" for c in caps if c.start <= 2.5 < c.end) == ["", "ro"] and len(caps) == 6
    edit(run, p, {"op": "captions", "style": "news"})
    assert all(c.captions.overrides["width"] < 0.64 for c in clips(engine, p, kind="captions")) and {c.captions.lang for c in clips(engine, p, kind="captions")} == {None, "ro"}


def test_corrections_reach_a_copy_that_was_undone(run, engine, talk, media, tmp_path):
    import subprocess

    from framewright.core.paths import ffmpeg

    p, a = talk
    big = tmp_path / "hd.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(media["v24"]), "-vf", "scale=640:360", "-c:v", "libx264", "-crf", "20", "-c:a", "aac", str(big)], check=True)
    new = run("media_import", project=p, paths=[str(big)]).data["assets"][0].split()[0]
    swap = {"op": "replace", "clip": f"asset:{a}", "asset": new}
    edit(run, p, {"op": "add", "asset": a}, swap)
    run("project_history", project=p, action="undo")
    edit(run, p, {"op": "add", "asset": a})
    run("transcript_edit", project=p, asset=a, replace={"euros": "dollars"})
    edit(run, p, swap)
    words = lambda i: [w["text"] for w in tx.load(engine.store(p).doc, i)["words"]]  # noqa: E731
    assert words(new) == words(a) and "dollars" in words(new)
    run("transcript_edit", project=p, asset=new, replace={"cost": "price"})
    edit(run, p, {"op": "replace", "clip": f"asset:{new}", "asset": a}, swap)
    assert "price" in words(new)  # what was corrected in the copy itself stays


@pytest.mark.parametrize(("template", "text", "other"), [
    ("plate", {"top": "edit for", "low": "five days"}, {"top": "montează timp de", "low": "cinci zile"}),
    ("huge_word", {"lead": "edit for", "word": "five", "soft": "days"}, {"lead": "montează", "word": "cinci", "soft": "zile lungi"}),
    ("opening_list", {"items": ["Edit", "Five days"]}, {"items": ["Montezi", "Cinci zile"]}),
    ("rolling_number", {"from": "5", "to": "300", "label": "days"}, {"from": "5", "to": "300", "label": "zile"}),
])  # fmt: skip
def test_a_spoken_title_speaks_another_language_on_the_same_words(run, engine, talk, template, text, other):
    from framewright.ops import retitle

    p, a = talk
    more = {"params": {"when": ["@five", "@300"]}} if template == "rolling_number" else {}
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": template, "at": "@edit", "duration": "end", "text": text, **more})
    run("edit", project=p, ops=[{"op": "cut_words", "phrase": "Most people"}])
    with engine.store(p).edit("another language") as d:
        (g,) = retitle.groups(d, d.seq())
        assert {k: v for k, v in g.fields.items() if v} == text
        ends = max(c.end for c in g.clips)
        new = retitle.remake(d, d.seq(), g, {**g.fields, **other})
        assert max(c.end for c in new) == pytest.approx(ends, abs=0.05) and all("start" in c.ties for c in new if c.kind == "text")
        assert len(retitle.groups(d, d.seq())) == 1
    shown = " ".join(c.text.text for c in clips(engine, p, kind="text"))
    assert all(w in shown or w.upper() in shown for v in other.values() for q in (v if isinstance(v, list) else [v]) for w in q.split() if not w.isdigit())


@pytest.mark.parametrize("shape", [(1920, 1080), (1080, 1080), (1080, 1350)])
def test_frames_are_laid_out_again_for_another_shape(run, engine, talk, shape):
    from framewright.ops.clips import picture_box
    from framewright.ops.registry import Ed
    from framewright.ops.devices import outline

    p, a = talk
    edit(run, p, {"op": "add", "asset": a, "src_out": 2, "name": "face"}, {"op": "add", "asset": a, "src_in": 2, "src_out": 4, "name": "glass"}, {"op": "add", "asset": a, "src_in": 4, "name": "win"},
         {"op": "frame_face", "clip": "face", "width": 0.45}, {"op": "glass", "clip": "glass"}, {"op": "window", "at": 4.6, "clip": "win"}, {"op": "resize", "width": shape[0], "height": shape[1]})  # fmt: skip
    doc = engine.store(p).doc
    ed, (W, H) = Ed(doc, doc.seq()), shape
    c = clips(engine, p, name="face")[0]
    x, y, w, h = picture_box(ed, c, 0.5)
    assert x < 1 and (y < 1 or c.background.type == "edge") and x + w > W - 1 and y + h > H - 1
    x, y, w, h = outline(ed, clips(engine, p, name="glass")[0])
    assert x > 0.02 * W and y > 0.02 * H and x + w < 0.98 * W and y + h < 0.98 * H  # the glass stands inside the canvas
    c = max((c for c in clips(engine, p, name="win")), key=lambda c: c.end)
    x, y, w, h = picture_box(ed, c, 0.0)
    assert (x < 1 and y < 1 and x + w > W - 1 and y + h > H - 1) or not isinstance(c.crop.left, dict)


def test_glass_comes_off_only_where_it_was_put(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a, "src_out": 2, "name": "own", "radius": 40, "x": 300, "crop": {"left": 0.1}, "background": {"type": "color", "color": "#112233"}}, {"op": "add", "asset": a, "src_in": 2, "name": "g"}, {"op": "glass", "clip": "g"},
         {"op": "glass", "clip": "main", "off": True})  # fmt: skip
    own, g = clips(engine, p, name="own")[0], clips(engine, p, name="g")[0]
    assert own.radius == 40 and own.transform.x == 300 and own.crop.left == 0.1 and own.background.color == "#112233" and g.border is None and g.made is None
    with pytest.raises(UserError, match="Nothing here is behind glass"):
        edit(run, p, {"op": "glass", "clip": "main", "off": True})


def test_a_window_begins_with_the_crop_the_footage_had(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a, "name": "one", "crop": {"top": 0.1, "bottom": 0.1}}, {"op": "window", "at": 2, "until": 4, "clip": "one"})["results"][1]
    c = clips(engine, p, id=r["clip"])[0]
    assert c.crop.top["kf"][0]["v"] == c.crop.top["kf"][-1]["v"] == 0.1 and c.crop.top["kf"][1]["v"] != 0.1


def test_what_nobody_sees_does_not_count(run, engine, talk):
    p, a = talk
    edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "huge_word", "at": "@five", "duration": 1, "text": {"word": "five"}, "params": {"page": True}}, {"op": "captions", "style": "spread"})
    assert "days" not in " ".join(lines(engine, p)).split()
    with engine.store(p).edit("hide") as d:
        next(t for t in d.seq().tracks if any(c.name == "Page" for c in t.clips)).hidden = True
    assert "days" in " ".join(lines(engine, p)).split()


def test_a_brand_font_goes_before_the_font_of_new_videos(run, engine, talk):
    p, a = talk
    with engine.store(p).edit("brand") as d:
        d.brand = {"fonts": {"heading": "Anton", "body": "Roboto"}, "caption_styles": {"ours": {"based_on": "clean", "font": "Inter"}}}
    edit(run, p, {"op": "add", "asset": a}, {"op": "add", "text": "Hi", "at": 0, "name": "t"}, {"op": "captions", "style": "ours"})
    doc = engine.store(p).doc
    assert clips(engine, p, name="t")[0].text.font == "Roboto" and resolve_style(clips(engine, p, kind="captions")[0].captions, doc)["font"] == "Inter"


def test_a_title_over_nothing_is_named_and_hair_at_the_edge_too(run, engine, talk):
    p, a = talk
    r = edit(run, p, {"op": "add", "asset": a}, {"op": "title", "template": "plate", "at": 5, "text": {"top": "Your name", "low": "yours.com"}})
    assert "longer than the last shot" in str(r["warnings"])
    with engine.store(p).edit("face") as d:
        d.tracks_data["mt_1"] |= {"t": [0, 1, 1.2, 6], "x": [0.5] * 4, "y": [0.1, 0.1, 0.3, 0.3], "w": [0.12] * 4, "h": [0.3] * 4}
    r = edit(run, p, {"op": "frame_face", "clip": "at:1", "y": 0.5})
    assert "dark patch" in str(r["warnings"])


def test_the_place_of_a_title_is_measured_where_the_head_covers_most(run, engine, talk, tmp_path):
    import subprocess

    from framewright.core.paths import ffmpeg

    p, a = talk
    mat = tmp_path / "matte.mp4"  # a head that comes up over the title for the last second
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=24:d=6", "-vf", "drawbox=x=0:y=60:w=320:h=120:color=white:t=fill,drawbox=x=0:y=0:w=320:h=180:color=white:t=fill:enable='gte(t,2.6)'", "-pix_fmt", "yuv420p", str(mat)], check=True)
    m = run("media_import", project=p, paths=[str(mat)]).data["assets"][0].split()[0]
    with engine.store(p).edit("matte") as d:
        d.assets[m].tags, d.assets[m].derived_from = ["matte", "remove_background"], a
    ask = {"op": "title", "template": "plate", "at": "@edit", "text": {"top": "edit for", "low": "five days"}, "behind": True}
    r = edit(run, p, {"op": "add", "asset": a, "fit": "cover"}, {**ask, "duration": 1.2})
    bad = run("edit", project=p, ops=[{**ask, "duration": 2.4, "params": {"size": 0.7}}]).data
    assert r["results"][1]["placed"]["letters_hidden"] < 0.2 < bad["results"]["placed"]["letters_hidden"] and bad["results"]["placed"]["size"] == 0.7
