"""Values are checked when they are written, may be relative to what is there, and every reply says what they were before."""

import json
import types
import typing

import numpy as np
import pytest
from pydantic import BaseModel

from framewright.core.errors import UserError
from framewright.core.model import Project
from framewright.ops import values


@pytest.fixture
def scene(run, request):
    """A solid background, a headline and a logo, on a vertical canvas."""
    p = run("project_create", name=request.node.name[:40], format="360x640").data["project"]
    run("edit", project=p, ops=[
        {"op": "add", "color": "#203040", "duration": 4, "name": "back"},
        {"op": "add", "text": "Sell it today", "duration": 4, "name": "headline", "position": "top", "size": 40},
        {"op": "add", "shape": "rect", "w": 100, "h": 50, "duration": 4, "name": "logo", "x": 300, "y": 600},
    ])  # fmt: skip
    return p


def clip(run, p, name, sequence=None):
    return run("project_get", project=p, clip=name, sequence=sequence).data


def models():
    todo, seen = [Project], []
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.append(m)
        for f in m.model_fields.values():
            stack = [f.annotation]
            while stack:
                a = stack.pop()
                if isinstance(a, type) and issubclass(a, BaseModel):
                    todo.append(a)
                stack += typing.get_args(a)
    return seen


def test_every_field_of_a_project_has_a_rule_or_a_reason_not_to():
    """A new field in the model has to be put in one of the two lists, so nothing slips through unchecked."""

    def plain(a):
        """bool, a fixed set of words, or models: the project model checks these itself."""
        if a is bool or a is type(None) or (isinstance(a, type) and issubclass(a, BaseModel)) or typing.get_origin(a) is typing.Literal:
            return True
        return typing.get_origin(a) in (typing.Union, types.UnionType, list, dict) and all(plain(x) or x is str and typing.get_origin(a) is dict for x in typing.get_args(a))

    open_ = [f"{m.__name__}.{k}" for m in models() if m.__name__ not in ("Project", "Asset") for k, f in m.model_fields.items()
             if not plain(f.annotation) and k not in values.RULES.get(m.__name__, {}) and k not in values.FREE.get(m.__name__, set())]  # fmt: skip
    assert not open_, open_
    names = {m.__name__: m for m in models()}
    gone = [f"{m}.{k}" for table in (values.RULES, values.FREE) for m, ks in table.items() for k in ks if m not in names or k not in names[m].model_fields]
    assert not gone, gone


WRONG = [
    ("logo", "scale", "150%", "1.5"), ("logo", "scale", {"by": -6}, "scale"), ("logo", "scale", 400, "4"), ("logo", "scale", [1, "a"], "scale"), ("logo", "scale", True, "scale"),
    ("logo", "opacity", "50%", "0.5"), ("logo", "opacity", 80, "0.8"), ("logo", "opacity", {"kf": [[0, 0], [1, 5]]}, "opacity"), ("logo", "opacity", {"kf": [[0, "a"], [1, 1]]}, "opacity"), ("logo", "opacity", {"kf": []}, "opacity"),
    ("logo", "x", "abc", "x"), ("logo", "x", {"expr": "value + nonsense(2)", "value": 3}, "x"), ("logo", "x", {"expr": "'a'"}, "x"), ("logo", "rotation", {"expr": "[1, 2]"}, "rotation"), ("logo", "opacity", {"expr": "50 + t"}, "opacity"),
    ("logo", "gain_db", {"by": -6}, "gain_db"), ("logo", "gain_db", "-6", "-6 dB"), ("logo", "gain_db", 300, "gain_db"), ("logo", "pan", 50, "0.5"), ("logo", "crop.left", 100, "crop.left"),
    ("logo", "color", "#12345", "#FFD60A"), ("logo", "shape.stroke", "blurple", "#FFD60A"), ("logo", "shape.w", -5, "shape.w"), ("logo", "shape.trim", "half", "shape.trim"), ("logo", "shape.repeat", {"count": "many"}, "count"), ("logo", "shape.repeat", {"times": 3}, "count"),
    ("logo", "transform.corners", [[0, 0], [1, 1]], "corners"), ("logo", "border", {"width": "thick"}, "border.width"), ("logo", "masks", [{"type": "rect", "w": 1920}], "share"), ("logo", "masks", [{"type": "path", "points": [["a", 1], [0, 1], [1, 1]]}], "points"),
    ("logo", "retime.ramp", [[0, "fast"]], "ramp"), ("logo", "size", ["big", None], "size"), ("logo", "anim_in", {"type": "pop", "params": {"strength": "strong"}}, "strong"), ("logo", "anim_in", {"type": "pop", "ease": "wobbly"}, "easing"),
    ("logo", "effects", [{"type": "gaussian_blur", "params": {"radius": "20%"}}], "radius"), ("logo", "effects", [{"type": "gaussian_blur", "params": {"radius": {"kf": [[0, 0], [1, 99999]]}}}], "radius"), ("logo", "effects", [{"type": "glow", "mix": 50}], "0.5"),
    ("logo", "transition_in", {"type": "crossfade", "duration": -2}, "duration"), ("logo", "audio.fx", [{"type": "compressor", "params": {"threshold": "loud"}}], "threshold"),
    ("headline", "text.size", "big", "text.size"), ("headline", "size", -3, "text.size"), ("headline", "text.color", "nice", "#FFD60A"), ("headline", "text.counter", {"from": 0, "to": "many"}, "counter.to"), ("headline", "text.weight", 5000, "text.weight"),
    ("headline", "text.max_width", "wide", "text.max_width"), ("headline", "text.box", {"color": 7}, "text.box.color"), ("headline", "text.gradient", {"colors": ["red", "nope"]}, "colors"), ("headline", "text.typewriter", {"cps": {"from": 1, "to": 2}}, "animated"),
]  # fmt: skip


@pytest.mark.parametrize("dry", [False, True])
def test_wrong_values_are_refused_with_the_field_the_value_and_an_example(run, scene, dry):
    before = json.dumps(run("project_get", project=scene, detail="json").data)
    for name, field, v, said in WRONG:
        with pytest.raises(UserError) as e:
            run("edit", project=scene, dry_run=dry, ops=[{"op": "set", "clip": name, field: v}])
        assert said in str(e.value) and "Traceback" not in str(e.value) and "Error:" not in str(e.value), (field, v, str(e.value))
        assert name in str(e.value) or "op 0 (set)" in str(e.value)
    assert json.dumps(run("project_get", project=scene, detail="json").data) == before


def test_tracks_buses_camera_sequence_and_captions_are_checked_too(run, scene):
    for o, said in (
        ({"op": "set_track", "track": "v1", "gain_db": "loud"}, "gain_db"), ({"op": "set_track", "track": "v1", "opacity": 50}, "0.5"), ({"op": "set_track", "track": "a1", "sends": {"room": "a lot"}}, "sends.room"),
        ({"op": "set_track", "track": "a1", "duck": {"under": ["dialogue"], "target_db": "low"}}, "target_db"), ({"op": "set_bus", "name": "music", "gain_db": {"by": 3}}, "gain_db"), ({"op": "camera", "zoom": "130%"}, "1.3"),
        ({"op": "set_sequence", "background": "nice"}, "background"), ({"op": "set_sequence", "loudness": 14}, "loudness"), ({"op": "resize", "width": 4, "height": 4}, "width"), ({"op": "marker", "at": 1, "color": "xx"}, "colour"),
        ({"op": "captions", "cues": [[0, 1, "Hi"]], "overrides": {"size": "large"}}, "size"), ({"op": "captions", "cues": [[0, 1, "Hi"]], "overrides": {"active": {"scale": "big"}}}, "captions"),
        ({"op": "captions", "cues": [[0, 1, "Hi"]], "overrides": {"color": "nice"}}, "nice"), ({"op": "add", "generator": {"type": "stripes", "params": {"angle": "steep"}}}, "angle"), ({"op": "keyframe", "clip": "logo", "field": "scale", "keys": [[0, 1], [1, "huge"]]}, "scale"),
        ({"op": "add", "text": "x", "scale": "+20%"}, "nothing here yet"), ({"op": "add_effect", "clip": "logo", "effect": "glow", "params": {"radius": "much"}}, "radius"),
    ):  # fmt: skip
        with pytest.raises(UserError) as e:
            run("edit", project=scene, ops=[o])
        assert said in str(e.value), (o, str(e.value))


def test_numbers_as_text_become_numbers(run, scene):
    run("edit", project=scene, ops=[{"op": "set", "clip": "logo", "scale": "1.5", "opacity": "1", "x": "50%"}])
    t = clip(run, scene, "logo")
    assert t["transform"]["scale"] == 1.5 and t["transform"].get("x", "50%") == "50%"


def test_an_old_project_with_a_wrong_value_opens_is_named_and_can_be_repaired(run, engine, scene):
    f = engine.store(scene).folder / "project.json"
    d = json.loads(f.read_text())
    bad = next(c for t in d["sequences"]["main"]["tracks"] for c in t.get("clips", []) if c.get("name") == "logo")
    bad["transform"]["scale"] = "150%"
    f.write_text(json.dumps(d))
    assert "logo" in str(run("project_get", project=scene).data)
    r = run("check", project=scene).data
    assert r["verdict"] == "fix errors first" and r["issues"][0]["clip"] == bad["id"] and "150%" in r["issues"][0]["what"] and "1.5" in r["issues"][0]["fix"]
    for tool, more in (("view", {"times": [1]}), ("export", {"preset": "draft"})):
        with pytest.raises(UserError, match="logo") as e:
            run(tool, project=scene, **more)
        assert '"op": "set"' in str(e.value)
    run("edit", project=scene, ops=[{"op": "set", "clip": "headline", "text": "Other edits still work"}])
    with pytest.raises(UserError, match="logo"):
        run("edit", project=scene, ops=[{"op": "set", "clip": "logo", "rotation": 5, "opacity": "x"}])
    run("edit", project=scene, ops=[{"op": "set", "clip": "logo", "scale": 1.5}])
    assert "150%" not in str(run("check", project=scene).data)
    assert run("view", project=scene, times=[1]).images


def test_what_a_cut_leaves_before_the_start_of_a_clip_is_no_mistake(run, engine, scene, media):
    """Speed curves, effect times, keyframes and own captions keep their places, which are then below zero."""
    a = run("media_import", project=scene, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    run("edit", project=scene, ops=[
        {"op": "add", "asset": a, "name": "pic", "at": 0, "src_out": 8, "track": "v1", "mode": "overwrite"},
        {"op": "set", "clip": "pic", "retime": {"ramp": [[0, 1], [2, 3], [4, 1]]}, "effects": [{"type": "glow", "start": 0.5, "end": 3}], "opacity": {"kf": [[0, 0.5], [1, 1]]}},
        {"op": "add", "captions": {"source": "cues", "cues": [{"t0": 0, "t1": 1.4, "text": "One"}, {"t0": 1.5, "t1": 3, "text": "Two"}]}, "name": "cap", "duration": 4, "at": 0},
    ])  # fmt: skip
    r = run("edit", project=scene, ops=[{"op": "split", "at": [1.2, 2], "all_tracks": True}, {"op": "set", "clip": "kind:video", "scale": "+10%"}]).data
    cs = [c for t in engine.store(scene).doc.seq().tracks for c in t.clips if c.kind == "video"]
    assert r["ok"] and len(cs) == 3 and min(k[0] for k in cs[-1].retime.ramp) < 0 and cs[-1].effects[0].start < 0
    assert "error" not in [q["level"] for q in run("check", project=scene).data["issues"] if "outside" in q["what"]]


# ---- relative


def test_relative_values(run, scene):
    def do(name, **f):
        run("edit", project=scene, ops=[{"op": "set", "clip": name, **f}])
        return clip(run, scene, name)

    assert do("logo", scale="+50%")["transform"]["scale"] == 1.5
    assert do("logo", scale="x2")["transform"]["scale"] == 3
    assert do("logo", scale="-50 %")["transform"]["scale"] == 1.5
    assert do("logo", scale="1.5x")["transform"]["scale"] == 2.25
    assert do("logo", x="+40px")["transform"]["x"] == 340
    assert do("logo", x="-10%")["transform"]["x"] == 304  # a tenth of the canvas
    assert do("headline", x="+10%")["transform"]["x"] == "60%"
    assert do("headline", x="+18px")["transform"]["x"] == 234
    assert do("headline", size="+25%")["text"]["size"] == 50
    assert do("headline", max_width="+10%")["text"]["max_width"] == "94.6%"
    assert do("logo", gain_db="-6 dB")["audio"]["gain_db"] == -6
    assert do("logo", gain_db="+1,5 dB")["audio"]["gain_db"] == -4.5
    assert do("logo", gain_db="x0.5")["audio"]["gain_db"] == pytest.approx(-10.52, abs=0.01)  # half the amplitude
    assert do("logo", rotation="+15deg")["transform"]["rotation"] == 15
    assert do("logo", duration="-50%")["duration"] == 2
    assert do("logo", start="+1s")["start"] == 1
    assert do("logo", duration="x1.25")["duration"] == 2.5
    assert do("headline", text="+20%")["text"]["text"] == "+20%"  # a headline is not a size


def test_relative_values_keep_what_moves_moving(run, scene):
    run("edit", project=scene, ops=[
        {"op": "keyframe", "clip": "logo", "field": "scale", "keys": [[0, 1, "out_cubic"], [2, 2]]}, {"op": "set", "clip": "logo", "opacity": {"expr": "0.5 + 0.1*sin(t)"}},
        {"op": "keyframe", "clip": "headline", "field": "x", "keys": [[0, "40%"], [1, 180]]},
    ])  # fmt: skip
    run("edit", project=scene, ops=[{"op": "set", "clip": "logo", "scale": "+20%", "opacity": "x0.5"}, {"op": "set", "clip": "headline", "x": "+5%"}])
    a, b = clip(run, scene, "logo"), clip(run, scene, "headline")
    assert [(k["t"], k["v"], k.get("ease")) for k in a["transform"]["scale"]["kf"]] == [(0, 1.2, "out_cubic"), (2, 2.4, None)]
    assert a["opacity"]["expr"].startswith("(0.5 + 0.1*sin(t))*0.5")
    assert [k["v"] for k in b["transform"]["x"]["kf"]] == ["45%", 198]
    run("edit", project=scene, ops=[{"op": "set", "clip": "headline", "scale": {"from": "x1", "to": "+30%"}}])
    assert [k["v"] for k in clip(run, scene, "headline")["transform"]["scale"]["kf"]] == [1, 1.3]
    run("edit", project=scene, ops=[{"op": "zoom", "clip": "back", "to": 1.5}, {"op": "set", "clip": "back", "scale": "x2"}])
    z = clip(run, scene, "back")["transform"]["scale"]
    assert z["base"] == 2 and max(k["v"] for k in z["kf"]) == 3


def test_relative_values_that_make_no_sense(run, scene):
    for f, said in (({"opacity": "+50%"}, "1.5"), ({"rotation": "+20%"}, "changes nothing"), ({"scale": "-6 dB"}, "scale"), ({"scale": "+40px"}, "scale"), ({"border.width": "+20%"}, "0"), ({"gain_db": "+40px"}, "gain_db"), ({"gain_db": "-100%"}, "mute"), ({"size": "+20%"}, "nothing is set")):
        with pytest.raises(UserError) as e:
            run("edit", project=scene, ops=[{"op": "set", "clip": "logo", **f}])
        assert said in str(e.value), (f, str(e.value))


def test_relative_values_for_tracks_effects_buses_and_camera(run, engine, scene):
    run("edit", project=scene, ops=[
        {"op": "set_track", "track": "a1", "gain_db": -10}, {"op": "set_track", "track": "a1", "gain_db": "-6 dB"}, {"op": "set_bus", "name": "music", "gain_db": "+2 dB"},
        {"op": "add_effect", "clip": "logo", "effect": "gaussian_blur", "params": {"radius": 20}}, {"op": "set_effect", "clip": "logo", "effect": "gaussian_blur", "params": {"radius": "+50%"}, "mix": "x0.5"},
        {"op": "camera", "zoom": "+10%"}, {"op": "set_sequence", "master_gain_db": "-1 dB"}, {"op": "set", "clip": "logo", "effects.gaussian_blur.params.radius": "x2"},
    ])  # fmt: skip
    s = engine.store(scene).doc.seq()
    fx = clip(run, scene, "logo")["effects"][0]
    assert next(t for t in s.tracks if t.id == "a1").gain_db == -16 and s.buses[0].gain_db == 2 and s.camera.zoom == 1.1 and s.master_gain_db == -1
    assert fx["params"]["radius"] == 60 and fx["mix"] == 0.5


# ---- replies


def test_the_reply_gives_old_and_new_values(run, scene):
    logo = clip(run, scene, "logo")["id"]
    r = run("edit", project=scene, ops=[{"op": "set", "clip": "logo", "scale": 1.2, "shape.fill": "#FF0000"}, {"op": "set", "clip": "headline", "text": "Now with more words"}, {"op": "add_effect", "clip": "logo", "effect": "glow"}]).data
    assert r["changes"]["changed"][logo] == ["scale 1 -> 1.2", "effects + glow", "shape.fill #FFFFFF -> #FF0000"]
    assert 'text.text "Sell it today" -> "Now with more words"' in str(r["changes"])
    r = run("edit", project=scene, ops=[{"op": "set_track", "track": "a1", "gain_db": -6}, {"op": "move", "clip": "logo", "at": 1}, {"op": "set_sequence", "background": "#111111"}]).data["changes"]
    assert r == {"shifted": [f"{logo} 0 -> 1"], "other": ["main: background #000000 -> #111111", "main: track a1: gain_db 0 -> -6"]}
    back = run("project_history", project=scene, action="undo").data["changes"]
    assert back["shifted"] == [f"{logo} 1 -> 0"]
    long = run("edit", project=scene, ops=[{"op": "set", "clip": "headline", "text": "word " * 200}]).data
    assert len(json.dumps(long["changes"])) < 200


# ---- every version at once


@pytest.fixture
def versions(run, scene):
    ops = []
    for sid, w, h in (("square", 360, 360), ("wide", 640, 360)):
        ops += [{"op": "add_sequence", "name": sid, "id": sid, "copy_of": "main", "activate": True}, {"op": "resize", "width": w, "height": h}]
    run("edit", project=scene, ops=[*ops, {"op": "activate", "sequence": "main"}])
    return scene


def test_one_edit_on_every_version(run, engine, versions):
    r = run("edit", project=versions, sequence="all", ops=[{"op": "set", "clip": "logo", "scale": "+50%"}, {"op": "set", "clip": "headline", "text": "Vinde azi"}], show=[1])
    doc = engine.store(versions).doc
    scales = {s.id: next(c for t in s.tracks for c in t.clips if c.name == "logo").transform.scale for s in doc.sequences.values()}
    assert scales == {"main": 1.5, "square": 1.5, "wide": 1.5}
    assert r.data["versions"] == {"main, square, wide": {"changed": {"logo": ["scale 1 -> 1.5"], "headline": ['text.text "Sell it today" -> "Vinde azi"']}}} and "not_changed" not in r.data
    assert len(r.images) == 1
    run("project_history", project=versions, action="undo")
    assert all(next(c for t in s.tracks for c in t.clips if c.name == "logo").transform.scale == 1 for s in engine.store(versions).doc.sequences.values())


def test_a_version_where_it_does_not_work_stays_whole_and_says_why(run, engine, versions):
    run("edit", project=versions, sequence="wide", ops=[{"op": "set", "clip": "logo", "name": "badge"}])
    before = engine.store(versions).doc.sequences["wide"].model_dump_json()
    r = run("edit", project=versions, sequence="all", ops=[{"op": "set", "clip": "headline", "scale": "x1.1"}, {"op": "set", "clip": "logo", "scale": "x2"}]).data
    assert list(r["versions"]) == ["main, square"] and "logo" in r["not_changed"]["wide"]
    assert engine.store(versions).doc.sequences["wide"].model_dump_json() == before
    r = run("edit", project=versions, sequence=["wide", "main"], dry_run=True, ops=[{"op": "set", "clip": "headline", "opacity": 0.5}]).data
    assert list(r["versions"]) == ["wide, main"] and r["dry_run"] == "not saved" and clip(run, versions, "headline").get("opacity", 1) == 1
    with pytest.raises(UserError, match="No version was changed"):
        run("edit", project=versions, sequence="all", ops=[{"op": "set", "clip": "nobody", "scale": 2}])
    with pytest.raises(UserError, match="whole project"):
        run("edit", project=versions, sequence="all", ops=[{"op": "add_sequence", "name": "x"}])
    with pytest.raises(UserError, match="logo"):  # the id of one version, and the name that works in all
        run("edit", project=versions, sequence="square", ops=[{"op": "set", "clip": clip(run, versions, "logo")["id"], "scale": 2}])


def test_adding_and_replies_per_version(run, versions):
    r = run("edit", project=versions, sequence="all", ops=[{"op": "add", "text": "New", "name": "tag", "duration": 2, "width": "50%"}]).data
    assert r["versions"] == {"main, square, wide": r["versions"]["main, square, wide"]} and r["versions"]["main, square, wide"]["added"] == ["tag"]


# ---- the smaller things


def test_a_dry_run_or_a_failed_edit_writes_no_template(run, scene):
    from framewright.ops.templates import folder

    f = folder() / "tryout.json"
    run("edit", project=scene, dry_run=True, ops=[{"op": "save_template", "name": "tryout"}])
    assert not f.exists()
    with pytest.raises(UserError):
        run("edit", project=scene, ops=[{"op": "save_template", "name": "tryout"}, {"op": "remove", "clip": "nobody"}])
    assert not f.exists()
    run("edit", project=scene, ops=[{"op": "save_template", "name": "tryout"}, {"op": "apply_template", "name": "tryout", "text": {"headline": "In the same edit"}, "sequence": "second"}])
    assert f.exists() and clip(run, scene, "headline", "second")["text"]["text"] == "In the same edit"
    run("edit", project=scene, dry_run=True, ops=[{"op": "remove_template", "name": "tryout"}])
    assert f.exists()
    run("edit", project=scene, ops=[{"op": "remove_template", "name": "tryout"}])
    assert not f.exists()


def test_sample_words_are_named_until_they_are_replaced(run, scene):
    r = run("edit", project=scene, ops=[{"op": "title", "template": "presents", "at": 0, "duration": 3}]).data
    assert "sample words" in str(r["warnings"]) and "orchard" in str(r["warnings"])
    hits = [q for q in run("check", project=scene).data["issues"] if "sample words" in q["what"]]
    assert len(hits) == 1 and hits[0]["level"] == "error"
    for c in run("project_get", project=scene, detail="json").data["tracks"]:
        for q in c.get("clips", []):
            if str(q.get("note", "")).startswith("sample text"):
                run("edit", project=scene, ops=[{"op": "set", "clip": q["id"], "text": "Real words"}])
    assert "sample words" not in str(run("check", project=scene).data)
    r = run("edit", project=scene, ops=[{"op": "title", "template": "presents", "text": {"title": "Mine"}, "at": 0, "duration": 3}]).data
    assert "sample" not in str(r.get("warnings"))


def test_a_photo_is_not_judged_as_a_video(run):
    p = run("project_create", name="photo check", format="4:5", kind="photo", background="#101826").data["project"]
    words = "Twenty four words that would need far more than three seconds on a screen but are perfectly fine to read on a slide of a carousel"
    run("edit", project=p, ops=[{"op": "add", "text": words, "size": 70}, {"op": "add", "text": "2/6", "position": "bottom_right", "size": 10}])
    r = run("check", project=p).data
    assert [q["what"] for q in r["issues"]] == ["Text is only 10px tall: hard to read on a phone"] and set(r["facts"]) == {"size"}


def test_width_and_height_work_for_every_kind(run, scene, media):
    a = run("media_import", project=scene, paths=[str(media["v30"])]).data["assets"][0].split()[0]
    r = run("edit", project=scene, ops=[{"op": "add", "asset": a, "width": "50%", "duration": 2, "name": "pic", "at": 0, "position": "bottom_right"}, {"op": "add", "shape": "ellipse", "width": 80, "height": 40, "name": "dot"}]).data
    assert r["ok"] and clip(run, scene, "pic")["size"] == ["50%", None] and (clip(run, scene, "dot")["shape"]["w"], clip(run, scene, "dot")["shape"]["h"]) == (80, 40)
    only = run("view", project=scene, times=[1], clips=[clip(run, scene, "pic")["id"]], size=360)
    assert only.images
    run("edit", project=scene, ops=[{"op": "set", "clip": "pic", "width": "+20%"}])
    assert clip(run, scene, "pic")["size"] == ["60%", None]
    run("edit", project=scene, ops=[{"op": "resize", "width": 640, "height": 360}])
    w = clip(run, scene, "pic")["size"][0]
    assert isinstance(w, float | int) and 200 < w < 230  # 60 % of 360, on a canvas whose short side is the same
    with pytest.raises(UserError, match="opacity"):
        run("edit", project=scene, ops=[{"op": "add", "text": "x", "opacty": 1}])


def test_music_may_come_before_the_picture(run, scene, media, tmp_path):
    from scipy.io import wavfile

    wavfile.write(tmp_path / "bed.wav", 48000, (0.3 * np.sin(np.arange(48000 * 8) / 20)).astype(np.float32))
    p = run("project_create", name="music first", format="320x180").data["project"]
    ids = [x.split()[0] for x in run("media_import", project=p, paths=[str(media["v30"]), str(tmp_path / "bed.wav")]).data["assets"]]
    r = run("edit", project=p, ops=[{"op": "music", "asset": ids[1]}, {"op": "montage", "assets": [ids[0], ids[0]], "total": 5}]).data
    assert r["duration"] == 5 and r["results"][0]["until"] == 5 and "warnings" not in r
    p = run("project_create", name="music only", format="320x180").data["project"]
    run("media_import", project=p, paths=[str(tmp_path / "bed.wav")])
    r = run("edit", project=p, ops=[{"op": "music", "asset": "bed.wav"}]).data
    assert r["duration"] == 8 and "no picture yet" in str(r["warnings"])


def test_chart_items_that_do_not_fit_say_which_and_how(run, scene):
    with pytest.raises(UserError) as e:
        run("edit", project=scene, ops=[{"op": "title", "template": "bar_chart", "text": {"title": "Signups", "items": ["W48=120", "W49 180"]}}])
    assert "'W49 180'" in str(e.value) and "Mon=420" in str(e.value) and "item 2" in str(e.value)
    assert run("edit", project=scene, ops=[{"op": "title", "template": "bar_chart", "text": {"title": "Signups", "items": "W48=120|W49=180"}}]).data["ok"]
    with pytest.raises(UserError, match="line_chart"):
        run("edit", project=scene, ops=[{"op": "title", "template": "line_chart", "text": {"title": "x", "values": ["a", "b"]}}])


def test_an_operation_that_stumbles_over_a_value_does_not_show_a_traceback(run, scene):
    with pytest.raises(UserError, match="cannot work with these values|not a number|not a time"):
        run("edit", project=scene, ops=[{"op": "montage", "assets": [5]}])
    with pytest.raises(UserError, match="50%"):
        run("edit", project=scene, ops=[{"op": "move", "clip": "logo", "by": "+20%"}])


def test_a_number_may_count_in_every_language(run, scene, engine):
    """The mark before the decimals was unknown to the checks: every title with "4,8" was refused."""
    from framewright.core.anim import EvalCtx
    from framewright.render.text import current_text

    for text, last in (("4,8|nota", "4,8"), ("12,5%|creștere", "12,5%"), ("1.299,50 lei|încasări", "1.299,50 lei"), ("4.8|rating", "4.8")):
        run("edit", project=scene, ops=[{"op": "title", "template": "counter", "text": text, "duration": 3}])
        c = next(c for t in engine.store(scene).doc.seq().tracks for c in t.clips if c.text and c.text.counter)
        assert current_text(c.text, EvalCtx(t=2.4, dur=3)) == last
        run("project_history", project=scene, action="undo")
    from framewright.library.titles import Num

    keys = Num(1.5, "", "", 1, ".", ",").counter(0, 1).keys()
    assert set(keys) <= set(values.INNER["TextSpec", "counter"])


def test_captions_in_a_style_of_the_brand_grow_too(run, scene, engine):
    run("project_history", project=scene, action="brand", value={"caption_styles": {"mine": {"based_on": "hormozi", "size": 90}}})
    run("edit", project=scene, ops=[{"op": "captions", "cues": [[0, 2, "Hello there"]], "style": "mine"}])
    run("edit", project=scene, ops=[{"op": "set", "clip": "kind:captions", "size": "+20%"}])
    assert next(c for t in engine.store(scene).doc.seq().tracks for c in t.clips if c.captions).captions.overrides["size"] == pytest.approx(108)
