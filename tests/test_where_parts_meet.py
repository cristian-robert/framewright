"""Dead time, devices, templates, new takes, replaced text and the export cache, where one of them has to know about the other."""

import pytest
from paper import Paper, asset, dot

from framewright.core import transcript as tx
from framewright.core.retime import clip_time, source_time
from framewright.ops.devices import outline
from framewright.ops.registry import Ed
from framewright.ops.takes import _in_one_go
from framewright.render.export import fingerprint

# --------------------------------------------------------------------------- dead time


def quiet(p: Paper, name: str, *spans, clicks=()):
    p.knows(name, "screen_activity", {"start": 0, "end": 60, "segments": [{"t0": a, "t1": b, "kind": k} for a, b, k in spans], "events": []})
    p.knows(name, "taps", {"clicks": [{"t": t, "x": 0.5, "y": 0.5} for t in clicks], "actions": []})


def side_by_side(p: Paper):
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 20, "name": "left"}, {"op": "add", "asset": "film2", "track": "v2", "at": 0, "duration": 20, "name": "right"}, {"op": "add", "text": "x", "track": "v3", "at": 16, "duration": 2, "name": "title"})


@pytest.mark.parametrize("mode", ["speed", "cut"])
def test_two_recordings_on_screen_lose_only_the_time_both_can_spare(mode):
    p = Paper()
    quiet(p, "film", (5, 10, "still"))
    quiet(p, "film2", (6, 14, "still"))
    side_by_side(p)
    [r] = p.edit({"op": "speed_dead_time", "clip": ["left", "right"], "mode": mode})
    [change] = r["changed"]
    assert change["at"] == 6 and change["was"] == 4
    assert p.at("title") == [(round(16 - r["saved_seconds"], 2), round(18 - r["saved_seconds"], 2))]
    for name in ("left", "right"):
        cs = p.all(name)
        assert sum(c.duration for c in cs) == pytest.approx(20 - r["saved_seconds"], abs=0.03)
        assert source_time(cs[-1], cs[-1].duration, None, 0) == pytest.approx(20, abs=0.05)
        for c in cs:
            ts = [q[0] for q in c.retime.ramp or []]
            assert ts == sorted(ts) and all(q[1] <= 9 for q in c.retime.ramp or [])


def test_a_click_in_one_recording_protects_the_other():
    p = Paper()
    quiet(p, "film", (5, 15, "still"))
    quiet(p, "film2", (5, 15, "still"), clicks=[10])
    side_by_side(p)
    p.edit({"op": "speed_dead_time", "clip": ["left", "right"]})
    for name in ("left", "right"):
        c = p.clip(name)
        assert clip_time(c, 10.4) - clip_time(c, 9.3) == pytest.approx(1.1, abs=0.01)


def test_the_slower_of_two_speeds_counts():
    p = Paper()
    quiet(p, "film", (4, 14, "still"))
    quiet(p, "film2", (4, 14, "type"))
    side_by_side(p)
    [r] = p.edit({"op": "speed_dead_time", "clip": ["left", "right"]})
    assert [q["kind"] for q in r["changed"]] == ["type"] and r["saved_seconds"] < 8


@pytest.mark.parametrize("mode", ["speed", "cut"])
def test_a_nested_sequence_keeps_its_voice(mode):
    p = Paper()
    quiet(p, "film", (5, 12, "still"))
    p.says("voice", ("hello", 1), ("there", 2), ("bye", 14))
    p.edit({"op": "add_sequence", "name": "talk", "id": "talk"})
    p.edit({"op": "add", "asset": "voice", "track": "a1", "at": 0, "duration": 20, "name": "voice"}, sequence="talk")
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 20, "name": "rec"}, {"op": "add", "sequence": "talk", "track": "v2", "at": 0, "duration": 20, "name": "nested"})
    [r] = p.edit({"op": "speed_dead_time", "mode": mode})
    said = {w.text: w.t0 for w in tx.timeline_words(p.doc, p.seq())}
    assert said == pytest.approx({"hello": 1, "there": 2, "bye": 14 - r["saved_seconds"]}, abs=0.04) and r["saved_seconds"] > 4
    cs = p.all("nested")
    assert cs[-1].end == pytest.approx(20 - r["saved_seconds"], abs=0.03) and all(a.end == pytest.approx(b.start) for a, b in zip(cs, cs[1:]))
    assert [c.audio.mute for c in cs] == ([False, True, False] if mode == "speed" else [False, False])


def test_a_silent_nested_sequence_stays_in_one_piece():
    p = Paper()
    quiet(p, "film", (5, 12, "still"))
    p.edit({"op": "add_sequence", "name": "deco", "id": "deco"})
    p.edit({"op": "add", "asset": "film2", "track": "v1", "at": 0, "duration": 20}, sequence="deco")
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 20, "name": "rec"}, {"op": "add", "sequence": "deco", "track": "v2", "at": 0, "duration": 20, "name": "nested"}, {"op": "speed_dead_time"})
    assert not p.clip("nested").audio.mute and p.clip("nested").retime.ramp


# --------------------------------------------------------------------------- another picture in the same place


def box(p: Paper, name: str, sequence: str | None = None):
    """Where it lies with its device, and the shape its picture is shown in."""
    c = p.clip(name, sequence)
    a = p.doc.assets[c.asset]
    return outline(Ed(p.doc, p.seq(sequence)), c), (c.size[0] / c.size[1]) / (a.width / a.height)


@pytest.fixture
def phone():
    p = Paper(1080, 1920)
    p.edit({"op": "add", "asset": "tall", "track": "v1", "at": 0, "duration": 5, "name": "demo"}, {"op": "device", "clip": "demo", "type": "phone", "size": "medium", "status": "add"})
    return p


def inside(new, old):
    return new[0] >= old[0] - 1 and new[1] >= old[1] - 1 and new[0] + new[2] <= old[0] + old[2] + 1 and new[1] + new[3] <= old[1] + old[3] + 1


def test_a_template_keeps_the_device_in_its_place(phone):
    was, _ = box(phone, "demo")
    phone.edit(dot(phone.clip("demo").id, 1, name="Tap"), {"op": "save_template", "name": "meet phone"})
    [r] = phone.edit({"op": "apply_template", "name": "meet phone", "media": {"demo": "tall2"}})
    now, stretched = box(phone, "demo", r["sequence"])
    c = phone.clip("demo", r["sequence"])
    assert c.device.type == "phone" and inside(now, was) and now[2] * now[3] > 0.8 * was[2] * was[3] and stretched == pytest.approx(1, abs=0.01)
    assert not phone.all("Tap", r["sequence"]) and any("taps" in n for n in r["notes"])  # made for the old recording


def test_a_template_keeps_the_cells_of_a_layout():
    p = Paper(1080, 1920)
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 5, "name": "top"}, {"op": "add", "asset": "film2", "track": "v2", "at": 0, "duration": 5, "name": "low"}, {"op": "layout", "type": "split_v", "clip": ["top", "low"]}, {"op": "save_template", "name": "meet split"})
    [r] = p.edit({"op": "apply_template", "name": "meet split", "media": {"top": "tall", "low": "film"}})
    for name, cell in (("top", (0, 0, 1080, 960)), ("low", (0, 960, 1080, 960))):
        got, stretched = box(p, name, r["sequence"])
        assert got == pytest.approx(cell, abs=1) and stretched == pytest.approx(1, abs=0.01), name


def test_other_media_are_never_stretched(phone):
    was, _ = box(phone, "demo")
    phone.edit({"op": "replace", "clip": "demo", "asset": "tall2"})
    now, stretched = box(phone, "demo")
    assert stretched == pytest.approx(1, abs=0.01) and inside(now, was) and abs(now[0] + now[2] / 2 - 540) < 1
    p = Paper()
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 5, "name": "pip", "size": [640, 360], "x": 400, "y": 300, "radius": 20}, {"op": "replace", "clip": "pip", "asset": "tall"})
    got, stretched = box(p, "pip")
    assert got == pytest.approx((80, 120, 640, 360), abs=1) and stretched == pytest.approx(1, abs=0.01)


def test_a_picture_stretched_on_purpose_stays_so():
    p = Paper()
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 5, "name": "wide", "size": [1920, 400]}, {"op": "replace", "clip": "wide", "asset": "tall"})
    assert p.clip("wide").size == [1920, 400]


# --------------------------------------------------------------------------- a new take


def steps(p: Paper, asset: str, *at, **more):
    p.knows(asset, "taps", {"pointer": "touch", "clicks": [{"t": t, "x": 0.5, "y": 0.5, "label": n, "name": n} for n, t in zip(("open", "buy", "pay"), at)], "actions": [], **more})


@pytest.fixture
def retaken():
    p = Paper()
    steps(p, "film", 4, 9, 14)
    steps(p, "film2", 5, 13, 16)
    p.knows("film2", "recording", {"take_of": "film"})
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "src_in": 2, "src_out": 18, "name": "rec"})
    return p


def seen(p: Paper, src: float):
    return [round(c.start + t, 2) for c in p.all("rec") if (t := clip_time(c, src)) is not None]


@pytest.mark.parametrize("cuts", [[], [6], [6, 10], [3, 6, 8, 10]])
def test_a_new_take_shows_every_step_once_however_the_old_one_was_split(retaken, cuts):
    if cuts:
        retaken.edit({"op": "split", "at": cuts})
    retaken.edit({"op": "new_take", "asset": "film2"})
    assert [seen(retaken, t) for t in (5, 13, 16)] == [[2], [7], [12]]
    cs = retaken.all("rec")
    for a, b in zip(cs, cs[1:]):
        assert source_time(a, a.duration, None, 0) == pytest.approx(source_time(b, 0, None, 0), abs=0.02)


def test_pieces_with_a_jump_between_them_are_lined_up_alone(retaken):
    retaken.edit({"op": "delete_range", "start": 8, "end": 10})
    cs = retaken.all("rec")
    ed = Ed(retaken.doc, retaken.seq())
    assert [_in_one_go([(ed, c) for c in cs])[c.id] for c in cs] == [pytest.approx((2, 10)), pytest.approx((12, 18))]
    retaken.edit({"op": "new_take", "asset": "film2"})
    assert [seen(retaken, t) for t in (5, 13, 16)] == [[2], [7], [10]]


def test_a_take_of_another_size_fits_into_the_phone(phone):
    steps(phone, "tall", 1, 2, 3)
    steps(phone, "tall2", 1, 2, 3)
    was, _ = box(phone, "demo")
    phone.edit({"op": "new_take", "asset": "tall2", "replaces": "tall"})
    now, stretched = box(phone, "demo")
    assert stretched == pytest.approx(1, abs=0.01) and inside(now, was)


# --------------------------------------------------------------------------- replaced text in a window


@pytest.mark.parametrize("still", [True, False])
def test_new_words_go_with_the_zoom_inside_the_window(still):
    p = Paper()
    p.media(asset("clean"))
    p.doc.assets["clean"].derived_from, p.doc.assets["clean"].tags = "film", ["remove_text"]
    look = {"size": 60, "layout": [200, 100, 400, 80], "font": "Inter", "weight": 700, "color": "#FFFFFF", "line_height": None, "spacing": 0, "upper": False, "stroke": None, "shadow": False, "plate": None}
    p.knows("film", "burned_text", {"texts": [{"n": 1, "text": "OLD", "start": 0, "end": 20, "align": "left", "lines": ["OLD"], "moves": False, "track": [], "px": [200, 100, 600, 180], "look": look}]})
    p.knows("film", "remove_text", {"path": p.doc.assets["clean"].path, "items": [1], "left": []})
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 10, "name": "rec", "size": [960, 540], "radius": 10, **({} if still else {"rotation": 2})}, {"op": "zoom", "clip": "rec", "to": 2, "start": 5, "end": 9, "focus": [0.2, 0.2]}, {"op": "replace_text", "texts": {"1": "NEW"}})
    c = p.clip("Text 1")
    assert not c.parent and c.follow["clip"] == p.clip("rec").id and c.transform.anchor == [0.0, 0.5]
    wide, close = p.drawn("Text 1", 1), p.drawn("Text 1", 7)
    if still:  # the middle of the left edge of the old letters: 200, 140 in a picture shown at half its size from 480, 270
        assert wide == (580, 340, 1)
        assert close[0] - 480 == pytest.approx(2 * (580 - 480), abs=2) and close[2] == 1  # the close-up begins at the left edge
    assert wide != close


# --------------------------------------------------------------------------- the export cache


def key(p: Paper, a: float, b: float) -> str:
    return fingerprint(p.doc, p.seq(), a, b, [], "")


def test_a_text_that_leaves_with_a_long_transition_is_in_the_key():
    """It ends at 4.0 with a fade of its own of 0.2 s and is seen until 4.8, as long as its shot slides away."""
    p = Paper()
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 4, "name": "A"}, {"op": "add", "asset": "film2", "track": "v1", "at": 4, "duration": 4, "name": "B"}, {"op": "transition", "type": "push", "clip": "B", "duration": 1.6}, {"op": "add", "text": "hi", "track": "v2", "at": 1, "duration": 3, "name": "t", "transition_out": {"type": "crossfade", "duration": 0.2}})
    was = key(p, 4.4, 6), key(p, 6, 8)
    p.edit({"op": "set", "clip": "t", "text.text": "changed"})
    assert key(p, 4.4, 6) != was[0] and key(p, 6, 8) == was[1]


def test_a_shot_that_is_switched_off_changes_who_travels():
    p = Paper()
    p.edit(*({"op": "add", "asset": "film", "src_in": 10 * i, "track": "v1", "at": 4 * i, "duration": 4, "name": n} for i, n in enumerate("ABC")), {"op": "transition", "type": "push", "clip": "C", "duration": 0.6}, {"op": "add", "text": "hi", "track": "v2", "at": 0, "duration": 8, "name": "t"})
    was = key(p, 7, 9)
    p.edit({"op": "set", "clip": "A", "enabled": False})  # the title now begins before the scene that is left
    assert key(p, 7, 9) != was
