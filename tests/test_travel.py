"""What hangs on a clip goes where the clip goes, the camera stays in step with its screen recording, and a cut is no new beginning for a drawing."""

import json

import numpy as np
import pytest
from paper import Paper, asset, colour, dot, shots

from framewright.core.retime import source_time
from framewright.ops.registry import Ed, run_op


@pytest.fixture
def p():
    q = Paper()
    q.media(asset("screen", seconds=40), asset("face", w=640, h=480, seconds=40), asset("short", w=640, h=480, seconds=5))
    return q


def chance(at, duration=1.0, name="chance", **k):
    return {"op": "add", "text": "Hello", "track": "v3", "at": at, "duration": duration, "name": name, **k}


def click(host, at):
    return {"op": "add", "asset": "voice", "track": "vo", "at": at, "duration": 0.5, "name": "click", "note": f"clicks of {host}"}


# --------------------------------------------------------------------------- moved and reordered


@pytest.mark.parametrize("how", [{"op": "move", "by": 10}, {"op": "move", "at": 13}, {"op": "set", "start": 13}, {"op": "move", "at": 13, "track": "v2"}])
def test_marks_sounds_and_labels_go_along_and_the_rest_stays(p, how):
    p.edit(*shots("a", "b", "c", track="v1"))
    p.edit(dot("b", 4), click(p.clip("b").id, 4), chance(3, 0.8), chance(5, 1, "label", shot="b"), dot("c", 7, name="other"))
    p.edit({**how, "clip": "b"})
    assert p.at("b") == [(13, 16)] and p.at("dot") == [(14, 15)] and p.at("click") == [(14, 14.5)] and p.at("label") == [(15, 16)]
    assert p.at("chance") == [(3, 3.8)] and p.at("other") == [(7, 8)]
    assert p.drawn("dot", 14.5)[2] == 1


def test_a_new_order_takes_every_mark_with_its_shot(p):
    p.edit(*shots("a", "b", "c", track="v1"))
    p.edit(dot("a", 1), dot("b", 4, name="on_b"), dot("c", 7, name="on_c"), chance(2.2, 0.5), {"op": "add", "asset": "voice", "track": "vo", "at": 0, "duration": 9, "name": "speech"})
    p.edit({"op": "reorder", "order": ["c", "a", "b"]})
    assert [p.at(q) for q in ("c", "a", "b")] == [[(0, 3)], [(3, 6)], [(6, 9)]]
    assert p.at("on_c") == [(1, 2)] and p.at("dot") == [(4, 5)] and p.at("on_b") == [(7, 8)]
    assert p.at("chance") == [(2.2, 2.7)] and p.at("speech") == [(0, 9)]
    for name, host in (("dot", "a"), ("on_b", "b"), ("on_c", "c")):
        assert p.clip(name).follow["clip"] == p.clip(host).id  # not the piece of the same film that lies there now


def test_a_mark_named_in_the_same_edit_is_moved_once(p):
    def fresh():
        q = Paper()
        q.edit(*shots("a"), dot("a", 1))
        return q

    a, d = {"op": "move", "clip": "a", "by": 5}, {"op": "move", "clip": "dot", "by": 5}
    for ops in ([a, d], [d, a], [{**a, "clip": ["a", "dot"]}], [a, {"op": "move", "clip": "dot", "at": 6}], [{"op": "group", "clip": ["a", "dot"]}, a, d], [{"op": "group", "clip": ["a", "dot"]}, d, a]):
        q = fresh()
        q.edit(*ops)
        assert q.at("a") == [(5, 8)] and q.at("dot") == [(6, 7)], ops
    q = fresh()
    q.edit(a, a)  # the clip itself goes as often as it is told to
    assert q.at("a") == [(10, 13)] and q.at("dot") == [(11, 12)]
    q.edit(d)
    assert q.at("a") == [(10, 13)] and q.at("dot") == [(16, 17)]  # moved alone it takes nothing along


def test_a_taken_place_a_locked_track_and_a_track_above(p):
    p.edit(*shots("a"), dot("a", 1), chance(10.5, 2))
    p.edit({"op": "move", "clip": "a", "by": 10})
    assert p.at("dot") == [(11, 12)] and p.track("dot") not in ("v3", "v2") and any("is on" in w for w in p.warnings)
    p.edit({"op": "move", "clip": "a", "by": -10, "track": p.track("dot")})
    rows = [t.id for t in p.seq().tracks]
    assert p.at("dot") == [(1, 2)] and rows.index(p.track("dot")) > rows.index(p.track("a"))  # still in front of it
    q = Paper()
    q.edit(*shots("a"), dot("a", 1), {"op": "set_track", "track": "v3", "locked": True})
    q.edit({"op": "move", "clip": "a", "by": 4})
    assert q.at("dot") == [(1, 2)] and any("locked track v3" in w for w in q.warnings)


def test_moved_into_a_row_that_makes_room(p):
    p.edit(*shots("a", "b", "c", track="v1"), dot("c", 7), dot("a", 1, name="on_a"))
    p.edit({"op": "move", "clip": "c", "at": 0, "mode": "insert"})
    assert p.at("c") == [(0, 3)] and p.at("dot") == [(1, 2)] and p.at("a") == [(3, 6)] and p.at("on_a") == [(4, 5)]


def test_the_later_half_of_an_overlay_takes_its_marks_along(p):
    p.edit(*shots("base", track="v1", each=12), *shots("a"), dot("a", 0.5), dot("a", 2, name="late"))
    p.edit({"op": "add", "asset": "shot1", "track": "v2", "at": 1.5, "duration": 4, "mode": "insert", "name": "card"})
    assert p.at("a") == [(0, 1.5), (5.5, 7)] and p.at("dot") == [(0.5, 1.5)] and p.at("late") == [(6, 7)]
    assert p.clip("late").follow["clip"] == p.all("a")[1].id


def test_every_way_to_shift_a_clip(p):
    p.edit(*shots("a", "b", "c", track="v1"), dot("b", 4))
    p.edit({"op": "slide", "clip": "b", "by": 0.5})
    assert p.at("b") == [(3.5, 6.5)] and p.at("dot") == [(4.5, 5.5)]
    p.edit({"op": "slip", "clip": "b", "by": 0.5})  # the button is on screen half a second sooner
    assert p.at("dot") == [(4, 5)]
    p.edit({"op": "slip", "clip": "b", "by": 2})
    assert not p.all("dot") and any("not shown any more" in w for w in p.warnings)
    p.edit({"op": "remove", "clip": "a"}, dot("b", 4), dot("b", 3.5, 3, "frame", track="v2"))
    p.edit({"op": "close_gaps"})
    assert p.at("b") == [(0, 3)] and p.at("dot") == [(0.5, 1.5)] and p.at("frame") == [(0, 3)]
    p.edit({"op": "slip", "clip": "b", "by": 0.5})
    assert p.at("dot") == [(0, 1)] and p.at("frame") == [(0, 3)]  # what frames the whole clip still does
    p.edit({"op": "reverse", "clip": "b"})
    assert p.at("dot") == [(2, 3)] and p.at("frame") == [(0, 3)]
    q = Paper()
    q.edit(*shots("a", "b"), dot("a", 1), dot("b", 4, name="on_b"))
    q.edit({"op": "trim", "clip": "a", "start": 0.5, "ripple": True})  # on an overlay track
    assert q.at("dot") == [(0.5, 1.5)] and q.at("on_b") == [(3.5, 4.5)]


def test_a_mark_keeps_its_distance_when_both_are_pushed(p):
    """The colour at the bottom leads here, and both lie in the time it loses."""
    p.edit(colour("one", 0, 10), colour("two", 11, 5), *({"op": "add", "asset": "film", "track": "v2", "at": 4, "duration": 3, "name": "a"},), dot("a", 6))
    assert p.sel("main")[0][1].name == "one"
    p.edit({"op": "trim", "clip": "one", "end": 3})
    assert p.at("a")[0][0] == 3 and p.at("dot")[0][0] == 5


def test_a_mark_stays_on_an_overlay_that_plays_on(p):
    p.edit(*shots("a", "b", track="v1"), {"op": "add", "asset": "film2", "track": "v2", "at": 2, "duration": 3, "name": "over"}, dot("over", 4))
    p.edit({"op": "trim", "clip": "a", "end": 4})
    assert p.at("b") == [(4, 7)] and p.at("over") == [(2, 5)] and p.at("dot") == [(4, 5)]


def test_a_mark_that_loses_its_first_half_begins_where_its_picture_comes_back(p):
    p.edit(*shots("a", "b", track="v1"), dot("a", 0.5, 2), dot("b", 3, 3, "frame", track="v2"))
    p.edit({"op": "add", "asset": "film", "src_in": 40, "track": "v1", "at": 0.2, "duration": 1, "mode": "overwrite", "name": "new"})
    assert p.at("dot") == [(1.2, 2.5)] and p.clip("dot").follow["clip"] == p.all("a")[1].id
    p.edit({"op": "trim", "clip": "b", "start": 3.5})
    assert p.at("frame") == [(3, 5.5)] == p.at("b")
    p.edit({"op": "trim", "clip": "b", "start": 3.5, "ripple": False})
    assert p.at("frame") == [(3.5, 5.5)] == p.at("b")


def test_a_mark_that_outlives_its_clip(p):
    """The picture went on after the cut, so the rest of the mark still points at the right place. Over another part of the film it would not."""
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 6, "name": "a"}, {"op": "split", "at": 3})
    first, second = p.all("a")
    p.edit(dot(first.id, 2.5, 1.5))
    p.edit({"op": "remove", "clip": first.id})
    assert p.at("dot") == [(3, 4)] and p.clip("dot").follow["clip"] == second.id
    q = Paper()
    q.edit(*shots("a", "b", track="v1"), dot("a", 2.5, 1.5))
    q.edit({"op": "set", "clip": "b", "name": "a"}, {"op": "remove", "clip": q.clip("a").id})
    assert not q.all("dot")


def test_a_controller_moves_the_picture_and_not_the_time(p):
    p.edit(*shots("a"), {"op": "add", "kind": "null", "track": "v1", "at": 0, "duration": 5, "name": "rig"}, {"op": "set", "clip": "a", "parent": "rig"}, dot("a", 1, parent="a"))
    p.edit({"op": "move", "clip": "rig", "by": 2})
    assert p.at("a") == [(0, 3)] and p.at("dot") == [(1, 2)]


def test_groups(p):
    p.edit(*shots("a", "b", track="v1"), chance(3.5, name="title"), {"op": "group", "clip": ["b", "title"]})
    p.edit({"op": "reorder", "order": ["b", "a"]})
    assert p.at("title") == [(0.5, 1.5)]
    p.edit({"op": "duplicate", "clip": ["b", "title"], "at": 8})
    copies = [c for t in p.seq().tracks for c in t.clips if c.start >= 8]
    assert len(copies) == 2 and len({c.group for c in copies}) == 1 and copies[0].group != p.all("b")[0].group
    p.edit({"op": "move", "clip": p.all("b")[-1].id, "by": 2})
    assert p.at("b") == [(0, 3), (10, 13)]  # the copy goes alone
    p.edit({"op": "move", "clip": p.all("title")[0].id, "by": 20, "track": "v2"})
    assert p.track("b") == "v1" and p.at("b") == [(10, 13), (20, 23)]  # the others of a group stay on their tracks


def test_a_clip_that_goes_back_to_its_word_takes_its_mark_along(p):
    p.says("voice", ("one", 1.0), ("two", 4.0))
    p.edit({"op": "add", "asset": "voice", "track": "vo", "at": 0, "duration": 8, "name": "speech"}, *shots("base", track="v1", each=20))
    p.edit({"op": "add", "asset": "shot1", "track": "v2", "at": "@two", "duration": 2, "name": "card"}, dot("card", 4.5))
    p.edit({"op": "insert_gap", "at": 0, "duration": 1, "tracks": ["vo"]})
    assert p.at("card") == [(5, 7)] and p.at("dot") == [(5.5, 6.5)]


# --------------------------------------------------------------------------- the camera beside a screen recording


def together(p, cam="face"):
    """Every frame shows one moment in both pictures, and the camera is there whenever the screen is. Returns the seconds seen."""
    clips = [c for t in p.seq().tracks for c in t.clips]
    screens, cams, n = [c for c in clips if c.asset == "screen"], [c for c in clips if c.asset == cam], 0
    for f in range(round(p.seq().end() * 30)):
        t = (f + 0.5) / 30
        a, b = ([c for c in q if c.start <= t < c.end] for q in (screens, cams))
        assert len(b) == len(a) <= 1, (t, a, b)
        if a:
            n += 1
            assert abs(source_time(a[0], t - a[0].start, None, 0) - source_time(b[0], t - b[0].start, None, 0)) < 0.02, t
            assert b[0].beside == a[0].id and b[0].group == a[0].group
    return round(n / 30, 2)


@pytest.fixture
def cam(p):
    p.edit({"op": "add", "asset": "screen", "src_in": 2, "duration": 6, "track": "v1", "name": "one"}, {"op": "add", "asset": "screen", "src_in": 20, "duration": 4, "track": "v1", "name": "two"})
    p.edit({"op": "facecam", "screen": "screen", "camera": "face", "focus": [0.5, 0.4]}, dot("one", 5))
    assert together(p) == 10
    return p


@pytest.mark.parametrize("op, seen", [
    ({"op": "delete_range", "start": 2, "end": 3}, 9), ({"op": "delete_range", "start": 5, "end": 7}, 8), ({"op": "delete_range", "start": 0, "end": 1}, 9), ({"op": "delete_range", "start": 2, "end": 3, "ripple": False}, 9),
    ({"op": "trim", "clip": "one", "start": 1.5}, 8.5), ({"op": "trim", "clip": "one", "duration": 1}, 5), ({"op": "trim", "clip": "one", "duration": 8}, 12), ({"op": "trim", "clip": "two", "start": 7, "end": 9, "ripple": False}, 8),
    ({"op": "split", "at": 2}, 10), ({"op": "split", "at": [2, 4, 8], "all_tracks": True}, 10), ({"op": "remove", "clip": "one", "ripple": True}, 4), ({"op": "remove", "clip": "one"}, 4),
    ({"op": "speed", "clip": "one", "speed": 2}, 7), ({"op": "speed", "clip": "one", "speed": 0.5}, 16), ({"op": "speed_ramp", "clip": "one", "preset": "montage"}, None), ({"op": "reverse", "clip": "one"}, 10),
    ({"op": "freeze_frame", "clip": "one", "at": 3, "duration": 1}, 11), ({"op": "slip", "clip": "one", "by": 1}, 10), ({"op": "roll", "clip": "two", "by": 1}, 10), ({"op": "insert_gap", "at": 3, "duration": 1}, 10),
    ({"op": "add", "asset": "film", "track": "v1", "at": 2, "duration": 1, "mode": "insert"}, 10), ({"op": "add", "asset": "film", "track": "v1", "at": 2, "duration": 1, "mode": "overwrite"}, 9), ({"op": "reorder", "order": ["two", "one"]}, 10),
    ({"op": "move", "clip": "two", "by": 3}, 10), ({"op": "move", "clip": "one", "at": 12}, 10), ({"op": "move", "clip": "two", "at": 0, "mode": "insert"}, 10),
], ids=lambda q: q["op"] if isinstance(q, dict) else None)  # fmt: skip
def test_the_camera_stays_in_step(cam, op, seen):
    cam.edit(op)
    n = together(cam)
    assert seen is None or n == seen
    assert not any("later against the picture" in w for w in cam.warnings), cam.warnings


def test_pieces_of_a_cut_recording_move_on_their_own(cam):
    cam.edit({"op": "delete_range", "start": 2, "end": 3})
    first, second = cam.all("one")
    assert first.group != second.group and cam.clip("dot").group in (None, second.group)
    assert len({c.model_dump_json(include={"transform", "crop", "size", "radius", "border", "name"}) for c in cam.all("facecam")}) == 1  # all in the same corner
    cam.edit({"op": "move", "clip": second.id, "by": 10})
    assert together(cam) == 9 and [round(c.start) for c in cam.all("one")] == [0, 12] and cam.at("dot") == [(14, 15)]
    cam.edit({"op": "nest", "clip": first.id, "name": "part"})
    assert not [c for t in cam.seq().tracks for c in t.clips if c.beside == first.id]  # the camera went into it with its screen


def test_a_camera_that_stopped_early_or_was_moved_by_hand(p):
    p.edit({"op": "add", "asset": "screen", "duration": 10, "track": "v1", "name": "one"})
    p.edit({"op": "facecam", "screen": "screen", "camera": "short", "focus": [0.5, 0.4]})
    p.edit({"op": "delete_range", "start": 1, "end": 2})
    cams = sorted((c for t in p.seq().tracks for c in t.clips if c.asset == "short"), key=lambda c: c.start)
    assert [(c.start, c.end, c.src_in) for c in cams] == [(0, 1, 0), (1, 4, 2)]  # its file ends at 5 s of the recording
    q = Paper()
    q.media(asset("screen"), asset("face"))
    q.edit({"op": "add", "asset": "screen", "duration": 10, "track": "v1", "name": "one"}, {"op": "facecam", "screen": "screen", "camera": "face", "focus": [0.5, 0.4]})
    q.edit({"op": "slip", "clip": "facecam", "by": 0.2})  # the camera ran late, and this puts it right
    q.edit({"op": "delete_range", "start": 1, "end": 2})
    assert [round(c.src_in, 3) for c in q.all("facecam")] == [0.2, 2.2]
    q.edit({"op": "set", "clip": q.all("facecam")[1].id, "beside": None})
    q.edit({"op": "trim", "clip": q.all("one")[1].id, "duration": 3})
    assert q.all("facecam")[1].duration == 8


# --------------------------------------------------------------------------- charts, slides and comparisons


ROWS = [["Mon", 12], ["Tue", 30], ["Wed", 21]]
DRAWN = {
    "chart": {"kind": "chart", "chart": {"type": "column", "columns": ["day", "n"], "rows": ROWS, "intro": 3}},
    "number": {"kind": "chart", "chart": {"type": "number", "columns": ["month", "orders"], "rows": [["May", 120], ["June", 480]], "intro": 3}},
    "race": {"kind": "chart", "chart": {"type": "race", "columns": ["month", "a", "b"], "rows": [["1", 1, 5], ["2", 4, 6], ["3", 9, 7]]}},
    "slide": {"kind": "slide", "slide": {"heading": "Three things", "items": ["one", "two", "three"], "reveal": [0.5, 1.6, 3.2]}},
    "sweep": {"kind": "compare", "compare": {"before": {"asset": "A"}, "after": {"asset": "B", "src_in": 1}}},
    "loop": {"kind": "compare", "compare": {"before": {"asset": "A"}, "after": {"asset": "B"}, "motion": "loop"}},
    "typed": {"text": {"text": "Typed letter by letter", "typewriter": {"cps": 6}}},
    "count": {"text": {"text": "{n}", "counter": {"from": 0, "to": 500}}},
    "pulse": {"text": "Pulse", "anim_loop": {"type": "pulse"}},
    "pattern": {"generator": {"type": "snow", "params": {"speed": {"kf": [[0, 1], [4, 1.5]]}}}},
    "particles": {"generator": {"type": "emitter"}},
}


@pytest.mark.parametrize("name", DRAWN)
def test_a_cut_is_no_new_beginning(engine, project, name):
    """The same picture with and without cuts at every moment, and after a deleted second it goes on where it would be."""
    pid, a, b = project
    text = json.dumps(DRAWN[name]).replace('"A"', f'"{a}"').replace('"B"', f'"{b}"')
    doc = engine.store(pid).doc.model_copy(deep=True)
    run_op(Ed(doc, doc.seq()), {"op": "add", "duration": 5, "at": 0, "track": "v1", **json.loads(text)})
    times = [0.3, 0.9, 1.2, 1.9, 2.4, 3.1, 3.5, 4.8]
    whole = engine.frames(doc, "main", times, 480)
    assert np.abs(whole[1].astype(int) - whole[4]).max() > 40  # it does move
    cut = doc.model_copy(deep=True)
    run_op(Ed(cut, cut.seq()), {"op": "split", "at": [1, 2, 3]})
    assert len(cut.seq().tracks[0].clips) == 4
    for t, x, y in zip(times, whole, engine.frames(cut, "main", times, 480), strict=True):
        assert np.abs(x.astype(int) - y).max() <= 8, t
    short = doc.model_copy(deep=True)
    run_op(Ed(short, short.seq()), {"op": "delete_range", "start": 1, "end": 2})
    now = [t - 1 if t >= 2 else t for t in times if not 1 <= t < 2]
    for t, x, y in zip(now, [f for t, f in zip(times, whole) if not 1 <= t < 2], engine.frames(short, "main", now, 480), strict=True):
        assert np.abs(x.astype(int) - y).max() <= 8, t


def test_pieces_of_a_drawing_that_are_trimmed_retimed_and_copied(p):
    p.edit({"op": "add", "kind": "compare", "compare": {"before": {"asset": "film"}, "after": {"asset": "film2", "src_in": 3}}, "duration": 6, "track": "v1", "at": 0, "name": "both"})
    p.edit({"op": "split", "at": 2})
    a, b = p.all("both")
    assert (b.src_in, b.drawn.gone, b.drawn.whole, b.drawn.of) == (2, 2, 6, a.id) and a.drawn.gone == 0
    p.edit({"op": "trim", "clip": b.id, "start": 3, "ripple": False}, {"op": "speed", "clip": b.id, "speed": 2, "ripple": False})
    assert (p.all("both")[1].src_in, p.all("both")[1].drawn.gone, p.all("both")[1].drawn.whole) == (3, 1.5, 3)
    p.edit({"op": "duplicate", "clip": b.id, "at": 10}, {"op": "nest", "clip": a.id, "name": "part"})
    assert p.all("both")[-1].drawn == p.all("both")[0].drawn and p.doc.sequences[p.clip("part").sequence].tracks[0].clips[0].drawn.whole == 6
    p.edit({"op": "add", "kind": "slide", "slide": {"items": ["a", "b"], "reveal": [1, 3]}, "duration": 5, "track": "v2", "at": 20, "name": "deck"}, {"op": "trim", "clip": "deck", "start": 20.5})
    assert p.clip("deck").slide.reveal == [0.5, 2.5] and p.clip("deck").drawn is None  # a point stays on the moment it was put on


def test_the_sound_of_a_comparison_is_cut_with_it(p):
    p.media(asset("talk", sound=True, seconds=20), asset("talk2", sound=True, seconds=20))
    p.edit({"op": "before_after", "before": "talk", "after": "talk2", "sound": "after", "duration": 8, "align": "off", "labels": False, "name": "both"})
    p.edit({"op": "trim", "clip": "both", "start": 1}, {"op": "delete_range", "start": 2, "end": 3})
    pics, sounds = p.all("both"), p.all("Sound of after")
    assert [(c.start, c.duration, c.src_in) for c in pics] == [(0, 2, 1), (2, 4, 4)] == [(c.start, c.duration, c.src_in) for c in sounds]


@pytest.mark.parametrize("kind", ["chart", "slide", "sweep"])
def test_which_track_leads_with_the_new_kinds(p, kind):
    card = json.loads(json.dumps(DRAWN[kind]).replace('"A"', '"film"').replace('"B"', '"film2"'))
    p.edit(colour("back", 0, 9), *({"op": "add", "duration": 3, "at": 3 * i, "track": "v2", "name": f"card{i}", **card} for i in range(3)))
    assert p.sel("main")[0][0].id == "v2" and p.sel("main")[0][1].kind == card["kind"]
    p.edit(chance(7, 1), {"op": "trim", "clip": "card1", "duration": 2})
    assert p.at("back") == [(0, 8)] and p.at("card2") == [(5, 8)] and p.at("chance") == [(6, 7)]
    p.edit({"op": "delete_range", "start": 1, "end": 2})
    assert p.at("card0") == [(0, 1), (1, 2)] and p.at("back") == [(0, 7)] and p.at("card2") == [(4, 7)]
    q = Paper()
    q.edit(*shots("a", "b", track="v1"), {"op": "add", "duration": 2, "at": 2, "track": "v2", "name": "over", **card})
    q.edit({"op": "delete_range", "start": 0, "end": 1})
    assert q.sel("main")[0][0].id == "v1" and q.at("over") == [(1, 3)]  # a card over the film is moved and not cut
