"""What hangs on a clip stays with it: through cuts, inserts, freezes, copies, nesting, and when it is taken away."""

import pytest
from paper import Paper, asset, dot, shots

from framewright.core import hosts
from framewright.core.errors import UserError


@pytest.fixture
def demo():
    """A recording of 20 s in a window with a close-up from 11 to 14 s, and a mark on what is tapped at 12 s."""
    p = Paper()
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 20, "name": "rec", "size": [1440, 810], "radius": 20})
    rec = p.clip("rec").id
    p.edit({"op": "zoom", "clip": rec, "to": 2, "start": 11, "end": 14, "focus": [0.2, 0.2]}, dot(rec, 12))
    p.rec = rec
    return p


@pytest.mark.parametrize(("ops", "now"), [
    ([{"op": "split", "at": 5}], 12.2), ([{"op": "delete_range", "start": 5, "end": 7}], 10.2), ([{"op": "delete_range", "start": 5, "end": 6}, {"op": "delete_range", "start": 2, "end": 3}], 10.2),
    ([{"op": "insert_gap", "at": 5, "duration": 2}], 14.2), ([{"op": "add", "asset": "film2", "track": "v1", "at": 5, "duration": 2, "mode": "insert"}], 14.2),
    ([{"op": "add", "asset": "film2", "track": "v1", "at": 5, "duration": 2, "mode": "overwrite"}], 12.2), ([{"op": "freeze_frame", "clip": "rec", "at": 5, "duration": 1}], 13.2),
])  # fmt: skip
def test_a_mark_stays_on_its_moment_when_the_recording_is_cut_before_it(demo, ops, now):
    place = demo.drawn("dot", 12.2)
    demo.edit(*ops)
    host = demo.seq().find(demo.clip("dot").follow["clip"])[1]
    assert demo.drawn("dot", now) == place and place[2] == 1 and host.start <= demo.clip("dot").start < host.end


def test_a_pointer_over_a_cut_goes_on_with_the_second_half(demo):
    demo.doc.tracks_data["mt"] = {"name": "pointer", "asset": "film", "t": [0, 20], "x": [0, 1], "y": [0.5, 0.5]}
    demo.edit({"op": "remove", "clip": "dot"}, dot(demo.rec, 0, 20, "pointer", follow={"clip": demo.rec, "track": "mt"}))
    late = demo.drawn("pointer", 17)
    demo.edit({"op": "delete_range", "start": 5, "end": 7})
    assert demo.at("pointer") == [(0, 18)] and demo.drawn("pointer", 15) == late


def test_a_child_goes_on_with_the_second_half_of_its_parent(demo):
    demo.edit({"op": "add", "text": "child", "track": "v2", "at": 0, "duration": 20, "name": "child", "parent": demo.rec}, {"op": "split", "at": 5})
    one, two = demo.all("rec")
    child = demo.clip("child")
    assert child.parent == one.id and hosts.shown(demo.seq(), one.id, child, 3)[1].id == one.id and hosts.shown(demo.seq(), one.id, child, 8)[1].id == two.id


@pytest.mark.parametrize("op", [{"op": "remove", "clip": "rec"}, {"op": "remove", "clip": "rec", "ripple": True}, {"op": "remove_track", "track": "v1"}, {"op": "delete_range", "start": 0, "end": 20}])
def test_marks_go_with_the_recording(demo, op):
    demo.edit(op)
    assert not demo.all("dot") and any("dot" in w or demo_id in w for w in demo.warnings for demo_id in ["went with"])


def test_removing_one_half_keeps_the_marks_of_the_other(demo):
    demo.edit({"op": "split", "at": 5})
    demo.edit({"op": "remove", "clip": demo.all("rec")[0].id})
    assert demo.drawn("dot", 12.2)[2] == 1
    demo.edit({"op": "remove", "clip": demo.clip("rec").id})
    assert not demo.all("dot")


@pytest.mark.parametrize("op", [{"op": "delete_range", "start": 11.8, "end": 13.5}, {"op": "trim", "clip": "rec", "end": 9}, {"op": "trim", "clip": "rec", "start": 14}, {"op": "add", "asset": "film2", "track": "v1", "at": 10, "duration": 5, "mode": "overwrite"}])
def test_a_mark_goes_with_the_moment_it_marks(demo, op):
    demo.edit(op)
    assert not demo.all("dot") and any("went with" in w for w in demo.warnings)


def test_what_is_left_of_a_mark_keeps_its_place_in_time(demo):
    demo.edit({"op": "keyframe", "clip": "dot", "field": "opacity", "keys": [[0, 0], [0.8, 1]]}, {"op": "delete_range", "start": 11, "end": 12.4})
    c = demo.clip("dot")
    assert (c.start, c.end) == pytest.approx((11, 11.6)) and c.opacity["kf"][1]["t"] == pytest.approx(0.4)


@pytest.mark.parametrize("speed", [2, 0.5])
def test_marks_go_with_their_moments_when_the_speed_changes(demo, speed):
    place = demo.drawn("dot", 12.2)
    demo.edit({"op": "add", "asset": "film2", "track": "v1", "at": 20, "duration": 5, "name": "next"}, dot("$0", 21, name="on next"), {"op": "speed", "clip": "rec", "speed": speed})
    now = 12 / speed
    assert demo.clip("dot").start == pytest.approx(now) and demo.clip("dot").duration == 1 and demo.drawn("dot", now + 0.2 / speed) == place
    assert demo.clip("on next").start == demo.clip("next").start + 1


def test_a_mark_without_its_clip_is_not_drawn(demo):
    """Projects made before had such marks; they stood in the middle of the canvas."""
    demo.seq().tracks[0].clips.clear()
    assert demo.drawn("dot", 12.2)[2] == 0 and [ref for _, ref in hosts.missing(demo.seq())] == [demo.rec]
    demo.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 2})  # and do not stop other edits
    assert demo.all("dot")


def test_to_hang_on_nothing_is_a_mistake(demo):
    with pytest.raises(UserError, match="no such clip"):
        demo.edit(dot("c_nobody", 1))
    with pytest.raises(UserError, match="no such clip"):
        demo.edit({"op": "set", "clip": "dot", "follow": {"clip": "c_nobody", "point": [0, 0]}})


def test_a_name_will_do(demo):
    demo.edit(dot("rec", 1, name="by name"), {"op": "split", "at": 5})
    assert demo.clip("by name").follow["clip"] == demo.rec
    with pytest.raises(UserError, match="no such clip") as e:
        demo.edit(dot("rec", 3, name="which"))
    assert "2 are called that" in e.value.hint


def test_nesting_takes_along_what_belongs_together(demo):
    demo.edit({"op": "nest", "clip": "rec", "name": "inner"})
    sub = demo.clip("inner").sequence
    assert demo.clip("dot", sub).follow["clip"] == demo.clip("rec", sub).id and any("came along" in w for w in demo.warnings)
    demo.edit({"op": "unnest", "clip": "inner"})
    assert demo.drawn("dot", 12.2)[2] == 1


def test_a_nested_part_lets_go_of_marks_outside_it(demo):
    demo.edit({"op": "nest", "clip": "rec", "name": "inner"})
    demo.edit({"op": "trim", "clip": "inner", "end": 10})
    demo.edit({"op": "unnest", "clip": "inner"})
    assert demo.at("rec") == [(0, 20)] and not demo.all("dot")


def test_tap_sounds_belong_to_the_copy_they_are_in():
    p = Paper(1080, 1920)
    p.media(asset("still", "image", 1080, 1920))
    tap = {"op": "taps", "clip": "rec", "at": [[2, 0.5, 0.5]], "sound": True}
    p.edit({"op": "add", "asset": "still", "track": "v1", "at": 0, "duration": 6, "name": "rec"}, tap, {"op": "add_sequence", "name": "tall", "id": "tall", "copy_of": "main"})
    p.edit(tap, sequence="tall")
    for s in ("main", "tall"):
        assert len(p.all("Tap", s)) == len(p.all("SFX tap", s)) == 1, s
        assert hosts.refs(p.clip("SFX tap", s))["sound"] == p.clip("rec", s).id


def test_ids_in_expressions_are_copied_too():
    p = Paper()
    p.edit(*shots("a"))
    p.edit({"op": "add", "text": "t", "track": "v3", "at": 0, "duration": 2, "name": "t", "x": {"expr": f'clip("{p.clip("a").id}").x + 5'}}, {"op": "add_sequence", "name": "b", "id": "b", "copy_of": "main"})
    assert p.clip("a", "b").id in p.clip("t", "b").transform.x["expr"]


# --------------------------------------------------------------------------- words


@pytest.fixture
def told():
    """A voice that says "publish" at 6 s, and a cut on that word."""
    p = Paper()
    p.says("voice", ("one", 1), ("two", 3), ("publish", 6), ("now", 8))
    p.edit({"op": "add", "asset": "voice", "track": "vo", "at": 0, "duration": 12, "name": "voice"}, {"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 5, "name": "A"}, {"op": "add", "asset": "film2", "track": "v1", "at": 5, "duration": 7, "name": "B"})
    p.edit({"op": "trim", "clip": "A", "end": "@publish"})
    return p


@pytest.mark.parametrize(("op", "pieces"), [({"op": "freeze_frame", "clip": "A", "at": 2, "duration": 1}, [(0, 2), (2, 3), (3, 7)]), ({"op": "add", "asset": "tall", "track": "v1", "at": 3, "duration": 2, "mode": "insert"}, [(0, 3), (5, 8)]), ({"op": "split", "at": 3}, [(0, 3), (3, 6)])])
def test_cutting_a_clip_that_ends_on_a_word_does_what_was_asked(told, op, pieces):
    told.edit(op)
    assert told.at("A") == pieces and not told.followed
    assert [c.ties.get("end") is not None for c in told.all("A")] == [False] * (len(pieces) - 1) + [True]  # the tie went to the last piece, once
    told.edit({"op": "follow_words"})
    assert told.at("A")[-1][1] == told.at("B")[0][0] == 6


def test_a_second_half_still_follows_a_word_that_moves(told):
    told.edit({"op": "split", "at": 3})
    told.edit({"op": "delete_range", "start": 1.5, "end": 2.5, "tracks": ["vo"]})
    assert told.at("A") == [(0, 2.5), (2.5, 5)] or told.at("A")[-1][1] == 5
