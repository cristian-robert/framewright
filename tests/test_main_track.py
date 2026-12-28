"""Which track is the story, what is a backdrop or a bed, and what is timed on the sequence itself: one answer for every operation."""

import pytest
from paper import Paper, asset, colour, dot, shots

from framewright.core import timeline as tl


def lead(p: Paper) -> str:
    return tl.main_track(p.seq()).id


@pytest.fixture
def demo():
    """A gradient at the bottom and three shots on it, each another part of a film."""
    p = Paper()
    p.edit(colour("back", 0, 9), *shots("s0", "s1", "s2"))
    return p


@pytest.mark.parametrize(("below", "above", "who"), [
    ([colour("a", 0, 9)], shots("s0", "s1"), "v2"),
    ([colour("a", 0, 4.5), colour("b", 4.5, 4.5)], shots("s0", "s1", "s2"), "v2"),  # one gradient for each scene
    ([colour("a", 0, 6), colour("b", 6, 6), colour("c", 12, 6)], shots("pip"), "v1"),  # cards with a picture on one of them
    ([colour("a", 0, 9)], shots("p", "q", asset="shot1"), "v2"),  # screenshots one after the other
    ([colour("a", 0, 9)], shots("logo", asset="shot1"), "v1"),
    ([colour("a", 0, 9)], [{"op": "add", "html": {"html": "<p>page</p>"}, "track": "v2", "at": 3 * i, "duration": 3} for i in range(2)], "v2"),
    ([colour("a", 0, 9)], [{"op": "add", "text": "hello", "track": "v2", "at": 0, "duration": 3}], "v1"),
    ([colour("a", 0, 9)], [{"op": "add", "text": "between", "track": "v2", "at": 0, "duration": 9}, *shots("s0", "s1", track="v3")], "v3"),
])  # fmt: skip
def test_who_leads(below, above, who):
    p = Paper()
    p.edit(*below, *above)
    assert lead(p) == who


def test_operations_without_a_track_mean_the_shots(demo):
    assert demo.edit({"op": "split", "at": 4})[0]["new_clips"] == [demo.all("s1")[1].id] and demo.at("back") == [(0, 9)] and lead(demo) == "v2"
    demo.edit({"op": "transition", "type": "crossfade", "all_cuts": True, "duration": 0.2})
    assert all(c.transition_in for c in demo.seq().tracks[1].clips[1:]) and demo.clip("back").transition_in is None
    demo.edit({"op": "move", "clip": "s2", "at": 8}, {"op": "close_gaps"})
    assert demo.at("s2") == [(6, 9)]
    assert [c.name for _, c in demo.sel("main")] == ["s0", "s1", "s1", "s2"]


def test_the_next_shot_goes_behind_the_last(demo):
    demo.edit({"op": "add", "asset": "film2", "duration": 3, "name": "next"}, {"op": "add", "asset": "film2", "duration": 2, "name": "after"})
    assert (demo.track("next"), demo.at("next"), demo.at("after")) == ("v2", [(9, 12)], [(12, 14)]) and lead(demo) == "v2"


@pytest.mark.parametrize("first", ["film", "shot1"])
def test_shots_fill_a_backdrop_that_was_laid_out_first(first):
    p = Paper()
    p.edit(colour("one", 0, 15), colour("two", 15, 15), {"op": "add", "asset": first, "track": "v2", "at": 0, "duration": 3, "name": "s0"}, {"op": "add", "asset": first, "duration": 3, "name": "s1"}, {"op": "montage", "assets": [first, first], "each": 2})
    assert p.track("s1") == "v2" and p.at("s1") == [(3, 6)] and [round(c.end) for c in p.seq().tracks[1].clips] == [3, 6, 8, 10]


def test_a_card_before_the_film_stays_on_the_main_track():
    p = Paper()
    p.edit(colour("card", 0, 3), {"op": "add", "asset": "shot1", "track": "v2", "at": 0, "duration": 3, "name": "logo"}, {"op": "add", "asset": "film", "duration": 4, "name": "s0"})
    assert p.track("s0") == "v1" and p.at("s0") == [(3, 7)]


def test_time_cut_out_over_two_backdrops_goes_from_the_shots():
    p = Paper()
    p.edit(colour("a", 0, 4.5), colour("b", 4.5, 4.5), *shots("s0", "s1", "s2"), {"op": "delete_range", "start": 1, "end": 2})
    assert [(c.start, c.end, c.src_in) for c in p.all("s0")] == [(0, 1, 0), (1, 2, 2)] and p.at("a") == [(0, 3.5)] and p.at("b") == [(3.5, 8)]
    p.edit({"op": "trim", "clip": "s1", "duration": 5})
    assert p.at("a") == [(0, 3.5)] and p.at("b") == [(3.5, 10)]  # s1 ends under the second one


@pytest.mark.parametrize("op", [{"op": "trim", "clip": "s0", "duration": 5}, {"op": "speed", "clip": "s0", "speed": 0.6}])
def test_a_flash_over_a_cut_stays_a_flash(op):
    p = Paper()
    p.edit(*shots("s0", "s1", track="v1"), {"op": "add", "color": "#FFFFFF", "track": "v2", "at": 2.9, "duration": 0.3, "name": "flash"}, {"op": "add", "kind": "adjustment", "track": "v3", "at": 2.9, "duration": 0.2, "name": "glitch"}, op)
    assert p.at("flash") == [(2.9, 3.2)] and p.at("glitch") == [(2.9, 3.1)] and p.at("s1") == [(5, 8)]


def test_a_colour_over_a_whole_shot_goes_with_the_shot():
    p = Paper()
    p.edit(*shots("s0", "s1", "s2", track="v1"), *(colour(f"panel{i}", 3 * i, 3, "v2") for i in range(3)), {"op": "trim", "clip": "s1", "duration": 5})
    assert [p.at(f"panel{i}") for i in range(3)] == [[(0, 3)], [(3, 8)], [(8, 11)]]
    p.edit({"op": "trim", "clip": "s1", "start": 4})
    assert [p.at(f"panel{i}") for i in range(3)] == [[(0, 3)], [(3, 7)], [(7, 10)]]
    p.edit({"op": "trim", "clip": "s1", "src_in": 10})
    assert [p.at(f"panel{i}") for i in range(3)] == [[(0, 3)], [(3, 8)], [(8, 11)]]


@pytest.mark.parametrize(("loop", "end"), [(True, 8), (False, 6.5)])
def test_music_gets_longer_as_far_as_there_is_any(loop, end):
    p = Paper()
    p.media(asset("song", "audio", 0, 0, 6.5, True))
    p.edit(*shots("s0", "s1", track="v1"), {"op": "add", "asset": "song", "track": "a1", "at": 0, "duration": 6, "loop": loop, "name": "music"}, {"op": "trim", "clip": "s0", "duration": 5})
    assert p.at("music")[0] == pytest.approx((0, end), abs=0.04)


def test_a_backdrop_ends_with_the_last_shot_to_the_frame():
    """1.5 s are 45 frames: rounded twice, one was lost."""
    p = Paper()
    p.edit(colour("back", 0, 6), *shots("s0", "s1"), {"op": "trim", "clip": "s0", "duration": 4.5})
    assert p.at("back") == [(0, 7.5)]


def test_a_clip_put_into_a_colour_card_cuts_the_card():
    p = Paper()
    p.edit(colour("card", 0, 4), {"op": "add", "asset": "film", "track": "v1", "at": 1, "duration": 2, "mode": "insert", "name": "in"})
    assert p.at("card") == [(0, 1), (3, 6)] and p.at("in") == [(1, 3)]


# --------------------------------------------------------------------------- moments of the sequence


@pytest.fixture
def timed():
    """12 s with captions hidden from 6 to 8, a page break, a camera move, a region marker and an effect over everything."""
    p = Paper()
    p.says("voice", *((f"w{i}", i) for i in range(12)))
    p.edit({"op": "add", "asset": "voice", "track": "vo", "at": 0, "duration": 12, "name": "voice"}, {"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 12, "name": "A"}, {"op": "captions", "breaks": [9]}, {"op": "hide_captions", "start": 6, "end": 8})
    p.edit({"op": "camera", "zoom": {"kf": [[5, 1], [6, 2], [9, 2], [10, 1]]}}, {"op": "marker", "at": 6, "duration": 2, "name": "m"}, {"op": "add_effect", "sequence": True, "effect": {"type": "glow", "start": 6, "end": 8}})
    return p


def moments(p: Paper):
    s = p.seq()
    cap = next(c for t in s.tracks for c in t.clips if c.kind == "captions").captions
    r = lambda v: round(v, 3)  # noqa: E731
    return [[r(v) for v in h] for h in cap.hide], [r(b) for b in cap.breaks], [r(k["t"]) for k in s.camera.zoom["kf"]], [(r(m.t), r(m.duration)) for m in s.markers], (r(s.effects[0].start), r(s.effects[0].end))


@pytest.mark.parametrize(("op", "hide", "breaks", "cam", "mark"), [
    ({"op": "delete_range", "start": 1, "end": 4}, [[3, 5]], [6], [2, 3, 6, 7], (3, 2)),
    ({"op": "delete_range", "start": 7, "end": 9.5}, [[6, 7]], [7], [5, 6, 7, 7.5], (6, 1)),
    ({"op": "insert_gap", "at": 2, "duration": 1}, [[7, 9]], [10], [6, 7, 10, 11], (7, 2)),
    ({"op": "insert_gap", "at": 7, "duration": 1}, [[6, 9]], [10], [5, 6, 10, 11], (6, 3)),
    ({"op": "insert_gap", "at": 6, "duration": 1}, [[7, 9]], [10], [5, 6, 7, 10, 11], (7, 2)),  # the camera arrives, waits, and goes on
    ({"op": "insert_gap", "at": 8, "duration": 1}, [[6, 8]], [10], [5, 6, 10, 11], (6, 2)),
    ({"op": "cut_words", "phrase": "w2"}, None, None, None, None),
])  # fmt: skip
def test_what_is_timed_on_the_sequence_moves_with_a_cut(timed, op, hide, breaks, cam, mark):
    was = moments(timed)
    end = timed.seq().end()
    timed.edit(op)
    got = moments(timed)
    if hide is None:
        by = end - timed.seq().end()
        assert by > 0.2 and got[0][0] == pytest.approx([v - by for v in was[0][0]], abs=0.04) and got[1] == pytest.approx([was[1][0] - by], abs=0.04)
        return
    assert got == (hide, breaks, cam, [mark], (mark[0], sum(mark)))


def test_hidden_captions_that_are_gone_leave_nothing(timed):
    timed.edit({"op": "delete_range", "start": 5, "end": 9})
    assert moments(timed)[0] == []


def test_hidden_captions_on_words_stay_on_them(timed):
    timed.edit({"op": "hide_captions", "start": "@w10", "end": "@w11"})
    timed.edit({"op": "delete_range", "start": 1, "end": 4})
    assert moments(timed)[0] == [[3, 5], [7, 8]]
    timed.edit({"op": "trim", "clip": timed.all("A")[1].id, "duration": 4})  # only the picture: the words stay, and so do the hidden captions
    assert moments(timed)[0][1] == [7, 8]


def test_a_locked_track_keeps_its_automation(timed):
    timed.edit({"op": "set_track", "track": "v2", "opacity": {"kf": [[6, 1], [8, 0]]}}, {"op": "set_track", "track": "a1", "gain_db": {"kf": [[6, 0], [8, -6]]}, "locked": True}, {"op": "delete_range", "start": 1, "end": 4})
    at = {t.id: t for t in timed.seq().tracks}
    assert [k["t"] for k in at["v2"].opacity["kf"]] == [3, 5] and [k["t"] for k in at["a1"].gain_db["kf"]] == [6, 8]


def test_dead_time_brings_them_along_too():
    p = Paper()
    p.knows("film", "screen_activity", {"start": 0, "end": 60, "segments": [{"t0": 5, "t1": 13, "kind": "still"}], "events": []})
    p.knows("film", "taps", {"clicks": [], "actions": []})
    p.edit({"op": "add", "asset": "film", "track": "v1", "at": 0, "duration": 20, "name": "rec"}, {"op": "camera", "zoom": {"kf": [[15, 1], [16, 2]]}}, {"op": "marker", "at": 15, "name": "m"}, dot("$0", 15))
    saved = p.edit({"op": "speed_dead_time"})[0]["saved_seconds"]
    assert saved > 5 and [k["t"] for k in p.seq().camera.zoom["kf"]] == pytest.approx([15 - saved, 16 - saved], abs=0.03) and p.seq().markers[0].t == pytest.approx(15 - saved, abs=0.03) and p.clip("dot").start == pytest.approx(15 - saved, abs=0.03)
