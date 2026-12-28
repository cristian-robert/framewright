"""Time goes away or is added in one place: what follows, what stays, and that nothing is reordered or cut without a word."""

import pytest

from framewright.core.errors import UserError


@pytest.fixture
def seq(run, engine, project):
    """Main track A 0-4, B 4-10, C 10-14, and helpers to add to it and to read it back by name."""
    p, a, _ = project

    class Timeline:
        asset = a

        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def at(self):
            return {c.name: (round(c.start, 3), round(c.end, 3)) for t in engine.store(p).doc.seq().tracks for c in t.clips}

        def clip(self, name):
            return next(c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.name == name)

        def check(self):
            return run("check", project=p).data

    t = Timeline()
    t.edit(*({"op": "add", "color": q, "track": "v1", "at": s, "duration": d, "name": n} for n, q, s, d in (("A", "#a03030", 0, 4), ("B", "#30a030", 4, 6), ("C", "#3030a0", 10, 4))))
    return t


def over(name, at, duration, track="v2", **k):
    return {"op": "add", "text": name, "track": track, "at": at, "duration": duration, "name": name, **k}


MAIN = {"A": (0, 4), "B": (4, 10), "C": (10, 14)}


@pytest.mark.parametrize("op", [{"op": "trim", "duration": 3}, {"op": "trim", "end": 3}, {"op": "trim", "start": 2}, {"op": "trim", "duration": 3, "ripple": True}, {"op": "remove", "ripple": True}, {"op": "remove"}])
def test_an_overlay_never_moves_the_main_track(seq, op):
    seq.edit(over("panel", 0, 8), over("later", 8, 2))
    seq.edit({**op, "clip": "panel"})
    got = seq.at()
    assert {k: got[k] for k in MAIN} == MAIN
    assert got["later"] == ((8, 10) if not op.get("ripple") else (3, 5) if op["op"] == "trim" else (0, 2))


def test_an_overlay_can_not_grow_into_its_neighbour_unasked(seq):
    seq.edit(over("one", 0, 2), over("two", 2, 2))
    with pytest.raises(UserError, match="would cover"):
        seq.edit({"op": "trim", "clip": "one", "duration": 3})
    seq.edit({"op": "trim", "clip": "one", "duration": 3, "ripple": True})
    assert (seq.at()["one"], seq.at()["two"]) == ((0, 3), (3, 5)) and seq.at()["B"] == (4, 10)


def test_overlay_speed_and_inserts_stay_on_their_track(seq):
    seq.edit({"op": "add", "asset": seq.asset, "track": "v2", "at": 1, "src_out": 4, "name": "pip"}, over("later", 6, 1))
    seq.edit({"op": "speed", "clip": "pip", "speed": 2})
    assert seq.at() | MAIN == seq.at() and seq.at()["pip"] == (1, 3) and seq.at()["later"] == (6, 7)
    seq.edit({"op": "freeze_frame", "clip": "pip", "at": 2, "duration": 1})
    assert seq.at() | MAIN == seq.at() and seq.at()["later"] == (7, 8)
    seq.edit(over("pushed in", 6.5, 1, mode="insert"))
    assert seq.at() | MAIN == seq.at()


def test_trimming_the_main_track_brings_everything_along_in_order(seq):
    seq.edit(over("in the hole", 3.5, 0.5), over("after", 4, 2), over("last", 11, 1), {"op": "marker", "at": 12, "name": "m"})
    seq.edit({"op": "trim", "clip": "A", "duration": 3})
    got = seq.at()
    assert (got["A"], got["B"], got["C"]) == ((0, 3), (3, 9), (9, 13))
    assert got["in the hole"][0] == 3 and got["in the hole"][1] <= got["after"][0] and got["last"] == (10, 11)


def test_a_trimmed_start_moves_what_lies_over_the_clip(seq):
    seq.edit(over("on B", 6, 1), over("on C", 11, 1))
    seq.edit({"op": "trim", "clip": "B", "start": 5})
    got = seq.at()
    assert (got["B"], got["C"], got["on B"], got["on C"]) == ((4, 9), (9, 13), (5, 6), (10, 11))


@pytest.fixture
def lines(seq, run, project, tmp_path):
    """Three voice lines and a music bed under the main track."""
    import numpy as np
    import soundfile as sf

    p = project[0]
    for n, s in (("line", 3.0), ("bed", 30.0)):
        sf.write(tmp_path / f"{n}.wav", 0.2 * np.sin(np.arange(int(48000 * s)) / 48000 * 2 * np.pi * 220), 48000)
    line, bed = (x.split()[0] for x in run("media_import", project=p, paths=[str(tmp_path / "line.wav"), str(tmp_path / "bed.wav")]).data["assets"])
    seq.edit({"op": "add_track", "type": "audio", "name": "Voice", "bus": "dialogue"}, {"op": "add_track", "type": "audio", "name": "Bed", "bus": "music"})
    seq.edit(*({"op": "add", "asset": line, "track": "Voice", "at": s, "duration": d, "name": n} for n, s, d in (("one", 0.5, 1.5), ("two", 2.5, 1.3), ("three", 4, 2), ("four", 10.5, 2))))
    seq.edit({"op": "add", "asset": bed, "track": "Bed", "at": 0, "duration": 14, "name": "music"})
    return seq


def test_voice_lines_are_never_shortened_by_a_trim(lines):
    r = lines.edit({"op": "trim", "clip": "A", "duration": 3})
    got = lines.at()
    assert got["one"] == (0.5, 2) and got["two"] == (2.5, 3.8) and got["three"] == (3.8, 5.8) and got["four"] == (9.5, 11.5)
    assert got["music"] == (0, 13)  # the bed ends with the picture
    assert any("later against the picture" in w for w in r["warnings"])
    lines.edit({"op": "trim", "clip": "A", "duration": 4})
    assert lines.at()["music"] == (0, 14) and lines.at()["C"] == (10, 14)


def test_removing_a_shot_says_which_voice_lines_went(lines):
    r = lines.edit({"op": "remove", "clip": "B", "ripple": True})
    got = lines.at()
    assert "three" not in got and got["C"] == (4, 8) and got["four"] == (4.5, 6.5) and got["music"] == (0, 8)
    assert any("went with the removed time" in w for w in r["warnings"])


def test_music_marked_as_speech_is_not_a_bed(lines, engine, project):
    st = engine.store(project[0])
    st.doc.asset(lines.clip("music").asset).tags.append("voice")
    lines.edit({"op": "trim", "clip": "A", "duration": 3})
    assert lines.at()["music"] == (0, 14)


def test_an_insert_splits_the_sound_with_its_picture(run, engine, project, media):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 4, "name": "shot"}, {"op": "detach_audio", "clip": "$0"}])
    run("edit", project=p, ops=[{"op": "insert_gap", "at": 1, "duration": 2}])
    cs = [c for t in engine.store(p).doc.seq().tracks for c in t.clips]
    pic, snd = (sorted((round(c.start, 3), round(c.end, 3), round(c.src_in, 3)) for c in cs if c.kind == k) for k in ("video", "audio"))
    assert pic == snd == [(0, 1, 0), (3, 6, 1)]


def test_clips_given_back_to_back_fit(seq):
    seq.edit(over("a", 3.05, 1.7), over("b", 4.75, 1), over("c", 5.75, 0.35), over("d", 6.1, 1))
    got = seq.at()
    assert all(got[x][1] == got[y][0] for x, y in ("ab", "bc", "cd"))


@pytest.fixture
def demo(run, engine, project):
    """How a demo is built: one gradient at the bottom, three shots on it, a title over each."""
    p, a, _ = project

    class Demo:
        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def at(self):
            return {c.name: (round(c.start, 3), round(c.end, 3)) for t in engine.store(p).doc.seq().tracks for c in t.clips}

    d = Demo()
    d.edit({"op": "add", "gradient": {"colors": ["#222244", "#8866ff"]}, "track": "v1", "at": 0, "duration": 9, "name": "backdrop"})
    d.edit(*({"op": "add", "asset": a, "track": "v2", "at": 3 * i, "src_in": i, "duration": 3, "name": f"shot{i}"} for i in range(3)), {"op": "add_track", "type": "video", "name": "Titles"})
    d.edit(*({"op": "add", "text": f"title{i}", "track": "Titles", "at": 3 * i + 0.5, "duration": 2, "name": f"title{i}"} for i in range(3)))
    return d


@pytest.mark.parametrize("op", [{"op": "trim", "clip": "shot0", "duration": 2}, {"op": "delete_range", "start": 2, "end": 3}])
def test_a_backdrop_is_not_the_main_track(demo, op):
    demo.edit(op)
    got = demo.at()
    assert got["backdrop"] == (0, 8) and got["shot0"] == (0, 2) and got["shot1"] == (2, 5) and got["shot2"] == (5, 8)
    assert got["title1"] == (2.5, 4.5) and got["title2"] == (5.5, 7.5)


def test_a_backdrop_grows_with_the_story_and_moves_nothing_itself(demo):
    demo.edit({"op": "trim", "clip": "shot0", "duration": 4})
    assert demo.at()["backdrop"] == (0, 10) and demo.at()["shot2"] == (7, 10)
    demo.edit({"op": "trim", "clip": "backdrop", "duration": 5})
    assert demo.at()["shot2"] == (7, 10) and demo.at()["title2"] == (7.5, 9.5)
