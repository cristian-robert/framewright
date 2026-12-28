import json

import numpy as np
import pytest

from framewright.core import transcript as tx
from framewright.core.errors import UserError


def clips(run, p, track="v1"):
    doc = run("project_get", project=p, detail="json").data
    return sorted(next(t for t in doc["tracks"] if t["id"] == track).get("clips", []), key=lambda c: c.get("start", 0))


def say(engine, p, asset, words):
    st = engine.store(p)
    tx.save(st.doc, asset, {"lang": "en", "words": [{"t0": a, "t1": b, "text": w} for a, b, w in words]})


WORDS = [(0.5, 0.9, "Hello"), (1.0, 1.4, "there."), (2.6, 2.9, "um"), (3.0, 3.4, "This"), (3.5, 3.9, "is"), (4.0, 4.5, "important."), (6.5, 7.0, "Goodbye"), (7.1, 7.5, "now.")]


def test_batch_is_atomic(run, project):
    p, a, _ = project
    before = json.dumps(run("project_get", project=p, detail="json").data)
    with pytest.raises(UserError, match="op 1"):
        run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "trim", "clip": "nope", "end": 1}])
    assert json.dumps(run("project_get", project=p, detail="json").data) == before


def test_no_change_is_reported(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    r = run("edit", project=p, ops=[{"op": "set", "clip": "all", "opacity": 1.0}]).data
    assert "NOTHING CHANGED" in str(r["changes"])


def test_undo_redo_snapshot(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 4}])
    run("project_history", project=p, action="snapshot", name="first")
    run("edit", project=p, ops=[{"op": "split", "at": [1, 2]}])
    assert len(clips(run, p)) == 3
    run("project_history", project=p, action="undo")
    assert len(clips(run, p)) == 1
    run("project_history", project=p, action="redo")
    assert len(clips(run, p)) == 3
    run("project_history", project=p, action="restore", name="first")
    assert len(clips(run, p)) == 1


def test_unknown_names_are_errors(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}])
    for bad in (
        {"op": "add_effect", "clip": "all", "effect": "gloww"}, {"op": "add_effect", "clip": "all", "effect": "gaussian_blur", "params": {"radiuss": 3}},
        {"op": "transition", "clip": "all", "type": "whooshy"}, {"op": "set", "clip": "all", "colour": 1}, {"op": "animate", "clip": "all", "intro": "popp"},
        {"op": "add", "text": "x", "font": "No Such Font 123", "duration": 1, "strokess": []}, {"op": "speed_ramp", "clip": "last", "preset": "zzz"},
        {"op": "keyframe", "clip": "last", "field": "opacity", "keys": [[0, 0, "wobbly"], [1, 1]]}, {"op": "nonsense"},
    ):  # fmt: skip
        with pytest.raises(UserError):
            run("edit", project=p, ops=[bad])


def test_occupied_track_explains_itself(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 4}])
    with pytest.raises(UserError, match="occupied"):
        run("edit", project=p, ops=[{"op": "add", "asset": a, "track": "v1", "at": 1, "duration": 1}])
    run("edit", project=p, ops=[{"op": "add", "asset": a, "track": "v1", "at": 1, "src_in": 5, "src_out": 6, "mode": "insert"}])
    c = clips(run, p)
    assert [round(x.get("start", 0), 3) for x in c] == [0, 1, 2] and sum(x.get("duration", 3.0) for x in c) == pytest.approx(5)


def test_ripple_keeps_overlays_in_sync(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "add", "text": "A", "at": 6, "duration": 1}, {"op": "marker", "at": 8, "name": "m"}, {"op": "delete_range", "start": 2, "end": 4}])
    d = run("project_get", project=p, detail="json").data
    t = next(c for tr in d["tracks"] for c in tr.get("clips", []) if c["kind"] == "text")
    assert t["start"] == 4 and d["markers"][0]["t"] == 6
    c = clips(run, p)
    assert c[1]["src_in"] == 4 and c[1]["start"] == 2


def test_roll_slip_slide_trim(run, project):
    p, a, _ = project
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 1, "src_out": 3}, {"op": "add", "asset": a, "src_in": 4, "src_out": 6}, {"op": "add", "asset": a, "src_in": 7, "src_out": 9}]).data["results"]
    ids = [x["clip"] for x in r]
    run("edit", project=p, ops=[{"op": "roll", "clip": ids[1], "by": 0.5}])
    c = clips(run, p)
    assert c[0]["duration"] == 2.5 and c[1]["start"] == 2.5 and c[1]["src_in"] == 4.5
    run("edit", project=p, ops=[{"op": "slip", "clip": ids[1], "by": -0.5}])
    assert clips(run, p)[1]["src_in"] == 4.0
    run("edit", project=p, ops=[{"op": "slide", "clip": ids[1], "by": 0.5}])
    c = clips(run, p)
    assert [x.get("start", 0) for x in c] == [0, 3.0, 4.5] and c[2]["src_in"] == 7.5
    run("edit", project=p, ops=[{"op": "trim", "clip": ids[0], "duration": 1}])
    c = clips(run, p)
    assert [x.get("start", 0) for x in c] == [0, 1.0, 2.5]


def test_text_based_editing_and_captions_follow(run, engine, project):
    p, a, _ = project
    say(engine, p, a, WORDS)
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "captions", "style": "clean"}])
    r = run("edit", project=p, ops=[{"op": "remove_fillers"}]).data
    assert "um" in str(r["results"])
    run("edit", project=p, ops=[{"op": "cut_words", "phrase": "is important"}])
    run("edit", project=p, ops=[{"op": "remove_silence", "min_length": 0.4, "keep": 0.1}])
    said = [ln.split("] ")[1] for ln in run("transcript_get", project=p).data["lines"]]
    assert " ".join(said) == "Hello there. This Goodbye now."
    st = engine.store(p)
    ws = tx.timeline_words(st.doc, st.doc.seq())
    assert all(b.t0 - a_.t1 < 0.75 for a_, b in zip(ws, ws[1:]))
    end = st.doc.seq().end()
    assert end < 4.6
    cap = next(c for t in st.doc.seq().tracks for c in t.clips if c.kind == "captions")
    assert cap.end == pytest.approx(end, abs=0.05)
    from framewright.library.captions import cues_for_export

    assert " ".join(c[2] for c in cues_for_export(st.doc, st.doc.seq(), cap)) == "Hello there. This Goodbye now."


def test_captions_follow_speed(run, engine, project):
    p, a, _ = project
    say(engine, p, a, WORDS)
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "speed", "clip": "$0", "speed": 2}])
    st = engine.store(p)
    ws = tx.timeline_words(st.doc, st.doc.seq())
    assert ws[0].t0 == pytest.approx(0.25, abs=0.01) and ws[-1].t1 == pytest.approx(3.75, abs=0.01)


def test_transcript_edit(run, engine, project):
    p, a, _ = project
    say(engine, p, a, WORDS)
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    run("transcript_edit", project=p, asset=a, replace={"Hello": "Hi dear"})
    assert "Hi dear there." in run("transcript_get", project=p).data["lines"][0]


def test_view_shows_real_pixels(run, engine, project):
    from conftest import read_barcode

    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 2}])
    st = engine.store(p)
    f = engine.frames(st.doc, None, [1.0], 320)[0]
    assert read_barcode(f) == 90
    r = run("view", project=p, times=[0.5, 1])
    assert r.images and r.images[0][0][:2] == b"\xff\xd8"


def test_speed_ramp_plays_the_same_source(run, engine, project):
    from framewright.core.retime import source_time

    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 1, "src_out": 7}, {"op": "speed_ramp", "clip": "$0", "preset": "hero"}])
    c = engine.store(p).doc.seq().tracks[0].clips[0]
    assert source_time(c, 0) == pytest.approx(1, abs=0.01)
    assert source_time(c, c.duration) == pytest.approx(7, abs=0.12)
    ts = [source_time(c, c.duration * i / 50) for i in range(51)]
    assert all(b >= x for x, b in zip(ts, ts[1:]))


def test_nest_unnest_roundtrip(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "add", "text": "Hi", "at": 0.5, "duration": 1}])
    st = engine.store(p)
    before = engine.frames(st.doc, None, [1.0], 320)[0]
    r = run("edit", project=p, ops=[{"op": "nest", "clip": "all", "name": "Scene"}]).data
    st = engine.store(p)
    after = engine.frames(st.doc, None, [1.0], 320)[0]
    assert np.abs(before.astype(int) - after.astype(int)).mean() < 1.5
    run("edit", project=p, ops=[{"op": "unnest", "clip": r["results"]["clip"]}])
    assert len(engine.store(p).doc.seq().tracks[0].clips) == 1


def test_layouts_fill_their_cells(run, engine, project):
    p, a, b = project
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "add", "asset": b, "at": 0, "src_out": 3}, {"op": "layout", "type": "split_h", "clip": ["$0", "$1"]}]).data
    st = engine.store(p)
    f = engine.frames(st.doc, None, [1.0], 320)[0]
    assert r["ok"] and f[5, 5:315].max() > 60  # no black seam or bars along the top row


def test_audio_ducking_and_loudness(run, engine, project):
    p, a, b = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 6}, {"op": "music", "asset": b, "gain_db": -6}])
    d = run("listen", project=p).data
    assert d["whole_mix_lufs"] == pytest.approx(-14, abs=1.6) or d["range"]["true_peak_db"] > -1.6


def test_external_edit_of_project_json(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}])
    st = engine.store(p)
    d = json.loads(st.file.read_text())
    d["sequences"]["main"]["tracks"][0]["clips"][0]["opacity"] = 0.5
    import os
    import time

    st.file.write_text(json.dumps(d))
    os.utime(st.file, (time.time() + 2, time.time() + 2))
    assert engine.store(p).doc.seq().tracks[0].clips[0].opacity == 0.5
    run("project_history", project=p, action="undo")
    assert engine.store(p).doc.seq().tracks[0].clips[0].opacity == 1.0


def test_sfx_and_check(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "add", "text": "Way too long to read in this time, honestly", "at": 0.5, "duration": 0.4, "size": 60, "max_width": None}])
    r = run("check", project=p).data
    kinds = " ".join(i["what"] for i in r["issues"])
    assert "off the canvas" in kinds and "words on screen" in kinds


def test_explicit_null_survives_later_edits(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "add", "shape": {"shape": "rect", "fill": None, "stroke": "#FF0000", "stroke_width": 4}, "at": 0, "duration": 2}, {"op": "add", "text": "no wrap", "max_width": None, "at": 0, "duration": 2}])
    run("edit", project=p, ops=[{"op": "marker", "at": 1}])
    cs = {c.kind: c for t in engine.store(p).doc.seq().tracks for c in t.clips}
    assert cs["shape"].shape.fill is None and cs["text"].text.max_width is None


def test_solid_corners_and_wipes_are_sharp(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "color": "#FFFFFF", "at": 0, "duration": 2, "size": [200, 100], "radius": 30, "track": "v2"}])
    f = engine.frames(engine.store(p).doc, None, [1.0], 320)[0][..., 0]
    assert f[90, 160] > 250 and f[42, 62] < 10 and f[42, 100] > 250  # solid middle, round corner, straight edge
    row = f[90, 50:75].astype(int)
    assert ((row > 10) & (row < 245)).sum() <= 2  # the side is an edge, not a ramp
    del a


def test_ntsc_rate_is_exact(run, engine):
    p = run("project_create", name="rate", fps=23.976).data["project"]
    assert engine.store(p).doc.seq().fps == pytest.approx(24000 / 1001, abs=1e-9)


def test_uploads_never_become_render_targets(engine):
    def go():
        from framewright.render.gl import GPU

        g = engine._gpu or GPU()
        engine._gpu = g
        t = g.upload(np.zeros((40, 40, 4), np.float32))
        g.release(t)
        assert g.target(40, 40, 4, "f2").fbo is not None

    engine.on_gpu(go)


def test_face_cover_counts_the_face_and_not_its_corners():
    from framewright.server.qa import face_hidden

    less = np.full((200, 200, 3), 90, np.uint8)
    corner, middle = less.copy(), less.copy()
    corner[60:110, 50:64] = 255  # beside the face, inside its box
    middle[90:120, 60:140] = 255
    box = (0.25, 0.25, 0.75, 0.75)
    assert face_hidden(corner, less, box) < 0.06 < face_hidden(middle, less, box)


def test_finished_caption_leaves_with_its_shot():
    from framewright.core.model import Clip, Sequence, Track, Word
    from framewright.library.captions import Page, leave_with_shot

    def seq(second_src: float) -> Sequence:
        cs = [Clip(kind="video", asset="a", start=0, duration=2, src_in=0), Clip(kind="video", asset="a", start=2, duration=2, src_in=second_src)]
        return Sequence(id="s", width=100, height=100, tracks=[Track(id="v1", type="video", clips=cs)])

    def page(t1: float) -> Page:
        p = Page([Word(t0=1.0, t1=t1, text="it's")])
        p.end = 2.6
        return p

    a, b, c = page(1.5), page(1.5), page(2.3)
    leave_with_shot([a], seq(9))  # a real cut
    leave_with_shot([b], seq(2))  # only a split: the picture runs on
    leave_with_shot([c], seq(9))  # still being spoken across the cut
    assert (a.end, b.end, c.end) == (2.0, 2.6, 2.6)
