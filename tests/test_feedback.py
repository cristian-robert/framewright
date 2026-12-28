"""Problems an independent Claude ran into while making a real teaser. Each one stays fixed."""

from __future__ import annotations

import shutil

import pytest

from framewright.core.errors import UserError


def clips(engine, p):
    return {c.id: c for t in engine.store(p).doc.seq().tracks for c in t.clips}


def pair(run, engine, p, a):
    """A picture clip with separate, linked sound, followed by a second one."""
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 2, "src_out": 5}, {"op": "add", "asset": a, "src_in": 6, "src_out": 8}, {"op": "replace_audio", "clip": "track:v1", "asset": a}])
    v1, v2 = r.data["results"][0]["clip"], r.data["results"][1]["clip"]
    s1, s2 = r.data["results"][2]["audio_clips"]
    return v1, v2, s1, s2


def in_sync(cs, v, s):
    return (cs[v].start, cs[v].duration, cs[v].src_in) == pytest.approx((cs[s].start, cs[s].duration, cs[s].src_in), abs=1e-6)


@pytest.mark.parametrize("op", [
    {"op": "trim", "end": 2.5}, {"op": "trim", "start": 0.5}, {"op": "trim", "src_in": 1.0}, {"op": "slip", "by": 0.5}, {"op": "speed", "speed": 1.5}, {"op": "trim", "end": 2, "ripple": False},
])  # fmt: skip
def test_replaced_sound_follows_the_picture(run, engine, project, op):
    p, a, _ = project
    v1, v2, s1, s2 = pair(run, engine, p, a)
    run("edit", project=p, ops=[{**op, "clip": v1}])
    cs = clips(engine, p)
    assert in_sync(cs, v1, s1) and in_sync(cs, v2, s2) and cs[v1].retime == cs[s1].retime


def test_rolling_a_cut_keeps_both_sounds_in_sync(run, engine, project):
    p, a, _ = project
    v1, v2, s1, s2 = pair(run, engine, p, a)
    run("edit", project=p, ops=[{"op": "roll", "clip": v2, "by": 0.5}])
    cs = clips(engine, p)
    assert cs[v2].start == pytest.approx(3.5) and in_sync(cs, v1, s1) and in_sync(cs, v2, s2)


def test_splitting_the_picture_splits_its_sound(run, engine, project):
    p, a, _ = project
    v1, _, s1, _ = pair(run, engine, p, a)
    run("edit", project=p, ops=[{"op": "split", "at": 1.0, "clip": v1}])
    cs = clips(engine, p)
    right = [c for c in cs.values() if c.start == pytest.approx(1.0)]
    assert in_sync(cs, v1, s1) and {c.kind for c in right} == {"video", "audio"}
    assert len({c.group for c in right}) == 1 and right[0].group != cs[v1].group


def test_moving_only_the_sound_stays_possible(run, engine, project):
    p, a, _ = project
    v1, _, s1, _ = pair(run, engine, p, a)
    run("edit", project=p, ops=[{"op": "trim", "clip": s1, "end": 2.6, "ripple": False}])
    cs = clips(engine, p)
    assert cs[s1].duration == pytest.approx(2.6) and cs[v1].duration == pytest.approx(3)


def test_replace_with_a_processed_copy_keeps_the_source_position(run, engine, project, media, tmp_path):
    p, a, b = project
    better = tmp_path / "better.mp4"
    shutil.copy(media["v30"], better)
    n = run("media_import", project=p, paths=[str(better)]).data["assets"][0].split()[0]
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 3, "src_out": 5}, {"op": "replace", "clip": "$0", "asset": n}])
    c = clips(engine, p)[r.data["results"][0]["clip"]]
    assert c.asset == n and c.src_in == 3 and r.data["results"][1]["source_position"] == "kept"
    del b


def test_reframe_keeps_a_move_that_runs_past_the_clip():
    from framewright.ops.smart import _path_at

    keys = [[0, 0.4, 0.5, 1.0], [10, 0.6, 0.5, 1.0, "cut"], [12, 0.2, 0.5, 1.0]]
    assert _path_at(keys, 5)[1] == pytest.approx(0.5) and _path_at(keys, 11)[1] == 0.6 and _path_at(keys, 99)[1] == 0.2
    assert 0.4 < _path_at(keys, 3)[1] < _path_at(keys, 4)[1] < 0.6


def test_new_keys_replace_the_old_animation(run, engine, project):
    p, a, _ = project
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 4}, {"op": "zoom", "clip": "$0", "to": 1.4}, {"op": "keyframe", "clip": "$0", "field": "scale", "keys": [[0, 1], [2, 1.2]]}])
    c = clips(engine, p)[r.data["results"][0]["clip"]]
    assert [k["t"] for k in c.transform.scale["kf"]] == [0, 2] and r.data["results"][2]["replaced"] >= 2
    run("edit", project=p, ops=[{"op": "keyframe", "clip": c.id, "field": "scale", "t": 3, "v": 1.5}])
    assert [k["t"] for k in clips(engine, p)[c.id].transform.scale["kf"]] == [0, 2, 3]


def test_starts_stay_on_exact_frames(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0.1, "src_out": 0.1 + (17 + i) / 30} for i in range(12)])
    fps = engine.store(p).doc.seq().fps
    for c in clips(engine, p).values():
        assert c.start == round(round(c.start * fps) / fps, 6)


def test_set_start_and_duration_work(run, engine, project):
    p, _, _ = project
    r = run("edit", project=p, ops=[{"op": "add", "text": "Hi", "at": 1, "duration": 2}, {"op": "set", "clip": "$0", "start": 3, "duration": 1.5}])
    c = clips(engine, p)[r.data["results"][0]["clip"]]
    assert (c.start, c.duration) == (3, 1.5)


def test_words_agents_reach_for(run, engine, project):
    p, a, _ = project
    r = run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_out": 3}, {"op": "add_track", "kind": "audio", "name": "VO"},
        {"op": "title", "template": "hook_box", "at": 0, "duration": 2, "text": "Hello there", "position": ["50%", "30%"]},
    ])  # fmt: skip
    assert r.data["ok"]
    with pytest.raises(UserError, match="empty"):
        run("edit", project=p, ops=[{"op": "add_effect", "effect": "vignette", "clip": []}])


def test_effects_do_not_outlast_the_picture(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "sound", "name": "shockwave", "at": 2.4}])
    assert engine.store(p).doc.seq().end() == pytest.approx(3)
    run("edit", project=p, ops=[{"op": "sound", "name": "shockwave", "at": 2.4, "past_end": True}])
    assert engine.store(p).doc.seq().end() > 3.2


@pytest.fixture
def spoken_project(run, engine, project):
    from framewright.core import transcript as tx

    p, a, _ = project
    said = "why are you freaked out by my robot hand it is fine of death".split()
    ws = [{"t0": 0.2 + i * 0.3, "t1": 0.45 + i * 0.3, "text": w} for i, w in enumerate(said)]
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": ws, "text": " ".join(said)})
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 6}])
    return p, a


def pages(engine, p):
    from framewright.library.captions import pages_for

    d = engine.store(p).doc
    c = next(c for t in d.seq().tracks for c in t.clips if c.kind == "captions")
    return pages_for(d, d.seq(), c)[0]


def test_transcript_edits_happen_once_and_can_add_words(run, engine, spoken_project):
    from framewright.core import transcript as tx

    p, a = spoken_project
    assert run("transcript_edit", project=p, asset=a, replace={"of death": "of death!"}).data["changed"] == {"of death": 1}
    assert run("transcript_edit", project=p, asset=a, replace={"of death!": "of death!"}).data["changed"] == {"of death!": 1}
    run("transcript_edit", project=p, asset=a, insert=[[5.0, 5.8, "we're done"]])
    ws = tx.load(engine.store(p).doc, a)["words"]
    assert [w["text"] for w in ws[-4:]] == ["of", "death!", "we're", "done"] and ws[-1]["t1"] == pytest.approx(5.8)


def test_caption_phrases_and_page_breaks(run, engine, spoken_project):
    p, _ = spoken_project
    r = run("edit", project=p, ops=[{"op": "captions", "style": "hormozi", "keywords": ["robot hand", "banana split"], "keep": ["robot hand", "of death"], "breaks": [1.1]}])
    assert "banana split" in str(r.data["warnings"]) and "robot hand" not in str(r.data["warnings"])
    ps = [[w.text for w in q.words] for q in pages(engine, p)]
    assert any(q[-2:] == ["robot", "hand"] or q[:2] == ["robot", "hand"] for q in ps) and any("of" in q and "death" in q for q in ps)
    assert any(q[0] == "freaked" for q in ps)  # the word that starts at 1.1 s
    assert [w.text for q in pages(engine, p) for w in q.words if w.emph] == ["robot", "hand"]


def test_sound_edits_do_not_render_the_picture_again(run, engine, spoken_project, tmp_path):
    p, a = spoken_project
    run("edit", project=p, ops=[{"op": "captions", "style": "clean"}])
    n = run("export", project=p, preset="h264_fast", path=str(tmp_path / "a.mp4"), wait=300).data["frames_rendered"]
    assert n == 180
    run("edit", project=p, ops=[{"op": "set", "clip": "track:v1", "gain_db": -6}, {"op": "sound", "name": "whoosh_fast", "at": 1}, {"op": "replace_audio", "clip": "track:v1", "asset": a}])
    r = run("export", project=p, preset="h264_fast", path=str(tmp_path / "b.mp4"), wait=300).data
    assert r.get("frames_rendered", 0) == 0
    run("transcript_edit", project=p, asset=a, replace={"why": "how"})
    r = run("export", project=p, preset="h264_fast", path=str(tmp_path / "c.mp4"), wait=300).data
    assert 0 < r["frames_rendered"] < n  # only where the word is on screen


def test_catalogue_answers_instead_of_refusing(run):
    assert "Orbitron" in str(run("catalog", kind="fonts", query="futuristic", limit=30).data)
    r = run("catalog", kind="luts", preview=True)
    assert r.images and "first" in r.data["pictures_show"]
    m = run("catalog", kind="models").data
    assert 5 < m["total"] < 40 and all("used_by" in x for x in m["items"])
    assert all(x.get("desc") for x in run("catalog", kind="music_styles").data["items"])


def test_slow_tools_can_be_limited_to_the_timeline(run, project, monkeypatch):
    p, a, _ = project
    with pytest.raises(UserError, match="not on any timeline"):
        run("media_tool", project=p, tool="denoise_video", asset=a, used_only=True)
    with pytest.raises(UserError, match="whole asset"):
        run("media_tool", project=p, tool="loudness", asset=a, used_only=True)


# ---------------------------------------------------------------- second session: explainer, thumbnail, photo batch


def test_caption_height_in_pixels_percent_or_fraction(run, engine, spoken_project):
    p, _ = spoken_project
    h = engine.store(p).doc.seq().height
    got = []
    for y in (0.8, 0.8 * h, "80%"):
        run("edit", project=p, ops=[{"op": "captions", "style": "clean", "overrides": {"y": y}}])
        a = engine.frames(engine.store(p).doc, None, [1.0], 320, {c.id for c in clips(engine, p).values() if c.kind == "captions"}, transparent=True)[0]
        got.append(a[..., 3].any(1).nonzero()[0].mean() / a.shape[0])
    assert got[0] == pytest.approx(0.8, abs=0.06) and got[1] == pytest.approx(got[0], abs=0.01) and got[2] == pytest.approx(got[0], abs=0.01)


def test_caption_styles_explain_their_units(run):
    d = run("catalog", kind="caption_styles", id="clean").data
    assert "px" in str(d["units"]) and d["other_fields_with_defaults"]


PAGE = """<style>div{position:absolute;font:700 60px Arial;color:#fff}</style>
<div style="left:-120px;top:20px">Cut off at the left</div><div style="left:40px;top:100px">First line here</div>
<div style="left:60px;top:105px">Second line here</div><div style="left:40px;top:300px;font-size:5px">tiny print</div><div style="left:40px;top:200px;opacity:0">hidden</div>"""


def test_html_clips_can_be_patched_and_checked(run, engine):
    p = run("project_create", name="page", format="640x360", fps=30).data["project"]
    r = run("edit", project=p, ops=[{"op": "add", "html": PAGE + "<!--" + "x" * 3000 + "-->", "at": 0, "duration": 2}])
    c = r.data["results"]["clip"]
    assert "characters" in run("project_get", project=p, clip=c).data["html"]["html"] and len(run("project_get", project=p, clip=c, detail="json").data["html"]["html"]) > 3000
    said = " ".join(i["what"] for i in run("check", project=p).data["issues"])
    assert "Cut off at the left" in said and "on top of each other" in said and "tiny print" in said and "hidden" not in said
    run("edit", project=p, ops=[{"op": "edit_html", "clip": c, "replace": {"left:-120px": "left:40px", "top:105px": "top:240px", "font-size:5px": "font-size:30px"}}])
    assert not [i for i in run("check", project=p).data["issues"] if "Page text" in i["what"]]
    with pytest.raises(UserError, match="occurs 0 times"):
        run("edit", project=p, ops=[{"op": "edit_html", "clip": c, "replace": {"nope": "x"}}])


def test_contact_sheet_stays_out_of_the_footage_folder(run, media, tmp_path):
    v = tmp_path / "v.mp4"
    shutil.copy(media["v30"], v)
    r = run("quick", action="contact_sheet", input=str(v))
    assert [f.name for f in tmp_path.iterdir()] == ["v.mp4"] and r.images


def test_previews_use_a_real_picture():
    from framewright.dev.sheet import ROOT, sample

    assert (ROOT / "assets/preview/photo.jpg").exists() and sample("photo", 160, 90).std() > 0.1


def test_single_clip_ops_take_selectors(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}, {"op": "add", "asset": a, "src_in": 4, "src_out": 7}, {"op": "add", "text": "Hi", "at": 0, "duration": 4}])
    run("edit", project=p, ops=[{"op": "trim", "clip": "at:3,track:v1", "duration": 1}, {"op": "keyframe", "clip": "kind:text", "field": "opacity", "keys": [[0, 0], [1, 1]]}])
    assert engine.store(p).doc.seq().tracks[0].clips[1].duration == pytest.approx(1)
    with pytest.raises(UserError, match="matches 2 clips"):
        run("edit", project=p, ops=[{"op": "trim", "clip": "at:1", "duration": 1}])


def test_undo_says_what_it_undid(run, project):
    p, a, _ = project
    c = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}]).data["results"]["clip"]
    d = run("project_history", project=p, action="undo").data
    assert d["changes"] == {"removed": [c]} or c in str(d["changes"])
    assert "timeline" not in d and d["duration"] == 0
    assert c in str(run("project_history", project=p, action="redo").data["changes"])


def test_check_can_hand_back_a_job(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}])
    d = run("check", project=p, wait=0).data
    assert "job" in d
    assert "verdict" in str(run("jobs", action="wait", job=d["job"], seconds=120).data)


def test_check_does_not_wait_for_slow_tools(run, engine, project):
    import threading

    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}])
    stop = threading.Event()
    slow = [engine.submit("slow", "slow", lambda j: stop.wait(60)) for _ in range(6)]
    try:
        assert "verdict" in run("check", project=p, wait=50).data
    finally:
        stop.set()
        for j in slow:
            j.done.wait(10)


def test_the_very_end_shows_the_last_frame(run, engine):
    for fps, dur in ((10, 1), (24, 1), (25, 1.2), (30, 1), (30, 1.1), (29.97, 2)):
        p = run("project_create", name="end", format="160x90", fps=fps).data["project"]
        run("edit", project=p, ops=[{"op": "add", "color": "#FFFFFF", "at": 0, "duration": dur}])
        d = engine.store(p).doc
        for t in (d.seq().end(), 99.0, d.seq().end() - 0.001):
            assert engine.frames(d, None, [t], 160)[0][45, 80, 0] > 250, (fps, dur, t)


# ---------------------------------------------------------------- found by the audits against Adobe, Resolve and CapCut


@pytest.mark.parametrize("fields", [
    {"anim_in": {"type": "zzz_nothing"}}, {"anim_loop": {"type": "zzz"}}, {"transition_in": {"type": "zzz"}}, {"effects": [{"type": "zzz"}]}, {"blend": "zzz"}, {"audio.fx": [{"type": "zzz"}]},
])  # fmt: skip
def test_unknown_names_are_never_saved(run, engine, project, fields):
    p, a, _ = project
    c = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}]).data["results"]["clip"]
    rev = engine.store(p).rev
    with pytest.raises(UserError, match="zzz"):
        run("edit", project=p, ops=[{"op": "set", "clip": c, "values": fields}])
    assert engine.store(p).rev == rev and run("view", project=p, times=[1]).images


def test_two_languages_at_once(run, engine, spoken_project):
    from framewright.core import transcript as tx

    p, a = spoken_project
    d = engine.store(p).doc
    tx.save(d, a, {"lang": "ro", "words": [{"t0": 0.2, "t1": 1.5, "text": "De ce"}, {"t0": 1.6, "t1": 4.0, "text": "te sperii"}]}, "ro")
    run("edit", project=p, ops=[{"op": "captions", "style": "clean"}])
    r = run("edit", project=p, ops=[{"op": "captions", "style": "clean", "lang": "ro", "track": "Romanian"}]).data
    caps = [c for c in clips(engine, p).values() if c.kind == "captions"]
    assert r["results"]["clip"] and {c.captions.lang for c in caps} == {None, "ro"}
    run("edit", project=p, ops=[{"op": "captions", "style": "netflix", "lang": "ro", "track": "Romanian"}])  # restyles its own set only
    assert sorted(c.captions.style for c in clips(engine, p).values() if c.kind == "captions") == ["clean", "netflix"]
    rows = []
    for c in caps:
        f = engine.frames(engine.store(p).doc, None, [1.2], 320, {c.id}, transparent=True)[0][..., 3]
        rows.append(set(f.max(1).nonzero()[0]))
    assert rows[0] and rows[1] and not rows[0] & rows[1]


def test_volume_automation_stays_on_its_sound(run, engine, project):
    """Trimming the start of a picture moves the start of its linked sound; a volume dip must stay on the word it was made for."""
    p, a, _ = project
    v1, _, s1, _ = pair(run, engine, p, a)
    run("edit", project=p, ops=[{"op": "keyframe", "clip": s1, "field": "gain_db", "keys": [[1.5, 0], [2.0, -20]]}])
    src = lambda c: [round(c.src_in + k["t"] * c.retime.speed, 3) for k in c.audio.gain_db["kf"]]  # noqa: E731
    before = src(clips(engine, p)[s1])
    run("edit", project=p, ops=[{"op": "trim", "clip": v1, "start": 0.5}])
    assert src(clips(engine, p)[s1]) == pytest.approx(before, abs=0.01)
    run("edit", project=p, ops=[{"op": "speed", "clip": v1, "speed": 2}])
    assert src(clips(engine, p)[s1]) == pytest.approx(before, abs=0.02)


def test_a_corrected_transcript_reaches_the_highlights(run, engine, project):
    from framewright.core import transcript as tx

    p, a, _ = project
    line = "Why do nine out of ten people quit in the first week? Because nobody told them the truth about it."
    ws = [{"t0": round(0.3 + i * 0.28, 2), "t1": round(0.55 + i * 0.28, 2), "text": w} for i, w in enumerate(line.split())]
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": ws, "text": line})
    go = lambda: str(run("media_tool", project=p, tool="find_highlights", asset=a, params={"count": 1, "min_length": 2, "max_length": 9}, wait=120).data)  # noqa: E731
    assert "quit" in go()
    run("transcript_edit", project=p, asset=a, replace={"quit": "resign"})
    assert "resign" in go()


# --- third outside session: demo, audiogram, personalised videos, photo shoot


def test_only_the_sound_of_a_video(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add_track", "type": "audio", "id": "talk"}, {"op": "add", "asset": a, "track": "talk", "src_out": 2}])
    c = next(t for t in engine.store(p).doc.seq().tracks if t.id == "talk").clips[0]
    assert c.kind == "audio" and c.duration == pytest.approx(2)


def test_fit_true_shrinks_text(run, engine, project):
    p, _, _ = project
    run("edit", project=p, ops=[{"op": "add", "text": "A long line of words", "at": 0, "duration": 1, "fit": True, "max_width": 200}])
    c = next(c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.kind == "text")
    assert c.text.fit is True and c.fit == "contain"


def test_an_empty_timeline_says_so(run):
    p = run("project_create", name="nothing yet", format="320x180", fps=30).data["project"]
    with pytest.raises(UserError, match="Nothing on the timeline yet"):
        run("listen", project=p)


def test_remap_and_length_in_one_go(run, engine, project):
    p, a, _ = project
    c = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 1}]).data["results"]["clip"]
    r = run("edit", project=p, ops=[{"op": "set", "clip": c, "duration": 4, "retime.remap": {"kf": [[0, 0], [1, 1], [3, 1], [4, 2]]}}]).data
    q = engine.store(p).doc.seq().find(c)[1]
    assert q.duration == pytest.approx(4) and "only 0.00s" not in str(r)


def test_short_music_plays_almost_to_its_end():
    from framewright.audio.music import STYLES, compose

    ends = {s: compose(s, 5.0)[1]["last_hit"] for s in STYLES}
    assert min(ends.values()) >= 2.4 and sum(e > 4 for e in ends.values()) > len(ends) * 0.6, ends


def test_labels_stand_beside_the_pictures():
    import numpy as np

    from framewright.server import visual as vis

    a = np.zeros((90, 160, 4), np.uint8)
    a[..., 1], a[..., 3] = 200, 255
    s = vis.sheet([a, a], ["one", "two"], cols=2)
    assert (s[..., 1] == 200).sum() >= 2 * 90 * 160 and s.shape[0] > 90


def test_a_template_can_be_poured_again(run, engine, project):
    p, a, b = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 1, "name": "shot"}, {"op": "add", "text": "Hi", "name": "line", "at": 0, "duration": 1}, {"op": "save_template", "name": "pour"}])
    rows = [{"name": "Ana", "shot": a, "line": "Hi Ana"}, {"name": "Dan", "shot": b, "line": "Hi Dan"}]
    for _ in range(2):
        r = run("edit", project=p, ops=[{"op": "apply_template", "name": "pour", "rows": rows, "replace": True}]).data["results"]
        assert r["sequences"] == ["ana", "dan"]
    assert set(engine.store(p).doc.sequences) == {"main", "ana", "dan"}
    run("edit", project=p, ops=[{"op": "remove_template", "name": "pour"}])
