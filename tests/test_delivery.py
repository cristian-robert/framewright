"""Delivery: several versions at once, stems, broadcast files, subtitles per language."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from framewright.core import transcript as tx
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg


def test_several_versions_in_one_call(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}, {"op": "add_sequence", "name": "Vertical", "id": "vertical", "width": 180, "height": 320}])
    run("edit", project=p, sequence="vertical", ops=[{"op": "add", "asset": a, "src_out": 1}])
    r = run("export", project=p, sequence="main", path=str(tmp_path), wait=400, versions=[{"preset": "h264_fast"}, {"sequence": "vertical", "preset": "h264_fast", "options": {"crf": 20}}, {"preset": "gif", "range": [0, 1]}]).data["files"]
    assert [q["sequence"] for q in r] == ["main", "vertical", "main"] and all(Path(q["path"]).parent == tmp_path and Path(q["path"]).exists() for q in r)
    assert r[0]["duration"] == pytest.approx(2, abs=0.05) and r[1]["duration"] == pytest.approx(1, abs=0.05) and "180x320" in r[1]["video"]
    assert len(run("export", project=p, preset="h264_fast", versions="all", path=str(tmp_path / "all"), wait=400).data["files"]) == 2


def test_mistakes_in_a_queue_are_found_before_it_starts(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 1}])
    for versions, says in (([{"preset": "h264"}, {"preset": "nope"}], "nope"), ([{"preset": "h264"}, {"preset": "h264"}], "same file"), ([{"size": 3}], "no field size"), ([{}, {"sequence": "zz"}], "zz")):
        with pytest.raises(UserError, match=says):
            run("export", project=p, versions=versions, path=str(tmp_path), wait=60)
    assert not list(tmp_path.iterdir())


def test_stems_add_up_to_the_mix(run, project, tmp_path):
    p, a, b = project
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_out": 4}, {"op": "add_track", "type": "audio", "id": "mu", "bus": "music"}, {"op": "detach_audio", "clip": "$0"},
        {"op": "sound", "name": "whoosh_fast", "at": 1, "gain_db": -20}, {"op": "set_sequence", "loudness": -30},
    ])  # fmt: skip
    r = run("export", project=p, stems="bus", path=str(tmp_path / "s"), wait=200).data
    mix = run("export", project=p, preset="wav", path=str(tmp_path / "mix.wav"), wait=200).data
    parts = [sf.read(q["path"])[0] for q in r["stems"]]
    whole = sf.read(mix["path"])[0]
    assert len(parts) >= 2 and all(len(q) == len(whole) for q in parts)
    assert np.abs(np.sum(parts, axis=0) - whole).max() < 0.002
    assert len(run("export", project=p, stems="track", path=str(tmp_path / "t"), wait=200).data["stems"]) >= 2
    with pytest.raises(UserError, match="folder"):
        run("export", project=p, stems="bus", path=str(tmp_path / "x.wav"))
    del b


def test_mxf_for_broadcast(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 1}, {"op": "resize", "width": 1280, "height": 720}])
    r = run("export", project=p, preset="dnxhr_mxf", path=str(tmp_path / "x.mxf"), wait=300).data
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", r["path"]], capture_output=True, text=True).stderr
    assert "Input #0, mxf" in info and "dnxhd" in info and "pcm_s24le" in info and "match the timeline" in r["picture_checked"]


def test_subtitles_keep_their_languages_apart(run, engine, project, tmp_path):
    p, a, _ = project
    d = engine.store(p).doc
    tx.save(d, a, {"lang": "en", "words": [{"t0": 0.2, "t1": 0.9, "text": "Good"}, {"t0": 1.0, "t1": 1.8, "text": "morning"}]})
    tx.save(d, a, {"lang": "ro", "words": [{"t0": 0.2, "t1": 0.9, "text": "Bună"}, {"t0": 1.0, "t1": 1.8, "text": "dimineața"}]}, "ro")
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}, {"op": "captions", "style": "clean"}, {"op": "captions", "style": "clean", "lang": "ro", "track": "Romanian"}])
    for name, has, lacks in (("f.srt", "Good", "Bună"), ("f.ro.srt", "Bună", "Good"), ("f.ro.ttml", "dimineața", "morning")):
        r = run("interchange", project=p, action="export", path=str(tmp_path / name)).data
        s = (tmp_path / name).read_text()
        assert has in s and lacks not in s, (name, s, r)
    q = run("project_create", name="back", format="320x180", fps=30).data["project"]
    run("edit", project=q, ops=[{"op": "add", "color": "#000000", "duration": 3}])
    run("interchange", project=q, action="import", path=str(tmp_path / "f.ro.ttml"))
    back = [c.captions for t in engine.store(q).doc.seq().tracks for c in t.clips if c.kind == "captions"]
    assert back and "dimineața" in " ".join(w.text for w in [*back[0].words, *back[0].cues])
    r = run("export", project=p, preset="h264_fast", path=str(tmp_path / "s.mp4"), options={"subtitles": True}, wait=300).data
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", r["path"]], capture_output=True, text=True).stderr
    assert "(eng): Subtitle" in info and "(ron): Subtitle" in info
