"""The exported file, decoded again, shows exactly the source frames and sounds the timeline says."""

import pytest
from conftest import frames_of, ticks_of

from framewright.core.errors import UserError


def test_cuts_are_frame_exact_and_in_sync(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_in": 1.5, "src_out": 3.5},
        {"op": "add", "asset": a, "src_in": 7.0, "src_out": 8.0},
        {"op": "add", "asset": a, "src_in": 0.5, "src_out": 2.5},
    ])  # fmt: skip
    r = run("export", project=p, path=str(tmp_path / "x.mp4"), options={"crf": 10}).data
    assert r["duration"] == pytest.approx(5.0, abs=0.03)
    want = [*range(45, 105), *range(210, 240), *range(15, 75)]
    assert frames_of(r["path"]) == want
    # source ticks at whole seconds: 2, 3 | 7 | 1, 2 -> timeline 0.5, 1.5, 2.0, 3.5, 4.5
    got = ticks_of(r["path"])
    assert len(got) == 5
    for g, w in zip(got, [0.5, 1.5, 2.0, 3.5, 4.5]):
        assert g == pytest.approx(w, abs=0.004)


def test_cached_reexport_only_renders_what_changed(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    one = run("export", project=p, path=str(tmp_path / "a.mp4"), options={"crf": 11}).data
    assert one["frames_rendered"] == 300
    run("edit", project=p, ops=[{"op": "add", "shape": "rect", "at": 9, "duration": 0.5}])
    two = run("export", project=p, path=str(tmp_path / "b.mp4"), options={"crf": 11}).data
    assert 0 < two["frames_rendered"] <= 60
    assert frames_of(two["path"])[:240] == list(range(240))


def test_speed_reverse_freeze(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "src_in": 0, "src_out": 2}, {"op": "speed", "clip": "$0", "speed": 2},
        {"op": "add", "asset": a, "src_in": 4, "src_out": 5}, {"op": "reverse", "clip": "$2"},
        {"op": "add", "asset": a, "src_in": 6, "src_out": 7}, {"op": "freeze_frame", "clip": "$4", "at": 2.5, "duration": 0.5},
    ])  # fmt: skip
    r = run("export", project=p, path=str(tmp_path / "s.mp4"), options={"crf": 10}).data
    f = frames_of(r["path"])
    assert f[:30] == list(range(0, 60, 2))
    assert f[30:60] == list(range(149, 119, -1))
    assert f[60:75] == list(range(180, 195))
    assert f[75:90] == [195] * 15
    assert f[90:105] == list(range(195, 210))


def test_ntsc_and_mixed_rates(run, media, tmp_path):
    p = run("project_create", name="ntsc", format="320x180", fps=29.97).data["project"]
    ids = [s.split()[0] for s in run("media_import", project=p, paths=[str(media["v2997"]), str(media["v24"])]).data["assets"]]
    run("edit", project=p, ops=[{"op": "add", "asset": ids[0], "src_in": 1, "src_out": 4}, {"op": "add", "asset": ids[1], "src_in": 0, "src_out": 2}])
    r = run("export", project=p, path=str(tmp_path / "n.mp4"), options={"crf": 10}).data
    f = frames_of(r["path"])
    assert f[:90] == list(range(30, 120))
    # 24 fps material on a 29.97 timeline: every source frame appears, in order, none skipped
    tail = f[90:]
    assert sorted(set(tail)) == list(range(0, 48)) and tail == sorted(tail)


def test_transition_uses_handles_and_keeps_length(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 1, "src_out": 3}, {"op": "add", "asset": a, "src_in": 5, "src_out": 7}, {"op": "transition", "clip": "$1", "type": "crossfade", "duration": 0.4}])
    r = run("export", project=p, path=str(tmp_path / "t.mp4"), options={"crf": 10}).data
    f = frames_of(r["path"])
    assert len(f) == 120
    assert f[:54] == list(range(30, 84)) and f[66:] == list(range(156, 210))


def test_export_range_and_formats(run, project, tmp_path):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    r = run("export", project=p, path=str(tmp_path / "r.mov"), preset="prores", range=[2, 3]).data
    assert frames_of(r["path"]) == list(range(60, 90))
    assert "prores" in r["video"]
    g = run("export", project=p, path=str(tmp_path / "g.gif"), preset="gif", range=[0, 1]).data
    assert "gif" in g["video"]
    w = run("export", project=p, path=str(tmp_path / "w.wav"), preset="wav", range=[0, 2]).data
    assert w["duration"] == pytest.approx(2.0, abs=0.001)


def test_empty_sequence_is_an_error(run):
    p = run("project_create", name="empty").data["project"]
    with pytest.raises(UserError, match="empty"):
        run("export", project=p)


@pytest.mark.parametrize("preset", ["h264", "h264_fast", "hevc", "hevc_hq", "av1", "prores", "prores_4444", "dnxhr", "webm", "webm_alpha", "hlg", "hdr10"])
def test_every_codec_carries_the_picture(run, project, tmp_path, preset):
    """Right frames in the right order, and the right brightness and colour, in every delivery codec."""
    import subprocess

    import numpy as np

    from framewright.core.paths import ffmpeg

    p, a, _ = project
    w, h = (320, 180) if preset != "dnxhr" else (1280, 720)
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "add", "color": "#C04020", "at": 0, "duration": 0.5, "track": "v2", "size": [320, 30], "y": 165}])
    r = run("export", project=p, path=str(tmp_path / "c"), preset=preset, range=[0, 0.5], options={"width": w, "height": h}).data
    f = frames_of(r["path"])
    assert f == list(range(0, 15))
    if preset in ("hlg", "hdr10"):
        return
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", r["path"], "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    px = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    band = px[int(h * 0.9) : int(h * 0.96), int(w * 0.1) : int(w * 0.9)].reshape(-1, 3).mean(0)
    assert np.abs(band - np.array([0xC0, 0x40, 0x20])).max() < 5, band


def test_export_renders_the_sequence_that_was_asked_for(run, engine, project):
    """A sequence that is not the active one: its own picture, to its own end."""
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "color": "#FF0000", "duration": 5}])
    run("edit", project=p, ops=[{"op": "add_sequence", "name": "Other", "id": "other", "activate": True}])
    run("edit", project=p, sequence="other", ops=[{"op": "add", "color": "#0000FF", "duration": 2}])
    r = run("export", project=p, sequence="main", preset="h264_fast", wait=300).data
    assert r["sequence"] == "main" and "match the timeline" in r["picture_checked"]
    import av

    with av.open(r["path"]) as c:
        px = [f.to_ndarray(format="rgb24")[::40, ::40].reshape(-1, 3).mean(0) for f in c.decode(video=0)]
    assert len(px) == round(5 * engine.store(p).doc.seq("main").fps)
    assert all(q[0] > 200 and q[2] < 40 for q in px)
    del a


def test_a_wrong_picture_is_not_reported_as_success(run, engine, project, monkeypatch):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}])
    real = engine.frames
    monkeypatch.setattr(engine, "frames", lambda *k, **q: [255 - f for f in real(*k, **q)])
    with pytest.raises(UserError, match="does not match the timeline"):
        run("export", project=p, preset="h264_fast", wait=300)
