"""Footage keeps its movement, its sharpness and its colours: the timeline takes its rate from it, and check says what would spoil it."""

import json
import subprocess

import pytest

from conftest import frames_of, make_video
from framewright.core.paths import ffprobe
from framewright.core.timecode import timeline_rate


@pytest.mark.parametrize(
    ("src", "want"),
    [(24, 24), (23.976, 24000 / 1001), (25, 25), (30, 30), (29.97, 30), (29.98, 30), (48, 24), (50, 25), (60, 30), (120, 30), (12, 24), (57.3, 30), (0, 30)],
)
def test_the_rate_that_plays_footage_evenly(src, want):
    assert timeline_rate(src) == pytest.approx(want, abs=1e-6)


@pytest.fixture
def make(run, request):
    def go(*paths, **k):
        p = run("project_create", name=request.node.name[:40], format="320x180", **k).data
        ids = [s.split()[0] for s in run("media_import", project=p["project"], paths=[str(x) for x in paths]).data["assets"]]
        return p["project"], ids

    return go


def said(run, p, **k):
    return " | ".join(f"{i['level']}: {i['what']} -> {i.get('fix', '')}" for i in run("check", project=p, **k).data["issues"])


def test_a_project_without_a_rate_takes_it_from_the_first_footage(run, engine, media, make, tmp_path):
    p, (film, phone) = make(media["v24"], media["v30"])
    seq = engine.store(p).doc.seq(None)
    assert seq.fps == 30 and not seq.own_rate
    title = {"op": "add", "text": "Hello", "at": 0, "duration": 1.1, "size": 20}
    r = run("edit", project=p, ops=[title, {"op": "add", "asset": film, "track": "v1", "at": 0, "src_in": 0, "src_out": 2}, {"op": "add", "asset": phone, "track": "v1", "src_in": 0, "src_out": 1}]).data
    seq = engine.store(p).doc.seq(None)
    assert seq.fps == 24 and seq.own_rate and "24 fps" in json.dumps(r["warnings"]) and "own_rate" not in json.dumps(r["changes"])
    for c in (c for t in seq.tracks for c in t.clips):  # what was there before is on whole frames of the new rate
        assert c.start * 24 == pytest.approx(round(c.start * 24), abs=1e-3) and c.duration * 24 == pytest.approx(round(c.duration * 24), abs=1e-3)
    run("edit", project=p, ops=[{"op": "remove", "clip": "kind:text"}])
    out = run("export", project=p, path=str(tmp_path / "x.mp4"), options={"crf": 10}).data
    assert frames_of(out["path"])[:48] == list(range(48))


def test_footage_at_the_usual_rate_changes_nothing(run, engine, media, make):
    p, (phone, film) = make(media["v30"], media["v24"])
    r = run("edit", project=p, ops=[{"op": "add", "asset": phone, "src_in": 0, "src_out": 1}, {"op": "add", "asset": film, "src_in": 0, "src_out": 1}]).data
    assert engine.store(p).doc.seq(None).fps == 30 and "fps" not in json.dumps(r.get("warnings", []))


def test_a_chosen_rate_stays(run, engine, media, make):
    p, (film,) = make(media["v24"], fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": film}])
    assert engine.store(p).doc.seq(None).fps == 30
    p, (film,) = make(media["v24"])
    run("edit", project=p, ops=[{"op": "set_sequence", "fps": 30}, {"op": "add", "asset": film}])
    assert engine.store(p).doc.seq(None).fps == 30


def test_check_says_when_the_rate_makes_footage_stutter(run, media, make):
    p, (film, phone) = make(media["v24"], media["v30"], fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": film, "src_in": 0, "src_out": 2}, {"op": "add", "asset": film, "src_in": 3, "src_out": 4}, {"op": "add", "asset": phone, "src_in": 0, "src_out": 1}])
    s = said(run, p)
    assert s.count("stutters") == 1 and "warning: v24.mov has 24 fps and the timeline 30: one frame in 5 is shown twice" in s and "interpolate_frames with fps=30" in s
    run("edit", project=p, ops=[{"op": "set_sequence", "fps": 24}])
    s = said(run, p)
    assert s.count("stutters") == 1 and "v30.mov has 30 fps and the timeline 24: one frame in 5 is left out" in s


def test_check_is_silent_about_rates_that_fit(run, media, make, tmp_path):
    fast = make_video(tmp_path / "v60.mov", "60", 2)
    p, ids = make(media["v2997"], media["v30"], fast, fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 1} for a in ids] + [{"op": "add", "asset": ids[1], "src_in": 2, "src_out": 4}, {"op": "speed", "clip": "$3", "speed": 1.1}])
    assert "stutters" not in said(run, p)
    run("edit", project=p, ops=[{"op": "set_sequence", "fps": 24}, {"op": "remove", "clip": f"asset:{ids[0]}"}, {"op": "remove", "clip": f"asset:{ids[1]}"}])
    assert "stutters" not in said(run, p)  # 60 frames a second leave a fresh one for every frame of 24


def test_check_says_early_that_small_footage_gets_soft(run, engine, media, make):
    p, (a,) = make(media["v30"], fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 2}, {"op": "add", "asset": a, "src_in": 4, "src_out": 6}])
    assert "look soft" not in said(run, p)
    run("edit", project=p, ops=[{"op": "set", "clip": "last", "scale": {"from": 1.0, "to": 1.6}}])
    assert "info: v30.mov is enlarged 1.6x and will look soft" in said(run, p)  # a push in for a moment
    run("edit", project=p, ops=[{"op": "set", "clip": "last", "scale": 1}, {"op": "resize", "width": 480, "height": 270}])
    s = said(run, p)
    assert s.count("look soft") == 1 and "warning: v30.mov is enlarged 1.5x and will look soft -> use media_tool upscale" in s


def test_a_size_in_pixels_is_an_enlargement_too(run, media, make):
    p, (a,) = make(media["v30"], fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 2, "size": [480, 270], "fit": "cover"}])
    assert "warning: v30.mov is enlarged 1.5x and will look soft" in said(run, p)
    for small in ([160, 90], [160, None], {"from": [100, 60], "to": [160, 90]}):
        run("edit", project=p, ops=[{"op": "set", "clip": "last", "size": small, "scale": 1.6}])
        assert "look soft" not in said(run, p)
    run("edit", project=p, ops=[{"op": "set", "clip": "last", "size": [480, None], "scale": 1}])
    assert "warning: v30.mov is enlarged 1.5x" in said(run, p)


def colours(path):
    ask = [ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space,color_transfer,color_primaries", "-of", "json", str(path)]
    s = json.loads(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)["streams"][0]
    return s.get("color_space"), s.get("color_transfer"), s.get("color_primaries")


@pytest.mark.parametrize(
    ("preset", "ext", "want"),
    [
        ("h264", "mp4", ("bt709", "bt709", "bt709")), ("h264_fast", "mp4", ("bt709", "bt709", "bt709")), ("hevc", "mp4", ("bt709", "bt709", "bt709")),
        ("hevc_hq", "mp4", ("bt709", "bt709", "bt709")), ("av1", "mp4", ("bt709", "bt709", "bt709")), ("prores", "mov", ("bt709", "bt709", "bt709")),
        ("webm", "webm", ("bt709", "bt709", "bt709")), ("webm_alpha", "webm", ("bt709", "bt709", "bt709")), ("prores_4444", "mov", ("bt709", "bt709", "bt709")),
        ("hdr10", "mp4", ("bt2020nc", "smpte2084", "bt2020")), ("hlg", "mp4", ("bt2020nc", "arib-std-b67", "bt2020")),
    ],
)  # fmt: skip
def test_the_file_says_which_colours_it_holds(run, media, make, tmp_path, preset, ext, want):
    p, (a,) = make(media["v30"], fps=30)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0, "src_out": 0.4}])
    out = run("export", project=p, path=str(tmp_path / f"c.{ext}"), preset=preset).data
    assert colours(out["path"]) == want
