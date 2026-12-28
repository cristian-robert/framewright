"""What a trial with real material turned up, each as it was found."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg


@pytest.mark.parametrize(("pix", "rng", "matrix"), [("yuvj420p", "pc", "bt709"), ("yuv420p", "tv", "bt709"), ("yuvj420p", "pc", "smpte170m"), ("yuv420p", "tv", "smpte170m")])
def test_processed_copies_keep_their_colours(tmp_path, pix, rng, matrix):
    from framewright.ai._vision_io import Sink, Source
    from framewright.media.probe import probe
    from framewright.media.shown import bare

    w, h, cols = 640, 360, [(255, 255, 255), (0, 0, 0), (124, 58, 237), (230, 40, 40), (20, 180, 90), (128, 128, 128)]
    a = np.zeros((h, w, 3), np.uint8)
    for i, c in enumerate(cols):
        a[:, i * w // 6 : (i + 1) * w // 6] = c
    subprocess.run(
        [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-vf", f"scale=out_color_matrix={matrix}:out_range={rng}", "-pix_fmt", pix,
         "-colorspace", matrix, "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", rng, "-crf", "4", str(tmp_path / "in.mp4")],
        input=a.tobytes() * 6, check=True,
    )  # fmt: skip
    src = Source(bare(probe(tmp_path / "in.mp4"), "a test"))
    with Sink(str(tmp_path / "out.mov"), src) as out:
        for f in src.frames(0, None):
            out.write(f.img, f.pts, f.dur)
    look = lambda p: Source(bare(probe(p), "a test")).one(0.3, "rgb24")[h // 2, [(2 * i + 1) * w // 12 for i in range(6)]].astype(int)  # noqa: E731
    assert np.abs(look(tmp_path / "in.mp4") - cols).max() <= 3 and np.abs(look(tmp_path / "out.mov") - cols).max() <= 4


def test_returned_pictures_do_not_overwrite_earlier_ones(tmp_path, monkeypatch, capsys):
    from framewright import cli
    from framewright.server import client

    monkeypatch.setattr(client, "ensure", lambda: None)
    monkeypatch.setattr(client, "call", lambda tool, args: {"ok": True, "content": [{"type": "image", "mimeType": "image/jpeg", "data": "QUJD"}] * 2})
    for _ in range(2):
        monkeypatch.setattr(sys, "argv", ["framewright", "call", "media_view", "{}", "--images", str(tmp_path)])
        with pytest.raises(SystemExit):
            cli.main()
    assert sorted(os.listdir(tmp_path)) == [f"media_view-{i}.jpg" for i in range(4)] and capsys.readouterr().out.count("[picture]") == 4


def test_a_local_page_given_as_url(run, engine, project, tmp_path):
    p = project[0]
    (tmp_path / "x.html").write_text("<body style='background:#f00'></body>")
    run("edit", project=p, ops=[{"op": "add", "html": {"url": str(tmp_path / "x.html")}, "at": 0, "duration": 0.2}])
    assert engine.store(p).doc.seq().tracks[0].clips[0].html.path == str(tmp_path / "x.html")
    r, g, b = engine.frames(engine.store(p).doc, "main", [0.1], 320)[0][90, 160, :3]
    assert r > 240 and g < 10 and b < 10
    for bad, why in (("/no/such/page.html", "No file"), ("x.html", "not an address")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "add", "html": {"url": bad}, "at": 0, "duration": 1}])


def test_a_copy_of_a_project_keeps_its_snapshots(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2}])
    run("project_history", project=p, action="snapshot", name="two seconds")
    run("edit", project=p, ops=[{"op": "remove", "clip": "all"}])
    n = run("project_history", project=p, action="duplicate", name="copy of it").data
    assert n["snapshots"] == ["two-seconds"]
    run("project_history", project=n["project"], action="restore", name="two seconds")
    copy = engine.store(n["project"]).doc
    assert copy.seq().end() == 2 and copy.id == n["project"] != p and copy.name == "copy of it" and engine.store(p).doc.seq().end() == 0


def test_a_clip_is_read_by_its_name(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 2, "name": "hero"}])
    assert run("project_get", project=p, clip="hero").data["name"] == "hero"
    with pytest.raises(UserError, match="No clip 'hero2'"):
        run("project_get", project=p, clip="hero2")


def test_the_catalogue_can_be_searched_without_knowing_the_kind(run):
    r = run("catalog", query="film grain").data["found"]
    assert any("film_grain" in x for x in r["effects"])
    assert run("catalog", id="detect_cursor").data["params"] is not None
    assert run("catalog").data["kinds"]["effects"] > 300
    with pytest.raises(UserError, match="Nothing matches"):
        run("catalog", query="zzqqx")


def test_help_shows_what_an_operation_takes():
    from framewright.server.guide import get

    line = next(x for x in get("ops full").splitlines() if x.startswith("- trim("))
    assert line.startswith("- trim(clip, start?, end?, duration?, src_in?, src_out?, ripple?): Change")


def test_near_names_of_a_search_word():
    from framewright.ai.registry import check_params, get

    assert check_params(get("find_text"), {"text": "Publish"})["query"] == "Publish"
    assert json.dumps(check_params(get("find_text"), {"query": "Publish"})) == json.dumps(check_params(get("find_text"), {"text": "Publish"}))
