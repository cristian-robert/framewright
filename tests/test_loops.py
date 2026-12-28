"""Loops without a seam, how the seam is measured, and the files for a landing page."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg, ffprobe
from framewright.render import landing
from framewright.render.loops import check_file, gray_frames, measure

W, H, N = 320, 180, 30


def film(path, seconds, draw):
    """A silent 30 fps video of draw(t) -> H x W x 3."""
    fr = np.stack([draw(i / N) for i in range(round(seconds * N))]).astype(np.uint8)
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(N), "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(path)], input=fr.tobytes(), check=True)
    return path


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def ball(cx, cy, back=60.0, r=22.0):
    d = np.clip(r - np.hypot(xx - cx, yy - cy), 0, 1)
    return np.dstack([back + xx * 0.2 + d * 150, back + d * 160, np.full_like(xx, back) + yy * 0.2])


def circle(t, period=3.0):
    a = 2 * np.pi * t / period
    return ball(160 + 80 * np.cos(a), 90 + 45 * np.sin(a))


def path(t):
    """Goes across once and never comes back."""
    return ball(30 + 34 * t, 50 + 9 * t, 40 + 14 * t)


@pytest.fixture
def add(run, project, tmp_path):
    p = project[0]

    def go(name, seconds, draw, **k):
        a = run("media_import", project=p, paths=[str(film(tmp_path / f"{name}.mp4", seconds, draw))]).data["assets"][0].split()[0]
        run("edit", project=p, ops=[{"op": "add", "asset": a, "track": "v1", "name": name, **k}])
        return a

    return p, go


def at(engine, p, ts, seq=None):
    return [f[..., :3].astype(np.float32) for f in engine.frames(engine.store(p).doc, seq, ts, W)]


def test_a_movement_that_repeats_is_cut_where_it_repeats(run, engine, add):
    p, go = add
    go("circle", 8, circle)
    r = run("edit", project=p, ops=[{"op": "make_loop"}]).data["results"]
    assert r["method"] == "cut" and len(r["clips"]) == 1 and (r["length"] % 3 < 0.07 or r["length"] % 3 > 2.93) and r["seam"]["seam"] == "not visible"
    end = r["length"]
    a, b, c = at(engine, p, [end - 1 / N, 0, 1 / N])
    assert np.abs(a - b).mean() < 1.4 * np.abs(b - c).mean() + 0.3


def test_a_shot_that_never_repeats_fades_into_what_was_before_its_start(run, engine, add):
    p, go = add
    a = go("path", 7, path)
    r = run("edit", project=p, ops=[{"op": "make_loop", "duration": 4, "blend": 0.5}]).data["results"]
    assert r["method"] in ("dissolve", "motion") and r["length"] == 4 and engine.store(p).doc.seq().end() == pytest.approx(4) and "differs" in r["why"]
    one, two = (engine.store(p).doc.seq().find(c)[1] for c in r["clips"])
    assert two.src_in == pytest.approx(one.src_in - 0.5, abs=1e-3) and two.end == pytest.approx(4)  # the last frame is the one before the first
    last, first, second = at(engine, p, [4 - 1 / N, 0, 1 / N])
    assert np.abs(last - first).mean() < 2 * np.abs(first - second).mean() + 0.5 and r["seam"]["seam"] == "not visible"
    assert run("check", project=p).data["facts"]["loop"]["seam"] == "not visible"
    del a


def test_a_small_shift_is_blended_along_the_movement():
    from framewright.ops.loops import _bends

    rng = np.random.default_rng(1)
    tex = np.kron(rng.integers(40, 220, (30, 48, 3)), np.ones((8, 8, 1))).astype(np.uint8)
    assert _bends(tex[20:200, 20:340], tex[26:206, 28:348])
    assert not _bends(tex[20:200, 20:340], np.ascontiguousarray(tex[::-1, ::-1][20:200, 20:340]))


def test_a_whole_sequence_becomes_one_loop(run, engine, add):
    p, go = add
    go("path", 5, path)
    run("edit", project=p, ops=[{"op": "add", "text": "Hi", "at": 0, "duration": 2, "size": 40}, {"op": "add", "color": "#204060", "track": "v1", "at": 5, "duration": 2}])
    r = run("edit", project=p, ops=[{"op": "make_loop", "method": "dissolve", "blend": 0.4}]).data["results"]
    s = engine.store(p).doc.seq()
    assert s.loops and {c.kind for t in s.tracks for c in t.clips} == {"sequence"} and 6.4 < r["length"] < 6.7 and r["seam"]["seam"] == "not visible"
    with pytest.raises(UserError, match="Unknown transition|No transition|not"):
        run("edit", project=p, ops=[{"op": "make_loop", "method": "no_such_thing"}])


def test_what_can_not_loop_says_why(run, add):
    p, go = add
    go("path", 3, path)
    with pytest.raises(UserError, match="only 3.00s of material"):
        run("edit", project=p, ops=[{"op": "make_loop", "duration": 6}])
    run("edit", project=p, ops=[{"op": "add", "text": "Hi", "at": 0, "duration": 2, "name": "t"}])
    with pytest.raises(UserError, match="made from a video"):
        run("edit", project=p, ops=[{"op": "make_loop", "clip": "t"}])


def test_check_finds_a_loop_that_jumps(run, add):
    p, go = add
    go("path", 4, path)
    run("edit", project=p, ops=[{"op": "set_sequence", "loops": True}])
    r = run("check", project=p).data
    assert r["facts"]["loop"]["seam"] == "visible jump" and any("loop jumps" in i["what"] and "make_loop" in i["fix"] for i in r["issues"])


def test_the_seam_of_a_file(run, tmp_path):
    good, bad = film(tmp_path / "good.mp4", 3, circle), film(tmp_path / "bad.mp4", 3, path)
    assert check_file(str(good))["seam"] == "not visible"
    r = run("quick", action="loop_check", input=str(bad)).data
    assert r["seam"] == "visible jump" and "make_loop" in r["fix"] and r["frames"] == 90


def test_measuring_a_file_does_not_hold_all_its_frames(tmp_path):
    import tracemalloc

    f = film(tmp_path / "good.mp4", 6, circle)
    tracemalloc.start()
    r = measure(f, f)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert r["frames"] == 180 and r["quality_db"] == 99 and r["added_by_compression"] == 0
    assert peak < 0.35 * 2 * 180 * W * H


def test_the_last_frames_keep_their_quality(tmp_path):
    rng = np.random.default_rng(2)
    tex = np.kron(rng.integers(30, 225, (60, 100, 3)), np.ones((4, 4, 1)))
    master = film(tmp_path / "m.mp4", 3, lambda t: tex[int(20 + 14 * np.sin(2 * np.pi * t / 3)) :][:H, int(30 + 14 * np.cos(2 * np.pi * t / 3)) :][:, :W])
    got = {}
    for boost in (1.0, 2.0):
        landing.encode(master, tmp_path / "o.mp4", "mp4", 90, 30, boost)
        got[boost] = measure(tmp_path / "o.mp4", master)
    drop = {b: q["quality_db"] - q["last_frames_db"] for b, q in got.items()}
    assert drop[1.0] > 0.8 and drop[2.0] < drop[1.0] - 0.7


def test_everything_for_a_landing_page(run, engine, add, tmp_path):
    p, go = add
    go("circle", 3.6, circle)
    run("edit", project=p, ops=[{"op": "make_loop"}, {"op": "add_sequence", "name": "Phone", "id": "phone", "copy_of": "main"}])
    run("edit", project=p, sequence="phone", ops=[{"op": "resize", "width": 200, "height": 240}])
    out = tmp_path / "land"
    r = run("export", project=p, preset="landing", path=str(out), options={"max_kb": 45, "name": "Hero", "alt": 'A "ball"', "url_base": "/media"}).data
    n = round(engine.store(p).doc.seq().end() * N)
    assert sorted(f.name for f in out.iterdir()) == ["hero-desktop.mp4", "hero-desktop.webm", "hero-desktop.webp", "hero-phone.mp4", "hero-phone.webm", "hero-phone.webp", "hero.html"]
    for f in r["files"]:
        d = json.loads(subprocess.run([ffprobe(), "-v", "error", "-show_streams", "-of", "json", f["path"]], capture_output=True, check=True, text=True).stdout)
        assert [s["codec_type"] for s in d["streams"]] == ["video"] and float(d["streams"][0]["start_time"]) == 0
        assert Path(f["path"]).stat().st_size <= 45000 and len(list(gray_frames(f["path"]))) == n and f["seam"] == "not visible" and f["last_frames_db"] > f["quality_db"] - 6
        assert d["streams"][0]["width"] == (320 if f["for"] == "desktop" else 200)
    s = r["snippet"]
    assert "muted loop playsinline" in s and s.count("prefers-reduced-motion: no-preference") == 4 and "display: none" in s and 'aria-label="A &quot;ball&quot;"' in s
    assert s.index("/media/hero-phone.webm") < s.index("/media/hero-phone.mp4") < s.index("/media/hero-desktop.webm") < s.index("/media/hero-desktop.mp4")
    first = next(gray_frames(r["files"][0]["path"]))
    from PIL import Image

    still = np.asarray(Image.open(r["stills"]["desktop"]["path"]).convert("L"))
    assert np.abs(first.astype(float) - still).mean() < 4  # nothing changes when the video starts


def test_a_landing_request_is_checked_first(run, add):
    p, go = add
    go("path", 3, path)
    for k, why in (({"options": {"size": 3}}, "no option 'size'"), ({"options": {"max_kb": 2}}, "out of range"), ({"options": {"phone": "nope"}}, "No sequence"), ({"path": "/tmp/x.mp4"}, "folder")):
        with pytest.raises(UserError, match=why):
            run("export", project=p, preset="landing", **k)
    with pytest.raises(UserError, match="on its own"):
        run("export", project=p, versions=[{"preset": "landing"}])
