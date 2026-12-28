"""Screen recordings: zooms, rings and a steady pointer land where the recording was clicked. And shared effect buses."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """A 1280x720 desktop: the pointer walks to a button at (250, 140), clicks at 1.7 s, walks to (1000, 560), clicks at 5 s."""
    import cv2

    arrow = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]]) * 1.4
    f = tmp_path_factory.mktemp("screen") / "rec.mov"
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(f)], stdin=subprocess.PIPE)
    for i in range(200):
        im = np.full((720, 1280, 3), 238, np.uint8)
        cv2.rectangle(im, (100, 100), (400, 180), (200, 120, 40) if i < 50 else (60, 170, 60), -1)
        cv2.rectangle(im, (900, 520), (1100, 600), (90, 90, 200) if i < 150 else (40, 190, 230), -1)
        if i >= 50:
            cv2.rectangle(im, (500, 200), (820, 420), (255, 255, 255), -1)
        if i >= 150:
            cv2.rectangle(im, (500, 440), (820, 660), (250, 250, 210), -1)
        x, y = np.interp(i, [0, 30, 70, 120, 199], [900, 250, 250, 1000, 1000]), np.interp(i, [0, 30, 70, 120, 199], [600, 140, 140, 560, 560])
        cv2.fillPoly(im, [(arrow + [x, y]).astype(np.int32)], (0, 0, 0))
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return str(f)


@pytest.fixture
def desk(run, recording):
    p = run("project_create", name="desk", format="1280x720", fps=30).data["project"]
    a = run("media_import", project=p, paths=[recording]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    return p, a


def test_it_asks_for_the_analysis_first(run, desk):
    with pytest.raises(UserError, match="not known yet"):
        run("edit", project=desk[0], ops=[{"op": "screen_polish"}])


def test_zooms_rings_and_pointer_follow_the_clicks(run, engine, desk):
    p, a = desk
    assert run("media_tool", project=p, tool="detect_cursor", asset=a, wait=200).data["count"] == 2
    r = run("edit", project=p, ops=[{"op": "screen_polish", "zoom": 1.8, "color": "#FF00FF", "click_sound": True}]).data["results"]
    assert r["clicks"] == 2 and r["zooms"] == 2 and r["click_sounds"] == 2
    d = engine.store(p).doc
    cs = {c.name: c for t in d.seq().tracks for c in t.clips}
    screen = next(c for t in d.seq().tracks for c in t.clips if c.kind == "video")
    out, near = engine.frames(d, None, [0.3, 2.0], 1280, {screen.id})
    assert (np.abs(out[140, 150, :3].astype(int) - [40, 120, 200]) < 25).all()  # wide at first
    blue = (np.abs(near.astype(int)[..., :3] - [60, 170, 60]) < 30).all(2)
    assert blue.sum() > 2.6 * 300 * 80  # the clicked button fills more of the frame: 1.8 x 1.8
    # the pointer's tip sits on the clicked spot, also in the zoomed picture
    f = engine.frames(d, None, [50 / 30], 1280, {cs["Pointer"].id}, transparent=True)[0]
    ys, xs = np.nonzero(f[..., 3] > 200)
    full = engine.frames(d, None, [50 / 30], 1280, {screen.id})[0].astype(int)
    bx = np.nonzero((np.abs(full[..., :3] - [60, 170, 60]) < 30).all(2))
    left, right, top, bottom = bx[1].min(), bx[1].max(), bx[0].min(), bx[0].max()
    assert (xs.min() - left) / (right - left) == pytest.approx(0.5, abs=0.09) and (ys.min() - top) / (bottom - top) == pytest.approx(0.5, abs=0.2)
    ring = engine.frames(d, None, [50 / 30 + 0.2], 1280, {c.id for t in d.seq().tracks for c in t.clips if c.name == "Click"}, transparent=True)[0]
    assert ((ring[..., 0] > 200) & (ring[..., 1] < 60) & (ring[..., 3] > 100)).any()
    assert engine.frames(d, None, [4.0], 1280, {screen.id})[0][140, 150, 1] > 150  # wide again between the two


def test_the_recorded_pointer_is_gone_and_the_page_is_whole(run, engine, desk, tmp_path_factory):
    """The copy without a pointer is compared with the same page drawn without one."""
    import cv2

    p, a = desk
    r = run("media_tool", project=p, tool="detect_cursor", asset=a, wait=300).data
    bare = engine.store(p).doc.asset(r["new_assets"][0]["asset"])
    assert bare.derived_from == a and bare.duration == pytest.approx(200 / 30, abs=0.05)
    cap, i, bad = cv2.VideoCapture(bare.path), 0, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        im = np.full((720, 1280, 3), 238, np.uint8)
        cv2.rectangle(im, (100, 100), (400, 180), (200, 120, 40) if i < 50 else (60, 170, 60), -1)
        cv2.rectangle(im, (900, 520), (1100, 600), (90, 90, 200) if i < 150 else (40, 190, 230), -1)
        if i >= 50:
            cv2.rectangle(im, (500, 200), (820, 420), (255, 255, 255), -1)
        if i >= 150:
            cv2.rectangle(im, (500, 440), (820, 660), (250, 250, 210), -1)
        x, y = np.interp(i, [0, 30, 70, 120, 199], [900, 250, 250, 1000, 1000]), np.interp(i, [0, 30, 70, 120, 199], [600, 140, 140, 560, 560])
        cut = (slice(int(y) - 4, int(y) + 34), slice(int(x) - 4, int(x) + 24))
        bad.append(float((np.abs(img[cut].astype(int) - im[cut]).max(2) > 40).mean()))  # share of pixels under the pointer that are wrong
        i += 1
    assert i == 200 and np.mean(np.array(bad) < 0.03) > 0.97, [(k, round(b, 2)) for k, b in enumerate(bad) if b >= 0.03]


def test_a_recording_in_a_window_zooms_inside_it(run, engine, desk):
    p, a = desk
    run("media_tool", project=p, tool="detect_cursor", asset=a, wait=300)
    r = run("edit", project=p, ops=[{"op": "screen_polish", "frame": True, "rings": False, "zoom": 1.8}]).data["results"]
    d = engine.store(p).doc
    n = d.seq().find(r["clip"])[1]
    assert n.kind == "video" and n.device.type == "window" and n.view.zoom["base"] == 1 and len(d.sequences) == 1
    f = engine.frames(d, None, [0.3, 2.2], 1280, {n.id}, transparent=True)
    for q in f:  # the window keeps its size and place, also while the picture in it is close up
        on = np.nonzero((q[..., 3] > 250).mean(0) > 0.5)[0]
        assert on.min() == pytest.approx(1280 * 0.08, abs=6) and on.max() == pytest.approx(1280 * 0.92, abs=6)
    green = [(np.abs(q[..., :3].astype(int) - [60, 170, 60]) < 30).all(2).sum() for q in f]
    assert green[1] > 2 * 300 * 80 * 0.84**2 and green[0] < 200


def test_polishing_again_replaces_the_first_result(run, engine, desk):
    p, a = desk
    run("media_tool", project=p, tool="detect_cursor", asset=a, wait=300)
    for z in (1.4, 1.9):
        run("edit", project=p, ops=[{"op": "screen_polish", "zoom": z, "hold": 0.5}])
    cs = [c for t in engine.store(p).doc.seq().tracks for c in t.clips]
    main = next(c for c in cs if c.kind == "video")
    assert sum(c.name == "Pointer" for c in cs) == 1 and sum(c.name == "Click" for c in cs) == 2 and max(k["v"] for k in main.transform.scale["kf"]) == pytest.approx(1.9)


def test_one_reverb_shared_by_two_tracks(run, project, engine):
    from framewright.audio.engine import AudioEngine

    p, a, b = project
    run("edit", project=p, ops=[
        {"op": "add_track", "type": "audio", "id": "one"}, {"op": "add_track", "type": "audio", "id": "two"}, {"op": "sound", "name": "mouse_click", "at": 1, "past_end": True}, {"op": "set_bus", "name": "room", "fx": ["reverb"]},
        {"op": "set_sequence", "loudness": None}, {"op": "add", "color": "#000000", "duration": 4},
    ])  # fmt: skip
    dry = AudioEngine(engine.store(p).doc).mix(engine.store(p).doc.seq()).master
    sfx = next(t.id for t in engine.store(p).doc.seq().tracks if t.type == "audio" and t.clips)
    run("edit", project=p, ops=[{"op": "set_track", "track": sfx, "sends": {"room": -6}}])
    wet = AudioEngine(engine.store(p).doc).mix(engine.store(p).doc.seq()).master
    tail = slice(int(1.6 * 48000), int(2.2 * 48000))
    assert np.abs(dry[tail]).max() < 1e-4 < np.abs(wet[tail]).max()
    assert run("edit", project=p, ops=[{"op": "set_track", "track": sfx, "sends": {"empty": -6}}]).data["warnings"]
    with pytest.raises(UserError, match="already plays through"):
        run("edit", project=p, ops=[{"op": "set_track", "track": sfx, "sends": {"sfx": -6}}])
    del a, b


@pytest.mark.parametrize(("speed", "crf"), [(0.5, 18), (1, 28), (5, 28)])
def test_the_pointer_is_found_at_any_speed_and_compression(tmp_path, speed, crf):
    """Slow movement once went unseen: the old and new place of the pointer touch, and that looks like one patch."""
    import cv2

    from framewright.ai.registry import Job, check_params, get
    from framewright.media.probe import probe
    from framewright.media.shown import bare

    arrow, n = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]]) * 1.4, int(150 / speed)
    f, page, rng = tmp_path / "r.mp4", np.full((720, 1280, 3), 238, np.uint8), np.random.default_rng(3)
    for q in range(60):
        cv2.putText(page, "lorem ipsum dolor " * 3, (30 + (q % 3) * 420, 40 + q * 11), 0, 0.4, (int(rng.integers(20, 120)),) * 3, 1)
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(f)], stdin=subprocess.PIPE)
    true = []
    for i in range(n + 60):
        im = page.copy()
        cv2.rectangle(im, (150, 100), (400, 180), (200, 120, 40) if i < n + 15 else (60, 170, 60), -1)
        if i >= n + 15:
            cv2.rectangle(im, (500, 200), (820, 420), (255, 255, 255), -1)
        u = min(1, i / n)
        u = u * u * (3 - 2 * u)
        true.append((900 - 650 * u, 600 - 460 * u))
        a = (arrow + true[-1]).astype(np.int32)
        cv2.fillPoly(im, [a], (0, 0, 0))
        cv2.polylines(im, [a], True, (255, 255, 255), 2)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    t = get("detect_cursor")
    r = t.fn(Job(out=tmp_path), bare(probe(str(f)), "a test"), check_params(t, {}))
    k, at, true = r.tracks[0], np.arange(len(true)) / 30, np.array(true)
    err = np.hypot(np.interp(at, k["t"], k["x"]) * 1280 - true[:, 0], np.interp(at, k["t"], k["y"]) * 720 - true[:, 1])[3:]
    assert np.median(err) < 8 and [c["t"] for c in r.data["clicks"]] == [pytest.approx((n + 15) / 30, abs=0.1)]
