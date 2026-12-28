"""Zooms and tap markers land where a recording was tapped, for every mix of recording shape, canvas shape and placement, also the second time."""

import json
import subprocess

import cv2
import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg, projects_dir

TAPS = [(1.2, 0.22, 0.31), (3.4, 0.78, 0.80)]
SHAPES = {"wide": (1280, 720), "tall": (720, 1560), "square": (900, 900)}
CANVAS = {"9:16": (540, 960), "16:9": (960, 540), "1:1": (720, 720)}


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """Five seconds of a light page with a red dot at the first tap and a blue one at the second."""
    out = {}
    for name, (w, h) in SHAPES.items():
        a = np.full((h, w, 3), 236, np.uint8)
        r = round(0.035 * min(w, h))
        for (_, x, y), col in zip(TAPS, ((20, 20, 220), (220, 40, 20))):
            cv2.circle(a, (round(x * w), round(y * h)), r, col, -1)
        f = tmp_path_factory.mktemp("rec") / f"{name}.mp4"
        subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "10", "-i", "-", "-crf", "14", "-pix_fmt", "yuv420p", str(f)], input=a.tobytes() * 50, check=True)
        out[name] = str(f)
    return out


def log(p, asset, pointer="touch", **more):
    f = projects_dir() / p / "analysis" / asset / "taps.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pointer": pointer, "size": [1, 1], "clicks": [{"t": t, "x": x, "y": y, "label": f"b{i}"} for i, (t, x, y) in enumerate(TAPS)], "actions": [], **more}))


def dot(a, colour):
    a = a.astype(int)
    m = (a[..., 0] > 150) & (a[..., 2] < 100) if colour == "red" else (a[..., 2] > 150) & (a[..., 0] < 100)
    ys, xs = np.nonzero(m & (a[..., 1] < 110))
    return (xs.mean(), ys.mean(), np.sqrt(len(xs) / np.pi)) if len(xs) > 4 else None


def window(a):
    ys, xs = np.nonzero(a[..., 3] > 128)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])


def placements(W, H, w, h):
    k = 0.7 * min(W / w, H / h)
    return {
        "contained": {}, "full": {"fit": "cover"}, "sized": {"size": [w * k, h * k], "x": W * 0.45, "y": H * 0.55},
        "bordered": {"size": [w * k, h * k], "x": W / 2, "y": H / 2, "radius": 20, "border": {"width": 4, "color": "#222222"}, "crop": {"left": 0.05, "right": 0.05}},
        "cell": {"size": [w * k * 1.3, h * k * 1.3], "x": W / 2, "y": H / 2, "crop": {"left": 0.1, "right": 0.1, "top": 0.1, "bottom": 0.1}},
    }  # fmt: skip


@pytest.mark.parametrize("canvas", CANVAS)
@pytest.mark.parametrize("shape", SHAPES)
def test_every_mix_of_shapes_and_places(run, engine, recordings, canvas, shape):
    W, H = CANVAS[canvas]
    p = run("project_create", name=f"mix {shape} {canvas}", format=f"{W}x{H}", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings[shape]]).data["assets"][0].split()[0]
    log(p, a)
    for name, place in placements(W, H, *SHAPES[shape]).items():
        run("edit", project=p, ops=[*([{"op": "remove", "clip": "all"}] if engine.store(p).doc.seq().end() else []), {"op": "add", "asset": a, **place}])
        c = lambda: next(q for t in engine.store(p).doc.seq().tracks for q in t.clips if q.kind == "video")
        rest = window(engine.frames(engine.store(p).doc, None, [0.0], None, {c().id}, transparent=True)[0])
        said = []
        for again in range(2):
            r = run("edit", project=p, ops=[{"op": "screen_polish", "zoom": 1.8, "hold": 0.5}]).data["results"]
            d = engine.store(p).doc
            marks = [q for t in d.seq().tracks for q in t.clips if q.name == "Tap"]
            assert r["clicks"] == 2 and len(marks) == 2 and len(d.sequences) == 1, (name, again)
            q = c()
            said.append((q.transform.model_dump(), q.view.model_dump() if q.view else None))
            for (t, _, _), col, m in zip(TAPS, ("red", "blue"), marks):
                pic = engine.frames(d, None, [t + 0.1], None, {q.id}, transparent=True)[0]
                now = window(pic)
                got = dot(pic, col)
                if name == "cell" or name == "bordered" or q.view is not None:
                    assert np.abs(now - rest).max() <= 1, (name, col, now, rest)  # the window stands still
                else:  # the picture grows from its place and covers at least what it covered
                    assert (now[:2] <= rest[:2] + 1).all() and (now[2:] >= rest[2:] - 1).all(), (name, col, now, rest)
                    assert abs(now[1] + now[3] - H) <= 3 and abs(now[0] + now[2] - W) <= 3, (name, col, now)
                assert got, (name, col, "the tapped place is out of view")
                cx, cy = (now[0] + now[2]) / 2, (now[1] + now[3]) / 2
                assert abs(got[0] - cx) < 0.45 * (now[2] - now[0]) and abs(got[1] - cy) < 0.45 * (now[3] - now[1])
                mark = engine.frames(d, None, [t + 0.1], None, {m.id}, transparent=True)[0]
                x0, y0, x1, y1 = window(mark)
                assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx(got[:2], abs=0.012 * max(W, H) + 1), (name, col)
        assert said[0] == said[1], name


def test_a_marker_hides_with_its_element(run, engine, recordings):
    """Zoomed to the red dot, a marker on the blue one is out of view and not drawn; wide again it is."""
    p = run("project_create", name="hide", format="540x960", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings["wide"]]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[
        {"op": "add", "asset": a, "size": [480, 270], "radius": 10}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "end": 2, "focus": [0.22, 0.31], "of": "picture", "style": "punch"},
        {"op": "taps", "clip": "$0", "at": [[1.0, 0.78, 0.8], [1.0, 0.22, 0.31], [3.0, 0.78, 0.8]], "style": "dot"},
    ])  # fmt: skip
    d = engine.store(p).doc
    ms = [q for t in d.seq().tracks for q in t.clips if q.name == "Tap"]
    on = lambda q, t: engine.frames(d, None, [t], None, {q.id}, transparent=True)[0][..., 3].max() > 100
    first = {round(q.follow["point"][0], 2): q for q in ms if q.start < 2}
    assert not on(first[0.78], 1.0) and on(first[0.22], 1.0) and on(next(q for q in ms if q.start > 2), 3.0)


@pytest.mark.parametrize("style", ["press", "ring", "dot"])
def test_a_tap_touches_at_its_moment(run, engine, recordings, style):
    p = run("project_create", name=f"tap {style}", format="540x960", fps=30).data["project"]
    a = run("media_import", project=p, paths=[recordings["tall"]]).data["assets"][0].split()[0]
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 1}, {"op": "taps", "clip": "$0", "at": [[2.0, 0.5, 0.5]], "time": "source", "style": style, "sound": True}]).data["results"][1]
    assert r["taps"][0]["at"] == 1.0 and r["sounds"] == 1
    d = engine.store(p).doc
    m = d.seq().find(r["added"][0])[1]
    size = []
    for t in (1.0, 1.2, 1.6):
        f = engine.frames(d, None, [t], None, {m.id}, transparent=True)[0][..., 3]
        ys, xs = np.nonzero(f > 40)
        size.append(np.ptp(xs) if len(xs) else 0)
    assert size[0] > 0 and size[1] > size[0] and size[2] == 0  # smallest on contact, gone soon after
    run("edit", project=p, ops=[{"op": "taps", "clip": "track:v1", "at": [[0.5, 0.2, 0.2]], "sound": True}])
    d = engine.store(p).doc
    assert sum(q.name == "Tap" for t in d.seq().tracks for q in t.clips) == 1 and sum(t.type == "audio" and len(t.clips) for t in d.seq().tracks) == 1


def test_taps_by_label_and_wrong_ones(run, engine, recordings):
    p = run("project_create", name="labels", format="540x960", fps=30).data["project"]
    a = run("media_import", project=p, paths=[recordings["tall"]]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    with pytest.raises(UserError, match="Nothing is known"):
        run("edit", project=p, ops=[{"op": "taps"}])
    log(p, a)
    got = run("edit", project=p, ops=[{"op": "taps", "at": ["B1"]}]).data["results"]["taps"]
    assert got == [{"at": 3.4, "x": 0.78, "y": 0.8, "label": "b1"}]
    assert len(run("edit", project=p, ops=[{"op": "taps"}]).data["results"]["taps"]) == 2
    for at, why in (([[9, 0.5, 0.5]], "not part of"), ([[1, 300, 20]], "shares of"), ([[1, 2, 3, 4]], "not understood"), ([{"label": "b0", "nth": 3}], "tapped 1 times")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "taps", "at": at}])


def test_a_tap_is_found_by_step_words_and_count(run, engine, recordings):
    p = run("project_create", name="names", format="540x960", fps=30).data["project"]
    a = run("media_import", project=p, paths=[recordings["tall"]]).data["assets"][0].split()[0]
    q = lambda t, x, **k: {"t": t, "x": x, "y": 0.5, **k}
    log(p, a, clicks=[q(1.0, 0.2, label="send", name="Trimite"), q(2.0, 0.4, label="send", name="Trimite"), q(3.0, 0.6, label="pay", name="Plătește")])
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 1.5, "src_out": 4, "name": "late"}])
    at = lambda *w: [(k["at"], k["x"]) for k in run("edit", project=p, ops=[{"op": "taps", "clip": "late", "at": list(w)}]).data["results"]["taps"]]
    assert at("send") == [(0.5, 0.4)] and at("PLĂTEȘTE") == [(1.5, 0.6)]  # the first one the clip shows; by the words on the button
    assert at({"label": "send", "nth": 2}) == [(0.5, 0.4)]  # nth counts in the whole recording
    with pytest.raises(UserError, match="at 1.00s of the recording"):
        at({"label": "send", "nth": 1})
    # a cleaned or upscaled copy has the taps of its original
    with engine.store(p).edit("copy") as doc:
        copy = doc.assets[a].model_copy(update={"id": "a_copy", "derived_from": a})
        doc.assets["a_copy"] = copy
        doc.seq().tracks[0].clips[0].asset = "a_copy"
    assert at("pay") == [(1.5, 0.6)]


def test_taps_given_by_hand_direct_the_zooms(run, engine, recordings):
    """No log and no mouse: the markers themselves say where to go, and polishing leaves them alone."""
    p = run("project_create", name="by hand", format="540x960", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings["tall"]]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "device", "clip": "$0", "size": "full"}, {"op": "taps", "clip": "$0", "at": [[2.0, 0.22, 0.31]], "style": "dot"}])
    mark = next(c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.name == "Tap").model_dump()
    r = run("edit", project=p, ops=[{"op": "screen_polish", "zoom": 1.6}]).data["results"]
    d = engine.store(p).doc
    c = d.seq().tracks[0].clips[0]
    assert r["from"] == "tap markers" and r["zooms"] == 1 and max(k["v"] for k in c.view.zoom["kf"]) == 1.6
    assert next(q for t in d.seq().tracks for q in t.clips if q.name == "Tap").model_dump() == mark
    assert next(k["t"] for k in c.view.zoom["kf"] if k["v"] == 1.6) == pytest.approx(1.9, abs=0.05)


def test_the_view_opens_when_another_page_comes_up(run, engine, tmp_path):
    """A tap that leads to a new page: the close view of the old place is left at once, not after the usual two seconds."""
    a, b = np.full((1560, 720, 3), 245, np.uint8), np.full((1560, 720, 3), 245, np.uint8)
    for i in range(12):
        cv2.putText(a, f"Line {i} of the first page", (40, 200 + i * 100), 0, 1.0, (40, 40, 40), 2)
        cv2.rectangle(b, (30, 150 + i * 110), (690, 220 + i * 110), (60 + 10 * i, 90, 160), -1)
    f = tmp_path / "turn.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "720x1560", "-r", "10", "-i", "-", "-crf", "14", "-pix_fmt", "yuv420p", str(f)], input=a.tobytes() * 22 + b.tobytes() * 28, check=True)
    p = run("project_create", name="turn", format="540x960", fps=10).data["project"]
    s = run("media_import", project=p, paths=[str(f)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": s}, {"op": "taps", "clip": "$0", "at": [[2.0, 0.3, 0.4]]}, {"op": "screen_polish", "clip": "$0", "zoom": 1.8}])
    k = engine.store(p).doc.seq().tracks[0].clips[0].transform.scale["kf"]
    assert [q["v"] for q in k] == [1, 1.8, 1.8, 1] and k[2]["t"] <= 2.35 and k[3]["t"] <= 2.95
    m = next(c for t in engine.store(p).doc.seq().tracks for c in t.clips if c.name == "Tap")
    assert m.end <= 2.45  # nor does the marker stay on the new page


def test_a_far_tap_without_a_zoom_is_still_seen(run, engine, recordings):
    """The second tap needs the whole picture; the close view of the first must have been left by then."""
    p = run("project_create", name="far", format="540x960", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings["tall"]]).data["assets"][0].split()[0]
    log(p, a, clicks=[{"t": 1.0, "x": 0.22, "y": 0.31}, {"t": 3.4, "x": 0.5, "y": 0.8, "box": [0.02, 0.76, 0.98, 0.84]}])
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "screen_polish", "zoom": 1.8}])
    c = engine.store(p).doc.seq().tracks[0].clips[0]
    assert dot(engine.frames(engine.store(p).doc, None, [3.4], None, {c.id}, transparent=True)[0], "blue")
    k = c.transform.scale["kf"]
    assert k[-1]["v"] == 1 and k[-1]["t"] <= 3.35


def test_typing_keeps_the_view_until_it_ends(run, engine, recordings):
    p = run("project_create", name="typing", format="540x960", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings["wide"]]).data["assets"][0].split()[0]
    log(p, a, clicks=[{"t": 1.0, "x": 0.22, "y": 0.31, "box": [0.1, 0.25, 0.35, 0.36]}], actions=[{"t": 1.2, "end": 3.6, "do": "type"}])
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "screen_polish", "zoom": 1.8, "hold": 0.3}])
    s = engine.store(p).doc.seq().tracks[0].clips[0].transform.scale["kf"]
    assert max(k["t"] for k in s if k["v"] > 1.7) >= 3.8


def test_a_mouse_log_needs_no_detection(run, engine, recordings):
    """The recorder stores the pointer's way itself; the pointer drawn follows it."""
    p = run("project_create", name="mouse log", format="960x540", fps=10).data["project"]
    a = run("media_import", project=p, paths=[recordings["wide"]]).data["assets"][0].split()[0]
    log(p, a, "mouse")
    engine.store(p).doc.tracks_data["mt_x"] = {"name": "wide.mp4 pointer", "asset": a, "ref_t": 0, "t": [0, 1, 2, 3, 4.9], "x": [0.5, 0.22, 0.22, 0.78, 0.78], "y": [0.5, 0.31, 0.31, 0.8, 0.8], "scale": [1] * 5, "rotation": [0] * 5}
    r = run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "screen_polish", "zoom": 1.6}]).data
    assert r["results"][1]["from"] == "recording log" and "warnings" not in r
    d = engine.store(p).doc
    ptr = next(q for t in d.seq().tracks for q in t.clips if q.name == "Pointer")
    pic, mark = (engine.frames(d, None, [1.2], None, {i}, transparent=True)[0] for i in (d.seq().tracks[0].clips[0].id, ptr.id))
    x0, y0 = window(mark)[:2]
    assert (x0, y0) == pytest.approx(dot(pic, "red")[:2], abs=4)
