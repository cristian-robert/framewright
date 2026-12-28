"""Zooms show the point that was asked for, and a clip in a window keeps its window."""

import cv2
import numpy as np
import pytest

W, H = 540, 960


@pytest.fixture
def stage(run, engine, tmp_path):
    """A 9:16 project and a landscape picture with a red dot at 20 %, 30 % and a blue one at 80 %, 75 %."""
    a = np.full((720, 1280, 3), 235, np.uint8)
    cv2.circle(a, (256, 216), 24, (30, 30, 220), -1)
    cv2.circle(a, (1024, 540), 24, (220, 60, 30), -1)
    cv2.imwrite(str(tmp_path / "ui.png"), a)
    p = run("project_create", name=tmp_path.name[:30], format=f"{W}x{H}", fps=30).data["project"]
    run("media_import", project=p, paths=[str(tmp_path / "ui.png")])

    class Stage:
        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def frame(self, t):
            d = engine.store(p).doc
            return engine.frames(d, "main", [t], W)[0][..., :3].astype(int)

        def load(self, path):
            run("media_import", project=p, paths=[str(path)])

        def doc(self):
            return engine.store(p).doc

        def clip(self):
            return engine.store(p).doc.seq().tracks[0].clips[0]

    return Stage()


def dot(a, colour):
    r, b = a[..., 0], a[..., 2]
    m = (r > 170) & (b < 90) if colour == "red" else (b > 170) & (r < 90)
    ys, xs = np.nonzero(m)
    return (xs.mean(), ys.mean(), np.sqrt(m.sum() / np.pi)) if len(xs) else None


def window(a):
    ys, xs = np.nonzero(a.max(2) > 60)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


BOX = {"op": "add", "asset": "ui.png", "at": 0, "duration": 3, "size": [400, 225], "x": 270, "y": 700, "radius": 16}


def test_a_zoom_inside_a_window_leaves_the_window_alone(stage):
    stage.edit(BOX, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "focus": [0.35, 0.4], "style": "punch"})
    a = stage.frame(1)
    assert window(a) == pytest.approx((70, 587, 470, 813), abs=1.5)
    x, y, r = dot(a, "red")  # the dot is 0.15 left and 0.1 above the focus, twice as far at zoom 2
    assert (x, y) == pytest.approx((270 - 0.15 * 400 * 2, 700 - 0.1 * 225 * 2), abs=1.5) and r == pytest.approx(24 * 400 / 1280 * 2, abs=0.8)
    assert dot(a, "blue") is None


def test_the_picture_never_leaves_a_hole_in_its_window(stage):
    stage.edit(BOX, {"op": "zoom", "clip": "$0", "to": 1.5, "start": 0, "focus": [0.0, 0.0], "style": "punch"})
    v, a = stage.clip().view, stage.frame(1)
    assert (v.x["kf"][0]["v"], v.y["kf"][0]["v"]) == pytest.approx((1 / 3, 1 / 3), abs=1e-4) and window(a) == pytest.approx((70, 587, 470, 813), abs=1.5)


@pytest.mark.parametrize("of", ["frame", "picture"])
def test_a_zoom_in_a_cropped_cell(stage, of):
    """Left half of the picture shows in a cell; the zoom centres its focus in the cell, not in the hidden whole."""
    stage.edit({**BOX, "radius": 0, "crop": {"right": 0.5}}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "focus": [0.4, 0.3] if of == "frame" else [0.2, 0.3], "of": of, "style": "punch"})
    a = stage.frame(1)
    assert window(a) == pytest.approx((70, 587, 270, 813), abs=1.5)
    x, y, _ = dot(a, "red")
    assert (x, y) == pytest.approx((170, 700), abs=1.5)


def test_a_wide_recording_on_a_tall_canvas_stays_in_the_middle(stage):
    stage.edit({"op": "add", "asset": "ui.png", "at": 0, "duration": 3}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "focus": [0.2, 0.3], "of": "picture", "style": "punch"})
    a = stage.frame(1)
    x0, y0, x1, y1 = window(a)
    assert (x0, x1) == (0, W) and (y0 + y1) / 2 == pytest.approx(H / 2, abs=1.5) and y1 - y0 == pytest.approx(2 * W * 720 / 1280, abs=2)
    x, y, _ = dot(a, "red")
    assert (x, y) == pytest.approx((0.2 * W * 2, H / 2 + (0.3 - 0.5) * 2 * W * 720 / 1280), abs=2)


def test_a_full_picture_zooms_as_before(stage):
    stage.edit({"op": "add", "asset": "ui.png", "at": 0, "duration": 3, "fit": "cover"}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "focus": [0.3, 0.6], "style": "punch"})
    tf = stage.clip().transform
    assert stage.clip().view is None and (tf.x["kf"][0]["v"], tf.y["kf"][0]["v"]) == pytest.approx((W / 2 + 0.2 * W * 2, H / 2 - 0.1 * H * 2))


def test_two_zooms_in_one_window_and_a_split(stage):
    stage.edit(BOX, {"op": "zoom", "clip": "$0", "to": 2, "start": 0.2, "end": 1.2, "focus": [0.35, 0.4], "hold": False}, {"op": "zoom", "clip": "$0", "to": 2, "start": 1.6, "end": 2.8, "focus": [0.7, 0.65], "hold": False})
    before = [stage.frame(t) for t in (0.7, 1.4, 2.2)]
    assert dot(before[0], "blue") is None and dot(before[2], "red") is None and dot(before[1], "red") and dot(before[1], "blue")
    stage.edit({"op": "split", "at": 1.4})
    assert all(np.abs(x - stage.frame(t)).max() <= 2 for x, t in zip(before, (0.7, 1.4, 2.2)))


@pytest.mark.parametrize("how", ["track", "asset"])
def test_overlays_and_masks_follow_the_inner_zoom(stage, how, tmp_path):
    """A marker on the red dot and a mask around it both stay on it while the picture zooms in its window."""
    a = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(a, (256, 216), 60, (255, 255, 255), -1)
    cv2.imwrite(str(tmp_path / "matte.png"), a)
    stage.load(tmp_path / "matte.png")
    ui = stage.doc().asset("ui.png").id
    stage.doc().tracks_data["mt_dot"] = {"name": "dot", "asset": ui, "t": [0, 3], "x": [0.2, 0.2], "y": [0.3, 0.3]}
    mask = {"type": "ellipse", "x": 0.2, "y": 0.3, "w": 120 / 1280, "h": 120 / 720, "track": "mt_dot"} if how == "track" else {"type": "asset", "asset": stage.doc().asset("matte.png").id}
    stage.edit({**BOX, "radius": 0, "masks": [mask]}, {"op": "zoom", "clip": "$0", "to": 2, "start": 0, "focus": [0.35, 0.4], "style": "punch"})
    x, y, _ = dot(stage.frame(1), "red")
    x0, y0, x1, y1 = window(stage.frame(1))
    assert ((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx((x, y), abs=2) and x1 - x0 == pytest.approx(120 * 400 / 1280 * 2, abs=4)
    stage.edit({"op": "add", "shape": {"shape": "ellipse", "w": 20, "h": 20, "fill": "#0000FF"}, "at": 0, "duration": 3, "track": "v2", "follow": {"track": "mt_dot", "clip": stage.clip().id}})
    assert dot(stage.frame(1), "blue")[:2] == pytest.approx((x, y), abs=1.5)
