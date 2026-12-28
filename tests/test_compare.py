"""Before and after in one clip: both sides lie on each other, and divider, handle and labels never run apart."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import read_barcode
from PIL import Image

from framewright.core.errors import UserError
from framewright.library import align

RED, BLUE = (220, 30, 30), (30, 30, 220)


@pytest.fixture(scope="module")
def pics(tmp_path_factory):
    """A detailed picture, the same moved, turned and graded, plain colours, and something else altogether."""
    d = tmp_path_factory.mktemp("pics")
    r = np.random.default_rng(3)
    a = np.full((900, 1600, 3), 128, np.uint8)
    for _ in range(420):
        x, y, s = int(r.integers(0, 1600)), int(r.integers(0, 900)), int(r.integers(8, 90))
        c = tuple(int(v) for v in r.integers(0, 255, 3))
        cv2.rectangle(a, (x, y), (x + s, y + int(s * 0.7)), c, -1) if r.random() < 0.5 else cv2.circle(a, (x, y), s // 2, c, -1)
    t = np.radians(1.5)
    m = np.array([[1.02 * np.cos(t), -1.02 * np.sin(t), 24], [1.02 * np.sin(t), 1.02 * np.cos(t), -30], [0, 0, 1]])
    b = cv2.warpPerspective(a, m, (1600, 900), flags=cv2.INTER_CUBIC)
    b = np.clip(b.astype(np.float32) * [0.8, 0.9, 1.05] + 12, 0, 255).astype(np.uint8)
    other = r.integers(0, 255, (30, 40, 3), np.uint8)
    out = {"a": a, "b": b, "other": cv2.resize(other, (1600, 900), interpolation=cv2.INTER_CUBIC), "red": np.full((900, 1600, 3), RED, np.uint8), "blue": np.full((900, 1600, 3), BLUE, np.uint8), "tall": np.full((1600, 900, 3), BLUE, np.uint8)}
    for k, v in out.items():
        Image.fromarray(v).save(d / f"{k}.png")
    return d, m, out


def make(run, request, pics, names, fmt="1080x1920", **k):
    p = run("project_create", name=request.node.name[:40], format=fmt, fps=30).data["project"]
    ids = [q.split()[0] for q in run("media_import", project=p, paths=[str(pics[0] / f"{n}.png") for n in names]).data["assets"]]
    r = run("edit", project=p, ops=[{"op": "before_after", "before": ids[0], "after": ids[1], "duration": 5, **k}])
    return p, r.data["results"], r.data.get("warnings", [])


def pic(engine, p, t, seq="main", width=540):
    return engine.frames(engine.store(p).doc, seq, [t], width)[0][..., :3].astype(int)


def edge(f, axis=1):
    """Where red turns into blue, as a share of the picture."""
    line = f[int(f.shape[0] * 0.3)] if axis == 1 else f[:, int(f.shape[1] * 0.3)]
    return float((line[:, 0] > line[:, 2] + 60).sum() / len(line))


def test_the_same_scene_is_found_again_below_a_pixel(pics):
    _, m, im = pics
    f = align.fit(im["a"], im["b"])
    assert f and f.model == "turn" and f.share > 0.7
    pts = np.array([[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.5, 0.5]]])
    want = cv2.perspectiveTransform(pts * [1600, 900], m)[0]
    got = cv2.perspectiveTransform(pts, f.warp)[0] * [1600, 900]
    assert np.linalg.norm(want - got, axis=1).max() < 0.6
    x0, y0, x1, y1 = align.shared(f.warp)
    corners = cv2.perspectiveTransform(np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), f.warp)[0]
    assert corners.min() >= -1e-6 and corners.max() <= 1 + 1e-6 and (x1 - x0) * (y1 - y0) > 0.8
    assert align.fit(im["a"], im["a"]).model == "same" and align.fit(im["a"], im["other"]) is None and align.fit(im["red"], im["blue"]) is None


@pytest.mark.parametrize("fmt", ["1080x1920", "1920x1080", "1080x1080"])
def test_aligned_sides_show_the_same_point_at_the_same_place(run, engine, request, pics, fmt):
    p, r, _ = make(run, request, pics, ["a", "b"], fmt, labels=False, line=0, handle=False)
    assert r["aligned"].startswith("moved") and r["left_over_px"] < 1
    c = r["clip"]
    run("edit", project=p, ops=[{"op": "set", "clip": c, "compare.position": 1}])
    before = pic(engine, p, 1)
    run("edit", project=p, ops=[{"op": "set", "clip": c, "compare.position": 0}])
    after = pic(engine, p, 1)
    g = [cv2.GaussianBlur(q.astype(np.float32).mean(2), (0, 0), 1) for q in (before, after)]
    move, sure = cv2.phaseCorrelate(*[(q - q.mean()) / q.std() for q in g])
    assert np.hypot(*move) < 0.15 and sure > 0.5
    assert after[[0, -1]].sum(2).min() > 0 and after[:, [0, -1]].sum(2).min() > 0  # no empty edge where the second picture ends


def test_the_divider_and_both_sides_move_as_one(run, engine, request, pics):
    p, r, w = make(run, request, pics, ["red", "blue"], labels=False)
    assert "do not show the same thing" in r["why"]
    seen = [edge(pic(engine, p, t)) for t in (0.2, 1.15, 2.2, 4.5)]
    assert seen[0] == 1 and 0.3 < seen[1] < 0.7 and seen[2] == 0 and seen[3] == pytest.approx(0.5, abs=0.02)
    for t in (0.9, 1.1, 1.3, 3.0, 4.5):  # the white line sits where one picture meets the other
        f = pic(engine, p, t, width=1080)
        row = f[500]
        white = np.flatnonzero(row.min(1) > 200)
        red, blue = np.flatnonzero(row[:, 0] > row[:, 2] + 60), np.flatnonzero(row[:, 2] > row[:, 0] + 60)
        assert len(white) and red.max() < white.min() and blue.min() > white.max() and blue.min() - red.max() <= 12
    run("edit", project=p, ops=[{"op": "speed", "clip": r["clip"], "speed": 2}] if False else [{"op": "trim", "clip": r["clip"], "duration": 2.5}])
    assert edge(pic(engine, p, 0.05)) == 1 and edge(pic(engine, p, 2.4)) == pytest.approx(0.5, abs=0.02)  # shorter: faster, and it still comes to rest


def test_labels_hide_before_the_divider_reaches_them(run, engine, request, pics):
    p, r, _ = make(run, request, pics, ["red", "blue"], labels=["Vechi", "Nou"], motion="still", colors=["#000000", "#FFFFFF"])
    whole = engine.frames(engine.store(p).doc, "main", [1], 540)[0][..., :3].astype(int)
    dark, light = (whole[:300].max(2) < 40), (whole[:300].min(2) > 215)
    assert dark[:, :200].sum() > 800 and light[:, 340:].sum() > 800
    run("edit", project=p, ops=[{"op": "before_after", "clip": r["clip"], "position": 0.05}])
    f = pic(engine, p, 1)
    assert (f[:300, :].max(2) < 40).sum() < 700 and (f[:300, 340:].min(2) > 215).sum() > 800


def test_side_by_side_follows_the_shape(run, engine, request, pics):
    p, r, _ = make(run, request, pics, ["red", "blue"], labels=False, style="side")
    f = pic(engine, p, 1)
    assert f[100, 270, 0] > 180 and f[-100, 270, 2] > 180 and f[f.shape[0] // 2, 270].max() < 30
    run("edit", project=p, ops=[{"op": "add_sequence", "name": "Wide", "id": "wide", "copy_of": "main"}])
    run("edit", project=p, sequence="wide", ops=[{"op": "resize", "width": 1920, "height": 1080}])
    f = pic(engine, p, 1, "wide", 960)
    assert f[270, 100, 0] > 180 and f[270, -100, 2] > 180 and f[270, 480].max() < 30


def test_cross_and_vertical_and_contain(run, engine, request, pics):
    p, r, _ = make(run, request, pics, ["red", "blue"], labels=False, style="cross")
    a, b = pic(engine, p, 0.3), pic(engine, p, 4.8)
    assert a[400, 200, 0] > 200 and b[400, 200, 2] > 200
    run("edit", project=p, ops=[{"op": "before_after", "clip": r["clip"], "style": "slide", "motion": "still", "direction": "vertical"}])
    assert edge(pic(engine, p, 1), 0) == pytest.approx(0.5, abs=0.02)
    run("edit", project=p, ops=[{"op": "before_after", "clip": r["clip"], "fit": "contain"}])
    f = pic(engine, p, 1)
    assert f[60].max() < 20 and f[480 - 60, 100, 0] > 180  # the whole 16:9 picture, black above it


def test_two_clips_run_in_step_also_at_another_speed(run, engine, project):
    p, a, _ = project
    r = run("edit", project=p, ops=[{"op": "before_after", "before": {"asset": a, "src_in": 1}, "after": {"asset": a, "src_in": 3}, "labels": False, "line": 0, "handle": False, "duration": 4, "align": "off"}]).data["results"]
    cid = r["clip"]

    def at(t, pos):
        run("edit", project=p, ops=[{"op": "set", "clip": cid, "compare.position": pos}])
        return read_barcode(engine.frames(engine.store(p).doc, "main", [t], None)[0])

    assert at(1, 1) == 60 and at(1, 0) == 120
    run("edit", project=p, ops=[{"op": "speed", "clip": cid, "speed": 0.5}])
    assert at(1, 1) == 45 and at(1, 0) == 105
    right = run("edit", project=p, ops=[{"op": "split", "at": 2, "clip": cid}]).data["results"]["new_clips"][0]
    run("edit", project=p, ops=[{"op": "set", "clip": right, "compare.position": 0}])
    assert read_barcode(engine.frames(engine.store(p).doc, "main", [3], None)[0]) == 90 + 45


def test_sound_of_one_side_and_a_template_for_other_pictures(run, engine, request, project, pics):
    p, a, b = project
    r = run("edit", project=p, ops=[{"op": "before_after", "before": a, "after": b, "sound": "after", "name": "room"}]).data["results"]
    snd = engine.store(p).doc.seq("main").find(r["sound"])[1]
    assert snd.asset == b and snd.group == engine.store(p).doc.seq("main").find(r["clip"])[1].group
    with pytest.raises(UserError, match="is still used|used by|in use"):
        run("edit", project=p, ops=[{"op": "remove_asset", "asset": a}])
    q, _, _ = make(run, request, pics, ["red", "blue"], name="room")
    try:
        got = run("edit", project=q, ops=[{"op": "save_template", "name": "two rooms"}]).data["results"]
        assert set(got["media_slots"]) == {"room_before", "room_after"}
        r = run("edit", project=q, ops=[{"op": "apply_template", "name": "two rooms", "media": {"room_before": str(pics[0] / "a.png"), "room_after": str(pics[0] / "b.png")}, "sequence": "New"}]).data["results"]
        assert any("moved" in n for n in r["notes"])
        assert next(c for t in engine.store(q).doc.sequences["new"].tracks for c in t.clips).compare.warp
    finally:
        run("edit", project=q, ops=[{"op": "remove_template", "name": "two rooms"}])


def test_what_cannot_be_compared_is_said(run, request, pics, project):
    p, a, _ = project
    for args, why in (({"before": a}, "after is missing"), ({"before": a, "after": "a_nope"}, "No asset"), ({"before": a, "after": a, "labels": ["x"]}, "two words"), ({"before": a, "after": a, "focus": [3, 1]}, "0..1")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "before_after", **args}])
    with pytest.raises(UserError, match="too little in common"):
        make(run, request, pics, ["a", "other"], align="force")
    _, _, w = make(run, request, pics, ["red", "tall"])
    assert any("different shapes" in q for q in w) and any("fits this shape" in q for q in w)
