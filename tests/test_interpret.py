"""Footage whose own label is wrong: another frame rate, edges from premultiplied transparency, squeezed pixels."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import read_barcode
from PIL import Image

from framewright.core.errors import UserError


def clips(engine, p):
    return [c for t in engine.store(p).doc.seq().tracks for c in t.clips]


def test_high_speed_footage_plays_every_frame(run, engine, project):
    p, a, _ = project
    fps = engine.store(p).doc.asset(a).fps
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 1}])
    r = run("edit", project=p, ops=[{"op": "set_asset", "asset": a, "fps": fps / 2}, {"op": "add", "asset": a, "src_in": 2, "src_out": 3}]).data["results"]
    video = sorted((c for c in clips(engine, p) if c.kind == "video"), key=lambda c: c.start)
    assert r[0]["plays_at"] == fps / 2 and [round(c.duration, 2) for c in video] == [2, 2] and all(c.retime.speed == pytest.approx(0.5) for c in video)
    d = engine.store(p).doc
    seen = [read_barcode(f) for f in engine.frames(d, None, [2 + i / 30 for i in range(0, 20, 2)], None)]
    assert seen == list(range(seen[0], seen[0] + 10))  # no frame skipped, none doubled
    run("edit", project=p, ops=[{"op": "set_asset", "asset": a, "fps": 0}])
    assert all(c.retime.speed == pytest.approx(1) for c in clips(engine, p) if c.kind == "video")


def test_premultiplied_edges_and_ignored_alpha(run, engine, tmp_path):
    a = np.zeros((90, 160, 4), np.uint8)
    a[..., :3], a[..., 3] = 100, 128  # a 200 grey, already multiplied by its half transparency
    Image.fromarray(a).save(tmp_path / "pre.png")
    p = run("project_create", name="alpha", format="160x90", fps=30).data["project"]
    i = run("media_import", project=p, paths=[str(tmp_path / "pre.png")]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": i, "duration": 1}])
    mid = lambda: int(engine.frames(engine.store(p).doc, None, [0.5], None)[0][45, 80, 0])  # noqa: E731
    assert mid() == pytest.approx(50, abs=3)
    run("edit", project=p, ops=[{"op": "set_asset", "asset": i, "alpha": "premultiplied"}])
    assert mid() == pytest.approx(100, abs=3)
    run("edit", project=p, ops=[{"op": "set_asset", "asset": i, "alpha": "ignore"}])
    assert mid() == pytest.approx(100, abs=3) and not engine.store(p).doc.asset(i).has_alpha
    run("edit", project=p, ops=[{"op": "set_asset", "asset": i, "alpha": "auto"}])
    assert mid() == pytest.approx(50, abs=3)


def test_squeezed_pixels(run, engine, project):
    p, a, _ = project
    d = engine.store(p).doc.asset(a)
    w, h = d.width, d.height
    r = run("edit", project=p, ops=[{"op": "set_asset", "asset": a, "pixel_aspect": 1.5}, {"op": "add", "asset": a, "src_out": 1}]).data["results"]
    assert r[0]["size"] == f"{round(w * 1.5)}x{h}"
    f = engine.frames(engine.store(p).doc, None, [0.5], None)[0]
    lit = np.nonzero(f[..., :3].max(2).max(1) > 30)[0]
    assert (lit.max() - lit.min() + 1) == pytest.approx(f.shape[1] * h / (w * 1.5), abs=4)  # wider picture, so bars above and below
    with pytest.raises(UserError, match="between 0.2 and 5"):
        run("edit", project=p, ops=[{"op": "set_asset", "asset": a, "pixel_aspect": 9}])
