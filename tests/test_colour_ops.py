from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).parent.parent


def picture(path: Path, cast=(1.0, 1.0, 1.0), gain=1.0, bars=0) -> Path:
    """A grey ramp with colour patches, optionally tinted, darkened or letterboxed."""
    h, w = 360, 640
    x = np.linspace(0.05, 0.95, w)[None, :, None].repeat(h, 0).repeat(3, 2)
    for i, c in enumerate(((0.7, 0.3, 0.25), (0.3, 0.55, 0.3), (0.25, 0.35, 0.65), (0.8, 0.65, 0.5))):
        x[40:140, 40 + i * 150 : 140 + i * 150] = c
    x = np.clip(x * np.array(cast) * gain, 0, 1)
    if bars:
        x[:bars] = 0
        x[-bars:] = 0
    Image.fromarray((x * 255).astype(np.uint8)).save(path)
    return path


@pytest.fixture
def pics(run, tmp_path, request):
    p = run("project_create", name=request.node.name[:40], format="640x360").data["project"]
    files = [picture(tmp_path / "ref.png"), picture(tmp_path / "blue.png", (0.8, 0.95, 1.2)), picture(tmp_path / "dark.png", gain=0.45), picture(tmp_path / "bars.png", bars=45)]
    ids = [s.split()[0] for s in run("media_import", project=p, paths=[str(f) for f in files]).data["assets"]]
    run("edit", project=p, ops=[{"op": "add", "asset": i, "duration": 1} for i in ids])
    return p, [c for c in run("project_get", project=p, detail="json").data["tracks"][0]["clips"]]


def shot(engine, p, t):
    return engine.frames(engine.store(p).doc, None, [t], 640)[0][..., :3].astype(float)


def test_auto_colour_neutralises_and_lifts(run, engine, pics):
    p, c = pics
    ids = [x["id"] for x in c]
    before = shot(engine, p, 1.5)
    run("edit", project=p, ops=[{"op": "auto_colour", "clip": [ids[1], ids[2]], "strength": 1.0}])
    after = shot(engine, p, 1.5)
    cast = lambda a: abs(a[250:, 250:400, 2].mean() - a[250:, 250:400, 0].mean())  # noqa: E731
    assert cast(after) < cast(before) * 0.5
    assert shot(engine, p, 2.5)[200:].mean() > 75


def test_match_colour_moves_toward_reference(run, engine, pics):
    p, c = pics
    ids = [x["id"] for x in c]
    ref = shot(engine, p, 0.5)
    d0 = np.abs(shot(engine, p, 1.5) - ref).mean()
    run("edit", project=p, ops=[{"op": "match_colour", "clip": ids[1], "reference": ids[0]}])
    assert np.abs(shot(engine, p, 1.5) - ref).mean() < d0 * 0.45


def test_crop_bars_fills_the_canvas(run, engine, pics):
    p, c = pics
    assert shot(engine, p, 3.5)[:20].max() < 5
    run("edit", project=p, ops=[{"op": "crop_bars", "clip": c[3]["id"]}])
    a = shot(engine, p, 3.5)
    assert a[:20, 300:].mean() > 60 and a[-20:, 300:].mean() > 60


def test_morph_cut_and_puppet(run, engine, pics):
    p, c = pics
    run("edit", project=p, ops=[{"op": "transition", "clip": c[1]["id"], "type": "morph_cut", "duration": 0.4}, {"op": "add_effect", "clip": c[2]["id"], "effect": "puppet", "params": {"pins": [[0.5, 0.5, 0.6, 0.5], [0, 0, 0, 0], [1, 1, 1, 1]]}}])
    a = shot(engine, p, 1.0)
    assert a.std() > 20
    assert np.isfinite(shot(engine, p, 2.5)).all()
