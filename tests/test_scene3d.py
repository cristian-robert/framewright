"""3D scenes: what is asked for is what is drawn, and mistakes are explained."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.render import scene3d as s3


def cube_glb(path, moving=False):
    """A red cube as a binary glTF, optionally with an animation that slides it 4 units to the right in one second."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], "<f4")
    i = np.array([0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3], "<u2")
    parts = [v.tobytes(), i.tobytes(), np.array([0, 1], "<f4").tobytes(), np.array([[0, 0, 0], [4, 0, 0]], "<f4").tobytes()]
    views, at = [], 0
    for p in parts:
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(p)})
        at += len(p)
    d = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "buffers": [{"byteLength": at}], "bufferViews": views,
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1], "metallicFactor": 0}}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-1] * 3, "max": [1] * 3}, {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"},
                      {"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]}, {"bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC3"}],
    }  # fmt: skip
    if moving:
        d["animations"] = [{"name": "slide", "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}], "samplers": [{"input": 2, "output": 3}]}]
    j = json.dumps(d).encode()
    j += b" " * (-len(j) % 4)
    b = b"".join(parts)
    b += b"\0" * (-len(b) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b)
    return str(path)


@pytest.fixture
def stage(run, engine):
    p = run("project_create", name="stage", format="480x270", fps=10).data["project"]

    def go(**scene):
        r = run("edit", project=p, ops=[{"op": "scene3d", "at": 0, "duration": 1, **scene}]).data["results"]
        n = len(engine.store(p).doc.seq().tracks)
        fr = [f.astype(int) for f in engine.frames(engine.store(p).doc, None, [0.0, 0.5, 0.95], 480, {r["clip"]}, transparent=True)]
        assert n
        return r["clip"], fr

    return p, go


def spot(f, channel):
    """Centre (0..1) of the pixels where one colour channel clearly leads."""
    rest = [c for c in range(3) if c != channel]
    m = (f[..., 3] > 128) & (f[..., channel] > f[..., rest].max(2) + 40)
    return (np.nonzero(m)[1].mean() / f.shape[1], np.nonzero(m)[0].mean() / f.shape[0], m.mean()) if m.any() else (None, None, 0.0)


def test_text_shapes_and_keyframes(stage):
    _, go = stage
    _, fr = go(objects=[{"text": "HI", "color": "#1030ff", "position": [-1, 0, 0]}, {"shape": "sphere", "color": "#ff1010", "position": {"from": [1, 0, 0], "to": [1, 1.5, 0], "ease": "linear"}}], light="flat")
    blue, red0, red1 = spot(fr[0], 2), spot(fr[0], 0), spot(fr[2], 0)
    assert blue[0] < 0.5 < red0[0] and red1[1] < red0[1] - 0.15  # text left, ball right and rising
    assert fr[0][0, 0, 3] == 0  # transparent around


def test_everything_is_framed_without_a_camera(stage):
    _, go = stage
    _, fr = go(objects=[{"text": "A VERY LONG LINE OF TEXT", "color": "#1030ff"}], camera={"orbit": {"from": -30, "to": 30}}, light="flat")
    for f in fr:
        a = f[..., 3] > 60
        assert a.any() and not (a[:, 0].any() or a[:, -1].any() or a[0].any() or a[-1].any())


def test_models_load_and_play_their_animation(stage, tmp_path):
    _, go = stage
    cam = {"position": [0, 0, 9], "look_at": [0, 0, 0]}
    still, fr = go(objects=[{"model": cube_glb(tmp_path / "a.glb")}], camera=cam, light="flat")
    assert spot(fr[0], 0)[2] > 0.01 and spot(fr[0], 0)[0] == pytest.approx(0.5, abs=0.02)
    _, fr = go(objects=[{"model": cube_glb(tmp_path / "b.glb", moving=True)}], camera=cam, light="flat")
    assert spot(fr[2], 0)[0] > spot(fr[0], 0)[0] + 0.1
    del still


def test_check_reads_3d_text(run, stage):
    p, go = stage
    go(objects=[{"text": "TOO WIDE FOR THIS"}], camera={"position": [0, 0, 4], "look_at": [0, 0, 0]}, background="#101010")
    assert any("cut off" in i["what"] and "TOO WIDE" in i["what"] for i in run("check", project=p).data["issues"])


def test_settings_can_be_changed_later(run, engine, stage):
    p, go = stage
    c, fr = go(objects=[{"id": "ball", "shape": "sphere", "color": "#ff1010"}], light="flat")
    run("edit", project=p, ops=[{"op": "set", "clip": c, "html.scene.objects.ball.color": "#1030ff"}])
    f = engine.frames(engine.store(p).doc, None, [0.5], 480, {c}, transparent=True)[0].astype(int)
    assert spot(fr[1], 0)[2] > 0.02 and spot(f, 2)[2] > 0.02 and spot(f, 0)[2] == 0


@pytest.mark.parametrize(("scene", "says"), [
    ({"objects": []}, "needs objects"), ({"objects": [{"shape": "teapot"}]}, "teapot"), ({"objects": [{"shape": "box", "text": "x"}]}, "exactly one"), ({"objects": [{"shape": "box", "colour": "red"}]}, "colour"),
    ({"objects": [{"model": "/x/y.fbx"}]}, "glb"), ({"objects": [{"model": "/x/y.glb"}]}, "not found"), ({"objects": [{"shape": "box"}], "light": "disco"}, "disco"), ({"objects": [{"shape": "box", "parent": "q"}]}, "parent"),
])  # fmt: skip
def test_mistakes_are_explained(scene, says):
    with pytest.raises(UserError, match=says):
        s3.check(scene)


def test_a_broken_model_is_an_error_and_not_an_empty_picture(stage, tmp_path):
    _, go = stage
    (tmp_path / "bad.glb").write_bytes(b"not a model at all")
    with pytest.raises(UserError, match="could not be built"):
        go(objects=[{"model": str(tmp_path / "bad.glb")}])


def test_the_page_reads_only_its_own_files(tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "secret.txt").write_text("no")
    f = tmp_path / "m" / "a.glb"
    f.write_bytes(b"x")
    assert s3.serve(f"{s3.HOST}/asset/0/a.glb", [f]) == (b"x", "model/gltf-binary")
    assert s3.serve(f"{s3.HOST}/asset/0/../secret.txt", [f]) is None and s3.serve(f"{s3.HOST}/asset/0/%2e%2e/secret.txt", [f]) is None
    assert s3.serve(f"{s3.HOST}/../../pyproject.toml", [f]) is None and s3.serve(f"{s3.HOST}/build/three.module.js", [])
