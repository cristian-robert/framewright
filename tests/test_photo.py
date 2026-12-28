"""The photo tool, PSD exchange and quick file actions, on small generated pictures."""

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg, ffprobe
from framewright.interchange import psd
from framewright.photo import oneshot, see
from framewright.photo.files import read
from framewright.photo.geometry import inner, quad_size, tilt
from framewright.photo.presets import PRESETS
from framewright.photo.schema import STEPS, check
from framewright.server import quick
from framewright.server.engine import Engine

W, H = 480, 320


def scene(seed: int = 1) -> np.ndarray:
    """A small landscape: sky, sea with texture, a red ball as the subject, two upright posts."""
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W, 3), np.float32)
    y = np.linspace(0, 1, H)[:, None]
    a[:] = np.stack([0.45 + 0.35 * y, 0.62 + 0.2 * y, 0.88 - 0.05 * y], -1)
    a[190:] = np.array([0.12, 0.32, 0.36])
    n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=1)
    a[190:] += (n[190:] / n.std() * 0.03)[..., None]
    for x in (70, 400):
        a[110:215, x : x + 9] = 0.14
    cv2.circle(a, (235, 185), 62, (0.82, 0.20, 0.14), -1, cv2.LINE_AA)
    cv2.circle(a, (215, 162), 14, (0.96, 0.62, 0.55), -1, cv2.LINE_AA)
    return np.clip(a + rng.normal(0, 0.006, a.shape), 0, 1)


def write(path: Path, a: np.ndarray, **kw: object) -> Path:
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, **kw)
    return path


@pytest.fixture(scope="module")
def eng() -> Engine:
    return Engine()


@pytest.fixture(scope="module")
def pics(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("photo")
    a = scene()
    ex = Image.Exif()
    ex[271], ex[272], ex[274] = "Test", "Camera One", 1
    out = {"a": write(d / "a.jpg", a, quality=95, exif=ex, dpi=(240, 240)), "b": write(d / "b.png", scene(2)[:, ::-1]), "dir": d}
    m = np.zeros((H, W), np.float32)
    cv2.circle(m, (235, 185), 62, 1, -1, cv2.LINE_AA)
    out["cut"] = write(d / "cut.png", np.dstack([a, m]))
    big = cv2.resize(a, None, fx=1.25, fy=1.25)
    for i, x in enumerate((0, 90, 180)):
        out[f"pan{i}"] = write(d / f"pan{i}.png", _textured(big)[:, x : x + 420])
    lin = _textured(a) ** 2.2
    for i, e in enumerate((-2, 0, 2)):
        out[f"ev{i}"] = write(d / f"ev{i}.png", np.clip(lin * 2.0**e, 0, 1) ** (1 / 2.2))
    soft = cv2.GaussianBlur(a, (0, 0), 3)
    out["near"] = write(d / "near.png", np.concatenate([a[:, : W // 2], soft[:, W // 2 :]], 1))
    out["far"] = write(d / "far.png", np.concatenate([soft[:, : W // 2], a[:, W // 2 :]], 1))
    return out


def _textured(a: np.ndarray) -> np.ndarray:
    """Corners all over, which stitching and alignment need."""
    b = a.copy()
    rng = np.random.default_rng(9)
    for _ in range(260):
        x, y, s = int(rng.integers(0, b.shape[1])), int(rng.integers(0, b.shape[0])), int(rng.integers(3, 11))
        cv2.rectangle(b, (x, y), (x + s, y + s), rng.random(3).tolist(), -1)
    return np.clip(b, 0, 1)


def edit(eng: Engine, path: Path | list[Path], *edits: dict, preset: str | None = None) -> np.ndarray:
    """Run steps and return the float picture, without the file in between."""
    files = path if isinstance(path, list) else [path]
    p = read(eng, files[0])
    if len(files) > 1:
        p.group = [p, *(read(eng, f) for f in files[1:])]
    oneshot.work(p, oneshot.plan(list(edits), preset, p.w, p.h))
    assert np.isfinite(p.a).all()
    assert p.a.dtype == np.float32
    assert p.a.shape[2] == 4
    return p.a


BALL = {"type": "radial", "center": [0.49, 0.58], "size": [0.27, 0.4], "feather": 10}
# step -> (arguments, expected size or None when only "changed" matters)
CASES: dict[str, tuple[dict, tuple[int, int] | None]] = {
    "auto": ({}, (W, H)),
    "adjust": ({"exposure": 0.4, "contrast": 10, "highlights": -30, "shadows": 20, "whites": 5, "blacks": -5, "temperature": 8, "tint": 2, "vibrance": 15, "saturation": 5, "clarity": 20, "texture": 10, "dehaze": 10, "sharpen": 40, "noise_reduction": 20, "vignette": -30, "grain": 20}, (W, H)),
    "curves": ({"r": [[0, 0], [128, 150], [255, 255]], "master": [[0, 0.05], [1, 0.95]]}, (W, H)),
    "levels": ({"black": 20, "white": 230, "gamma": 1.2}, (W, H)),
    "hsl": ({"blue": {"hue": 20, "sat": -40, "lum": 10}, "red": [10, 10, 0]}, (W, H)),
    "color_grade": ({"shadows": "#1E5A78", "highlights": {"hue": 40, "sat": 25}, "balance": 10}, (W, H)),
    "white_balance": ({"kelvin": 9000}, (W, H)),
    "black_white": ({"mix": "red_filter", "tone": "#B08D5B"}, (W, H)),
    "look": ({"name": "portrait_400"}, (W, H)),
    "effect": ({"type": "glow", "params": {"radius": 40}}, (W, H)),
    "denoise": ({"amount": 60}, (W, H)),
    "sharpen": ({"amount": 90}, (W, H)),
    "blur": ({"radius": 30}, (W, H)),
    "dodge_burn": ({"sculpt": 0.3, "dodge": [[0.5, 0.5, 0.2, 0.5]]}, (W, H)),
    "local": ({"mask": BALL, "exposure": 0.6, "edits": [{"do": "black_white"}]}, (W, H)),
    "colour_match": ({}, (W, H)),
    "crop": ({"aspect": "1:1", "focus": "center"}, (H, H)),
    "straighten": ({"angle": 5}, None),
    "rotate": ({"angle": 90}, (H, W)),
    "flip": ({}, (W, H)),
    "perspective": ({"corners": [[0.1, 0.1], [0.9, 0.05], [0.95, 0.9], [0.05, 0.95]]}, None),
    "resize": ({"long_side": 240}, (240, 160)),
    "canvas": ({"aspect": "1:1", "fill": ["#112233", "#445566"]}, (W, W)),
    "trim": ({}, None),
    "upscale": ({"factor": 1.5, "method": "lanczos"}, (720, 480)),
    "lens_correction": ({"distortion": 40, "vignetting": 30, "defringe": 40}, (W, H)),
    "remove_background": ({"mask": BALL, "replace": "#FFFFFF", "shadow": "soft", "margin": 0.2, "aspect": "1:1"}, None),
    "background": ({"mask": BALL, "mode": "blur"}, (W, H)),
    "inpaint": ({"box": [0.14, 0.33, 0.17, 0.68], "method": "classic"}, (W, H)),
    "heal": ({"spots": [[215, 162, 16]]}, (W, H)),
    "clone": ({"source": [0.8, 0.2], "target": [0.5, 0.5], "radius": 0.1}, (W, H)),
    "lens_blur": ({"focus": 0.9}, (W, H)),
    "depth_fog": ({"amount": 60}, (W, H)),
    "text": ({"text": "Hello", "position": "bottom", "size": 160, "strokes": [{"color": "#000", "width": 8}]}, (W, H)),
    "shape": ({"shape": "ellipse", "w": "30%", "h": 200, "fill": "#FFCC00"}, (W, H)),
    "overlay": ({"width": 0.3, "position": "top_right", "rotation": 8}, (W, H)),
    "watermark": ({"text": "me", "tile": True}, (W, H)),
    "frame": ({"style": "polaroid"}, None),
    "rounded": ({"radius": 0.2}, (W, H)),
    "shadow": ({}, None),
    "background_fill": ({"fill": "#00FF00"}, (W, H)),
    "meme": ({"top": "one", "bottom": "two"}, (W, H)),
    "before_after": ({"style": "stacked", "gap": 0}, (W, 2 * H)),
    "clean_paper": ({}, (W, H)),
    "dpi": ({"dpi": 300, "width_mm": 50.8}, (600, 400)),
    "soft_proof": ({}, (W, H)),
    "hide_private": ({"boxes": [[0.1, 0.1, 0.4, 0.2]], "style": "pixels"}, (W, H)),
}  # fmt: skip
ELSEWHERE = {"dust", "red_eye", "retouch", "passport", "convert", "strip_metadata", "sizes", "collage", "hdr_merge", "panorama", "focus_stack"}
ELSEWHERE |= {"metadata", "save_preset", "import_preset", "delete_preset", "list_presets", "cull", "replace_sky"}  # tests/test_photo_colour.py


def test_every_step_is_covered() -> None:
    assert set(CASES) | ELSEWHERE == set(STEPS)


@pytest.mark.parametrize("name", CASES)
def test_step(eng: Engine, pics: dict[str, Path], name: str) -> None:
    args, size = CASES[name]
    src = pics["a"]
    if name in ("colour_match",):
        args = {"reference": str(pics["cut"]), **args}
    if name == "overlay":
        args = {"image": str(pics["b"]), **args}
    if name in ("trim", "background_fill"):
        src = pics["cut"]
    a = edit(eng, src, {"do": name, **args})
    was = read(eng, src).a
    if size:
        assert (a.shape[1], a.shape[0]) == size
    if a.shape == was.shape:
        moved = float(np.abs(np.clip(a, 0, 1) - was).mean())
        assert moved > 1e-4, f"{name} changed nothing"
        assert moved < 0.6


@pytest.mark.parametrize("name", [p for p in PRESETS if not any(e["do"] in ("remove_background", "retouch", "passport", "background", "local") for e in PRESETS[p]["edits"])])
def test_preset(eng: Engine, pics: dict[str, Path], name: str) -> None:
    a = edit(eng, pics["a"], preset=name)
    assert min(a.shape[:2]) > 30
    assert 0.01 < float(np.clip(a[..., :3], 0, 1).mean()) < 0.999


def test_presets_are_valid() -> None:
    assert len(PRESETS) >= 30
    for name in PRESETS:
        assert oneshot.plan([], name, 1000, 800)
    assert oneshot.plan([], "passport:us", 10, 10)[1][1]["country"] == "us"
    assert oneshot.plan([], "passport:40x60", 10, 10)[1][1]["size_mm"] == "40x60"
    assert "auto" in oneshot.HELP
    assert "passport" in oneshot.HELP


# --------------------------------------------------------------------------- what the steps promise


def test_straighten_measures_the_tilt(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    p = read(eng, pics["a"])
    from framewright.photo.geometry import turn

    for deg in (-4.0, 3.0):
        q = read(eng, pics["a"])
        turn(q, deg)
        a, sure, _ = tilt(q)
        assert abs(a - deg) < 0.4, deg
        assert sure > 0.12
    assert abs(tilt(p)[0]) < 0.3
    w, h = inner(400, 300, 10)
    assert w < 400
    assert abs(w / h - 4 / 3) < 1e-6


def test_paper_keeps_its_shape() -> None:
    f, (w, h) = 3000.0, (4000, 3000)
    c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
    pts = np.array([[-105, -148.5, 0], [105, -148.5, 0], [105, 148.5, 0], [-105, 148.5, 0]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T + [10, 5, 450]
    W2, H2 = quad_size(pts[:, :2] / pts[:, 2:] * f + [w / 2, h / 2], w, h)
    assert abs(W2 / H2 / (210 / 297) - 1) < 0.02


def test_white_balance_removes_a_cast(eng: Engine, tmp_path: Path) -> None:
    a = np.full((200, 300, 3), 0.5, np.float32) + np.random.default_rng(0).normal(0, 0.08, (200, 300, 1))
    f = write(tmp_path / "cast.png", a * [1.12, 1.0, 0.72])
    b = edit(eng, f, {"do": "white_balance", "mode": "auto"})[..., :3].reshape(-1, 3).mean(0)
    assert np.ptp(b) < 0.03
    c = edit(eng, f, {"do": "white_balance", "pick": [0.5, 0.5]})[..., :3].reshape(-1, 3).mean(0)
    assert np.ptp(c) < 0.04


def test_local_stays_inside_its_mask(eng: Engine, pics: dict[str, Path]) -> None:
    was = read(eng, pics["a"]).a
    a = edit(eng, pics["a"], {"do": "local", "mask": {"type": "box", "box": [0, 0, 0.5, 1]}, "exposure": 1})
    d = np.abs(a - was).max(-1)
    assert d[:, : W // 2 - 4].mean() > 0.05
    assert d[:, W // 2 + 4 :].max() < 1e-4


@pytest.mark.parametrize(("spec", "inside", "outside"), [
    ({"type": "linear", "from": [0.5, 0], "to": [0.5, 1]}, (5, 240), (315, 240)), (BALL, (185, 235), (20, 20)), ({"type": "luminance", "low": 0, "high": 0.25}, (150, 74), (20, 240)),
    ({"type": "color", "pick": [0.51, 0.66], "tolerance": 0.15}, (215, 240), (20, 240)), ({"type": "brush", "points": [[0.2, 0.2], [0.8, 0.2]], "size": 0.1}, (64, 240), (250, 240)),
    ({"type": "path", "points": [[0, 0], [1, 0], [0, 1]]}, (20, 20), (300, 460)), ([{"type": "box", "box": [0, 0, 1, 1]}, {**BALL, "mode": "subtract"}], (20, 20), (185, 235)), ({"type": "box", "box": [0, 0, 0.5, 0.5], "invert": True}, (300, 400), (20, 20)),
])  # fmt: skip
def test_masks(eng: Engine, pics: dict[str, Path], spec: object, inside: tuple[int, int], outside: tuple[int, int]) -> None:
    m, _ = see.select(read(eng, pics["a"]), spec)
    assert m.shape == (H, W)
    assert m[inside] > 0.9
    assert m[outside] < 0.1


def test_sky_is_found(eng: Engine, pics: dict[str, Path]) -> None:
    m, _ = see.sky(read(eng, pics["a"]))
    assert m[:80].mean() > 0.9
    assert m[230:].mean() < 0.05


def test_cutout_is_clean(eng: Engine, pics: dict[str, Path]) -> None:
    a = edit(eng, pics["cut"], {"do": "remove_background", "replace": "#FFFFFF", "margin": 0.25, "aspect": "1:1"})
    assert a.shape[0] == a.shape[1]
    assert a[:6].min() > 0.99  # pure white around it
    h = a.shape[0]
    assert a[h // 2, h // 2, 0] > a[h // 2, h // 2, 2] + 0.3  # the red ball in the middle


def test_red_eye_and_heal(eng: Engine, tmp_path: Path) -> None:
    a = np.full((200, 300, 3), (0.80, 0.62, 0.52), np.float32)
    cv2.circle(a, (100, 100), 9, (0.85, 0.12, 0.12), -1, cv2.LINE_AA)
    f = write(tmp_path / "eye.png", a)
    b = edit(eng, f, {"do": "red_eye", "eyes": [[100, 100]], "size": 14})
    assert np.ptp(b[100, 100, :3]) < 0.08
    assert np.abs(b[20, 20, :3] - a[20, 20]).max() < 0.01
    c = edit(eng, f, {"do": "heal", "spots": [[100, 100, 13]]})
    assert np.abs(c[100, 100, :3] - a[20, 20]).max() < 0.03


def test_dust_goes_and_clean_pictures_stay(eng: Engine, tmp_path: Path) -> None:
    clean = scene()
    bad = clean.copy()
    hurt = np.zeros((H, W), np.float32)
    for x, y in ((120, 40), (300, 60), (330, 250), (60, 280)):
        cv2.line(bad, (x, y), (x + 6, y + 34), (0.95, 0.95, 0.95), 1, cv2.LINE_AA)
        cv2.line(hurt, (x, y), (x + 6, y + 34), 1, 1, cv2.LINE_AA)
    a = edit(eng, write(tmp_path / "bad.png", bad), {"do": "dust"})[..., :3]
    m = hurt > 0.5
    assert np.abs(a - clean)[m].mean() < 0.2 * np.abs(bad - clean)[m].mean()
    f = write(tmp_path / "clean.png", clean)
    assert np.abs(edit(eng, f, {"do": "dust"}) - read(eng, f).a).max() == 0


def test_faces_are_optional(eng: Engine, pics: dict[str, Path]) -> None:
    for name in ("passport", "red_eye"):
        with pytest.raises(UserError, match="face"):
            edit(eng, pics["a"], {"do": name})


# --------------------------------------------------------------------------- joining


def test_joins(eng: Engine, pics: dict[str, Path]) -> None:
    a = edit(eng, [pics["a"], pics["b"], pics["cut"]], {"do": "collage", "width": 900, "layout": "mosaic", "focus": "center"})
    assert a.shape[1] == 900
    for lay in ("grid", "strip", "column", "hero"):
        assert edit(eng, [pics["a"], pics["b"]], {"do": "collage", "width": 600, "layout": lay, "focus": "center"}).shape[1] == 600
    h = edit(eng, [pics["ev0"], pics["ev1"], pics["ev2"]], {"do": "hdr_merge"})[..., :3]
    one = read(eng, pics["ev2"]).a[..., :3]
    assert (h.max(-1) > 0.99).mean() < 0.5 * (one.max(-1) > 0.99).mean()
    p = edit(eng, [pics["pan0"], pics["pan1"], pics["pan2"]], {"do": "panorama"})
    assert p.shape[1] > 500
    s = edit(eng, [pics["near"], pics["far"]], {"do": "focus_stack", "align": False})[..., :3]
    ref = read(eng, pics["a"]).a[..., :3]
    lap = lambda x: float(np.abs(cv2.Laplacian(x[..., 1], cv2.CV_32F)).mean())  # noqa: E731
    assert lap(s) > 0.85 * lap(ref)
    with pytest.raises(UserError, match="several photos"):
        oneshot.run(eng, str(pics["a"]), None, [{"do": "collage"}])


# --------------------------------------------------------------------------- files


def test_original_is_never_overwritten(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    f = write(tmp_path / "x.jpg", scene())
    raw = f.read_bytes()
    one = oneshot.run(eng, str(f), None, [{"do": "flip"}]).data
    assert Path(one["path"]).name == "x-edited.jpg"
    assert Path(oneshot.run(eng, str(f), None, [{"do": "flip"}]).data["path"]).name == "x-edited.jpg"  # our own result may be replaced
    write(tmp_path / "x-edited.jpg", scene(3))  # someone else's file may not
    assert Path(oneshot.run(eng, str(f), None, [{"do": "flip"}]).data["path"]).name == "x-edited-2.jpg"
    with pytest.raises(UserError, match="never overwritten"):
        oneshot.run(eng, str(f), str(f), [{"do": "flip"}])
    assert f.read_bytes() == raw
    n = len(list(tmp_path.iterdir()))
    out = oneshot.run(eng, str(f), None, [{"do": "flip"}], None, True)
    assert "path" not in out.data
    assert out.images
    assert len(list(tmp_path.iterdir())) == n


def test_metadata(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    keep = oneshot.run(eng, str(pics["a"]), str(tmp_path / "k.jpg"), [{"do": "resize", "width": 200}]).data
    with Image.open(keep["path"]) as im:
        assert im.getexif()[272] == "Camera One"
        assert im.size == (200, 133)
        assert round(im.info["dpi"][0]) == 240
    gone = oneshot.run(eng, str(pics["a"]), str(tmp_path / "s.jpg"), [{"do": "strip_metadata"}]).data
    with Image.open(gone["path"]) as im:
        assert len(im.getexif()) == 0


def test_orientation_is_applied(eng: Engine, tmp_path: Path) -> None:
    ex = Image.Exif()
    ex[274] = 6
    f = write(tmp_path / "r.jpg", scene(), exif=ex)
    r = oneshot.run(eng, str(f), str(tmp_path / "o.jpg"), [{"do": "auto"}]).data
    with Image.open(r["path"]) as im:
        assert im.size == (H, W)
        assert im.getexif().get(274, 1) == 1


@pytest.mark.parametrize("fmt", ["jpg", "png", "webp", "avif", "heic", "tiff", "bmp", "pdf"])
def test_formats(eng: Engine, pics: dict[str, Path], tmp_path: Path, fmt: str) -> None:
    r = oneshot.run(eng, str(pics["cut"]), str(tmp_path) + "/", [{"do": "convert", "format": fmt, "quality": 80}]).data
    f = Path(r["path"])
    assert f.stat().st_size > 500
    if fmt != "pdf":
        from framewright.media.images import load_image

        a = load_image(str(f))
        assert a.shape[:2] == (H, W)
        assert (a[..., 3].min() < 0.1) == (fmt in ("png", "webp", "avif", "heic", "tiff"))


def test_size_limit_and_depth(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    for fmt in ("jpg", "webp", "png"):
        r = oneshot.run(eng, str(pics["a"]), str(tmp_path / f"s.{fmt}"), [{"do": "convert", "max_kb": 9}]).data
        assert Path(r["path"]).stat().st_size <= 9000, fmt
    r = oneshot.run(eng, str(pics["a"]), str(tmp_path / "deep.png"), [{"do": "convert", "bits": "16"}]).data
    u = cv2.imread(r["path"], cv2.IMREAD_UNCHANGED)
    assert u.dtype == np.uint16
    with Image.open(r["path"]) as im:
        im.load()
        assert im.info.get("icc_profile")


def test_batch(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    (tmp_path / "in").mkdir()
    for i in range(3):
        write(tmp_path / "in" / f"{i}.jpg", scene(i))
    (tmp_path / "in" / "broken.jpg").write_bytes(b"not a picture")
    r = oneshot.run(eng, str(tmp_path / "in"), str(tmp_path / "out"), [{"do": "resize", "width": 100}])
    assert r.data["photos"] == 3
    assert "broken.jpg" in r.data["failed"][0]["input"]
    assert len(list((tmp_path / "out").iterdir())) == 3
    assert r.images
    with pytest.raises(UserError, match="folder"):
        oneshot.run(eng, str(tmp_path / "in" / "[0-9].jpg"), str(tmp_path / "one.jpg"), [{"do": "flip"}])


def test_sizes(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    r = oneshot.run(eng, str(pics["a"]), str(tmp_path / "pack"), [{"do": "sizes", "platforms": ["instagram_square", "x_header", "320x200"], "focus": "center"}]).data
    got = {f["path"]: f["size"] for f in r["files"]}
    assert got == {"a-instagram_square.jpg": "1080x1080", "a-x_header.jpg": "1500x500", "a-320x200.jpg": "320x200"}
    assert len(list((tmp_path / "pack").iterdir())) == 3


def test_look_without_edits(eng: Engine, pics: dict[str, Path]) -> None:
    d = oneshot.run(eng, str(pics["a"])).data
    assert d["size"] == f"{W}x{H}"
    assert "path" in d
    assert d["camera"]["camera"] == "Camera One"


@pytest.mark.parametrize(("bad", "say"), [
    ({"do": "adjst"}, "Close: adjust"), ({"do": "adjust", "exposure": 9}, "outside"), ({"do": "adjust", "exposur": 1}, "exposure"), ({"do": "adjust"}, "every slider is 0"), ({"exposure": 1}, "step name"),
    ({"do": "crop"}, "aspect"), ({"do": "text"}, "needs 'text'"), ({"do": "text", "text": "x", "font_size": 4}, "font_size"), ({"do": "look", "name": "nope"}, "nope"), ({"do": "effect", "type": "blurr"}, "blurr"),
    ({"do": "local", "mask": "sun"}, "mask"), ({"do": "local", "mask": "sky", "edits": [{"do": "crop", "aspect": 1}]}, "mask"), ({"do": "resize", "width": "wide"}, "number"), ({"do": "convert", "format": "xyz"}, "Options"),
    ({"do": "canvas", "aspect": "1:1", "fill": "nocolour"}, "background"), ({"do": "vibrance"}, "parameter of 'adjust'"),
])  # fmt: skip
def test_errors_help(eng: Engine, pics: dict[str, Path], bad: dict, say: str) -> None:
    with pytest.raises(UserError) as e:
        oneshot.run(eng, str(pics["a"]), None, [bad], None, True)
    assert say in str(e.value)


def test_effect_parameters_may_be_called_type(eng: Engine, pics: dict[str, Path]) -> None:
    from framewright.render.registry import registry

    spec = registry().get("effect", "wave")
    assert "type" in spec.params
    was = read(eng, pics["a"]).a
    a = edit(eng, pics["a"], {"do": "effect", "type": "wave", "params": {"type": spec.params["type"]["options"][-1]}})
    assert np.abs(a - was).mean() > 1e-4


def test_tools_that_cannot_run_leave_a_way_out(eng: Engine, pics: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from framewright.ai import registry as reg

    def refuse(text: str) -> object:
        def fn(*_: object) -> None:
            raise UserError(text)

        return fn

    def swap(name: str, text: str) -> None:
        t = reg.tools()[name]
        monkeypatch.setitem(reg.TOOLS, name, reg.Tool(t.id, t.kind, t.desc, t.params, refuse(text)))  # type: ignore[arg-type]

    for text in ("The Apple vision helper is not built", "This tool needs onnxruntime", "Text search needs the tokenizers package", "Could not download model x", "Not enough disk space for model x"):
        swap("saliency", text)
        with pytest.raises(see.Missing):
            see.ask(read(eng, pics["a"]), "saliency", {})
    swap("saliency", "No clear subject found in a.jpg")
    with pytest.raises(UserError) as e:
        see.ask(read(eng, pics["a"]), "saliency", {})
    assert not isinstance(e.value, see.Missing)  # it ran and found nothing
    swap("upscale", "a.jpg is already 9000x9000; 2x would be too large")
    assert edit(eng, pics["a"], {"do": "upscale", "factor": 2}).shape[:2] == (2 * H, 2 * W)
    with pytest.raises(UserError, match="too large"):
        edit(eng, pics["a"], {"do": "upscale", "factor": 2, "method": "ai"})


def test_check_fills_defaults() -> None:
    s, o = check({"do": "bw"})
    assert s.id == "black_white"
    assert o["mix"] == "neutral"


# --------------------------------------------------------------------------- PSD


def test_psd_round_trip(eng: Engine, pics: dict[str, Path], tmp_path: Path) -> None:
    from framewright.core.model import Clip, Transform
    from framewright.media.probe import probe

    pytest.importorskip("psd_tools")
    st = eng.library.create("psd test", W, H, kind="photo", background="#FFFFFF")
    a = probe(pics["a"])
    with st.edit("setup") as doc:
        doc.assets[a.id] = a
        clips = doc.seq().tracks[0].clips
        clips.append(Clip(kind="image", name="Photo", asset=a.id, duration=5))
        clips.append(Clip(kind="solid", name="Tint", color="#FF8800", size=[200, 100], duration=5, opacity=0.5, blend="multiply", transform=Transform(x=150, y=100), start=0.0))
    r = psd.export_psd(eng, st.doc.id, str(tmp_path / "x.psd"))
    assert [x["name"] for x in r["layers"]] == ["Background", "Photo", "Tint"]
    assert r["layers"][2] == {"name": "Tint", "box": [50, 50, 250, 150], "opacity": 0.5, "blend": "multiply"}
    before = eng.frames(st.doc, None, [0.0])[0]
    back = eng.library.create("psd back", W, H, kind="photo")
    got = psd.import_psd(eng, back.doc.id, r["path"])
    assert len(got["layers"]) == 3
    assert got["layers"][2]["position"] == [50, 50]
    after = eng.frames(back.doc, got["sequence"], [0.0])[0]
    assert np.abs(before[..., :3].astype(int) - after[..., :3].astype(int)).mean() < 1.5


# --------------------------------------------------------------------------- quick


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("quick")
    make = lambda f, size, rate, *x: subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d=2", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2", "-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", *x, str(d / f)], check=True)  # noqa: E731
    make("a.mp4", "320x180", 30)
    make("b.mp4", "320x180", 30)
    make("c.mp4", "240x240", 25, "-an")
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=880:r=44100:d=1", str(d / "s.wav")], check=True)
    return {"a": d / "a.mp4", "b": d / "b.mp4", "c": d / "c.mp4", "s": d / "s.wav", "dir": d}


def _q(eng: Engine, action: str, src: object, out: Path | None = None, **o: object) -> dict:
    r = quick.run(eng, action, src, str(out) if out else None, o)  # type: ignore[arg-type]
    return r if isinstance(r, dict) else r.data


def test_quick_info_and_trim(eng: Engine, clip: dict[str, Path], tmp_path: Path) -> None:
    a = str(clip["a"])
    d = _q(eng, "info", a)
    assert (d["size"], d["aspect"], d["fps"]) == ("320x180", "16:9", 30)
    t = _q(eng, "trim", a, tmp_path / "t.mp4", start=0.5, end=1.5)
    assert abs(t["duration"] - 1.0) < 0.04
    assert "exact" in t["cut"]
    c = _q(eng, "trim", a, tmp_path / "tc.mp4", start=0.7, end=1.5, exact=False)
    assert "copied" in c["cut"]
    assert "0.500s" in c["cut"]
    assert 0.95 < c["duration"] < 1.15  # from the keyframe, plus the frames a copy cannot split
    from framewright.media.probe import probe

    first, want = quick._shots(probe(tmp_path / "tc.mp4"), [0.0])[0], quick._shots(probe(a), [0.5])[0]
    assert np.abs(first.astype(int) - want.astype(int)).mean() < 0.5  # it really starts at the keyframe it names
    with pytest.raises(UserError, match="never overwritten"):
        _q(eng, "trim", a, clip["a"], start=0.5)
    with pytest.raises(UserError, match="Options"):
        _q(eng, "trim", a, None, begin=1)


def test_quick_concat(eng: Engine, clip: dict[str, Path], tmp_path: Path) -> None:
    same = _q(eng, "concat", [str(clip["a"]), str(clip["b"])], tmp_path / "s.mp4")
    assert "copied" in same["how"]
    assert abs(same["duration"] - 4) < 0.15
    mixed = _q(eng, "concat", [str(clip["a"]), str(clip["c"])], tmp_path / "m.mp4")
    assert "encoded" in mixed["how"]
    assert mixed["size"] == "320x180"
    assert mixed["fps"] == 30
    assert abs(mixed["duration"] - 4) < 0.1


def test_quick_audio(eng: Engine, clip: dict[str, Path], tmp_path: Path) -> None:
    x = _q(eng, "extract_audio", str(clip["a"]), tmp_path / "x.m4a")
    assert "copied" in x["how"]
    assert abs(x["duration"] - 2) < 0.1
    assert _q(eng, "extract_audio", str(clip["a"]), None, format="mp3")["codec"] == "mp3"
    r = _q(eng, "replace_audio", str(clip["a"]), tmp_path / "r.mp4", audio=str(clip["s"]), keep_original_db=-12)
    assert abs(r["duration"] - 2) < 0.1
    assert r["codec"] == "h264"
    assert "ends" in r["note"]
    with pytest.raises(UserError, match="no sound"):
        _q(eng, "extract_audio", str(clip["c"]))


def test_quick_picture(eng: Engine, clip: dict[str, Path], tmp_path: Path) -> None:
    a = str(clip["a"])
    g = _q(eng, "gif", a, tmp_path / "g.gif", start=0, end=1, width=160, fps=10)
    assert g["size"] == "160x90"
    f = _q(eng, "frame", a, tmp_path / "f.png", time=1)
    assert f["size"] == "320x180"
    s = _q(eng, "speed", a, tmp_path / "v.mp4", factor=2)
    assert abs(s["duration"] - 1) < 0.08
    z = _q(eng, "resize", a, tmp_path / "z.mp4", width=200, height=200)
    assert z["size"] == "200x200"
    r = _q(eng, "rotate", a, tmp_path / "r.mp4", degrees=90)
    assert r["size"] == "180x320"
    assert "tag" in r["how"]
    e = _q(eng, "rotate", a, tmp_path / "e.mp4", degrees=90, exact=True)
    assert e["size"] == "180x320"
    import cv2 as cv

    def first(p: str) -> np.ndarray:  # as a player shows it
        subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", p, "-frames:v", "1", str(tmp_path / "o.png")], check=True)
        return cv.imread(str(tmp_path / "o.png")).astype(int)

    assert np.abs(first(r["path"]) - first(e["path"])).mean() < 6  # both turn the same way
    c = _q(eng, "contact_sheet", a, tmp_path / "c.jpg", count=6, width=600)
    assert c["frames"] == 6


def test_quick_convert(eng: Engine, clip: dict[str, Path], tmp_path: Path) -> None:
    r = _q(eng, "convert", str(clip["a"]), tmp_path / "h.mp4", preset="h264", height=90)
    assert "160x90" in r["video"]
    assert abs(r["duration"] - 2) < 0.1
    with pytest.raises(UserError, match="writes"):
        _q(eng, "convert", str(clip["a"]), tmp_path / "h.webm", preset="h264")
    n = subprocess.run([ffprobe(), "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", r["path"]], capture_output=True, text=True).stdout.split()
    assert sorted(n) == ["audio", "video"]
