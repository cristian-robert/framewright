"""Burned-in text is found with its look, taken out, and set again in other words. The clips are made here, so the truth is known."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg

W, H, FPS = 960, 540, 30


def ground(t: float) -> np.ndarray:
    """A camera panning over a painted wall."""
    import cv2

    rng = np.random.default_rng(4)
    wide = np.full((H, W + 400, 3), (120, 150, 110), np.uint8)
    for _ in range(60):
        x, y, r = int(rng.integers(0, W + 400)), int(rng.integers(0, H)), int(rng.integers(20, 90))
        cv2.circle(wide, (x, y), r, tuple(int(v) for v in rng.integers(40, 200, 3)), -1, cv2.LINE_AA)
    wide = cv2.GaussianBlur(wide, (0, 0), 1.5)
    x = 40 + t * 60
    return cv2.warpAffine(wide, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """(clip without text, photo without text)"""
    import cv2

    d = tmp_path_factory.mktemp("ground")
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(d / "wall.mp4")], stdin=subprocess.PIPE)
    assert p.stdin
    for i in range(3 * FPS):
        p.stdin.write(ground(i / FPS).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    y = np.linspace(0, 1, 700)[:, None, None]
    sky = (np.array([200, 140, 70]) * (1 - y) + np.array([120, 190, 240]) * y) * np.ones((700, 1000, 1))
    cv2.imwrite(str(d / "sky.png"), sky.astype(np.uint8))
    return str(d / "wall.mp4"), str(d / "sky.png")


CAPTIONS = [
    {"op": "add", "text": "Three simple steps", "at": 0.4, "duration": 1.1, "font": "Montserrat", "weight": 800, "size": 58, "color": "#FFE14D", "y": 440, "strokes": [{"color": "#000000", "width": 5}]},
    {"op": "add", "text": "Try it today", "at": 1.7, "duration": 1.0, "font": "Poppins", "weight": 700, "size": 46, "color": "#FFFFFF", "y": 440, "box": {"color": "#5B21B6", "pad_x": 22, "pad_y": 10, "radius": 12}},
    {"op": "add", "text": "Autumn", "at": 0.3, "duration": 2.4, "font": "Playfair Display", "weight": 700, "size": 74, "color": "#FFFFFF", "anchor": [0, 0.5], "x": {"kf": [[0, -260, "out_cubic"], [0.6, 60]]}, "y": 110, "align": "left"},
]  # fmt: skip


@pytest.fixture(scope="module")
def burned(files, engine, tmp_path_factory):
    """The clip and the photo with text burned in, through the same renderer that is asked to match it."""
    from framewright.server.tools import call

    d = tmp_path_factory.mktemp("burned")
    out = {}
    for name, src, size, ops in (("video", files[0], f"{W}x{H}", CAPTIONS), ("photo", files[1], "1000x700", [{"op": "add", "text": "Open Sunday", "at": 0, "duration": 1, "font": "Inter", "weight": 600, "size": 90, "color": "#FFFFFF", "x": 70, "y": 200, "anchor": [0, 0.5], "align": "left"}])):
        p = call(engine, "project_create", {"name": f"burn {name}", "format": size, "fps": FPS}).data["project"]
        a = call(engine, "media_import", {"project": p, "paths": [src]}).data["assets"][0].split()[0]
        call(engine, "edit", {"project": p, "ops": [{"op": "add", "asset": a, **({"duration": 1} if name == "photo" else {})}, *ops]})
        f = str(d / f"{name}.{'png' if name == 'photo' else 'mp4'}")
        call(engine, "export_still" if name == "photo" else "export", {"project": p, "path": f, **({"time": 0.5} if name == "photo" else {"options": {"crf": 16}, "wait": 200})})
        out[name] = f
    return out


@pytest.fixture(scope="module")
def swapped(burned, engine):
    """The video, analysed and cleaned once for all tests."""
    from framewright.server.tools import call

    p = call(engine, "project_create", {"name": "swap", "format": f"{W}x{H}", "fps": FPS}).data["project"]
    a = call(engine, "media_import", {"project": p, "paths": [burned["video"]]}).data["assets"][0].split()[0]
    found = call(engine, "media_tool", {"project": p, "tool": "burned_text", "asset": a, "params": {"every": 0.2}, "wait": 300}).data
    clean = call(engine, "media_tool", {"project": p, "tool": "remove_text", "asset": a, "wait": 600}).data
    return p, a, found, clean


def frames(path: str) -> np.ndarray:
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def test_words_times_and_look_are_found(swapped):
    by = {q["text"]: q for q in swapped[2]["texts"]}
    assert set(by) == {"Three simple steps", "Try it today", "Autumn"}
    a, b, c = by["Three simple steps"], by["Try it today"], by["Autumn"]
    step = 1 / FPS + 1e-3
    assert a["start"] == pytest.approx(0.4, abs=step) and a["end"] == pytest.approx(1.5, abs=step)
    assert b["start"] == pytest.approx(1.7, abs=step) and b["end"] == pytest.approx(2.7, abs=step)
    assert a["font"].startswith("Montserrat") and a["size_px"] == pytest.approx(58, rel=0.06) and a["outline"] == "#000000" and a["align"] == "center"
    assert b["font"].startswith("Poppins") and b["size_px"] == pytest.approx(46, rel=0.06) and b["color"] == "#FFFFFF" and "outline" not in b
    rgb = [int(b["plate"][i : i + 2], 16) for i in (1, 3, 5)]
    assert np.abs(np.array(rgb) - [0x5B, 0x21, 0xB6]).max() < 14
    assert np.abs(np.array([int(a["color"][i : i + 2], 16) for i in (1, 3, 5)]) - [0xFF, 0xE1, 0x4D]).max() < 16
    # it slides in from the left: followed back to when its first letters showed
    assert c["moves"] and c["start"] < 0.6 and c["end"] == pytest.approx(2.7, abs=step) and c["align"] == "left" and c["font"].startswith("Playfair")


def test_the_picture_behind_comes_back(swapped, engine, burned):
    p, _, _, r = swapped
    assert sorted(r["removed"]) == [1, 2, 3] and "still_readable" not in r and "traces" not in r
    clean = frames(engine.store(p).doc.asset(r["new_assets"][0]["asset"]).path)
    text = frames(burned["video"])
    assert len(clean) == len(text) == 3 * FPS
    was, now, away = [], [], []
    for i in range(0, 3 * FPS, 6):
        true = ground(i / FPS)[..., ::-1].astype(int)
        hit = np.abs(text[i].astype(int) - true).max(2) > 45
        if hit.sum() > 500:
            was.append(np.abs(text[i].astype(int) - true)[hit].mean())
            now.append(np.abs(clean[i].astype(int) - true)[hit].mean())
        away.append(np.abs(clean[i].astype(int) - text[i])[:300, 500:].mean())
    assert len(was) >= 9 and np.mean(was) > 60 and np.mean(now) < 0.13 * np.mean(was), (was, now)
    assert np.mean(away) < 2


def test_the_same_words_land_on_the_old_ones(swapped, run, engine, burned):
    """Set again with their own words, the texts must cover the burned-in ones: place, size, weight, colour, plate and movement."""
    p, a, _, _ = swapped
    s = run("edit", project=p, ops=[{"op": "add_sequence", "name": "same", "id": "same"}]).data["results"]["sequence"]
    run("edit", project=p, sequence=s, ops=[{"op": "add", "asset": a}])
    r = run("edit", project=p, sequence=s, ops=[{"op": "replace_text", "texts": {"Three simple steps": "Three simple steps", "Try it today": "Try it today", "Autumn": "Autumn"}}]).data["results"]
    assert len(r["clips"]) == 3
    d, text = engine.store(p).doc, frames(burned["video"])
    for i, least in ((14, 0.8), (30, 0.87), (66, 0.87)):
        f = engine.frames(d, s, [i / FPS], W)[0][..., :3].astype(int)
        true = ground(i / FPS)[..., ::-1].astype(int)
        old, new = (np.abs(v.astype(int) - true).max(2) > 60 for v in (text[i], f))
        assert (old & new).sum() / (old | new).sum() > least, i


def test_new_words_are_normal_text_clips(swapped, run, engine):
    p, a, found, _ = swapped
    n = {q["text"]: str(q["n"]) for q in found["texts"]}
    s = run("edit", project=p, ops=[{"op": "add_sequence", "name": "ro", "id": "ro", "width": 540, "height": 960}]).data["results"]["sequence"]
    run("edit", project=p, sequence=s, ops=[{"op": "add", "asset": a, "src_in": 0.5, "src_out": 2.5, "at": 1, "speed": 0.5, "fit": "contain"}])
    r = run("edit", project=p, sequence=s, ops=[{"op": "replace_text", "texts": {n["Three simple steps"]: "Trei pași simpli, pe care îi poate face oricine", n["Try it today"]: "", n["Autumn"]: "Toamnă"}}]).data["results"]
    d = engine.store(p).doc
    cs = {c.name: c for t in d.seq(s).tracks for c in t.clips if c.kind == "text"}
    assert len(cs) == 2 == len(r["texts"])
    a1, au = cs[f"Text {n['Three simple steps']}"], cs[f"Text {n['Autumn']}"]
    # source 0.4 to 1.5 s at half speed in a clip that starts at 1 s with source 0.5 s
    assert a1.start == pytest.approx(1.0, abs=0.04) and a1.end == pytest.approx(1 + (1.5 - 0.5) / 0.5, abs=0.08)
    k = 540 / W
    assert a1.text.size == pytest.approx(58 * k, rel=0.07) and a1.text.weight in (700, 800, 900) and a1.transform.anchor == [0.5, 0.5]
    assert a1.transform.y == pytest.approx(480 - H * k / 2 + 440 * k, abs=2)
    assert au.follow and au.follow["track"] in d.tracks_data
    from framewright.core.anim import EvalCtx
    from framewright.render.text import layout_text

    lay = layout_text(a1.text, EvalCtx(w=540, h=960), a1.text.text)
    assert lay.w <= 540 and len(lay.lines) == 2  # longer words take one more line


def test_what_is_missing_is_asked_for(swapped, run):
    p, a, _, _ = swapped
    s = run("edit", project=p, ops=[{"op": "add_sequence", "name": "err", "id": "err"}]).data["results"]["sequence"]
    run("edit", project=p, sequence=s, ops=[{"op": "add", "asset": a}])
    for texts, why in ((None, "no new words"), ({"1": "x"}, "No new words for text 2, 3"), ({"Nothing like it": "x"}, "No burned-in text"), (["x"], "1 texts for 3 places")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, sequence=s, ops=[{"op": "replace_text", "texts": texts}])


def test_a_photo_with_the_offline_steps_in_order(run, engine, burned, files):
    import cv2

    p = run("project_create", name="poster", format="1000x700", kind="photo").data["project"]
    a = run("media_import", project=p, paths=[burned["photo"]]).data["assets"][0].split()[0]
    c = run("edit", project=p, ops=[{"op": "add", "asset": a}]).data["results"]["clip"]
    with pytest.raises(UserError, match="burned_text|not known yet"):
        run("edit", project=p, ops=[{"op": "replace_text", "clip": c, "texts": {"1": "x"}}])
    with pytest.raises(UserError, match="not known yet"):
        run("media_tool", project=p, tool="remove_text", asset=a)
    q = run("media_tool", project=p, tool="burned_text", asset=a, wait=200).data["texts"][0]
    assert q["text"] == "Open Sunday" and q["font"].startswith("Inter") and q["size_px"] == pytest.approx(90, rel=0.05) and q["background"].startswith("easy") and q["align"] == "left"
    with pytest.raises(UserError, match="still in the picture"):
        run("edit", project=p, ops=[{"op": "replace_text", "clip": c, "texts": {"1": "x"}}])
    run("media_tool", project=p, tool="remove_text", asset=a, params={"items": [1]}, wait=200)
    r = run("edit", project=p, ops=[{"op": "replace_text", "clip": c, "texts": {"1": "Deschis duminică"}}]).data["results"]
    d = engine.store(p).doc
    true = cv2.imread(files[1])[..., ::-1].astype(int)
    bare = engine.frames(d, None, [0], 1000, {c})[0][..., :3].astype(int)
    assert np.abs(bare - true).max(2)[60:340].mean() < 3
    f = engine.frames(d, None, [0], 1000)[0][..., :3].astype(int)
    ink = np.abs(f - true).max(2) > 60
    xs = np.nonzero(ink.any(0))[0]
    assert xs[0] == pytest.approx(75, abs=8) and xs[-1] < 1000 - 40 and r["texts"][0]["was"] == "Open Sunday"


def test_text_over_a_face_is_called_too_hard(run, engine, tmp_path):
    from pathlib import Path

    face = Path(__file__).parents[1] / "samples" / "face.jpg"
    if not face.exists():
        pytest.skip("no sample")
    p = run("project_create", name="face", format="1200x1200", kind="photo").data["project"]
    a = run("media_import", project=p, paths=[str(face)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "fit": "cover"}])
    from framewright.server.faces import find

    x0, y0, x1, y1 = find(engine.frames(engine.store(p).doc, None, [0], 1200)[0][..., :3])[0]
    run("edit", project=p, ops=[{"op": "add", "text": "BIG NEWS", "size": 150, "weight": 900, "x": (x0 + x1) * 600, "y": (y0 + y1) * 600}])
    f = str(tmp_path / "face.png")
    run("export_still", project=p, path=f)
    b = run("media_import", project=p, paths=[f]).data["assets"][0].split()[0]
    r = run("media_tool", project=p, tool="burned_text", asset=b, wait=200).data
    q = next(t for t in r["texts"] if "NEWS" in t["text"])
    assert q["background"].startswith("hard") and "face" in q["background"] and str(q["n"]) in r["too_hard"]


# --------------------------------------------------------------------------- without text recognition or models


def _letters(text: str, stroke: dict | None = None) -> np.ndarray:
    """The words as our renderer sets them, on a full frame: BGR and alpha."""
    from framewright.core.anim import EvalCtx
    from framewright.core.model import TextSpec
    from framewright.render.text import render_text

    a, _, _, _ = render_text(TextSpec(text=text, font="Montserrat", weight=800, size=58, color="#FFFFFF", max_width=None, strokes=[stroke] if stroke else []), EvalCtx(w=W, h=W), 1.0)
    out = np.zeros((H, W, 4), np.float32)
    x, y = (W - a.shape[1]) // 2, 400 - a.shape[0] // 2
    out[y : y + a.shape[0], x : x + a.shape[1]] = a[..., [2, 1, 0, 3]].astype(np.float32) / (255 if a.dtype == np.uint8 else 1)
    return out


def _over(img: np.ndarray, ink: np.ndarray) -> np.ndarray:
    return np.clip(img * (1 - ink[..., 3:]) + ink[..., :3] * 255, 0, 255).astype(np.uint8)


def _block(text: str, ink: np.ndarray, start: float, end: float, ref: float):
    """What text recognition would hand over for one line."""
    from framewright.ai import _vision_textswap as ts

    def box(m: np.ndarray) -> list[float]:
        ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        return [xs[0] / W, ys[0] / H, (xs[-1] + 1) / W, (ys[-1] + 1) / H]

    on = ink[..., 3] > 0.5
    whole = box(on)
    cols = np.nonzero(on.any(0))[0]
    gap = int(np.argmax(np.diff(cols)))  # the space between the two words
    left, right = on.copy(), on.copy()
    left[:, cols[gap] + 1 :], right[:, : cols[gap + 1]] = False, False
    words = [[w, box(m)] for w, m in zip(text.split(), (left, right), strict=True)]
    px = (whole[0] * W, whole[1] * H, whole[2] * W, whole[3] * H)
    return ts.Block([{"text": text, "box": whole, "conf": 1.0, "words": words}], start, end, px, ref, [[t, *px] for t in np.arange(start, end, 0.1)]), left, right


def _film(path, picture) -> str:
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    assert p.stdin
    for i in range(36):
        p.stdin.write(picture(i).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return str(path)


@pytest.mark.parametrize("before", ["nothing", "another text"])
def test_a_text_that_builds_up_word_by_word_is_masked_from_its_first_word(tmp_path, before):
    """The first word stands alone for a while. If it were not masked then, the fill would copy it from there."""
    from framewright.ai import _vision_textswap as ts
    from framewright.ai._vision_io import Source
    from framewright.media.probe import probe
    from framewright.media.shown import bare

    ink, other = _letters("Good morning"), _letters("Good evening")
    b, left, _ = _block("Good morning", ink, 16 / FPS, 36 / FPS, 24 / FPS)
    first = ink * left[..., None]
    first[..., 3] = ink[..., 3] * left

    def picture(i: int) -> np.ndarray:
        if i < 6:
            return _over(ground(i / FPS), other) if before == "another text" else ground(i / FPS)
        return _over(ground(i / FPS), first if i < 16 else ink)

    a = probe(_film(tmp_path / "words.mp4", picture))
    src = Source(bare(a, "a test"))
    ts.study(b, [src.one(24 / FPS, "bgr24", (W, H)), src.one(30 / FPS, "bgr24", (W, H))], True)
    bs = [b]
    if before == "another text":
        c, *_ = _block("Good evening", other, 0.0, 6 / FPS, 2 / FPS)
        ts.study(c, [src.one(2 / FPS, "bgr24", (W, H))], True)
        bs.append(c)
    ts.follow(src, bs, 0.0, None, 0.85, lambda t: None)
    assert b.start == pytest.approx(6 / FPS, abs=1.1 / FPS) and b.end == pytest.approx(36 / FPS, abs=1.1 / FPS)
    hole = ts.place(b, 10 / FPS, W, H, 1 / FPS)
    assert hole is not None and hole[first[..., 3] > 0.1].all() and hole.mean() < 0.2
    if before == "another text":
        assert bs[1].end == pytest.approx(6 / FPS, abs=1.1 / FPS)


@pytest.mark.parametrize("source", ["sharp", "film"])
@pytest.mark.parametrize("width", [0, 3, 5, 8])
def test_the_outline_is_measured_to_half_a_pixel(width, source, tmp_path):
    from framewright.ai import _vision_textswap as ts
    from framewright.ai._vision_io import Source
    from framewright.media.probe import probe
    from framewright.media.shown import bare

    ink = _letters("Good morning", {"color": "#000000", "width": width} if width else None)
    b, *_ = _block("Good morning", _letters("Good morning"), 0.0, 1.0, 0.0)
    views = [_over(ground(t), ink) for t in (0.0, 0.5, 1.0)]
    if source == "film":
        src = Source(bare(probe(_film(tmp_path / "outline.mp4", lambda i: _over(ground(i / FPS), ink))), "a test"))
        views = [src.one(t, "bgr24", (W, H)) for t in (0.0, 0.5, 1.0)]
    ts.study(b, views, True)
    assert b.look["font"] == "Montserrat" and b.look["size"] == pytest.approx(58, rel=0.03)
    if width:
        assert b.look["stroke"]["width"] == pytest.approx(width, abs=0.7) and b.look["stroke"]["color"] == "#000000"
    else:
        assert b.look["stroke"] is None


def test_an_even_wall_is_no_outline():
    from framewright.ai import _vision_textswap as ts

    ink = _letters("Good morning")
    b, *_ = _block("Good morning", ink, 0.0, 1.0, 0.0)
    ts.study(b, [_over(np.full((H, W, 3), (110, 150, 120), np.uint8), ink)], False)
    assert b.look["stroke"] is None and b.look["plate"] is None
