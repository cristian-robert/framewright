"""App icons from one mark: every file as Xcode, Android and browsers expect it, and honest warnings."""

from __future__ import annotations

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw

from framewright.core.errors import UserError
from framewright.stills import icons

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><path d="M22 86c0-24 34-20 34-38 0-9-8-14-17-14" fill="none" stroke="#0E8F63" stroke-width="16" stroke-linecap="round"/><circle cx="84" cy="60" r="20" fill="#FF7A1A"/></svg>'


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("icons")
    (d / "logo.svg").write_text(SVG)
    return d / "out", icons.make(d / "logo.svg", d / "out", {"background": "#FFF7E8", "name": "Stride"})


def test_files_and_their_kinds(made):
    out, r = made
    want = {
        "ios/AppIcon.appiconset/AppIcon.png": (1024, "RGB"), "ios/AppIcon.appiconset/AppIcon-dark.png": (1024, "RGBA"), "ios/AppIcon.appiconset/AppIcon-tinted.png": (1024, "RGB"), "play/icon-512.png": (512, "RGBA"),
        "android/res/mipmap-mdpi/ic_launcher_foreground.png": (108, "RGBA"), "android/res/mipmap-xxxhdpi/ic_launcher_foreground.png": (432, "RGBA"), "android/res/mipmap-xxxhdpi/ic_launcher_monochrome.png": (432, "RGBA"),
        "android/res/mipmap-xxhdpi/ic_launcher_round.png": (144, "RGBA"), "web/apple-touch-icon.png": (180, "RGB"), "web/icon-192.png": (192, "RGBA"), "web/icon-maskable-512.png": (512, "RGB"), "ios/Splash.imageset/splash-dark-2732x2732.png": (2732, "RGB"),
        "android/res/drawable-xxxhdpi/splash_icon.png": (1152, "RGBA"),
    }  # fmt: skip
    for f, (px, mode) in want.items():
        im = Image.open(out / f)
        assert im.size == (px, px) and im.mode == mode, f
    assert "warnings" not in r and r["background"] == "#FFF7E8"
    assert Image.open(out / "ios/AppIcon.appiconset/AppIcon.png").getpixel((2, 2)) == (255, 247, 232)
    dark = np.asarray(Image.open(out / "ios/AppIcon.appiconset/AppIcon-dark.png"))
    assert dark[2, 2, 3] == 0 and dark[..., 3].max() == 255  # the system puts its own dark ground behind it
    gray = np.asarray(Image.open(out / "ios/AppIcon.appiconset/AppIcon-tinted.png")).astype(int)
    assert np.ptp(gray, 2).max() <= 1 and gray.max() > 230 and gray[2, 2, 0] == 0
    assert (out / "play/icon-512.png").stat().st_size < 1024 * 1000
    assert sorted(Image.open(out / "web/favicon.ico").info["sizes"]) == [(16, 16), (32, 32), (48, 48)]


def test_descriptions_name_files_that_exist(made):
    out, _ = made
    for d in ("ios/AppIcon.appiconset", "ios/Splash.imageset"):
        c = json.loads((out / d / "Contents.json").read_text())
        assert c["images"] and all((out / d / q["filename"]).exists() for q in c["images"])
    looks = [q.get("appearances", [{}])[0].get("value") for q in json.loads((out / "ios/AppIcon.appiconset/Contents.json").read_text())["images"]]
    assert looks == [None, "dark", "tinted"]
    ns = "{http://schemas.android.com/apk/res/android}drawable"
    root = ET.parse(out / "android/res/mipmap-anydpi-v26/ic_launcher.xml").getroot()
    assert {q.tag: q.get(ns) for q in root} == {"background": "@color/ic_launcher_background", "foreground": "@mipmap/ic_launcher_foreground", "monochrome": "@mipmap/ic_launcher_monochrome"}
    assert "#FFF7E8" in (out / "android/res/values/ic_launcher_background.xml").read_text()
    web = json.loads((out / "web/site.webmanifest").read_text())
    assert web["name"] == "Stride" and {q["purpose"] for q in web["icons"]} == {"any", "maskable"} and all((out / "web" / q["src"].lstrip("/")).exists() for q in web["icons"])
    ET.parse(out / "web/favicon.svg")


def test_svg_favicon_looks_like_the_png(made):
    from framewright.render.shapes import render_svg

    out, _ = made
    a = render_svg(str(out / "web/favicon.svg"), 512, 512).astype(int)
    orange = lambda q: np.argwhere(np.abs(q[..., :3] - [255, 122, 26]).max(2) < 30)  # noqa: E731
    b = np.asarray(Image.open(out / "web/favicon.ico").convert("RGBA").resize((512, 512))).astype(int)
    assert len(orange(a)) and np.abs(orange(a).mean(0) - orange(b).mean(0)).max() < 14


def test_mark_stays_in_the_safe_zone_or_it_is_said(made, tmp_path):
    out, _ = made
    fg = np.asarray(Image.open(out / "android/res/mipmap-xxxhdpi/ic_launcher_foreground.png"))
    ys, xs = np.nonzero(fg[..., 3] > 24)
    assert np.hypot(xs - 215.5, ys - 215.5).max() <= 432 * 33 / 108 + 1 and np.ptp(xs) > 432 * 40 / 108
    m = np.asarray(Image.open(out / "web/icon-maskable-512.png")).astype(int)
    ys, xs = np.nonzero(np.abs(m - [255, 247, 232]).max(2) > 24)
    assert np.hypot(xs - 255.5, ys - 255.5).max() <= 512 * 0.4 + 1
    (tmp_path / "logo.svg").write_text(SVG)
    r = icons.make(tmp_path / "logo.svg", tmp_path / "big", {"scale": 1.5, "for": ["android", "web"]})
    said = " ".join(r["warnings"])
    assert "safe zone of Android" in said and "maskable" in said
    fits = float(said.split("scale ")[1].split(" ")[0])
    r = icons.make(tmp_path / "logo.svg", tmp_path / "fits", {"scale": fits, "for": ["android"]})
    assert not any("safe zone of Android" in w for w in r.get("warnings", []))


def _word(path, text, size):
    from framewright.stills import draw as dr

    r = dr.Raster(1400, 500)
    dr.block(text, dr.Style("Montserrat", 700, "left", 1.0, 0), size, 1300, lines=1, color=(0.1, 0.1, 0.3, 1)).draw(r.canvas, 40, 40)
    Image.fromarray(icons._straight(r.done()), "RGBA").save(path)


def test_unreadable_marks_are_named(tmp_path):
    _word(tmp_path / "letter.png", "S", 400)
    _word(tmp_path / "word.png", "Mealplanner", 200)
    good = icons.make(tmp_path / "letter.png", tmp_path / "a", {"for": "web"})
    bad = icons.make(tmp_path / "word.png", tmp_path / "b", {"for": "web"})
    assert not any("16 px" in w for w in good.get("warnings", [])) and any("not readable at 16 px" in w for w in bad["warnings"])
    fixed = icons.make(tmp_path / "word.png", tmp_path / "c", {"for": "web", "small": str(tmp_path / "letter.png")})
    assert not any("16 px" in w for w in fixed.get("warnings", []))
    pale = icons.make(tmp_path / "letter.png", tmp_path / "d", {"for": "web", "background": "#20203A"})
    assert any("hardly stands out" in w for w in pale["warnings"])


def test_pictures_without_transparency(tmp_path):
    im = Image.new("RGB", (900, 900), "#FFF7E8")
    ImageDraw.Draw(im).ellipse((210, 260, 690, 740), fill="#E23B2E")
    ImageDraw.Draw(im).ellipse((330, 360, 410, 440), fill="#FFF7E8")  # a hole in the mark in the colour of the ground
    im.save(tmp_path / "plain.png")
    r = icons.make(tmp_path / "plain.png", tmp_path / "a", {"for": ["ios", "android"]})
    assert r["background"] == "#FFF7E8" and any("freed from its plain background" in n for n in r["notes"])
    fg = np.asarray(Image.open(tmp_path / "a/android/res/mipmap-xxxhdpi/ic_launcher_foreground.png"))
    assert fg[2, 2, 3] == 0 and fg[216, 216, 3] == 255 and (fg[fg[..., 3] > 250][:, 2] > 200).any()  # the light spot inside stays
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (60, 60, 3), np.uint8)).resize((1200, 1200)).save(tmp_path / "photo.png")
    r = icons.make(tmp_path / "photo.png", tmp_path / "b", {})
    assert any("no themed icon" in n for n in r["notes"]) and not (tmp_path / "b/ios/AppIcon.appiconset/AppIcon-dark.png").exists()
    assert "transparent" in (tmp_path / "b/android/res/mipmap-anydpi-v26/ic_launcher.xml").read_text()


def test_through_the_tool_and_nothing_foreign_overwritten(run, tmp_path):
    (tmp_path / "logo.svg").write_text(SVG)
    r = run("store", what="icons", mark=str(tmp_path / "logo.svg"), output=str(tmp_path / "o"), options={"for": ["web", "play"]})
    assert r.data["files"] == 10 and len(r.images) == 1 and set(r.data["put_them"]) == {"web", "play"}
    (tmp_path / "p" / "web").mkdir(parents=True)
    (tmp_path / "p" / "web" / "favicon.ico").write_bytes(b"theirs")
    with pytest.raises(UserError, match="not from Framewright"):
        run("store", what="icons", mark=str(tmp_path / "logo.svg"), output=str(tmp_path / "p"), options={"for": "web"})
    assert (tmp_path / "p" / "web" / "favicon.ico").read_bytes() == b"theirs"
    with pytest.raises(UserError, match="Unknown option"):
        run("store", what="icons", mark=str(tmp_path / "logo.svg"), output=str(tmp_path / "q"), options={"colour": "red"})
    with pytest.raises(UserError, match="mark"):
        run("store", what="icons", output=str(tmp_path / "q"))


@pytest.mark.skipif(shutil.which("xcrun") is None or subprocess.run(["xcrun", "--find", "actool"], capture_output=True).returncode != 0, reason="Xcode is not installed")
def test_xcode_compiles_the_icon_set(made, tmp_path):
    cat = tmp_path / "Assets.xcassets"
    shutil.copytree(made[0] / "ios/AppIcon.appiconset", cat / "AppIcon.appiconset")
    (cat / "Contents.json").write_text('{"info":{"author":"xcode","version":1}}')
    (tmp_path / "out").mkdir()
    r = subprocess.run(["xcrun", "actool", "--compile", str(tmp_path / "out"), "--platform", "iphoneos", "--minimum-deployment-target", "17.0", "--app-icon", "AppIcon", "--output-partial-info-plist", str(tmp_path / "p.plist"), "--warnings", "--errors", str(cat)], capture_output=True, text=True)
    assert r.returncode == 0 and "error" not in r.stdout.lower() and "warning" not in r.stdout.lower(), r.stdout
    assert (tmp_path / "out" / "Assets.car").exists()
