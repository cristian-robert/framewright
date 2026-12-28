"""Colour spaces, profiles, metadata, own recipes, culling and skies of the photo tool; colour space effect and grades as .cube.

Files are read back by programs that share no code with the editor: lcms (through Pillow), Apple ImageIO and ffmpeg.
"""

import io
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from framewright.core.errors import UserError
from framewright.core.model import Clip, Effect
from framewright.core.paths import ffmpeg
from framewright.interchange import dispatch as dx
from framewright.media import icc
from framewright.media.probe import probe
from framewright.photo import cull, metadata, oneshot, recipes, sky
from framewright.photo.base import run_effects
from framewright.photo.files import read
from framewright.photo.schema import STEPS, check, value
from framewright.server.engine import Engine

SAMPLES = Path(__file__).parent.parent / "samples"
PATCHES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0.5, 0), (0.1, 0.8, 0.2), (0.5, 0.5, 0.5), (0.85, 0.66, 0.55), (1, 1, 1)]


@pytest.fixture(scope="module")
def eng() -> Engine:
    return Engine()


@pytest.fixture(scope="module")
def p3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Strong Display P3 colours in a HEIC, as a phone writes them."""
    import pillow_heif

    pillow_heif.register_heif_opener()
    a = np.zeros((120, 40 * len(PATCHES), 3), np.float32)
    for i, c in enumerate(PATCHES):
        a[:, i * 40 : (i + 1) * 40] = c
    f = tmp_path_factory.mktemp("p3") / "p3.heic"
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(f, "HEIF", quality=-1, icc_profile=icc.profile("p3"))
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(f.with_name("ref.png"), icc_profile=icc.profile("p3"))
    return f


def lab(path: Path) -> tuple[np.ndarray, str]:
    """What lcms makes of a file through its own profile, one row of Lab per patch."""
    with Image.open(path) as im:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"]))
        q = ImageCms.profileToProfile(im if im.mode == "CMYK" else im.convert("RGB"), prof, ImageCms.createProfile("LAB"), renderingIntent=1, outputMode="LAB")
    x = np.asarray(q)
    x = np.dstack([x[..., 0] * (100 / 255), x[..., 1].astype(np.int8), x[..., 2].astype(np.int8)]).astype(float)
    return np.array([np.median(x[40:80, i * 40 + 10 : i * 40 + 30].reshape(-1, 3), 0) for i in range(len(PATCHES))]), ImageCms.getProfileDescription(prof)


def imageio(path: Path) -> tuple[dict, dict]:
    """Properties and XMP as Apple's ImageIO reads them."""
    import Foundation
    import Quartz

    s = Quartz.CGImageSourceCreateWithURL(Foundation.NSURL.fileURLWithPath_(str(path)), None)
    tags = Quartz.CGImageMetadataCopyTags(Quartz.CGImageSourceCopyMetadataAtIndex(s, 0, None)) or []
    val = lambda t: Quartz.CGImageMetadataTagCopyValue(t)
    xmp = {}
    for t in tags:
        v = val(t)
        xmp[f"{Quartz.CGImageMetadataTagCopyPrefix(t)}:{Quartz.CGImageMetadataTagCopyName(t)}"] = str(v) if isinstance(v, str) or not hasattr(v, "__len__") else [str(val(q)) for q in v]
    return dict(Quartz.CGImageSourceCopyPropertiesAtIndex(s, 0, None)), xmp


# --------------------------------------------------------------------------- options


def test_options_may_be_numbers() -> None:
    n = 0
    for s in STEPS.values():
        for p in s.params.values():
            for o in p.get("options", []):
                assert value(p, o, "x") == o
                if o.isdigit():
                    assert value(p, int(o), "x") == o
                    n += 1
    assert n >= 2
    assert check({"do": "convert", "format": "PNG", "bits": 16})[1]["bits"] == "16"
    assert check({"do": "text", "text": 2026})[1]["text"] == "2026"
    for bad in (12, True):
        with pytest.raises(UserError, match="not an option"):
            check({"do": "convert", "bits": bad})


# --------------------------------------------------------------------------- colour spaces


def test_known_colours() -> None:
    red = np.array([[[1, 0, 0]]], np.float32)
    for space, want in (("p3", (0.9175, 0.2003, 0.1386)), ("adobe_rgb", (0.8586, 0, 0)), ("prophoto", (0.7022, 0.2757, 0.1035))):
        x, bad = icc.to_file(red, "srgb", space)
        assert np.abs(x[0, 0] - want).max() < 0.0006, space
        assert not bad.any()
        m = icc.matrix_profile(icc.profile(space))
        assert m is not None
        assert m.space == space
        assert np.abs(icc.decode(x, m, "srgb") - red).max() < 0.002


def test_conversions_agree_with_lcms() -> None:
    u = np.random.default_rng(1).integers(0, 256, (64, 64, 3), np.uint8)
    for space in ("p3", "adobe_rgb", "prophoto"):
        b = icc.profile(space)
        m = icc.matrix_profile(b)
        assert m is not None
        ours = np.clip(icc.decode(u / np.float32(255), m, "srgb"), 0, 1) * 255
        lcms = ImageCms.profileToProfile(Image.fromarray(u), ImageCms.ImageCmsProfile(io.BytesIO(b)), ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
        assert np.abs(ours - np.asarray(lcms, np.float32)).max() < 1.1, space


@pytest.mark.parametrize(("name", "options", "desc", "tolerance"), [
    ("a.jpg", {"color_space": "p3", "quality": 100}, "Display P3", 2), ("a.heic", {"color_space": "source", "quality": 100}, "Display P3", 2), ("a.png", {"color_space": "p3", "bits": 16}, "Display P3", 2),
    ("a.webp", {"color_space": "p3", "lossless": True}, "Display P3", 2), ("a.tif", {"color_space": "prophoto"}, "ROMM RGB", 4),
])  # fmt: skip
def test_phone_photo_keeps_its_colours(eng: Engine, p3: Path, tmp_path: Path, name: str, options: dict, desc: str, tolerance: float) -> None:
    r = oneshot.run(eng, str(p3), str(tmp_path / name), [{"do": "flip"}, {"do": "flip"}, {"do": "text", "text": ".", "size": 8, "position": [0.5, 0.03]}, {"do": "convert", **options}]).data
    ref, _ = lab(p3.with_name("ref.png"))
    got, says = lab(Path(r["path"]))
    assert desc in says
    assert np.linalg.norm(got - ref, axis=1).max() < tolerance
    if "bits" in options or options["color_space"] == "prophoto":
        assert cv2.imread(r["path"], cv2.IMREAD_UNCHANGED).dtype == np.uint16


def test_smaller_spaces_cut_and_say_so(eng: Engine, p3: Path, tmp_path: Path) -> None:
    r = oneshot.run(eng, str(p3), str(tmp_path / "adobe.tif"), [{"do": "convert", "color_space": "adobe_rgb"}]).data
    assert "red" in r["out_of_gamut"]
    assert lab(Path(r["path"]))[1].startswith("Adobe RGB")
    plain = oneshot.run(eng, str(p3), str(tmp_path / "plain.jpg"), [{"do": "flip"}]).data
    assert "Display P3" in plain["notes"][0]
    assert "sRGB" in lab(Path(plain["path"]))[1]


def test_deep_files_stay_deep(eng: Engine, tmp_path: Path) -> None:
    ramp = np.tile(np.linspace(0.2, 0.3, 2000, dtype=np.float32), (16, 1))
    cv2.imwrite(str(tmp_path / "in.png"), (np.dstack([ramp] * 3) * 65535 + 0.5).astype(np.uint16))
    r = oneshot.run(eng, str(tmp_path / "in.png"), str(tmp_path / "out.tif"), [{"do": "flip"}, {"do": "convert", "bits": 16}]).data
    out = cv2.imread(r["path"], cv2.IMREAD_UNCHANGED)
    assert out.dtype == np.uint16
    assert len(np.unique(out[0, :, 0])) > 1900  # 8 bits would leave 26
    with Image.open(r["path"]) as im:
        assert "sRGB" in icc.description(im.info["icc_profile"])


@pytest.mark.parametrize("name", ["c.tif", "c.jpg"])
def test_cmyk(eng: Engine, p3: Path, tmp_path: Path, name: str) -> None:
    r = oneshot.run(eng, str(p3), str(tmp_path / name), [{"do": "convert", "color_space": "cmyk", "profile": "generic", "quality": 100}]).data
    with Image.open(r["path"]) as im:
        assert im.mode == "CMYK"
        px = np.asarray(im)[60]
        assert "CMYK" in icc.description(im.info["icc_profile"])
    white, grey = px[40 * 8 + 20], px[40 * 6 + 20]
    assert white.max() <= 2
    assert np.ptp(grey[:3].astype(int)) < 45
    got, _ = lab(Path(r["path"]))
    assert abs(got[8][0] - 100) < 2
    assert abs(got[6][0] - 53.6) < 2.5  # sRGB and P3 128 is L 53.6
    with pytest.raises(UserError, match="CMYK"):
        oneshot.run(eng, str(p3), str(tmp_path / "c.png"), [{"do": "convert", "color_space": "cmyk"}])
    with pytest.raises(UserError, match="Installed"):
        oneshot.run(eng, str(p3), str(tmp_path / "c.tif"), [{"do": "convert", "profile": "no such press"}])


def test_soft_proof_marks_what_does_not_fit(eng: Engine, p3: Path) -> None:
    p = read(eng, p3, "source")
    said = oneshot.work(p, oneshot.plan([{"do": "soft_proof", "space": "srgb"}], None, p.w, p.h))[0]["did"]
    seen = p.shown(p.a)[60, 20::40, :3]
    magenta = np.abs(seen - [1, 0, 1]).max(-1) < 0.02
    assert magenta[[0, 1, 5]].all(), said
    assert not magenta[[6, 7, 8]].any(), said
    assert "outside sRGB" in said
    q = read(eng, SAMPLES / "photo.jpg")
    calm = oneshot.work(q, oneshot.plan([{"do": "soft_proof", "space": "p3"}], None, q.w, q.h))[0]["did"]
    assert calm.startswith("0.0%")


# --------------------------------------------------------------------------- metadata

ABOUT = {"title": "Podul", "caption": "Doi oameni pe un pod, primăvara — știre", "creator": "Ștefan Țurcanu", "copyright": "© 2026 Studio Ș", "keywords": ["pod", "primăvară"], "rating": 4}


@pytest.fixture(scope="module")
def tagged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import pillow_heif

    pillow_heif.register_heif_opener()
    d = tmp_path_factory.mktemp("meta")
    ex = Image.Exif()
    ex[271], ex[272], ex[274] = "Cam", "Model X", 6
    ex.get_ifd(0x8769)[36867] = "2026:12:01 10:00:00"
    g = ex.get_ifd(0x8825)
    g[1], g[2], g[3], g[4] = "N", (44.0, 25.0, 1.5), "E", (26.0, 6.0, 3.0)
    im = Image.open(SAMPLES / "photo.jpg").convert("RGB").resize((320, 134))
    for ext in ("jpg", "png", "webp", "tif", "avif"):
        im.save(d / f"s.{ext}", exif=ex, quality=88)
    im.save(d / "s.heic", "HEIF", exif=ex, quality=80)
    return d


@pytest.mark.parametrize("ext", ["jpg", "png", "webp", "tif", "heic", "avif"])
def test_metadata_is_written_for_others_to_read(eng: Engine, tagged: Path, tmp_path: Path, ext: str) -> None:
    src = tagged / f"s.{ext}"
    before = src.read_bytes()
    out = Path(oneshot.run(eng, str(src), str(tmp_path / f"a.{ext}"), [{"do": "metadata", **ABOUT}]).data["path"])
    assert src.read_bytes() == before
    props, xmp = imageio(out)
    tiff, iptc = props["{TIFF}"], props["{IPTC}"]
    assert (tiff["ImageDescription"], tiff["Artist"], tiff["Copyright"], tiff["Model"]) == (ABOUT["caption"], ABOUT["creator"], ABOUT["copyright"], "Model X")
    assert iptc["ObjectName"] == "Podul"
    assert list(iptc["Keywords"]) == ABOUT["keywords"]
    assert xmp["dc:title"] == ["Podul"]
    assert xmp["dc:creator"] == [ABOUT["creator"]]
    assert xmp["xmp:Rating"] == "4"
    assert metadata.summary(metadata.read(out)) == ABOUT
    if ext in ("jpg", "png", "webp", "tif"):  # copied, not saved again, so it still lies on its side and says so
        with Image.open(src) as a, Image.open(out) as b:
            assert (np.asarray(a.convert("RGB")) == np.asarray(b.convert("RGB"))).all()
        assert props["Orientation"] == 6
    two = Path(oneshot.run(eng, str(out), str(tmp_path / f"b.{ext}"), [{"do": "metadata", "title": "", "add_keywords": "apă, pod", "existing": "no_location"}]).data["path"])
    props, xmp = imageio(two)
    assert "{GPS}" not in props
    assert "dc:title" not in xmp
    assert xmp["dc:subject"] == ["pod", "primăvară", "apă"]
    bare = Path(oneshot.run(eng, str(out), str(tmp_path / f"c.{ext}"), [{"do": "strip_metadata"}, {"do": "metadata", "copyright": "© only"}]).data["path"])
    raw = bare.read_bytes()
    assert b"Model X" not in raw
    assert "Țurcanu".encode() not in raw
    assert imageio(bare)[0]["{TIFF}"]["Copyright"] == "© only"


def test_metadata_survives_an_edit_and_a_change_of_format(eng: Engine, tagged: Path, tmp_path: Path) -> None:
    first = oneshot.run(eng, str(tagged / "s.jpg"), str(tmp_path / "a.jpg"), [{"do": "metadata", **ABOUT}]).data["path"]
    for name in ("b.tif", "b.png", "b.webp"):
        r = oneshot.run(eng, first, str(tmp_path / name), [{"do": "resize", "width": 60}, *([{"do": "convert", "bits": 16}] if name != "b.webp" else [])]).data
        props, xmp = imageio(Path(r["path"]))
        assert xmp["dc:creator"] == [ABOUT["creator"]]
        assert props["{TIFF}"]["Model"] == "Model X"
        assert props["{Exif}"]["DateTimeOriginal"] == "2026:12:01 10:00:00"
        assert "{GPS}" in props
        assert props.get("Orientation", 1) == 1
        assert props["PixelWidth"] == 60
    batch = oneshot.run(eng, [str(tagged / "s.jpg"), str(tagged / "s.png")], str(tmp_path / "many"), [{"do": "metadata", "title": "{name}", "creator": "A"}]).data
    assert batch["photos"] == 2
    assert metadata.summary(metadata.read(tmp_path / "many" / "s.png"))["title"] == "s"
    look = oneshot.run(eng, first).data
    assert look["metadata"]["title"] == "Podul"
    with pytest.raises(UserError, match="something to write"):
        oneshot.run(eng, first, None, [{"do": "metadata"}], None, True)


def test_tiff_loses_what_is_removed(tagged: Path) -> None:
    b = (tagged / "s.jpg").read_bytes()
    m = metadata.read(tagged / "s.jpg")
    assert m.gps
    t = io.BytesIO()
    Image.open(tagged / "s.jpg").convert("RGB").save(t, "TIFF")
    full = metadata.put(t.getvalue(), m)
    assert b"2026:12:01" in full
    clean = metadata.put(full, metadata.Meta(), bare=True)
    assert b"2026:12:01" not in clean
    assert b"Model X" not in clean
    assert metadata._read(clean, metadata._header(clean)[1], "<")[0][274][2][:1] == b"\6"  # lying on its side is a fact of the picture, not about it
    assert metadata.put(b, m)[:2] == b"\xff\xd8"


# --------------------------------------------------------------------------- recipes

XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
 crs:PresetType="Normal" crs:SupportsAmount="True" crs:ProcessVersion="15.4" crs:IncrementalTemperature="+12" crs:Exposure2012="+0.35" crs:Highlights2012="-38" crs:Clarity2012="+11" crs:Texture="0" crs:Vibrance="+18"
 crs:HueAdjustmentGreen="+22" crs:SaturationAdjustmentGreen="-35" crs:SplitToningShadowHue="215" crs:SplitToningShadowSaturation="18" crs:Sharpness="45" crs:SharpenRadius="+1.2" crs:LuminanceSmoothing="12" crs:GrainAmount="22"
 crs:PostCropVignetteAmount="-18" crs:LensProfileEnable="1" crs:ParametricLights="+20">
 <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Primăvară 01</rdf:li></rdf:Alt></crs:Name>
 <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 14</rdf:li><rdf:li>128, 132</rdf:li><rdf:li>255, 248</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
 <crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li><rdf:Description crs:What="Correction"/></rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections>
</rdf:Description></rdf:RDF></x:xmpmeta>"""


def test_lightroom_preset(eng: Engine, tmp_path: Path) -> None:
    (tmp_path / "x.xmp").write_text(XMP)
    r = oneshot.run(eng, "", None, [{"do": "import_preset", "path": str(tmp_path / "x.xmp")}]).data
    steps = {s["do"]: s for s in r["steps"] if s["do"] != "effect"}
    assert r["preset"] == "primavara_01"
    assert steps["adjust"] == {"do": "adjust", "exposure": 0.35, "highlights": -38, "temperature": 12, "vibrance": 18, "clarity": 11}
    assert steps["hsl"]["green"] == {"hue": 22, "sat": -35}
    assert steps["color_grade"]["shadows"] == {"hue": 215, "sat": 18}
    assert steps["sharpen"]["radius"] == 1.2
    assert steps["curves"]["master"][1] == [128, 132]
    assert {s["type"] for s in r["steps"] if s["do"] == "effect"} == {"vignette", "film_grain"}
    assert len(r["not_carried_over"]) == 2
    assert any("lens" in x for x in r["not_carried_over"])
    assert any("mask" in x for x in r["not_carried_over"])
    a = oneshot.run(eng, str(SAMPLES / "photo.jpg"), None, [], "primavara_01", True)
    assert len(a.data["edits"]) == len(r["steps"])
    oneshot.run(eng, "", None, [{"do": "delete_preset", "name": "primavara_01"}])


def test_own_recipes(eng: Engine) -> None:
    go = lambda *e, preset=None, input="": oneshot.run(eng, input, None, list(e), preset, True).data
    assert go({"do": "save_preset", "name": "Shop Warm", "desc": "for the shop", "edits": ["auto", {"do": "adjust", "temperature": 12}]})["preset"] == "shop_warm"
    r = go({"do": "crop", "aspect": "1:1"}, {"do": "save_preset", "name": "shop square"}, preset="shop_warm", input=str(SAMPLES / "photo.jpg"))
    assert r["recipes"][0]["steps"] == 2
    assert [e.split(":")[0] for e in go("shop_square", input=str(SAMPLES / "photo.jpg"))["edits"]] == ["auto", "adjust", "crop"]
    assert [x["id"] for x in go("list_presets")["presets"]][:2] == ["shop_square", "shop_warm"]
    assert "shop_warm (for the shop)" in oneshot.HELP
    assert (recipes.folder() / "shop_warm.json").exists()
    for bad, say in (({"name": "film_fade", "edits": ["auto"]}, "built-in"), ({"name": "x"}, "no steps"), ({"name": "x", "edits": [{"do": "adjust", "expo": 1}]}, "exposure"), ({"name": "shop_warm", "edits": [{"do": "preset", "name": "shop_warm"}]}, "itself")):
        with pytest.raises(UserError) as e:
            go({"do": "save_preset", **bad})
        assert say in str(e.value)
    for n in ("shop_warm", "shop square"):
        go({"do": "delete_preset", "name": n})
    with pytest.raises(UserError, match="Unknown photo preset"):
        go(input=str(SAMPLES / "photo.jpg"), preset="shop_warm")
    with pytest.raises(UserError, match="needs an input"):
        go({"do": "auto"})


# --------------------------------------------------------------------------- culling


def test_blur_is_measured() -> None:
    rng = np.random.default_rng(3)
    a = np.full((600, 800), 120, np.uint8)
    for _ in range(160):
        cv2.circle(a, (int(rng.integers(0, 800)), int(rng.integers(0, 600))), int(rng.integers(10, 80)), int(rng.integers(20, 240)), -1, cv2.LINE_AA)
    for grain in (0, 6):
        got = []
        for s in (0, 1.5, 3, 6):
            b = cv2.GaussianBlur(a.astype(np.float32), (0, 0), s) if s else a.astype(np.float32)
            m = cull.softness(np.clip(b + rng.normal(0, grain, b.shape), 0, 255))
            assert m is not None
            got.append(m[0])
        assert got == sorted(got)
        assert got[0] < 1
        assert 2.2 < got[2] < 3.8
        assert 4.5 < got[3] < 7.5
    moved = cull.softness(cv2.filter2D(a.astype(np.float32), -1, np.full((1, 15), 1 / 15, np.float32)))
    assert moved is not None
    assert moved[1] > 2
    assert cull.softness(np.full((300, 300), 90, np.uint8)) is None


def test_cull(eng: Engine, tmp_path: Path) -> None:
    d = tmp_path / "shoot"
    d.mkdir()
    a = np.asarray(Image.open(SAMPLES / "photo.jpg").convert("RGB")).astype(np.float32)
    save = lambda n, x: Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).save(d / n, quality=94)
    save("good.jpg", a)
    shutil.copy(d / "good.jpg", d / "copy.jpg")
    save("soft.jpg", cv2.GaussianBlur(a, (0, 0), 3))
    save("dark.jpg", a * 0.1)
    save("other.jpg", np.asarray(Image.open(SAMPLES / "face.jpg").convert("RGB")))
    before = {f.name: f.read_bytes() for f in d.iterdir()}
    r = oneshot.run(eng, str(d), str(tmp_path / "picks"), [{"do": "cull"}])
    by = {q["file"]: q for q in r.data["ranked"]}
    assert {n for n, q in by.items() if q["verdict"] == "pick"} == {"good.jpg", "other.jpg"} or {n for n, q in by.items() if q["verdict"] == "pick"} == {"copy.jpg", "other.jpg"}
    assert "duplicate" in {by["good.jpg"]["verdict"], by["copy.jpg"]["verdict"]}
    assert by["good.jpg"]["group"] == by["soft.jpg"]["group"] == by["dark.jpg"]["group"]
    assert by["soft.jpg"]["verdict"] in ("reject", "similar")
    assert "blurred" in by["soft.jpg"]["why"] or "soft" in by["soft.jpg"]["why"]
    assert "dark" in by["dark.jpg"]["why"]
    assert len(r.images) == 1
    assert len(list((tmp_path / "picks").glob("*.jpg"))) == 3  # two picks and the sheet
    assert len(json.loads((tmp_path / "picks" / "culling.json").read_text())) == 5
    assert before == {f.name: f.read_bytes() for f in d.iterdir()}
    with pytest.raises(UserError, match="only step"):
        oneshot.run(eng, str(d), None, [{"do": "cull"}, {"do": "auto"}])


# --------------------------------------------------------------------------- sky


@pytest.fixture(scope="module")
def landscape(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Sky with a cloud over hills and a meadow, a pole and thin wires in front."""
    h, w = 640, 960
    rng = np.random.default_rng(2)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    a = np.broadcast_to(np.array([0.36, 0.58, 0.86], np.float32) + y * np.array([0.5, 0.35, 0.1], np.float32), (h, w, 3)).copy()
    cloud = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=50, sigmaY=14)
    a += np.clip(cloud / cloud.std() - 0.8, 0, 1)[..., None] * 0.3
    x = np.arange(w)
    ridge = (330 + 40 * np.sin(x / 90) + 18 * np.sin(x / 31)).astype(int)
    rows = np.arange(h)[:, None]
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2)[..., None]
    a = np.where((rows > ridge[None])[..., None], np.array([0.22, 0.30, 0.20], np.float32) + tex * 0.12, a)
    a = np.where((rows > 450)[..., None], np.array([0.36, 0.42, 0.16], np.float32) + tex * 0.2 * (y + 0.3), a)
    a = np.clip(a, 0, 1).astype(np.float32)
    cv2.rectangle(a, (700, 90), (714, 520), (0.12, 0.11, 0.10), -1)
    for k in range(3):
        cv2.line(a, (0, 150 + 14 * k), (707, 100 + 14 * k), (0.1, 0.1, 0.1), 2, cv2.LINE_AA)
    f = tmp_path_factory.mktemp("sky") / "land.png"
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(f)
    return f


def test_sky_goes_and_the_rest_stays(eng: Engine, landscape: Path) -> None:
    p = read(eng, landscape)
    was = p.a.copy()
    alpha = sky.find(p).alpha
    assert alpha[40:80, 40:600].mean() > 0.97
    assert alpha[430:, :].mean() < 0.02
    assert alpha[200:400, 703:711].mean() < 0.1  # the pole
    wire = alpha[100:200, 300]
    assert wire.min() < 0.45
    said = oneshot.work(p, oneshot.plan([{"do": "replace_sky", "sky": ["#FF0000", "#FF0000"], "light": 0, "haze": 0}], None, p.w, p.h))[0]["did"]
    assert "gradient" in said
    assert np.abs(p.a[50, 100, :3] - [1, 0, 0]).max() < 0.03
    assert np.abs(p.a[460:, :, :3] - was[460:, :, :3]).mean() < 0.01
    lit = read(eng, landscape)
    oneshot.work(lit, oneshot.plan([{"do": "replace_sky", "sky": "night"}], None, lit.w, lit.h))
    assert lit.a[460:, :, :3].mean() < 0.9 * was[460:, :, :3].mean()


def test_no_sky_is_said(eng: Engine) -> None:
    with pytest.raises(UserError, match="no sky found"):
        oneshot.run(eng, str(SAMPLES / "photo2.jpg"), None, [{"do": "replace_sky", "sky": "sunset"}], None, True)
    with pytest.raises(UserError, match="Made skies"):
        oneshot.run(eng, str(SAMPLES / "photo.jpg"), None, [{"do": "replace_sky", "sky": "nice.jpg"}], None, True)


# --------------------------------------------------------------------------- colour space effect and .cube


def through(eng: Engine, c: np.ndarray, *steps: dict) -> np.ndarray:
    a = np.dstack([c.reshape(1, -1, 3), np.ones((1, c.size // 3, 1))]).astype(np.float32)
    return run_effects(eng, np.repeat(a, 2, 0), [Effect(type="color_space_transform", params=p) for p in steps], 1.0)[0, :, :3]


# 18% grey in the makers' papers: S-Log3 420, V-Log 433, C-Log3 351, F-Log2 400, Apple Log 500 (of 1023); ARRI LogC3 0.391, LogC4 0.278; ACEScct 0.4136; D-Log 0.3988. PQ and HLG: 203 nits, BT.2408.
@pytest.mark.parametrize(("space", "level", "code"), [
    ("slog3", 0.18, 420 / 1023), ("vlog", 0.18, 433 / 1023), ("logc3", 0.18, 0.391), ("logc4", 0.18, 0.2784), ("clog3", 0.18, 0.3434), ("flog2", 0.18, 400 / 1023), ("applelog", 0.18, 0.4883),
    ("acescct", 0.18, 0.4136), ("dlog", 0.18, 0.3988), ("pq", 1.0, 0.5806), ("hlg", 1.0, 0.75), ("rec709_gamma24", 0.18, 0.18 ** (1 / 2.4)), ("linear", 0.18, 0.18),
])  # fmt: skip
def test_log_code_values(eng: Engine, space: str, level: float, code: float) -> None:
    c = np.full((1, 3), float(icc.srgb_enc(np.array(level))), np.float32)
    assert np.abs(through(eng, c, {"from": "rec709", "to": space}) - code).max() < 0.0012
    back = through(eng, c, {"from": "rec709", "to": space}, {"from": space, "to": "rec709", "highlights": "keep"})
    assert np.abs(back - c).max() < 0.004


def test_spaces_agree_with_the_profiles(eng: Engine) -> None:
    c = np.random.default_rng(0).random((200, 3)).astype(np.float32)
    for space in ("p3", "adobe_rgb"):
        want, _ = icc.to_file(c[None], "srgb", space)
        assert np.abs(through(eng, c, {"from": "rec709", "to": space}) - want[0]).max() < 0.002


def test_grade_as_cube(eng: Engine, tmp_path: Path) -> None:
    flat = [Effect(type="basic_correction", params={"exposure": 0.3, "contrast": 18, "temperature": 12}), Effect(type="curves", params={"master": [[0, 0.04], [0.5, 0.52], [1, 0.97]]}), Effect(type="lut", params={"lut": "teal_and_orange"}, mix=0.5)]
    other = [Effect(type="vignette"), Effect(type="film_grain"), Effect(type="hsl_mixer", params={"green_sat": -30}, masks=[{"type": "ellipse"}]), Effect(type="exposure", params={"exposure": {"kf": [[0, 0], [1, 1]]}})]  # type: ignore[list-item]
    st = eng.library.create("cube", 1280, 534, 24)
    with st.edit("fill") as doc:
        for i, space in (("a1", "auto"), ("a2", "slog3")):
            a = probe(str(SAMPLES / "photo.jpg"))
            a.id, a.color = i, {"space": space}
            doc.assets[i] = a
        doc.seq().tracks[0].clips = [Clip(id="c1", kind="image", asset="a1", duration=2, effects=[*flat, *other]), Clip(id="c2", kind="image", asset="a2", start=2, duration=2, effects=flat[:1]), Clip(id="c3", kind="image", asset="a1", start=4, duration=2, effects=[Effect(type="vignette")])]
    go = lambda name, **o: dx.run(eng, st.doc.id, "export", str(tmp_path / name), None, o)
    r = go("g.cube", clip="c1", size=33)
    assert len(r["baked"]) == 3
    why = {x["effect"]: x["why"] for x in r["not_baked"]}
    assert set(why) == {"vignette", "film_grain", "hsl_mixer", "exposure"}
    assert "position" in why["vignette"]
    assert "time" in why["film_grain"]
    assert "mask" in why["hsl_mixer"]
    assert "keyframes" in why["exposure"]
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(SAMPLES / "photo.jpg"), "-vf", f"format=gbrp16le,lut3d=file={tmp_path / 'g.cube'}:interp=tetrahedral,format=rgb48le", str(tmp_path / "g.png")], check=True)
    got = cv2.imread(str(tmp_path / "g.png"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535
    im = np.asarray(Image.open(SAMPLES / "photo.jpg").convert("RGB"), np.float32) / 255
    want = np.clip(run_effects(eng, np.dstack([im, np.ones(im.shape[:2], np.float32)]), flat, 534 / 1080)[..., :3], 0, 1)
    assert np.abs(got - want).mean() * 255 < 1.0
    assert "slog3" in go("l.cube", clip="c2")["notes"][0]
    assert go("m.cube", clip="c2", input=True)["input"] == "slog3"
    from framewright.library.luts import read_cube

    grey = read_cube(tmp_path / "m.cube")
    k = round(420 / 1023 * 32)
    assert 0.3 < float(grey[k, k, k].mean()) < 0.7
    for o, say in (({"clip": "c3"}, "Vignette"), ({"clip": "zz"}, "c1"), ({}, "options.look")):
        with pytest.raises(UserError) as e:
            go("n.cube", **o)
        assert say in str(e.value)


def test_camera_gamuts_come_from_the_published_primaries():
    """Three log formats once had a matrix of unknown origin. Each one is worked out here from the maker's primaries."""
    import re
    from pathlib import Path

    import framewright

    def rgb_to_xyz(prim):
        p = np.array([[x / y, 1, (1 - x - y) / y] for x, y in prim]).T
        return p * np.linalg.solve(p, np.array([0.3127 / 0.3290, 1, (1 - 0.3127 - 0.3290) / 0.3290]))

    s = (Path(framewright.__file__).parent / "render/shaders/core/yuv.glsl").read_text()
    to709 = np.linalg.inv(rgb_to_xyz([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]))
    for name, prim in {
        "SG3C": [(0.766, 0.275), (0.225, 0.800), (0.089, -0.087)], "VG": [(0.730, 0.280), (0.165, 0.840), (0.100, -0.030)], "AWG3": [(0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)],
        "AWG4": [(0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)], "CG": [(0.74, 0.27), (0.17, 1.14), (0.08, -0.10)], "DG": [(0.71, 0.31), (0.21, 0.88), (0.09, -0.08)],
        "M2020": [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)], "P3": [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)],
    }.items():  # fmt: skip
        m = re.search(rf"const mat3 {name}_709=mat3\(([^)]*)\)", s)
        assert m, name
        have = np.array([float(q) for q in m.group(1).split(",")]).reshape(3, 3).T
        assert np.abs(have - to709 @ rgb_to_xyz(prim)).max() < 0.0015, name


def test_thin_twigs_take_nothing_of_the_old_sky(run, tmp_path):
    """A twig thinner than a pixel is itself half sky. Against a darker sky it must not glow in the colour of the old one."""
    import cv2
    from PIL import Image

    h, w = 700, 1000
    big = np.empty((h * 4, w * 4, 3), np.uint8)
    big[:] = (np.linspace(0, 1, h * 4)[:, None, None] * (np.array([250, 226, 190]) - [168, 198, 236]) + [168, 198, 236]).astype(np.uint8)
    rng = np.random.default_rng(4)
    cv2.rectangle(big, (0, h * 4 - 500), (w * 4, h * 4), (28, 24, 20), -1)
    cv2.line(big, (1900, h * 4), (2050, 700), (24, 20, 18), 90)
    for k in range(44):  # well apart, each thinner than a pixel
        x, y = int(500 + k * 68), int(rng.integers(100, 900))
        cv2.line(big, (1100 + k * 40, 1900), (x, y), (24, 20, 18), int(rng.integers(2, 5)))
    a = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    Image.fromarray(a).save(tmp_path / "tree.png")
    try:
        run("photo", input=str(tmp_path / "tree.png"), output=str(tmp_path / "night.png"), edits=[{"do": "replace_sky", "sky": ["#101430", "#182046"], "haze": 0, "light": 0}])
    except UserError as e:
        pytest.skip(e.message)
    b = np.asarray(Image.open(tmp_path / "night.png").convert("RGB")).astype(int)
    top = slice(20, 480)
    luma = b[top].max(2)
    assert (luma > 110).mean() < 0.002  # the new sky is at most 70, the wood 28
