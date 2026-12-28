"""The table of places, and everything that takes its sizes from it."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from framewright.core import places as P
from framewright.core.errors import UserError
from framewright.core.model import Sequence
from framewright.core.paths import ffprobe
from framewright.render.export import resolve_options


def test_table_is_consistent():
    seen = set()
    for p in P.PLACES.values():
        assert p.sizes and all(w > 0 and h > 0 for w, h in p.sizes), p.id
        assert p.accepts(*p.size), p.id
        assert not p.read or (p.url.startswith("https://") and p.checked), p.id
        for a in p.also:
            assert a not in P.PLACES and a not in seen and a not in P.SHAPES, a
            seen.add(a)
        assert ("UNCONFIRMED" in p.line()["source"]) == (not p.read)


def test_sizes_as_apple_google_steam_and_youtube_give_them():
    for name, size in {
        "app_store_iphone": (1320, 2868), "app_store_iphone_medium": (1206, 2622), "app_store_ipad": (2064, 2752), "app_store_mac": (2880, 1800), "app_preview_iphone": (886, 1920), "app_preview_ipad": (1200, 1600),
        "play_phone": (1080, 1920), "play_feature": (1024, 500), "play_icon": (512, 512), "steam_header": (920, 430), "steam_small": (462, 174), "steam_main": (1232, 706), "steam_vertical": (748, 896), "steam_library": (600, 900),
        "steam_hero": (3840, 1240), "itch_cover": (630, 500), "youtube_thumbnail": (3840, 2160),
    }.items():  # fmt: skip
        assert P.place(name).size == size and P.place(name).read
    assert P.place("youtube_thumbnail").max_mb == 50 and P.place("app_preview_iphone").seconds == (15, 30)
    assert P.place("ipad").id == "app_store_ipad" and P.place("Google Play Feature").id == "play_feature"
    with pytest.raises(UserError, match="Unknown place") as e:
        P.place("app_store_ipod")
    assert "app_store_ipad" in str(e.value.hint)


def test_faults_of_pictures_and_videos():
    phone = P.place("app_store_iphone")
    assert not P.picture_faults(phone, 2868, 1320, alpha=False, mb=3, ext=".png")  # turned is fine
    assert [q[0] for q in P.picture_faults(phone, 1179, 2556, alpha=True, ext=".webp")] == ["error"] * 3
    assert P.place("play_phone").accepts(1080, 2340) and not P.place("play_phone").accepts(1080, 2600) and not P.place("play_phone").accepts(300, 600)
    # a number that nobody confirmed never stops anything
    loose = P.place("product_hunt_gallery")
    assert not loose.read and {q[0] for q in P.picture_faults(loose, 100, 100, mb=99, ext=".heic")} == {"info"}
    p = P.place("app_preview_iphone")
    assert not P.video_faults(p, 886, 1920, 20, 30, codec="h264", channels=2, mb=30, ext=".mp4")
    said = " ".join(q[1] for q in P.video_faults(p, 1080, 1920, 40, 60, codec="hevc", channels=0, mb=600, ext=".webm"))
    assert all(w in said for w in ("1080x1920", "40.0 s", "60 frames", "600 MB", "no sound track", "hevc", "webm"))
    assert any("1 sound channel " in q[1] for q in P.video_faults(p, 886, 1920, 20, 30, channels=1))


def test_photo_projects_keep_odd_sizes(run, tmp_path):
    r = run("project_create", name="odd", format="1179x2556", kind="photo", background="#FF8800").data
    assert r["size"] == "1179x2556" and "note" not in r
    run("edit", project=r["project"], ops=[{"op": "add", "text": "Hi", "size": 90}])
    out = run("export_still", project=r["project"], path=str(tmp_path / "a.png")).data
    assert out["size"] == "1179x2556"
    im = Image.open(tmp_path / "a.png")
    assert im.size == (1179, 2556) and im.getpixel((1178, 2555)) == (255, 136, 0)
    v = run("project_create", name="oddv", format="1179x2556").data
    assert v["size"] == "1178x2556" and "even" in v["note"]
    assert run("project_create", name="yt", format="youtube_thumbnail", kind="photo").data["size"] == "3840x2160"
    with pytest.raises(UserError, match="Unknown format") as e:
        run("project_create", name="x", format="app_store_iphon")
    assert "app_store_iphone" in str(e.value.hint)


def test_photo_sizes_use_the_table(run, tmp_path):
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (90, 160, 3), np.uint8)).resize((1600, 900)).save(tmp_path / "p.jpg")
    r = run("photo", input=str(tmp_path / "p.jpg"), output=str(tmp_path / "out"), edits=[{"do": "sizes", "platforms": ["youtube_thumbnail", "play_feature", "instagram_grid", "4k"], "focus": "center"}]).data
    got = {f["path"]: f["size"] for f in r["files"]}
    # a thumbnail may be as large as the photo allows, but it is not blown up
    assert got == {"p-youtube_thumbnail.jpg": "1600x900", "p-play_feature.jpg": "1024x500", "p-instagram_grid.jpg": "1080x1440", "p-4k.jpg": "3840x2160"}


def test_linkedin_and_app_preview_sizes():
    size = lambda w, h, preset, **o: (lambda q: (q["w"], q["h"]))(resolve_options(Sequence(width=w, height=h, fps=60), preset, o))  # noqa: E731
    assert size(3840, 2160, "linkedin") == (1920, 1080) and size(1080, 1920, "linkedin") == (1080, 1920) and size(2160, 3840, "linkedin") == (1080, 1920)
    for w, h, want in ((1320, 2868, (886, 1920)), (1206, 2622, (886, 1920)), (2868, 1320, (1920, 886)), (2064, 2752, (1200, 1600)), (3840, 2160, (1920, 1080))):
        assert size(w, h, "app_preview") == want
    assert resolve_options(Sequence(width=886, height=1920, fps=60), "app_preview", {})["out_fps"] == 30
    with pytest.raises(UserError, match="886x1920") as e:
        size(1080, 1920, "app_preview")
    assert "resize" in str(e.value.hint)
    with pytest.raises(UserError, match="fixed size"):
        size(886, 1920, "app_preview", height=1000)
    with pytest.raises(UserError, match="app_preview"):
        size(886, 1920, "h264", place="app_preview_ipad")


def _streams(f):
    return json.loads(subprocess.run([ffprobe(), "-v", "error", "-show_streams", "-of", "json", str(f)], capture_output=True, check=True).stdout)["streams"]


def test_app_preview_has_a_silent_stereo_track(run, tmp_path):
    p = run("project_create", name="preview", format="886x1920", fps=30).data["project"]
    run("edit", project=p, ops=[{"op": "add", "text": "Hi", "size": 200, "duration": 0.4}])
    r = run("export", project=p, preset="app_preview", path=str(tmp_path / "a.mp4")).data
    v, a = _streams(tmp_path / "a.mp4")
    assert (v["width"], v["height"], v["codec_name"], v["level"]) == (886, 1920, "h264", 40)
    assert (a["codec_name"], a["channels"]) == ("aac", 2)
    assert any("silent stereo track" in w for w in r["warnings"]) and any("15 to 30 s" in w for w in r["warnings"]) and r["place"] == "app_preview_iphone"
    run("export", project=p, path=str(tmp_path / "b.mp4"))
    assert [s["codec_type"] for s in _streams(tmp_path / "b.mp4")] == ["video"]
    run("export", project=p, path=str(tmp_path / "c.mp4"), options={"silent_audio": True, "height": 480})
    assert len(_streams(tmp_path / "c.mp4")) == 2


def test_check_against_the_app_store(run, media):
    p = run("project_create", name="store check", format="1080x1920", fps=30).data["project"]
    run("media_import", project=p, paths=[str(media["v30"])])
    run("edit", project=p, ops=[{"op": "add", "asset": "v30.mov", "src_out": 6}, {"op": "device", "clip": "last", "type": "phone", "size": "large"}])
    said = [(q["level"], q["what"]) for q in run("check", project=p, platform="app_store").data["issues"]]
    assert any(k == "error" and "shape" in w for k, w in said)
    assert any(k == "error" and "6.0 s long" in w for k, w in said)
    assert any("device is drawn" in w for _, w in said)


def test_resize_keeps_the_lines_of_a_text(run):
    """A width in percent of the canvas is measured before the scale: at half the size the same words need the same share."""
    p = run("project_create", name="half", format="2464x1412", kind="photo").data["project"]
    run("edit", project=p, ops=[{"op": "add", "text": "CANAL RIDERS", "font": "Anton", "size": 340}])
    run("edit", project=p, ops=[{"op": "resize", "width": 920, "height": 430}])
    c = run("project_get", project=p, detail="json").data["tracks"][0]["clips"][0]
    assert float(c["text"]["max_width"].rstrip("%")) == pytest.approx(86 * 1412 / 430, rel=0.01)


def test_places_and_designs_in_the_catalogue_and_help(run):
    d = run("catalog", kind="places", query="steam capsule").data
    assert {"steam_small", "steam_main"} <= {x["id"] for x in d["items"]}
    assert run("catalog", kind="places", id="app_store_ipad").data["size"] == "2064x2752"
    assert {"clean", "poster", "flow", "editorial", "night", "pop", "plain"} == {x["id"] for x in run("catalog", kind="store_designs").data["items"]}
    text = run("help", topic="sizes").data
    assert "app_store_iphone 1320x2868" in text and "UNCONFIRMED" in text
    assert "fastlane" in run("help", topic="store").data
    r = run("store", what="sizes", sizes=["play_phone"]).data["places"][0]
    assert r["max_mb"] == 8 and r["transparency"] == "not allowed"
