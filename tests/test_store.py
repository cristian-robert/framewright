"""Store screenshots: real pictures out of real calls, held against the rules of the shops."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from framewright.core.errors import UserError
from framewright.core.model import Asset
from framewright.core.places import PLACES
from framewright.stills import designs, draw, inspect, store
from framewright.stills.demo import app_screen
from framewright.stills.palette import choose, contrast, on, parse_color, shade

RED, BLUE, GREEN = "#C81E1E", "#1E40C8", "#1E8C3C"


def shot(path, w, h, color):
    a = np.zeros((h, w, 3), np.uint8)
    a[...] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    a[int(0.4 * h) : int(0.5 * h), int(0.2 * w) : int(0.8 * w)] = 255
    Image.fromarray(a).save(path)
    return str(path)


@pytest.fixture
def app(run, tmp_path):
    """A project with phone and tablet screens in two languages, each with a colour of its own."""
    p = run("project_create", name="shop", format="9:16").data["project"]
    files = [shot(tmp_path / "ph-en.png", 1206, 2622, RED), shot(tmp_path / "ph-ro.png", 1206, 2622, BLUE), shot(tmp_path / "tab.png", 2064, 2752, GREEN)]
    run("media_import", project=p, paths=files)
    return p, [{"name": "plan", "shot": {"phone": {"en": "ph-en.png", "ro": "ph-ro.png"}, "tablet": "tab.png"}, "title": {"en": "Plan *every* week", "ro": "Planifică *fiecare* săptămână"}}, {"name": "list", "shot": {"phone": "ph-en.png", "tablet": "tab.png"}, "title": {"en": "Lists that write themselves", "ro": "Liste care se scriu singure"}, "line": {"en": "Free", "ro": "Gratuit"}}]


def test_one_call_makes_every_size_and_language(run, app, tmp_path):
    p, screens = app
    out = tmp_path / "fastlane"
    r = run("store", what="screenshots", project=p, screens=screens, output=str(out), options={"app": "Shop"})
    d = r.data
    assert d["pictures"] == 2 * 2 * 5 + 2 and d["languages"] == ["en", "ro"] and len(r.images) == 1 and "refused_by_the_store" not in d
    sizes = {"screenshots/en-US/iphone_6.9_01_plan.png": (1320, 2868), "screenshots/ro/iphone_6.3_02_list.png": (1206, 2622), "screenshots/ro/ipad_13_01_plan.png": (2064, 2752), "metadata/android/en-US/images/phoneScreenshots/01_plan.png": (1080, 1920), "metadata/android/ro/images/tenInchScreenshots/02_list.png": (1440, 2560), "metadata/android/ro/images/featureGraphic.png": (1024, 500)}  # fmt: skip
    for f, size in sizes.items():
        im = Image.open(out / f)
        assert im.size == size and im.mode == "RGB", f
    share = lambda f, c: float((np.abs(np.asarray(Image.open(out / f)).astype(int) - [int(c[i : i + 2], 16) for i in (1, 3, 5)]).max(2) < 12).mean())  # noqa: E731
    assert share("screenshots/en-US/iphone_6.9_01_plan.png", RED) > 0.3 and share("screenshots/ro/iphone_6.9_01_plan.png", BLUE) > 0.3  # each language shows its own screen
    for f in ("screenshots/ro/ipad_13_01_plan.png", "metadata/android/en-US/images/tenInchScreenshots/01_plan.png"):  # a tablet picture shows the tablet
        assert share(f, GREEN) > 0.25 and share(f, RED) < 0.01
    # the folder passes our own check, languages included
    c = run("store", what="check", input=str(out), languages=["en", "ro"]).data
    assert c["checked"] == 22 and {q["what"].split(":")[0] for q in c["issues"]} == {"play_tablet_10 en-US", "play_tablet_10 ro"}, c["issues"]  # Google wants four for tablets
    assert any("at least 4" in n for n in d["notes"])


def test_a_second_run_takes_only_its_own_leftovers_away(run, app, tmp_path):
    p, screens = app
    out = tmp_path / "o"
    go = lambda s, **k: run("store", what="screenshots", project=p, screens=s, sizes=["app_store_iphone"], output=str(out), **k).data  # noqa: E731
    go(screens)
    mine = out / "screenshots/ro/mine.png"
    Image.new("RGB", (1320, 2868)).save(mine)
    d = go(screens[:1], languages=["ro"])
    left = sorted(f.name for f in (out / "screenshots/ro").iterdir())
    assert left == ["iphone_6.9_01_plan.png", "mine.png"] and d["removed_older_files"] == ["screenshots/ro/iphone_6.9_02_list.png"]
    assert (out / "screenshots/en-US/iphone_6.9_02_list.png").exists()  # another set is none of this run's business
    assert any("mine.png" in n for n in d["notes"])
    Image.new("RGB", (9, 9)).save(out / "screenshots/ro/iphone_6.9_01_plan.png")  # somebody changed it
    with pytest.raises(UserError, match="not from Framewright"):
        go(screens[:1], languages=["ro"])
    go(screens[:1], languages=["ro"], options={"replace": True})


def test_what_is_wrong_is_said_before_the_work(run, app, tmp_path):
    p, screens = app
    go = lambda s, **k: run("store", what="screenshots", project=p, screens=s, output=str(tmp_path / "no"), **k)  # noqa: E731
    with pytest.raises(UserError, match="missing: plan .title: ro.") as e:
        go([{**screens[0], "title": {"en": "Plan"}}], languages=["en", "ro"])
    assert '"ro": "..."' in str(e.value)
    phone = [{**screens[0], "shot": "ph-en.png"}]
    with pytest.raises(UserError, match="no screenshot of a iPad"):  # an iPad picture never shows a phone
        go(phone, sizes=["app_store_ipad"])
    d = go(phone).data  # by default the iPad is left out, and it says so
    assert not any("ipad" in k for k in d["sets"]) and any("app_store_ipad" in s for s in d["skipped"])
    with pytest.raises(UserError, match="Unknown design"):
        go(phone, design="fancy")
    with pytest.raises(UserError, match="language 'xx'"):
        go([{**phone[0], "title": {"xx": "a"}}], sizes=["app_store_iphone"])
    with pytest.raises(UserError, match="key art"):
        go(phone, sizes=["steam_header"])
    with pytest.raises(UserError, match="no use for mark"):
        go(phone, mark="x.svg")
    d = go([{**phone[0], "title": {"en": "Better than on Android"}}], sizes=["app_store_iphone"], options={"replace": True}).data
    assert any("Android" in n for n in d["notes"])
    long = "This caption goes on and on about every single thing that the app can do for the whole family on every day of the week and at night too"
    d = go([{**phone[0], "title": {"en": long}}], sizes=["app_store_iphone"], design="poster", options={"replace": True}).data
    assert len(d["captions_too_long"]) == 1 and "app_store_iphone en, picture 1" in d["captions_too_long"][0]
    assert any("shows no captions" in n for n in go(phone, sizes=["app_store_iphone"], design="plain", options={"replace": True}).data["notes"])


def test_bare_screenshots_are_not_cut_to_pieces(run, app, tmp_path):
    p, screens = app
    d = run("store", what="screenshots", project=p, screens=screens[:1], design="plain", languages=["en"], output=str(tmp_path / "a")).data
    assert set(d["sets"]) == {"app_store_iphone 1320x2868", "app_store_iphone_medium 1206x2622", "app_store_ipad 2064x2752"}
    assert len(d["skipped"]) == 3 and all("cut off" in q for q in d["skipped"])
    d = run("store", what="screenshots", project=p, screens=screens[:1], design="plain", languages=["en"], sizes=["play_phone"], output=str(tmp_path / "b")).data
    assert d["pictures"] == 1 and any("is cut off" in n for n in d["notes"])  # asked for by name: made, and said


def test_every_device_belongs_to_its_place():
    a = Asset(kind="image", path="x", width=1206, height=2622)
    for pid, k, want in (("app_store_iphone", "phone", "phone"), ("app_store_ipad", "tablet", "tablet"), ("play_phone", "phone", "android"), ("play_tablet_10", "tablet", "android_tablet"), ("app_store_mac", "desktop", "laptop"), ("og_image", "desktop", "window"), ("play_feature", "phone", "android")):
        assert store._kind(store.Take(a, klass=k), PLACES[pid], store.Shown("", {}, {}, []), "") == want
    assert store._kind(store.Take(a, klass="desktop"), PLACES["og_image"], store.Shown("", {}, {}, []), "site.com") == "browser"
    assert [store.klass_of(*s) for s in ((1206, 2622), (1080, 1920), (2064, 2752), (2868, 1320), (2752, 2064), (2880, 1800), (416, 496))] == ["phone", "phone", "tablet", "phone", "tablet", "desktop", "watch"]


@pytest.mark.parametrize("design", list(designs.DESIGNS))
def test_designs_in_every_shape(design):
    """No seams, no empty pictures, writing inside the frame, for tall, wide and square pictures."""
    phone = draw.screen(app_screen(0, 603, 1311), "phone")
    col = choose(None, ["#8F1446", "#FFD45C"], [])
    made = {}
    for w, h in ((660, 1434), (540, 960), (516, 688), (512, 250), (600, 600)):
        s = designs.Sheet(w, h, [designs.Card("Die Woche der ganzen Familie *geplant*", "Kostenlos", phone), designs.Card("Ouă și lapte", "", phone)], col, "Mealu")
        pics = designs.DESIGNS[design].draw(s)
        assert len(pics) == 2 and all(p.shape == (h, w, 4) and p[..., 3].min() == 255 for p in pics)
        assert np.abs(pics[0].astype(int) - pics[1]).mean() > 0.2 or design == "plain"
        made[(w, h)] = pics[0]
    assert made[(660, 1434)][..., :3].std() > 20


def test_designs_do_not_look_alike():
    phone = draw.screen(app_screen(0, 603, 1311), "phone")
    small = []
    for d in designs.DESIGNS:
        s = designs.Sheet(330, 717, [designs.Card("Every day sorted", "", phone)], choose(None, ["#4F5BFF", "#FFB23E"], []))
        a = designs.DESIGNS[d].draw(s)[0][..., :3]
        small.append(np.asarray(Image.fromarray(a).resize((33, 72), Image.Resampling.BOX), np.float32))
    far = [np.abs(a - b).mean() for i, a in enumerate(small) for b in small[i + 1 :]]
    assert min(far) > 14, far


def test_panorama_runs_on_into_the_next_picture():
    phone = draw.screen(app_screen(0, 603, 1311), "phone")
    s = designs.Sheet(660, 1434, [designs.Card("One", "", phone), designs.Card("Two", "", phone), designs.Card("Three", "", phone)], choose(None, ["#4F5BFF", "#FFB23E"], []))
    a, b, c = (p[..., :3].astype(int) for p in designs.DESIGNS["flow"].draw(s))
    for left, right in ((a, b), (b, c)):
        inside = np.abs(left[:, -2] - left[:, -1]).max(1)
        seam = np.abs(left[:, -1] - right[:, 0]).max(1)
        assert np.percentile(seam, 97) <= np.percentile(inside, 97) + 12
        assert np.ptp(right[:, 0], 0).max() > 60  # something does cross: the device of the picture before


def test_captions_fit_every_language_and_say_when_they_are_too_long():
    phone = draw.screen(app_screen(0, 603, 1311), "phone")
    long = "Donaudampfschifffahrtsgesellschaftskapitän plant die Wochenübersicht aller Familienmitglieder gemeinsam mit den Großeltern und Nachbarn"
    for d in ("clean", "poster", "editorial"):
        s = designs.Sheet(1320, 2868, [designs.Card("Plan your week", "", phone), designs.Card(long, "", phone)], choose(None, ["#4F5BFF"], []))
        designs.DESIGNS[d].draw(s)
        assert any("picture 2" in n and "characters are too many" in n for n in s.notes), d
        assert not any("picture 1" in n and "characters" in n for n in s.notes)
    t = draw.block("Wochenübersicht der Familie", draw.Style("Inter", 800), 200, 700, height=400, color=(0, 0, 0, 1))
    assert t.w <= 700.5 and t.h <= 400.5 and t.size < 200
    assert draw.marked("Your *whole week* planned") == ("Your whole week planned", [(5, 15)])
    assert draw.marked("Fără *griji*", True) == ("FĂRĂ GRIJI", [(5, 10)])


def test_screens_keep_their_pixels_and_get_the_right_front():
    has_bar, bare = app_screen(0, 603, 1311), np.full((1311, 603, 4), 255, np.uint8)
    bare[20:90, 40:560, :3] = 30  # a page whose header goes from edge to edge
    s = draw.screen(has_bar, "phone")
    assert s.device and s.device.cutout == "island" and s.device.top == 0
    assert draw.screen(has_bar, "android").device.cutout == "hole"
    assert draw.screen(bare, "phone").device.cutout == "none"  # nothing of the app is covered
    web = draw.screen(bare, "phone", web=True)
    assert web.device.top > 0 and web.device.status == "9:41"
    r = draw.Raster(800, 1700)
    draw.device(r.canvas, s, 60, 60, 680)
    x, y = 60 + 680 / 2, 60 + 680 * s.aspect * 0.18
    k = (x - 60) / 680 * s.outer[0] - s.shell.left, (y - 60) / 680 * s.outer[0] - s.shell.top
    assert np.abs(r.done()[int(y), int(x), :3].astype(int) - has_bar[int(k[1]), int(k[0]), :3]).max() < 14


def test_colours_come_from_the_brand_or_the_screens():
    a = np.full((400, 200, 4), 245, np.uint8)
    a[50:150, :] = (14, 143, 99, 255)
    a[200:230, :] = (255, 122, 26, 255)
    c = choose(None, None, [a])
    assert np.allclose(c.accent[:3], (14 / 255, 143 / 255, 99 / 255), atol=0.06) and c.second[0] > 0.9 and "screenshots" in c.source
    assert choose({"accent": "#8F1446", "secondary": "#FFD45C"}, None, [a]).source == "brand kit"
    assert "default" in choose(None, None, [np.full((40, 40, 4), 200, np.uint8)]).source
    for ground in ("#FFD45C", "#8F1446", "#0E8F63", "#FFFFFF", "#111111"):
        g = parse_color(ground)
        assert contrast(on(g, shade(g, 0.5)), g) >= 4.5


def test_stills_of_the_recorder_are_found_by_label_language_and_size(run, engine, tmp_path):
    p = run("project_create", name="shots", format="9:16").data["project"]
    st = engine.store(p)
    files = {("plan", "en-GB", "iphone-6.9"): RED, ("plan", "ro-RO", "iphone-6.9"): BLUE, ("plan", "en-GB", "ipad-13"): GREEN, ("plan", "en-GB", "play-phone"): "#555500"}
    for (label, lang, size), c in files.items():
        w, h = {"iphone-6.9": (660, 1434), "ipad-13": (516, 688), "play-phone": (540, 960)}[size]
        run("media_import", project=p, paths=[shot(tmp_path / f"{lang}-{size}.png", w, h, c)])
        with st.edit("mark") as doc:
            a = next(q for q in doc.assets.values() if q.name.startswith(f"{lang}-{size}"))
            a.tags = ["shot", "web", lang, size]
            a.info = {**a.info, "shot": {"label": label, "locale": lang, "size": size, "on": "web"}}
    got = store.gather(st.doc, [{"shot": "Plan", "title": {"en": "A", "ro": "B"}}], None)[0]
    assert got.name == "plan" and len(got.takes) == 4
    name = lambda pid, lang: store.pick(got, PLACES[pid], lang, False)[0].asset.name  # noqa: E731
    assert name("app_store_iphone", "ro").startswith("ro-RO-iphone") and name("app_store_iphone", "en").startswith("en-GB-iphone") and name("app_store_ipad", "en").startswith("en-GB-ipad")
    assert name("play_phone", "en").startswith("en-GB-play") and name("play_phone", "ro").startswith("ro-RO-iphone")  # the right language counts more than the right phone
    best, said = store.pick(got, PLACES["app_store_ipad"], "ro", False)
    assert best.asset.name.startswith("en-GB-ipad") and "in en-gb" in said
    device = lambda size, on, w, h: store._take(Asset(kind="image", path="x", width=w, height=h, info={"shot": {"label": "a", "size": size, "on": on}})).klass  # noqa: E731 - simulators and phones give their own name
    assert [device("iPhone 17 Pro Max", "ios", 1320, 2868), device("iPad Pro 13-inch (M5)", "ios", 2064, 2752), device("Pixel 9", "android", 1080, 2424), device("play-tablet", "web", 2560, 1440), device("desktop", "web", 2880, 1620)] == ["phone", "tablet", "android", "android_tablet", "desktop"]
    twice = store.Shown("a", {}, {}, [store.Take(Asset(id=i, kind="image", path=i, width=1320, height=2868), "en", "phone") for i in ("a_old", "a_new")])
    assert store.pick(twice, PLACES["app_store_iphone"], "en", False)[0].asset.id == "a_new"
    d = run("store", what="screenshots", project=p, sizes=["app_store_iphone"], output=str(tmp_path / "o")).data  # no screens named: all stills with the tag
    assert d["pictures"] == 2 and d["languages"] == ["en-GB", "ro-RO"] and (tmp_path / "o/screenshots/en-GB").exists() and (tmp_path / "o/screenshots/ro").exists() and any("without captions" in n for n in d["notes"])


def test_check_finds_what_a_store_refuses(run, tmp_path):
    d = tmp_path / "fastlane"
    for sub in ("screenshots/en-US", "screenshots/ro", "metadata/android/en-US/images/phoneScreenshots", "metadata/android/ro/images"):
        (d / sub).mkdir(parents=True)
    ok = Image.new("RGB", (1206, 2622), "#336699")
    ok.save(d / "screenshots/en-US/iphone_01.png")
    ok.save(d / "screenshots/en-US/iphone_02.png")
    Image.new("RGBA", (1206, 2622), (9, 9, 9, 200)).save(d / "screenshots/ro/iphone_01.png")
    Image.new("RGB", (1200, 2622)).save(d / "screenshots/ro/iphone_6.9_03.png")
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (1920, 1080, 3), np.uint8)).resize((2160, 3840)).save(d / "metadata/android/en-US/images/phoneScreenshots/1.png")
    Image.new("RGBA", (1024, 500)).save(d / "metadata/android/ro/images/featureGraphic.png")
    (d / "notes.txt").write_text("x")
    r = run("store", what="check", input=str(d), languages=["en", "ro", "de"]).data
    said = "\n".join(f"{q['level']} {q['what']}" for q in r["issues"])
    assert "error screenshots/ro/iphone_01.png has transparency" in said and "1200x2622 is not a size" in said
    assert "phoneScreenshots/1.png weighs" in said and "featureGraphic.png has transparency" in said
    assert "1 file(s), Google Play takes 2 to 8" in said and "nothing in de" in said and "different number of pictures per language: en-US 2, ro 1" in said
    assert "refuse" in r["verdict"]
    with pytest.raises(UserError, match="No store material"):
        (tmp_path / "empty").mkdir()
        inspect.check_folder(tmp_path / "empty")


def test_check_of_previews(run, tmp_path, media):
    import subprocess

    from framewright.core.paths import ffmpeg

    d = tmp_path / "app-previews" / "en-US"
    d.mkdir(parents=True)
    make = lambda f, size, sec, *more: subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=red:s={size}:r=30:d={sec}", *more, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(d / f)], check=True)  # noqa: E731
    make("IPHONE_67_ok.mp4", "886x1920", 16, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-c:a", "aac", "-shortest")
    make("IPHONE_67_mute.mp4", "886x1920", 5)
    r = run("store", what="check", input=str(tmp_path / "app-previews")).data
    assert {q["file"].split("_")[-1]: q["sound"] for q in r["previews"]} == {"ok.mp4": "aac 2 channels", "mute.mp4": "none"}
    bad = [q["what"] for q in r["issues"] if q["level"] == "error"]
    assert len(bad) == 2 and all("mute" in b for b in bad) and any("no sound track" in b for b in bad) and any("5.0 s long" in b for b in bad)
    assert json.dumps(r)
