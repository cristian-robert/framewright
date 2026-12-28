"""Stills of a page in several languages, sizes and themes, the state it starts in, and films that are made picture by picture."""

from __future__ import annotations

import io
import math
import json
import time

import numpy as np
import pytest
from PIL import Image

from framewright.capture import gate, log, setup, web
from framewright.capture.steps import parse, worded
from framewright.capture.timeline import Frames
from framewright.core.errors import UserError
from record_help import GREEN, RED, near, pixels, serve

BLUE = (31, 95, 208)
STATE = {
    "local_storage": {"field": {"name": "Ana's field"}}, "time": "2027-01-12T17:40:00+02:00", "random": 7,
    "answers": [{"url": "https://api.field.invalid/v1/plan", "method": "post", "body": {"week": 3}, "json": {"plan": "Water row 4"}}], "block": ["*"],
}  # fmt: skip


@pytest.fixture(scope="module")
def site():
    yield from (u.replace("demo.html", "app.html") for u in serve())


def call(engine, tool, args):
    from framewright.server.tools import call as c

    return c(engine, tool, args)


def rgb(a):
    return np.asarray(Image.open(a.path).convert("RGB"))


@pytest.fixture(scope="module")
def shots(engine, site):
    """Two languages in the phone size and the exact size of a store, one of them dark."""
    p = call(engine, "project_create", {"name": "stills", "format": "9:16", "fps": 30}).data["project"]
    steps = [
        {"do": "open", "url": site + "?ask&rows=4"}, {"do": "wait", "for": "Water row 4"}, {"do": "shot", "label": "home", "boxes": {"map": {"selector": "#late"}}},
        {"do": "shot", "label": "card", "on": {"selector": "#card"}, "transparent": True, "pad": 10}, {"do": "shot", "label": "all", "whole": True},
        {"do": "tap", "on": "{{add}}"}, {"do": "shot", "label": "ask"},
    ]  # fmt: skip
    ask = {"project": p, "what": "stills", "name": "field", "steps": steps, "options": {"sizes": ["phone", "play-phone"], "locales": ["ro-RO", "en-GB"], "words": {"ro": {"add": "Adaugă"}, "en": {"add": "Add"}}, "setup": STATE}}
    return p, ask, call(engine, "record", ask)


def test_every_language_and_size_gives_full_pixels_found_by_label(engine, shots):
    p, _, r = shots
    st = engine.store(p)
    assert len(r.data["shots"]) == 16 and "failed" not in r.data and "missing" not in r.data, r.data
    assert r.data.get("notes") in (None, [])
    home = log.shots(st.doc, "HOME", locale="ro-RO", size="play-phone")
    assert len(home) == 1 and (home[0].width, home[0].height) == (1080, 1920) and "shot" in home[0].tags and home[0].name == "home ro-RO play-phone"
    assert {(a.width, a.height) for a in log.shots(st.doc, "home", size="phone")} == {(1206, 2622)}
    had = log.load(st.folder, home[0].id)
    assert log.box_of(had, "Adaugă") and log.box_of(had, "Ana's field") and log.box_of(had, "Water row 4") and log.box_of(had, "map")
    assert log.box_of(had, "2027-01-12T15:40 Jan 12, 2027")  # the fixed date, also in formats
    im = rgb(home[0])
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(log.box_of(had, "Adaugă"), (1080, 1920) * 2, strict=True))
    assert near(im[(y0 + y1) // 2, x0 + 20], RED) and not near(im[y0 - 6, (x0 + x1) // 2], RED)
    luck = {next(b["label"] for b in log.load(st.folder, a.id)["boxes"] if b["label"].startswith("Luck")) for a in log.shots(st.doc, "home")}
    assert len(luck) == 1  # chance is the same in every window


def test_one_element_without_background_and_the_whole_page(engine, shots):
    p, _, _ = shots
    st = engine.store(p)
    a = log.shots(st.doc, "card", locale="en-GB", size="phone")[0]
    im = np.asarray(Image.open(a.path))
    assert im.shape == (180 * 3, 320 * 3, 4)
    assert im[2, 2, 3] == 0 and im[33, 33, 3] == 0  # around it, and in its round corner
    assert im[270, 60, 3] == 255 and near(im[270, 60, :3], BLUE)
    had = log.load(st.folder, a.id)
    x0, y0, x1, y1 = log.box_of(had, "Sunflower, row 4")
    assert (round(x0 * 960), round(x1 * 960)) == (30, 930) and abs(y0 * 540 - 30) < 2 and abs(y1 * 540 - 510) < 2
    whole = rgb(log.shots(st.doc, "all", locale="en-GB", size="phone")[0])
    assert whole.shape[1] == 1206 and whole.shape[0] > 2 * 2622
    assert near(whole[30, 30], GREEN) and near(whole[-120, 200], RED)  # the bar on top once, the foot of the page at the end
    assert near(whole[:, 900], GREEN).sum() < 200


def test_a_dialog_covers_what_is_below_it_and_has_arrived(engine, shots):
    p, _, _ = shots
    st = engine.store(p)
    a = log.shots(st.doc, "ask", locale="en-GB", size="phone")[0]
    had = log.load(st.folder, a.id)
    assert log.box_of(had, "Sow") and log.box_of(had, "Sunflower") is None
    assert near(rgb(a)[210 * 3, 600], (255, 224, 138))


def test_making_them_again_puts_the_new_pictures_into_the_same_assets(engine, shots):
    p, ask, _ = shots
    st = engine.store(p)
    a = log.shots(st.doc, "home", locale="en-GB", size="phone")[0]
    n = len(st.doc.assets)
    one = {**ask, "steps": [ask["steps"][0], ask["steps"][2]], "options": {**ask["options"], "sizes": ["phone"], "locales": "en-GB", "themes": ["light", "dark"]}}
    r = call(engine, "record", one)
    b = engine.store(p).doc.assets[a.id]
    assert b.path != a.path and len(engine.store(p).doc.assets) == n + 1  # the dark one is new
    dark = log.shots(engine.store(p).doc, "home", dark=True)
    assert len(dark) == 1 and rgb(dark[0])[700, 1190].max() < 40 and "same asset" in " ".join(r.data["shots"])


def test_what_is_missing_is_said(engine, site):
    p = call(engine, "project_create", {"name": "gaps", "format": "9:16", "fps": 30}).data["project"]
    state = {**STATE, "answers": [{**STATE["answers"][0], "body": {"week": 4}}]}
    r = call(engine, "record", {"project": p, "what": "stills", "url": site + "?ask", "options": {"setup": state}})
    said = " ".join(r.data["notes"])
    assert "never asked for" in said and "other values in week" in said and "Refused, no real server got it" in said and "POST https://api.field.invalid/v1/plan (other values in week)" in said
    steps = [{"do": "open", "url": site}, {"do": "tap", "on": "Add"}, {"do": "shot", "label": "x"}, {"do": "tap", "on": "Gone", "timeout": 0.3}, {"do": "shot", "label": "y"}]
    r = call(engine, "record", {"project": p, "what": "stills", "steps": steps, "options": {"locales": ["en-GB", "ro-RO"]}})
    assert len(r.data["shots"]) == 1 and len(r.data["failed"]) == 2 and r.data["missing"] == "3 of 4 pictures"


def test_a_canvas_is_filmed_picture_by_picture(engine, site):
    """Every picture of the film is the next one the game drew, however long it took."""
    p = call(engine, "project_create", {"name": "game", "format": "9:16", "fps": 30}).data["project"]
    steps = [{"do": "open", "url": site + "?game"}, {"do": "run", "js": "game.y = 200", "film": False}, {"do": "pause", "ms": 1500}, {"do": "shot", "label": "cover"}, {"do": "pause", "ms": 500}]
    films = []
    for _ in range(2):
        r = call(engine, "record", {"project": p, "what": "web", "name": "game", "steps": steps, "options": {"size": "402x874@1", "exact": True, "fps": 30, "setup": {"each_frame": "if (frame === 0) game.w = 7; if (frame === 10) game.y = 300; if (game.w !== 7) throw 'frame 0 was left out'"}}})
        a = engine.store(p).doc.asset(r.data["asset"])
        f = pixels(a.path, 402, 874)[..., 0]
        films.append(f)
        left = [int(np.argmax((q[210] if k < 10 else q[310]) > 128)) for k, q in enumerate(f)]
        assert a.fps == 30 and len(f) == 60  # as long as the two pauses
        assert set(np.diff(left)) == {2}, left  # not one picture doubled or dropped, across the still too
        bar = np.array([(q[810] > 128).sum() for q in f])
        assert abs((bar[59] - bar[0]) - 20) <= 1  # its timers run on the same clock: 100 ms each
        assert len(r.data["shots"]) == 1
    assert np.array_equal(films[0][30] > 128, films[1][30] > 128)


def test_webgl_is_filmed_picture_by_picture(engine, site):
    p = call(engine, "project_create", {"name": "gl", "format": "9:16", "fps": 30}).data["project"]
    r = call(engine, "record", {"project": p, "what": "web", "url": site + "?gl", "steps": [{"do": "pause", "ms": 800}], "options": {"size": "540x810@2", "touch": False, "exact": True, "fps": 30}})
    a = engine.store(p).doc.asset(r.data["asset"])
    assert (a.width, a.height) == (1080, 1620)
    v = pixels(a.path, 40, 60)[:, 5, 5, 0].astype(int)
    steps = np.diff(v)
    assert len(v) == 24 and all(3 <= d <= 7 or d < -200 for d in steps), v


def test_stills_taken_during_a_live_film_do_not_show_in_it(engine, site):
    """While the element is photographed alone, the rest of the page is hidden; the film must not see that."""
    p = call(engine, "project_create", {"name": "live", "format": "9:16", "fps": 60}).data["project"]
    steps = [{"do": "open", "url": site}, {"do": "pause", "ms": 500}, {"do": "shot", "label": "card", "on": {"selector": "#card"}, "transparent": True}, {"do": "pause", "ms": 700}]
    r = call(engine, "record", {"project": p, "what": "web", "steps": steps, "options": {"size": "402x874@1"}})
    st = engine.store(p)
    f = pixels(st.doc.asset(r.data["asset"]).path, 402, 874)
    assert len(f) > 60 and all(near(q[30, 380], GREEN) and near(q[-100, 20], (255, 255, 255)) for q in f)
    a = log.shots(st.doc, "card")[0]
    assert np.asarray(Image.open(a.path))[1, 1, 3] == 0 and len(r.data["shots"]) == 1


def test_a_picture_of_one_element_never_gets_into_the_film(tmp_path):
    take = web._Take(parse([{"do": "open", "url": "https://a.b"}]), web.Look(size="402x874@1"), tmp_path / "v.mp4", lambda f, m: None, lambda: False, {})
    take.frames = Frames(tmp_path / "p")
    for size in ((402, 874), (300, 160), (500, 874)):
        b = io.BytesIO()
        Image.new("RGB", size).save(b, "JPEG")
        take._picture(time.time(), b.getvalue())
    take.frames.close()
    assert len(take.frames.items) == 2


def test_a_late_picture_of_the_changed_page_stays_out(tmp_path):
    """The page stands still after the still, so Chrome sent nothing more and its last picture, with everything hidden, stayed in the film. It
    happened in every second run on a busy Mac; here the pictures come in just that order."""
    take = web._Take(parse([{"do": "open", "url": "https://a.b"}]), web.Look(size="402x874@1"), tmp_path / "v.mp4", lambda f, m: None, lambda: False, {})
    take.frames = Frames(tmp_path / "p")
    b = io.BytesIO()
    Image.new("RGB", (402, 874)).save(b, "JPEG")
    take.unseen.append([10.0, math.inf])
    for t in (9.9, 10.05, 10.2):
        take._picture(t, b.getvalue())
    take.unseen[-1][1] = 10.3
    for t in (9.95, 10.25, 10.35):  # they do not come in order either
        take._picture(t, b.getvalue())
    take.frames.close()
    assert [round(t + web.LAG, 2) for t, _, _ in take.frames.items] == [9.9, 9.95, 10.35]


def test_a_person_is_not_too_fast_for_an_exact_film(engine, site):
    """Taps, waiting and a dialog that slides in, with time standing still between two pictures."""
    p = call(engine, "project_create", {"name": "exact", "format": "9:16", "fps": 30}).data["project"]
    steps = [{"do": "open", "url": site + "?rows=2"}, {"do": "tap", "on": "Add", "label": "add"}, {"do": "tap", "on": "Sow", "label": "sow"}, {"do": "scroll", "to": "bottom"}]
    r = call(engine, "record", {"project": p, "what": "web", "steps": steps, "options": {"size": "402x874@1", "exact": True, "fps": 30, "pace": "quick"}})
    a = engine.store(p).doc.asset(r.data["asset"])
    f = pixels(a.path, 402, 874)
    t = {c["label"]: c["t"] for c in r.data["taps"]}
    yellow = [int(near(q[:, 200], (255, 224, 138)).sum()) for q in f]
    first = next(i for i, n in enumerate(yellow) if n > 20) / 30
    assert 0 <= first - t["add"] < 0.25 and t["sow"] - t["add"] > 0.4
    assert near(f[-1][-60, 200], RED)
    ask = [int(np.argmax(near(q[:, 200], (255, 224, 138)))) for q in f[round(first * 30) : round(first * 30) + 14]]
    assert ask == sorted(ask, reverse=True) and len(set(ask)) > 6 and ask[-1] == 200  # it slides, and comes to rest


def test_prepared_states_are_checked_before_anything_runs(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"url": "api.x.y", "json": {"a": 1}}]))
    (tmp_path / "s.json").write_text(json.dumps({"localStorage": {"k": [1]}, "answers": "a.json", "block": "*.ads.com/*", "seed": 3}))
    s = setup.parse(str(tmp_path / "s.json"))
    assert s.answers[0].reply == {"a": 1} and s.local_storage == {"k": [1]} and s.random == 3
    assert gate.fits("api.x.y", "https://api.x.y/v1?q=1") and gate.fits("*.ads.com/*", "https://a.ads.com/x") and not gate.fits("api.x.y", "https://api.x.yy/")
    assert gate.fits("https://a.b/v1/plan", "https://a.b/v1/plan?x=1") and not gate.fits("https://a.b/v1/plan", "https://a.b/v1/plans")
    for bad in ({"time": "tomorrow"}, {"answers": [{"url": "x", "file": "/no/such"}]}, {"colour": 1}, {"answers": [{"url": "x", "text": "a", "json": 1}]}, {"local_storage": {"k": "@/no/file"}}):
        with pytest.raises(UserError):
            setup.parse(bad)
    assert setup.private(setup.parse({"local_storage": {"t": {"secret": "MY_TOKEN"}}, "cookies": {"c": "1"}})) == {"MY_TOKEN"}


def test_shots_are_named_and_words_are_filled_in():
    s = parse([{"open": "https://a.b"}, {"shot": "Buy"}, {"do": "shot", "whole": True}, {"do": "screenshot"}])
    assert [q.label for q in s[1:]] == ["Buy", "page", "shot 3"] and s[1].on == "Buy"
    for bad in ([{"do": "shot", "label": "a"}, {"do": "shot", "label": "A"}], [{"do": "shot", "transparent": True}], [{"do": "shot", "on": "x", "whole": True}], [{"do": "tap", "on": "x", "whole": True}]):
        with pytest.raises(UserError):
            parse([{"open": "https://a.b"}, *bad])
    assert worded({"on": "{{ add }}", "js": "`{{x}}`"}, {"add": "Adaugă"}) == {"on": "Adaugă", "js": "`{{x}}`"}
    with pytest.raises(UserError):
        worded({"on": "{{add}}"}, {})


def test_a_page_that_ignores_the_theme_is_noticed(engine, tmp_path):
    (tmp_path / "plain.html").write_text("<body style='background:#fff'>Plain</body>")
    p = call(engine, "project_create", {"name": "plain", "format": "9:16", "fps": 30}).data["project"]
    r = call(engine, "record", {"project": p, "what": "stills", "url": str(tmp_path / "plain.html"), "options": {"themes": ["light", "dark"], "sizes": "300x400@1"}})
    assert len(r.data["shots"]) == 2 and "Light and dark look the same" in r.data["notes"][0]
    first = [q.split()[0] for q in r.data["shots"]]
    was = engine.store(p).doc.assets[first[0]].path
    again = call(engine, "record", {"project": p, "what": "again", "asset": first[0]})
    assert [q.split()[0] for q in again.data["shots"]] == first and engine.store(p).doc.assets[first[0]].path != was
