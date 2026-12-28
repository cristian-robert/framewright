"""Filming a page: the clock on the page proves that every picture is on time, the buttons prove that every tap is."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from framewright.capture import web
from framewright.capture.log import load, recipe
from framewright.capture.steps import parse
from record_help import GREEN, RED, near, pixels, serve

SECRET = "kiln-4711"


@pytest.fixture(scope="module")
def site():
    yield from serve()


@pytest.fixture(scope="module")
def phone(engine, site, tmp_path_factory):
    """One film with a login nobody sees, a tap, typing, a long scroll and another tap."""
    import os

    from framewright.server.tools import call

    os.environ["FW_TEST_PASS"] = SECRET
    p = call(engine, "project_create", {"name": "phone", "format": "9:16", "fps": 60}).data["project"]
    steps = [
        {"do": "open", "url": site + "?cookies&pots=9"}, {"do": "tap", "on": "Accept", "optional": True, "film": False}, {"do": "tap", "on": "Reject all", "optional": True, "film": False, "timeout": 0.3}, {"do": "type", "into": "Email", "secret": "FW_TEST_PASS", "film": False},
        {"do": "type", "into": "Password", "secret": "FW_TEST_PASS", "film": False}, {"do": "tap", "on": {"role": "button", "name": "Sign in"}, "film": False},
        {"do": "tap", "on": "Publish", "label": "publish"}, {"do": "type", "into": "Search", "text": "Verde ță"}, {"do": "scroll", "to": "Pricing"}, {"do": "tap", "on": "Buy a bowl", "label": "buy", "note": "Buy it."},
    ]  # fmt: skip
    r = call(engine, "record", {"project": p, "what": "web", "steps": steps, "options": {"seed": 7, "pace": "quick"}, "wait": 300})
    return p, r


def test_a_phone_is_filmed_sharp_and_at_a_constant_rate(engine, phone):
    p, r = phone
    a = engine.store(p).doc.asset(r.data["asset"])
    assert (a.width, a.height, a.fps, a.info["vfr"]) == (1206, 2622, 60.0, False) and a.info["color"]["color_space"] == "bt709"
    im = pixels(a.path, 1206, 2622, "select='eq(n,20)',")[0].astype(int)
    c = load(engine.store(p).folder, a.id)["clicks"][0]
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(c["box"], (1206, 2622) * 2, strict=True))
    assert near(im[(y0 + y1) // 2, x0 + 20], RED) and near(im[y0 + 12, (x0 + x1) // 2], RED)  # the box in the log is the button in the picture
    word = im[y0:y1, x0:x1].min(-1)
    edges = np.abs(np.diff(word, axis=1)).max()
    assert edges > 150  # from red to white within one pixel: drawn at three pixels per point, not enlarged


def strips(path):
    """The three numbers the page shows in every frame: its clock in seconds, its count of pictures, its clock when it was last pressed."""
    f = pixels(path, 402, 8, "crop=1206:72:0:0,")
    bits = lambda y: np.array([sum(int(q[y, 20 * i + 10].mean() > 128) << i for i in range(16)) for q in f])
    return bits(1) * 0.004, bits(4), bits(6) * 0.004


def test_every_picture_is_on_time(engine, phone):
    """The film runs exactly as fast as the page's own clock, and no picture the page has drawn is missing."""
    p, r = phone
    a = engine.store(p).doc.asset(r.data["asset"])
    act = next(q for q in load(engine.store(p).folder, a.id)["actions"] if q["do"] == "scroll" and q["label"] == "Pricing")
    clock, drawn, _ = strips(a.path)
    i, j = round(act["t"] * 60), round(act["end"] * 60)
    off = clock[i:j] - np.arange(j - i) / 60
    assert off.max() - np.median(off) < 0.03  # never ahead; behind only while the page itself stands still
    assert (off > np.median(off) - 0.05).mean() > 0.7
    seen = len(set(drawn[i:j]))
    rate, said = seen / ((j - i) / 60), any("jerky" in n for n in r.data.get("notes", []))
    assert seen > 0.85 * (drawn[j - 1] - drawn[i] + 1) or said, "pictures were lost and nothing was said"
    assert rate > 45 or said, rate  # smooth but for the slow end of a flick, or the reply says that it is not and to record again
    assert said == (min(r.data["pictures_per_second_while_scrolling"]) < 50)


def test_a_tap_is_logged_when_the_page_feels_it(engine, phone):
    p, r = phone
    a = engine.store(p).doc.asset(r.data["asset"])
    lg = load(engine.store(p).folder, a.id)
    assert [(c["label"], c["name"]) for c in lg["clicks"]] == [("publish", "Publish"), ("Search", "Search"), ("buy", "Buy a bowl")] and lg["pointer"] == "touch"
    f = pixels(a.path, 201, 437)
    clock, _, pressed = strips(a.path)
    for c in (lg["clicks"][0], lg["clicks"][2]):
        x, y = round((c["box"][0] + 0.015) * 201), round((c["box"][1] + c["box"][3]) / 2 * 437)
        first = np.flatnonzero(near(f[:, y, x], GREEN) & (np.arange(len(f)) >= c["t"] * 60 - 12))[0]
        assert first / 60 >= c["t"] - 0.001  # the button changes when it is pressed, not before
        near_it = slice(max(0, first - 30), first + 30)
        ahead = np.median(clock[near_it] - np.arange(len(f))[near_it] / 60)
        assert pressed[first + 1] - ahead == pytest.approx(c["t"], abs=0.035), c["label"]  # the page's own clock says the same
        assert c["box"][0] < c["x"] < c["box"][2] and c["box"][1] < c["y"] < c["box"][3]


def test_what_is_not_filmed_leaves_no_trace(engine, phone):
    p, r = phone
    st = engine.store(p)
    lg = load(st.folder, r.data["asset"])
    assert [(q["do"], q["label"]) for q in lg["actions"]] == [("tap", "publish"), ("type", "Search"), ("scroll", "Pricing"), ("tap", "buy")] and lg["actions"][1]["text"] == "Verde ță"
    assert any("Reject all" in n and "skipped" in n for n in r.data["notes"])
    for f in st.folder.rglob("*"):
        if f.is_file():
            assert SECRET.encode() not in f.read_bytes(), f
    assert SECRET not in json.dumps(r.data) and SECRET not in json.dumps([j.public() for j in engine.jobs.values()], default=str)
    assert recipe(st.folder, r.data["asset"])["steps"][3]["secret"] == "FW_TEST_PASS"
    shot = pixels(st.doc.asset(r.data["asset"]).path, 201, 437, "select='eq(n,3)',")[0]
    assert near(shot[-20:, :], (34, 34, 34)).mean() < 0.3  # the cookie bar was closed before the film began
    assert r.images and not list(st.folder.rglob("*.pictures"))


def test_the_same_steps_again_after_the_page_changed(run, engine, phone, site):
    """The new version of the page has a notice at the top and more glazes: every element is somewhere else, and the scroll takes longer."""
    p, r = phone
    old = r.data["asset"]
    st = engine.store(p)
    how = recipe(st.folder, old)
    how["steps"][0]["url"] = site + "?cookies&news&pots=14"
    (st.folder / "analysis" / old / "recording.json").write_text(json.dumps(how))
    a = load(st.folder, old)
    publish, buy = a["clicks"][0], a["clicks"][2]
    run("edit", project=p, ops=[{"op": "add", "asset": old, "name": "app"}, {"op": "zoom", "clip": "app", "to": 1.8, "start": 0, "end": publish["t"] + 0.6, "move": 0.2, "focus": [publish["x"], publish["y"]], "of": "picture"}])
    W, H, end = st.doc.seq().width, st.doc.seq().height, st.doc.seq().end()

    def green(t):
        """Middle of the pressed button on the canvas, or None."""
        ys, xs = np.nonzero(near(engine.frames(st.doc, None, [t], W)[0][..., :3], GREEN))
        return (xs.mean() / W, ys.mean() / H) if len(xs) > 2000 else None

    was = green(publish["t"] + 0.2)
    n = run("record", project=p, what="again", asset=old, wait=300).data
    b = load(st.folder, n["asset"])
    assert n["same_steps"] == 5 and "steps_missing_now" not in n
    assert b["clicks"][0]["y"] - publish["y"] > 0.05  # the notice pushed it down
    scroll = lambda q: next(x["end"] - x["t"] for x in q["actions"] if x["do"] == "scroll" and x["label"] == "Pricing")
    assert scroll(b) - scroll(a) > 0.5  # planned by the distance, and carried out by the page itself: the same under any load
    got = run("edit", project=p, ops=[{"op": "new_take", "asset": n["asset"]}]).data["results"]
    assert got["lined_up"] == ["publish", "search", "search", "pricing", "buy"] and "publish" in got["zooms_moved_to"] and st.doc.seq().end() == pytest.approx(end)
    # the same moment, the same place in the zoom. Around it the new take may play a little slower or faster, so not to the picture
    assert green(publish["t"] - 0.2) is None and green(publish["t"] + 0.2) == pytest.approx(was, abs=0.02)
    assert green(buy["t"] - 0.2) is None and green(buy["t"] + 0.2) is not None


def test_a_jerky_take_is_called_that(run, site):
    """A page that needs 60 ms for every picture, as on a Mac that is far too busy."""
    p = run("project_create", name="jerky", format="9:16").data["project"]
    r = run("record", project=p, what="web", steps=[{"do": "open", "url": site + "?any&slow&pots=6#in"}, {"do": "scroll", "to": "Pricing"}], options={"size": "402x874@1"}, wait=120).data
    assert max(r["pictures_per_second_while_scrolling"]) < 25 and any("jerky" in n and "again" in n for n in r["notes"])


def test_a_slow_mac_does_not_make_a_slow_film(site, tmp_path, monkeypatch):
    """Finding each thing takes a second longer in the second film. The log stays the same but for the little that hides better in a pause
    than a cut would, at most PATIENCE at a step and only where the picture moves."""
    steps = [{"do": "open", "url": ""}, {"do": "tap", "on": "Publish"}, {"do": "type", "into": "Search", "text": "Verde"}, {"do": "scroll", "to": "Pricing"}, {"do": "tap", "on": "Buy a bowl"}]
    look, wait = web._Take._look, 0.0

    async def slow(self, *a):
        await asyncio.sleep(wait)
        return await look(self, *a)

    monkeypatch.setattr(web._Take, "_look", slow)

    def film(query, late):
        nonlocal wait
        wait = late
        steps[0]["url"] = f"{site}?pots=5&any{query}#in"
        f = web.record(parse(steps), web.Look(size="402x874@1", pace="quick"), tmp_path / "f.mp4", lambda f, m: None, lambda: False)
        return np.array([f.length, *(x[k] for x in f.log["actions"] for k in ("t", "end"))])

    quick, late = film("&still", 0.0), film("&still", 1.0)
    gaps = np.abs(np.diff(quick[1:]) - np.diff(late[1:]))
    assert np.median(gaps) < 0.04 and np.abs(quick - late).max() < 0.15 + web.PATIENCE, (quick, late)  # of five seconds and more
    moving = film("", 1.0)
    assert (moving - quick).max() < 0.15 + web.PATIENCE * (len(steps) - 1), (quick, moving)
