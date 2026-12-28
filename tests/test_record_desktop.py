"""Filming with a mouse, over several tabs, and what is said when a step does not work."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest

from framewright.capture import web
from framewright.capture.log import load
from framewright.capture.steps import parse
from framewright.capture.timeline import Frames
from framewright.core.errors import UserError
from record_help import GREEN, RED, near, pixels, serve


@pytest.fixture(scope="module")
def site():
    yield from serve()


def test_a_desktop_with_mouse_new_tab_list_and_menu(run, engine, site):
    p = run("project_create", name="desktop", format="16:9", fps=60).data["project"]
    steps = [
        {"do": "open", "url": site + "?still&any#in"}, {"do": "select", "on": "Kiln", "value": "Wood"}, {"do": "tap", "on": "Shelf 18"}, {"do": "hover", "on": "Publish"}, {"do": "tap", "on": "Open in a new tab", "label": "tab"},
        {"do": "open", "url": site.replace("127.0.0.1", "localhost") + "?still&any#in"},
        {"do": "tap", "on": "Publish", "label": "publish"}, {"do": "wait", "gone": "Sign in"},
    ]  # fmt: skip
    r = run("record", project=p, what="web", steps=steps, options={"size": "1280x720@1", "pace": "quick"}, wait=300).data
    st = engine.store(p)
    lg = load(st.folder, r["asset"])
    assert r["size"] == "1280x720" and lg["pointer"] == "mouse" and [c["label"] for c in lg["clicks"]] == ["Kiln", "Shelf 18", "tab", "publish"]
    f = pixels(st.doc.asset(r["asset"]).path, 1280, 720)
    c = lg["clicks"][3]
    x, y = round((c["box"][0] + 0.004) * 1280), round((c["box"][1] + c["box"][3]) / 2 * 720)
    at = round(c["t"] * 60)
    assert near(f[at - 3, y, x], RED) and near(f[at + 8, y, x], GREEN)  # another site, in the tab that the tap before opened
    k = st.doc.tracks_data[r["pointer_track"]]
    assert k["asset"] == r["asset"] and k["name"].endswith(" pointer") and k["t"] == sorted(k["t"])
    for c in lg["clicks"]:
        assert (np.interp(c["t"], k["t"], k["x"]), np.interp(c["t"], k["t"], k["y"])) == (pytest.approx(c["x"], abs=0.004), pytest.approx(c["y"], abs=0.004))
    shelf = lg["clicks"][1]
    assert shelf["name"] == "Shelf 18" and 0 < shelf["box"][1] < shelf["box"][3] < 1  # the list inside the page was scrolled for it


def test_a_step_that_fails_says_what_is_there(run, engine, site):
    p = run("project_create", name="fails", format="9:16").data["project"]
    go = lambda *steps, **o: run("record", project=p, what="web", steps=[{"do": "open", "url": site + "?still&any&cookies#in"}, *steps], options={"size": "402x874@1", **o}, wait=120)
    with pytest.raises(UserError) as e:
        go({"do": "tap", "on": "Publlish", "timeout": 0.5})
    assert "Step 1" in str(e.value) and "Publish" in str(e.value) and Path(str(e.value).split("Picture: ")[1].strip()).exists()
    with pytest.raises(UserError, match="disabled"):
        go({"do": "tap", "on": "Fire", "timeout": 0.6})
    with pytest.raises(UserError, match="Accept"):  # the button that is covered, and what to do about the cookie bar
        go({"do": "scroll", "to": "bottom"}, {"do": "tap", "on": "Buy a bowl", "timeout": 1.5}, size="402x500@1")
    assert not [a for a in engine.store(p).doc.assets.values() if a.kind == "video"]
    with pytest.raises(UserError, match="did not open"):
        run("record", project=p, what="web", steps=[{"do": "open", "url": "http://127.0.0.1:9/"}, {"do": "pause", "ms": 10}])
    for bad, why in (({"what": "web", "url": site, "options": {"sise": "phone"}}, "no option"), ({"what": "web"}, "steps is missing"), ({"what": "web", "url": site, "options": {"size": "4000x3000@2"}}, "4096"), ({"what": "again"}, "Which"), ({"what": "ios"}, "how long"), ({"what": "camera"}, "How long")):
        with pytest.raises(UserError, match=why):
            run("record", project=p, **bad)


def test_a_browser_that_knows_a_secret_listens_to_nobody(site, tmp_path, monkeypatch):
    """Without a secret the pictures come through a port on this Mac. With one, no program but ours may reach the browser."""
    monkeypatch.setenv("FW_TEST_PASS", "kiln-4711")
    secret = [{"do": "open", "url": site + "?still"}, {"do": "type", "into": "Password", "secret": "FW_TEST_PASS", "film": False}, {"do": "tap", "on": {"role": "button", "name": "Sign in"}}]
    seen: dict[int, list[str]] = {}

    def look(share, message):
        for q in psutil.Process().children(recursive=True):
            with contextlib.suppress(psutil.Error):
                seen[q.pid] = q.cmdline()

    film = web.record(parse(secret), web.Look(size="402x874@1", pace="quick"), tmp_path / "f.mp4", look, lambda: False)
    browser = [c for c in seen.values() if any(a.startswith("--force-device-scale-factor") for a in c) and not any(a.startswith("--type=") for a in c)]
    assert len(browser) == 1 and "--remote-debugging-pipe" in browser[0]
    assert not [a for c in seen.values() for a in c if a.startswith(("--remote-debugging-port", "--remote-allow-origins"))]
    assert film.length > 1 and [c["label"] for c in film.log["clicks"]] == ["Sign in"] and "kiln-4711" not in str(film)
    plain = web._Take(parse(secret[:1]), web.Look(), tmp_path / "p.mp4", look, lambda: False, {})
    assert plain.port


def test_a_private_recording_that_falls_behind_says_so(tmp_path):
    take = web._Take(parse([{"do": "open", "url": "example.com"}]), web.Look(size="402x874@1"), tmp_path / "p.mp4", lambda f, m: None, lambda: False, {"P": "x"})
    assert take.port is None
    jpeg = cv2.imencode(".jpg", np.zeros((874, 500, 3), np.uint8))[1].tobytes()
    take.frames = Frames(tmp_path / "p.pictures")
    now = time.time()
    take._picture(now - 2, jpeg)
    take.frames.close()
    take.clock.roll(now - 2)
    take.clock.cut(now - 1.5)
    assert any("2.0 s behind" in n and "again" in n for n in take._develop().notes)
