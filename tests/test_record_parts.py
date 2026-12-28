"""The recorder without a browser: steps, private values, the even grid, Maestro's files, the mouse, the guide, product pages and new takes."""

from __future__ import annotations

import http.server
import json
import math
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import read_barcode
from framewright.capture import guide, log, mac, page, prompter, secrets
from framewright.capture.human import Human
from framewright.capture.ios import develop, read_commands
from framewright.capture.steps import parse
from framewright.capture.timeline import Clock, distinct, grid, tighten
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg

HERE = Path(__file__).parent


def test_steps_are_read_forgivingly_and_refused_clearly(tmp_path):
    s = parse([{"open": "example.com"}, {"click": "Buy"}, {"do": "type", "into": "Email", "text": "a@b.ro"}, {"do": "tap", "role": "button", "name": "Go", "nth": 1}, {"do": "scroll", "by": 400}, {"sleep": 500}])
    assert [q.do for q in s] == ["open", "tap", "type", "tap", "scroll", "pause"] and s[0].url == "https://example.com" and s[0].film is False
    assert s[2].on == "Email" and s[2].text == "a@b.ro" and s[3].on == {"role": "button", "name": "Go", "nth": 1} and s[3].title() == "Go"
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"steps": [{"do": "open", "url": "localhost:3000/x"}]}))
    assert parse(str(f))[0].url == "http://localhost:3000/x"
    for bad, why in (([], "empty"), ([{"do": "tap", "on": "x"}], "first step"), ([{"open": "x.ro"}, {"do": "tap"}], "step 1"), ([{"open": "x.ro"}, {"do": "type", "text": "a", "secret": "B"}], "both"), ([{"open": "x.ro"}, {"do": "tap", "on": {"id": "x"}}], "no id"), ([{"open": "x.ro"}, {"do": "fly"}], "step 1")):
        with pytest.raises(UserError, match=why):
            parse(bad)


def test_private_values_come_by_name_and_leave_no_trace(monkeypatch):
    monkeypatch.setenv("FW_T_ONE", "kiln-4711")
    monkeypatch.delenv("FW_T_TWO", raising=False)
    asked: set[str] = set()
    a, g = secrets.ASKED.set(asked), secrets.GIVEN.set(None)
    try:
        with pytest.raises(UserError, match="FW_T_ONE, FW_T_TWO"):  # the engine has the first one, perhaps from another project: it is not used
            secrets.read(["FW_T_ONE", "FW_T_TWO"])
        assert asked == {"FW_T_ONE", "FW_T_TWO"}
        secrets.GIVEN.set({"FW_T_ONE": "kiln-4711", "FW_T_TWO": "x-9"})  # what the client sends along the second time
        assert secrets.read(["FW_T_ONE", "FW_T_TWO"]) == {"FW_T_ONE": "kiln-4711", "FW_T_TWO": "x-9"}
    finally:
        secrets.ASKED.reset(a)
        secrets.GIVEN.reset(g)
    assert secrets.scrub({"a": ["url?p=kiln-4711&x"], "n": 3}, ["kiln-4711"]) == {"a": ["url?p=[hidden]&x"], "n": 3}


def test_the_client_sends_a_value_only_when_the_engine_asks(monkeypatch):
    from framewright.server import client

    sent = []

    def request(path, body=None, timeout=0):
        sent.append(body)
        return {"ok": "env" in body, "content": [], **({} if "env" in body else {"needs_env": ["FW_T_ONE"]})}

    monkeypatch.setattr(client, "request", request)
    monkeypatch.setenv("FW_T_ONE", "kiln-4711")
    assert client.call("record", {"what": "web"})["ok"] and "env" not in sent[0] and sent[1]["env"] == {"FW_T_ONE": "kiln-4711"}


def test_same_seed_same_person():
    a, b, c = Human(4), Human(4), Human(5)
    plan = lambda h: ([h.pause(i, "tap") for i in range(8)], h.keys(2, "Celadon blue."), h.path(3, (0, 0), (900, 400), 40), h.glides(4, 2600, 874))
    x, y, z = plan(a), plan(b), plan(c)
    assert x == y and x != z
    assert np.ptp(x[0]) > 0.2 and np.std(x[1]) > 0.02  # not a machine's rhythm
    way = np.array(x[2])
    assert tuple(way[-1][1:]) == pytest.approx((900, 400)) and sum(g["px"] for g in x[3]) == pytest.approx(2600)
    off = np.abs(way[:, 1] * 400 - way[:, 2] * 900) / math.hypot(900, 400)
    v = np.hypot(*np.diff(way[:, 1:], axis=0).T)
    assert off.max() > 15 and v[:5].max() < v.max() / 3 and v[-8:].max() < v.max() / 3  # bent, and soft at both ends


def test_uneven_pictures_land_on_an_even_grid():
    r = random.Random(2)
    ts = sorted(100.004 + i / 60 + r.uniform(-0.003, 0.003) for i in range(600))
    c = Clock(60)
    c.roll(101.0)
    c.cut(103.0)
    c.roll(105.0)
    c.cut(106.0)
    picks = grid(ts, c)
    assert len(picks) == 180 and len(set(picks)) >= 178  # hardly one doubled or lost, whatever the phase
    assert max(abs(ts[p] - (101.0 + k / 60)) for k, p in enumerate(picks[:120])) < 0.02
    assert c.film(102.5) == pytest.approx(1.5) and c.film(104.0) is None and c.film(105.5) == pytest.approx(2.5) and c.filmed_until(104.5) == pytest.approx(2.0)
    assert distinct(picks, 60, (0, 2)) > 58
    part = [1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 8, 9]
    assert distinct(part, 60, (0, 1)) == pytest.approx(9 / 14 * 60) and distinct(part, 60, (0, 5 / 60), (10 / 60, 14 / 60)) == pytest.approx(8 / 9 * 60)


def test_waiting_is_shortened_but_not_around_a_tap():
    c = Clock(60)
    c.roll(0.0)
    c.cut(20.0)
    gone = tighten([0.0, 1.0, 9.0, 9.5, 19.5], c, 1.0, [5.0])
    assert gone == pytest.approx(14.0, abs=0.1) and c.length == pytest.approx(20 - gone)
    assert c.film(5.0) is not None and c.film(5.0) - c.film(4.6) == pytest.approx(0.4, abs=0.02)  # the half second before the tap is whole


def test_what_maestro_did_becomes_the_log(tmp_path):
    """The files of Maestro 2.12, shortened: where a tap landed is in its log, not in commands.json."""
    t0 = time.mktime((2026, 12, 24, 16, 14, 36, 0, 0, -1))
    cmd = lambda name, body, at, took: {"command": {name: body}, "metadata": {"status": "COMPLETED", "timestamp": round((t0 + at) * 1000), "duration": took}}
    (tmp_path / "commands.json").write_text(json.dumps([
        cmd("defineVariablesCommand", {"env": {"MAESTRO_PASS": "kiln-4711"}}, 0, 15), cmd("tapOnElement", {"selector": {"textRegex": "Sign in"}, "label": "off: sign in"}, 1, 900),
        cmd("openLinkCommand", {"link": "http://x.ro/a?token=1", "label": "open"}, 2, 500), cmd("tapOnElement", {"selector": {"textRegex": "Publish"}, "label": "publish"}, 3, 1700),
        cmd("tapOnPointV2Command", {"point": "50%, 25%"}, 5, 900), cmd("inputTextCommand", {"text": "kiln-4711"}, 6, 900), cmd("swipeCommand", {"duration": 600, "label": "down"}, 7, 1500),
    ]))  # fmt: skip
    zone = time.strftime("%z", time.localtime(t0))
    (tmp_path / "xctest_runner.log").write_text(f"2026-12-24 16:14:39.500000{zone} runner[1:2] Tapping 71.0, 431.0\n2026-12-24 16:14:40.000000{zone} runner[1:2] Tapping took 0.45\n")
    (tmp_path / "maestro.log").write_text("16:14:39.100 [ INFO] maestro.Maestro.tap: Tapping on element:  UiElement(treeNode=TreeNode(attributes={text=, bounds=[20,404][123,458], enabled=true}\n16:14:41.200 [ INFO] maestro.Maestro.x: Try tapping at (201, 218) using hierarchy\n")
    got = read_commands(tmp_path, 3, (1206, 2622))
    assert [(g["do"], g["label"], g["off"]) for g in got] == [("tap", "sign in", True), ("open", "open", False), ("tap", "publish", False), ("tap", "50%, 25%", False), ("type", "", False), ("scroll", "down", False)]
    hit = got[2]
    assert hit["t"] - t0 == pytest.approx(3.5, abs=0.05) and (hit["x"], hit["y"]) == pytest.approx((71 / 402, 431 / 874), abs=1e-3) and hit["box"] == pytest.approx([20 / 402, 404 / 874, 123 / 402, 458 / 874], abs=1e-3)
    assert (got[3]["x"], got[3]["y"]) == pytest.approx((0.5, 0.25), abs=0.01) and "kiln-4711" not in json.dumps(got)


def test_a_simulator_video_gets_an_even_frame_rate(tmp_path, media):
    """A video with a picture only now and then, as the simulator writes it."""
    raw = tmp_path / "raw.mp4"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(media["v30"]), "-an", "-vf", "select='lt(n,3)+between(n,60,120)+eq(n,150)'", "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0", "-crf", "10", str(raw)], check=True)
    did = [{"t": 1001.0, "end": 1001.2, "do": "open", "label": "open", "off": False}, {"t": 1001.98, "end": 1002.4, "do": "tap", "label": "go", "off": False, "x": 0.5, "y": 0.5}, {"t": 1003.0, "end": 1003.4, "do": "tap", "label": "secret", "off": True, "x": 0.1, "y": 0.1}, {"t": 1003.6, "end": 1003.9, "do": "scroll", "label": "down", "off": False}]
    film = develop(raw, tmp_path / "out.mp4", 1000.0, 1006.0, did, (320, 180), 60, None, None, lambda f, m: None)
    from conftest import frames_of

    n = frames_of(str(tmp_path / "out.mp4"))
    assert len(n) == round(film.length * 60) and film.length == pytest.approx(2.6 + 1.3, abs=0.05)
    assert [c["label"] for c in film.log["clicks"]] == ["go"]
    at = film.log["clicks"][0]["t"]
    assert at == pytest.approx(1.58, abs=0.01) and n[round((at + 0.02) * 60) + 1] == 60 and n[round(at * 60) - 6] == 2  # 0.4 s to 3.0 s, then from 3.6 s on
    k = round((film.log["actions"][-1]["t"] + 0.2) * 60)
    assert n[k] == pytest.approx(114, abs=1)  # source second 3.8 at 30 fps


def test_mac_screen_clicks_are_placed_on_the_picture(tmp_path, monkeypatch, media):
    """The mouse is read beside ffmpeg; both are replaced here, the arithmetic is real."""

    class Mouse:
        def __init__(self, bounds):
            assert bounds == (0, 0, 2000, 1000)
            self.path = [(500 + i / 120, 0.25 + i / 1200, 0.5) for i in range(240)]
            self.presses = [(501.0, 0.35, 0.5), (501.5, 0.9, 0.5), (510.0, 0.3, 0.5)]

        def stop(self):
            pass

    def run(source, raw, seconds, coder, tell, cancelled, say):
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(media["v30"]), "-an", "-t", "2.2", "-c:v", "libx264", str(raw)], check=True)
        return 500.0

    monkeypatch.setattr(mac, "allow", lambda *a: None)
    monkeypatch.setattr(mac, "_Mouse", Mouse)
    monkeypatch.setattr(mac, "_run", run)
    monkeypatch.setattr(mac, "screens", lambda: [(0, 0, 2000, 1000)])
    monkeypatch.setattr(mac, "devices", lambda: {"video": ["Cam", "Capture screen 0"], "audio": []})
    film = mac.record_screen(tmp_path / "s.mp4", 2.0, lambda f, m: None, lambda: False, region=[0.2, 0.0, 0.5, 1.0])
    assert film.length == 2.0 and film.log["clicks"] == [{"t": 1.0, "x": 0.3, "y": 0.5}]  # the others lie outside the part or the time
    t, x, _ = np.array(film.pointer).T
    assert np.interp(1.0, t, x) == pytest.approx(0.3, abs=0.002)


def test_missing_permission_says_what_the_person_must_do(monkeypatch):
    monkeypatch.setattr(mac, "permission", lambda what: "denied")
    for what, pane in mac.PANES.items():
        with pytest.raises(UserError) as e:
            mac.allow(what, lambda f, m: None)
        assert pane in (e.value.hint or "") and "Privacy & Security" in (e.value.hint or "")


def test_teleprompter_is_as_long_as_the_speech(tmp_path):
    s = "One two three four five. " * 28
    assert prompter.seconds(s, 140) == pytest.approx(28 * 5.6 / 140 * 60 + 2, abs=0.2)
    f = prompter.write(tmp_path / "p.html", 'Bună! </script><b>"x"</b>', 140, "ro")
    assert "</script><b>" not in f.read_text() and "{{" not in f.read_text()
    with pytest.raises(UserError, match="speaking speed"):
        prompter.write(tmp_path / "p.html", "x", 900)


LOG = {
    "pointer": "touch", "size": [320, 180],
    "clicks": [{"t": 1.0, "x": 0.3, "y": 0.4, "label": "publish", "name": "Publish", "box": [0.2, 0.3, 0.4, 0.5]}, {"t": 2.0, "x": 0.7, "y": 0.6, "label": "Search", "box": [0.5, 0.5, 0.9, 0.7]}, {"t": 4.0, "x": 0.5, "y": 0.8, "label": "buy"}],
    "actions": [{"t": 1.0, "end": 1.1, "do": "tap", "label": "publish"}, {"t": 2.0, "end": 2.1, "do": "tap", "label": "Search"}, {"t": 2.5, "end": 3.0, "do": "type", "label": "Search", "text": "blue"}, {"t": 3.2, "end": 3.8, "do": "scroll", "label": "Pricing"}, {"t": 4.0, "end": 4.1, "do": "tap", "label": "buy"}],
}  # fmt: skip


def test_a_guide_shows_each_step_at_its_moment(tmp_path):
    seen = []

    def grab(ts, w):
        seen.extend(ts)
        return [np.dstack([np.full((180, 320, 3), 90, np.uint8), np.full((180, 320), 255, np.uint8)]) for _ in ts]

    r = guide.build(LOG, 6.0, grab, tmp_path / "g", "Cum <publici>", "ro", {"buy": "Comandă."}, "#00C853")
    assert r["steps"] == ["1. Apasă pe „Publish”.", "2. Scrie „blue” în „Search”.", "3. Comandă.", "4. Gata."]
    assert seen[0] == pytest.approx(0.94) and 3.0 < seen[1] < 3.2 and seen[2] == pytest.approx(3.94) and seen[3] == pytest.approx(5.9)
    from PIL import Image

    im = np.asarray(Image.open(tmp_path / "g/images/step-01.jpg").convert("RGB")).astype(int)
    green = (np.abs(im - [0, 200, 83]) < 60).all(2)
    ys, xs = np.nonzero(green)
    assert xs.min() / 320 == pytest.approx(0.19, abs=0.02) and xs.max() / 320 == pytest.approx(0.41, abs=0.02) and ys.max() / 180 == pytest.approx(0.51, abs=0.03)
    html, md = (tmp_path / "g/index.html").read_text(), (tmp_path / "g/guide.md").read_text()
    assert "{{" not in html and "&lt;publici&gt;" in html and "http" not in html.split("<script>")[0] and html.count("data:image/jpeg") == 4 and "![Comandă.](images/step-03.jpg)" in md


# ---------------------------------------------------------------- product pages


@pytest.fixture(scope="module")
def shop():
    """A shop on this Mac with a robots.txt."""
    import cv2

    def pic(seed, w, h):
        im = cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 255, (h, w, 3), np.uint8), (0, 0), 60)
        return cv2.imencode(".png", cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX))[1].tobytes()

    files = {"/bowl.png": pic(1, 900, 700), "/side.png": pic(2, 800, 800), "/small.png": pic(3, 60, 60), "/logo.png": pic(4, 200, 60), "/private/secret.png": pic(5, 900, 900), "/robots.txt": b"User-agent: *\nDisallow: /private/\n"}
    asked = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append((self.path, self.headers["User-Agent"]))
            b = files.get(self.path) or ((HERE / "pages/product.html").read_bytes() if self.path in ("/bol", "/private/bol") else None)
            self.send_response(200 if b else 404)
            self.send_header("Content-Type", "text/plain" if self.path.endswith("txt") else "image/png" if self.path.endswith("png") else "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b or b"")

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", asked
    s.shutdown()


def test_a_product_page_becomes_material(run, engine, shop):
    p = run("project_create", name="shop", format="9:16").data["project"]
    r = run("record", project=p, what="product_page", url=shop[0] + "/bol").data
    s = r["summary"]
    assert s["title"] == "Bol celadon" and s["price"] == "124.00 RON" and s["price_from"] == "structured data" and s["brand"] == "Atelier Lut" and s["description"] == "Bol celadon de 14 cm."
    assert s["points"] == ["Se spală la mașină", "Glazură fără plumb"] and s["button"] == "Adaugă în coș" and s["colours"]["button"] == "#C4501B" and s["fonts"] == ["Georgia"]
    near = lambda c, d: max(abs(int(c[i : i + 2], 16) - int(d[i : i + 2], 16)) for i in (1, 3, 5)) < 14
    assert any(near(c, "#17594A") for c in s["colours"]["page"]) and any(near(c, "#F3EFE6") for c in s["colours"]["page"])
    a = {q.tags[1] + " " + Path(q.path).stem: q for q in engine.store(p).doc.assets.values()}
    assert set(a) == {"screenshot desktop", "screenshot phone", "screenshot whole-page", "picture picture-1", "picture picture-2", "logo logo"}
    assert (a["picture picture-1"].width, a["picture picture-1"].height) == (900, 700) and a["screenshot phone"].width == 1206 and a["picture picture-2"].note == "Bolul din profil"
    from PIL import Image

    im = np.asarray(Image.open(a["screenshot desktop"].path).convert("RGB")).astype(int)
    assert not (np.abs(im - [255, 0, 255]) < 30).all(2).any()  # the cookie box is not in the picture
    assert "private/secret.png" in str(r["left_out"])


def test_robots_txt_decides(run, shop):
    p = run("project_create", name="no", format="9:16").data["project"]
    n = len(shop[1])
    with pytest.raises(UserError, match="robots.txt"):
        run("record", project=p, what="product_page", url=shop[0] + "/private/bol")
    assert [q for q, _ in shop[1][n:]] == ["/robots.txt"]  # the page itself was never asked for


def test_a_price_without_structured_data():
    assert page._price({"offers": [{"lowPrice": 9, "priceCurrency": "EUR"}]}) == "from 9 EUR" and page._price({"offers": {"priceSpecification": [{"price": "5", "priceCurrency": "USD"}]}}) == "5 USD" and page._price({}) == ""


# ---------------------------------------------------------------- a new take on the timeline


def takes(run, engine, media, name, old, new):
    """A project with two takes of the same steps; their frames carry their own number."""
    p = run("project_create", name=name, format="320x180", fps=30).data["project"]
    a, b = (x.split()[0] for x in run("media_import", project=p, paths=[str(media["v30"]), str(media["v2997"])]).data["assets"])
    st = engine.store(p)
    with st.edit("log") as doc:
        for aid, lg, how in ((a, old, {"what": "web"}), (b, new, {"what": "web", "take_of": a})):
            log.save(st.folder, doc, doc.assets[aid], lg, how)
    return p, a, b


def moved(lg, shift, buy=(0.5, 0.8)):
    out = json.loads(json.dumps(lg))
    for c in out["clicks"] + out["actions"]:
        c["t"] += shift(c["t"])
        if "end" in c:
            c["end"] += shift(c["end"])
    out["clicks"][-1] |= {"x": buy[0], "y": buy[1]}
    return out


def test_every_step_stays_at_its_moment(run, engine, media):
    """The new take is slower in the middle. On the timeline each tap still happens when the voice speaks of it."""
    new = moved(LOG, lambda t: 0.3 if t < 1.9 else 0.8 if t < 2.4 else 1.4)
    p, a, b = takes(run, engine, media, "stay", LOG, new)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 0.5, "src_out": 3.0}, {"op": "add", "asset": a, "src_in": 3.5, "src_out": 4.5}])
    r = run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data
    d = engine.store(p).doc
    cs = [c for t in d.seq().tracks for c in t.clips]
    assert [c.asset for c in cs] == [b, b] and [round(c.end, 3) for c in cs] == [2.5, 3.5] and "missing" not in r["results"]
    shown = lambda t: read_barcode(engine.frames(d, None, [t], 320)[0][..., :3]) / 29.97
    # publish at timeline 0.5, Search at 1.5 (first clip); buy at 3.0 (second clip)
    for at, c in ((0.5, new["clicks"][0]), (1.5, new["clicks"][1]), (3.0, new["clicks"][2])):
        assert shown(at) == pytest.approx(c["t"], abs=0.05), (at, c)
    assert cs[1].retime.speed == 1 and cs[1].retime.remap is None and cs[0].retime.remap is not None  # one step in a clip: only moved


def test_zooms_follow_an_element_that_moved(run, engine, media):
    new = moved(LOG, lambda t: 0.2, buy=(0.5, 0.5))
    p, a, b = takes(run, engine, media, "follow", LOG, new)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 5, "name": "app"}, {"op": "zoom", "clip": "app", "to": 2, "start": 3, "end": 5, "focus": [0.5, 0.74]}, {"op": "zoom", "clip": "app", "to": 2, "start": 0.4, "end": 1.8, "focus": [0.3, 0.4]}])
    c = lambda: next(c for t in engine.store(p).doc.seq().tracks for c in t.clips)
    before = {k["t"]: k["v"] for k in c().transform.y["kf"]}
    r = run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data["results"]
    after = {k["t"]: k["v"] for k in c().transform.y["kf"]}
    assert r["zooms_moved_to"] == ["buy"]
    changed = {t for t in before if abs(before[t] - after[t]) > 1}
    assert changed == {3.6} and after[3.6] - before[3.6] == pytest.approx(0.3 * 180 * 2, abs=22)  # up to the edge of the picture
    assert c().src_in == pytest.approx(0.2)


def test_steps_that_are_gone_are_named(run, engine, media):
    new = moved(LOG, lambda t: 0.0)
    new["clicks"].pop(0)
    new["actions"].pop(0)
    p, a, b = takes(run, engine, media, "gone", LOG, new)
    with pytest.raises(UserError, match="not on this timeline"):
        run("edit", project=p, ops=[{"op": "new_take", "asset": b}])
    run("edit", project=p, ops=[{"op": "add", "asset": a}])
    assert run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data["results"]["missing"] == ["publish"]
    assert log.find(LOG, "PUBLISH")["t"] == 1.0 and log.find(LOG, "publish", 2) is None
    st = engine.store(p)
    assert log.load(st.folder, b) == new
    with pytest.raises(UserError, match="no recording log|not known"):
        run("edit", project=p, ops=[{"op": "new_take", "asset": a}])


def test_a_drawn_pointer_goes_along_the_new_path(run, engine, media):
    p, a, b = takes(run, engine, media, "pointer", LOG, moved(LOG, lambda t: 0.0))
    st = engine.store(p)
    with st.edit("paths") as doc:
        old, new = (log.save(st.folder, doc, doc.assets[q], LOG, {"what": "web", "take_of": a}, [(0.0, x, 0.5), (9.0, x, 0.5)]) for q, x in ((a, 0.2), (b, 0.8)))
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "app", "src_out": 5}, {"op": "add", "shape": "ellipse", "w": 20, "h": 20, "fill": "#FF00FF", "at": 0, "duration": 5, "name": "Pointer"}, {"op": "set", "clip": "Pointer", "follow": {"track": old, "clip": "app"}}])
    clip = lambda n: next(c for t in st.doc.seq().tracks for c in t.clips if c.name == n)
    with st.edit("id") as doc:
        next(c for t in doc.seq().tracks for c in t.clips if c.name == "Pointer").follow = {"track": old, "clip": clip("app").id}

    def x():
        f = engine.frames(st.doc, None, [2.0], 320, {clip("Pointer").id}, transparent=True)[0]
        return np.nonzero(f[..., 3] > 200)[1].mean() / 320

    assert x() == pytest.approx(0.2, abs=0.02)
    assert "warnings" not in run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data
    assert clip("Pointer").follow["track"] == new and x() == pytest.approx(0.8, abs=0.02)


def test_a_zoom_inside_a_window_follows_too(run, engine, media):
    """A clip with its own size zooms in its field view, not by moving itself."""
    p, a, b = takes(run, engine, media, "window", LOG, moved(LOG, lambda t: 0.0, buy=(0.5, 0.5)))
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 5, "name": "app", "size": [160, 90]}, {"op": "zoom", "clip": "app", "to": 2, "start": 3, "end": 4.8, "focus": [0.5, 0.7]}])
    c = lambda: next(c for t in engine.store(p).doc.seq().tracks for c in t.clips)
    y, place = {k["t"]: k["v"] for k in c().view.y["kf"]}, c().transform.model_dump()
    assert run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data["results"]["zooms_moved_to"] == ["buy"]
    now = {k["t"]: k["v"] for k in c().view.y["kf"]}
    close = [t for t in y if y[t] > 0.6]
    assert close and all(now[t] - y[t] == pytest.approx(-0.3, abs=0.01) for t in close) and all(now[t] == y[t] for t in y if t not in close)
    assert c().transform.model_dump() == place  # the window itself stays where it is


def test_a_mark_does_not_follow_its_neighbour(run, engine, media):
    """Two taps half a second apart; only the second button is somewhere else now."""
    old = json.loads(json.dumps(LOG))
    old["clicks"][1]["t"] = 1.5
    old["actions"][1] |= {"t": 1.5, "end": 1.6}
    new = json.loads(json.dumps(old))
    new["clicks"][1] |= {"x": 0.7, "y": 0.3, "box": [0.5, 0.2, 0.9, 0.4]}
    p, a, b = takes(run, engine, media, "neighbour", old, new)
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "app", "src_out": 5}, {"op": "taps", "clip": "app", "at": ["publish", "Search"]}])
    points = lambda: [c.follow["point"] for t in engine.store(p).doc.seq().tracks for c in sorted(t.clips, key=lambda q: q.start) if c.name == "Tap"]
    was = points()
    run("edit", project=p, ops=[{"op": "new_take", "asset": b}])
    now = sorted(points())
    assert now[0] == min(was) and now[1] == pytest.approx([0.7, 0.3], abs=0.001)


def test_tap_marks_move_and_device_names_stay(run, engine, media):
    """A mark and the box of its element go where the button is now; the name under a device belongs to the device."""
    old = json.loads(json.dumps(LOG))
    old["clicks"][-1]["box"] = [0.4, 0.75, 0.6, 0.85]
    new = moved(old, lambda t: 0.0, buy=(0.3, 0.5))
    new["clicks"][-1]["box"] = [0.2, 0.45, 0.4, 0.55]
    p, a, b = takes(run, engine, media, "marks", old, new)
    run("edit", project=p, ops=[{"op": "devices", "clips": [{"asset": a, "type": "window"}, {"asset": a, "type": "window"}], "at": 0, "duration": 5, "labels": ["App", "Web"]}])
    app = next(c.id for t in engine.store(p).doc.seq().tracks for c in t.clips if c.asset)
    run("edit", project=p, ops=[{"op": "taps", "clip": app, "at": ["buy"]}])
    clips = lambda: [c for t in engine.store(p).doc.seq().tracks for c in t.clips]
    name = next(c for c in clips() if c.text).follow
    assert not 0 <= name["point"][1] <= 1
    r = run("edit", project=p, ops=[{"op": "new_take", "asset": b}]).data["results"]
    mark = next(c for c in clips() if c.name == "Tap").follow
    assert mark["point"] == pytest.approx([0.3, 0.5]) and mark["box"] == pytest.approx([0.2, 0.45, 0.4, 0.55]) and "buy" in r["zooms_moved_to"]
    assert next(c for c in clips() if c.text).follow == name


@pytest.mark.parametrize("bad", ["http://127.0.0.1:9/x.png", "http://localhost:9/x.png", "http://[::1]:9/x.png", "http://[::ffff:127.0.0.1]:9/x.png", "http://192.168.1.1/x.png", "http://169.254.169.254/latest", "http://10.0.0.5/", "http://0x7f000001/", "file:///etc/hosts", "ftp://example.com/x"])
def test_a_page_can_not_send_us_into_the_local_network(bad, monkeypatch):
    from framewright.capture import page

    monkeypatch.setattr(page.httpx.Client, "stream", lambda *a, **k: pytest.fail("a private address was asked"))
    with pytest.raises(page.Private):
        page.fetch(bad, "shop.example")


def test_redirects_and_second_answers_are_checked_too(shop, monkeypatch):
    """A public page may redirect inside, and a name may be answered differently once it has passed the check."""
    from framewright.capture import page

    port = int(shop[0].rsplit(":", 1)[1])
    assert page.fetch(shop[0] + "/bowl.png", f"127.0.0.1:{port}").status_code == 200  # the address the person gave
    real = page.socket.getaddrinfo
    monkeypatch.setattr(page.socket, "getaddrinfo", lambda h, *a, **k: [(2, 1, 6, "", ("93.184.215.14", port))] if h == "localhost" and k.get("type") == page.socket.SOCK_STREAM and len(a) == 1 else real(h, *a, **k))
    with pytest.raises(page.Private):  # looked public, answered from this Mac
        page.fetch(f"http://localhost:{port}/bowl.png", "shop.example")

    class Hop(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", shop[0] + "/bowl.png")
            self.end_headers()

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hop)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        n = len(shop[1])
        with pytest.raises(page.Private):
            page.fetch(f"http://127.0.0.1:{s.server_port}/", f"127.0.0.1:{s.server_port}")
        assert len(shop[1]) == n  # the place it pointed to was never asked
    finally:
        s.shutdown()


def test_a_flow_only_gets_its_own_variables(run):
    from framewright.capture import ios

    ios.for_flow(["MAESTRO_EMAIL", "MAESTRO_PASSWORD_2"])
    for bad in ("JAVA_TOOL_OPTIONS", "MAESTRO_OPTS", "MAESTRO_CLI_NO_ANALYTICS", "PATH", "DYLD_INSERT_LIBRARIES", "MAESTRO_", "MAESTRO_A B"):
        with pytest.raises(UserError, match="Not a variable for a flow"):
            ios.for_flow([bad])
    p = run("project_create", name="flow", format="9:16").data["project"]
    with pytest.raises(UserError, match="JAVA_TOOL_OPTIONS"):
        run("record", project=p, what="ios", steps="flow.yaml", options={"env": {"JAVA_TOOL_OPTIONS": "-javaagent:x.jar"}})


def test_a_guide_never_writes_into_somebody_elses_folder(tmp_path):
    grab = lambda ts, w: [np.full((180, 320, 4), 255, np.uint8) for _ in ts]  # noqa: E731
    site = tmp_path / "site"
    (site / "images").mkdir(parents=True)
    (site / "index.html").write_text("my site")
    (site / "images/step-hero.jpg").write_bytes(b"hero")
    with pytest.raises(UserError, match="already has other files"):
        guide.build(LOG, 6.0, grab, site, "Guide")
    assert (site / "index.html").read_text() == "my site" and (site / "images/step-hero.jpg").exists()
    guide.build(LOG, 6.0, grab, tmp_path / "g", "Guide")
    (tmp_path / "g/images/step-hero.jpg").write_bytes(b"hero")
    guide.build(LOG, 6.0, grab, tmp_path / "g", "Guide again")  # its own folder may be written again
    assert "Guide again" in (tmp_path / "g/index.html").read_text() and (tmp_path / "g/images/step-hero.jpg").exists()


def test_a_full_disk_is_said_and_nothing_piles_up(tmp_path, monkeypatch):
    from collections import namedtuple

    from framewright.capture import timeline

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(timeline.shutil, "disk_usage", lambda p: usage(1, 1, 1 << 30))
    with pytest.raises(UserError, match="GB are free"):
        timeline.Frames(tmp_path / "x")
    monkeypatch.setattr(timeline.shutil, "disk_usage", lambda p: usage(1, 1, 1 << 40))
    f = timeline.Frames(tmp_path / "y")
    f._error = OSError("No space left on device")
    f.add(0.0, b"x" * 1000)
    assert f._todo.empty() and not f.items
    with pytest.raises(UserError, match="No space left"):
        f.check()
