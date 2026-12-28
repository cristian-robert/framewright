"""The person points at things in the viewer; the agent reads what is meant. Tried in a real browser against a real server."""

from __future__ import annotations

import json
import os
import socket
import threading
import time

import httpx
import pytest

from framewright.core.errors import UserError
from framewright.server import pointing


@pytest.fixture(scope="module")
def server(engine):
    import uvicorn

    from framewright.server.daemon import create_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = srv.force_exit = True
    t.join(5)


@pytest.fixture
def film(run, project):
    p, a, _ = project
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "duration": 8}, {"op": "add", "text": "Hello there", "size": 40, "at": 1, "duration": 4, "y": "25%", "name": "headline"}, {"op": "add", "shape": "rect", "w": 60, "h": 30, "at": 1, "duration": 4, "x": "80%", "y": "80%", "fill": "#00FF00", "name": "badge"}]).data["results"]
    return p, [q["clip"] for q in r]


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch()
        yield b
        b.close()


def test_the_topmost_clip_at_a_point(engine, film):
    p, (shot, text, badge) = film
    doc = engine.store(p).doc
    at = lambda x, y, t=2.0: [c.id for c in pointing.under(engine, doc, doc.seq("main"), t, x, y)]  # noqa: E731
    assert at(0.5, 0.25) == [text, shot] and at(0.8, 0.8) == [badge, shot] and at(0.1, 0.9) == [shot] and at(0.5, 0.25, 6.0) == [shot]


def test_only_this_mac_and_only_json(server, film):
    p, (_, text, _) = film
    url = f"{server}/api/projects/{p}/point"
    body = {"do": "add", "text": "too small", "sequence": "main", "t": 2, "clip": text}
    assert httpx.post(url, json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert httpx.post(url, json=body, headers={"Host": "framewright.example"}).status_code == 403
    assert httpx.post(url, content=json.dumps(body), headers={"Content-Type": "text/plain"}).status_code == 415
    assert httpx.get(f"{server}/api/projects/{p}/notes").json() == []
    assert httpx.post(url, json={**body, "text": " "}).status_code == 400 and httpx.post(url, json={**body, "point": [3, 1]}).status_code == 400
    assert httpx.post(url, json=body).json()["clip"] == text


def test_point_write_read_answer(server, browser, engine, run, film):
    p, (shot, text, _) = film
    page = browser.new_page(viewport={"width": 1360, "height": 860})
    wrong: list[str] = []
    page.on("pageerror", lambda e: wrong.append(str(e)))
    page.goto(f"{server}/#/p/{p}")
    page.wait_for_selector(".clip")
    page.keyboard.press("ArrowRight")
    for _ in range(2):
        page.keyboard.press("Shift+ArrowRight")
    page.wait_for_function("document.getElementById('still').complete && !document.getElementById('still').hidden")
    box = page.locator("#frame").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.25)
    page.wait_for_selector(".pin.now")
    page.wait_for_function(f"document.querySelector('[data-id=\"{text}\"]').getAttribute('aria-pressed') === 'true'")
    page.wait_for_timeout(600)
    # before any note is written, "this one" already means something
    r = run("viewer", project=p)
    q = r.data["pointing_at"]
    assert q["clip"] == text and q["sequence"] == "main" and q["time"] == pytest.approx(2 + 1 / 30, abs=0.02) and q["point"] == pytest.approx([160, 45], abs=3) and 'text "Hello there"' in q["clip_is"]
    assert len(r.images) == 1 and r.data["notes"] == []
    page.fill("#note-text", "this one is too small")
    page.screenshot(path=os.environ["VIEWER_SHOT"]) if os.environ.get("VIEWER_SHOT") else None
    run("edit", project=p, ops=[{"op": "set", "clip": shot, "name": "first shot"}])  # an edit arrives while the person is writing
    page.wait_for_function("document.getElementById('news').textContent.includes('changed')")
    assert page.input_value("#note-text") == "this one is too small" and page.evaluate("document.activeElement.id") == "note-text"
    page.click("text=Leave note")
    page.wait_for_selector(".notes li.open")
    r = run("viewer", project=p)
    n = r.data["notes"][0]
    assert n["note"] == "this one is too small" and n["clip"] == text and n["time"] == pytest.approx(2.033, abs=0.02) and n["point"] == pytest.approx([160, 45], abs=3) and "Hello there" in n["line"]
    assert "1 open note" in run("project_get", project=p).data["from_the_person"]
    run("edit", project=p, ops=[{"op": "set", "clip": text, "text.size": 60}, {"op": "move", "clip": text, "at": 2}])
    assert run("viewer", project=p, pictures=False).data["notes"][0]["time_now"] == pytest.approx(3.033, abs=0.02)  # the note went along with its clip
    d = run("viewer", project=p, done=[n["id"]], reply="made it half as large again").data
    assert d["notes"] == [] and d["done"] == 1
    page.wait_for_selector(".notes li.done .reply")
    assert "half as large again" in page.inner_text(".notes li.done")
    # what the agent changed last, also after a reload
    page.reload()
    page.wait_for_selector(".clip.latest")
    page.click("#tab-activity")
    assert "Hello there" in page.inner_text(".latest-list") and "words or style" in page.inner_text(".latest-list")
    page.click("#tab-notes")
    page.click("text=Open again")
    page.wait_for_selector(".notes li.open")
    page.click(".notes li.open .go")
    page.wait_for_selector(".pin:not(.now)")
    page.click("text=Delete")
    page.wait_for_function("!document.querySelector('.notes')")
    assert not wrong, wrong
    page.close()


def test_a_click_while_it_plays_only_stops_it_and_a_moment_can_be_noted(server, browser, run, film):
    p, _ = film
    page = browser.new_page(viewport={"width": 1100, "height": 760})
    page.goto(f"{server}/#/p/{p}")
    page.wait_for_selector(".clip")
    page.click("#b-play")
    page.wait_for_function("!document.getElementById('video').hidden", timeout=30000)
    page.click("#frame")
    assert page.locator(".pin").count() == 0
    page.keyboard.press("Escape")
    page.keyboard.press("End")
    page.keyboard.press("n")
    page.keyboard.type("end card missing")
    page.keyboard.press("Control+Enter")
    page.wait_for_selector(".notes li.open")
    n = run("viewer", project=p).data["notes"][0]
    assert n["note"] == "end card missing" and "clip" not in n and "point" not in n and n["time"] > 7.9
    page.close()


def test_notes_outlive_undo_and_a_removed_clip(run, engine, film):
    p, (_, text, _) = film
    st = engine.store(p)
    n = pointing.add(st, {"text": "wrong colour", "sequence": "main", "t": 2, "clip": text})
    run("edit", project=p, ops=[{"op": "remove", "clip": text}])
    assert "removed since" in run("viewer", project=p, pictures=False).data["notes"][0]["clip"]
    run("project_history", project=p, action="undo", steps=2)
    assert [q["id"] for q in pointing.load(st)["notes"]] == [n["id"]]
    with pytest.raises(UserError, match="No note"):
        run("viewer", project=p, done=["n_nope"])


def test_other_pages_on_this_mac_get_nothing(server, browser, film, tmp_path):
    """A page of some other program, open in a real browser, once could run every tool, and an <img> could start renders and find project names."""
    import functools
    import http.server
    import threading

    p, _ = film
    (tmp_path / "index.html").write_text(f"""<!doctype html><a id=go href="{server}/">viewer</a><iframe id=f></iframe><script>
    const base = "{server}", img = u => new Promise(r => {{const i = new Image(); i.onload = () => r("shown"); i.onerror = () => r("no"); i.src = u}});
    const send = (path, type, body) => fetch(base + path, {{method: "POST", mode: "no-cors", headers: {{"Content-Type": type}}, body}}).then(r => r.type, () => "no");
    const read = path => fetch(base + path).then(r => r.status, () => "no");
    window.tried = (async () => {{
      const call = JSON.stringify({{tool: "project_create", args: {{name: "planted"}}}}), out = {{}};
      out.image = await img(base + "/api/projects/{p}/frame?t=1&w=200");
      out.read = await read("/api/projects");
      await send("/api/call", "text/plain;application/json", call); await send("/api/call", "text/plain", call);
      await send("/api/shutdown", "text/plain", "");
      const f = document.getElementById("f"); await new Promise(r => {{f.onload = r; f.src = base + "/"; setTimeout(r, 1500)}});
      return out;
    }})();</script>""")
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=str(tmp_path)))
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        for host in ("127.0.0.1", "localhost"):
            page = browser.new_page()
            page.goto(f"http://{host}:{other.server_port}/")
            assert page.evaluate("window.tried") == {"image": "no", "read": "no"}
            assert not any(f.url.startswith(server) and f.query_selector("#still") for f in page.frames)
            names = [q["name"] for q in httpx.get(f"{server}/api/projects").json()]  # still running, and nothing was made
            assert "planted" not in names and names
            page.click("#go")  # a link to the viewer still opens it, and there everything works
            page.wait_for_selector("#still", state="attached")
            assert page.evaluate("fetch('/api/projects').then(r => r.status)") == 200
            page.close()
    finally:
        other.shutdown()
