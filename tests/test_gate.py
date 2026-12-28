"""Nothing gets past the gate: what is blocked or prepared must never reach a real server, whatever asks for it. The other server writes down
everything that comes, and how often it was touched at all."""

from __future__ import annotations

import asyncio
import json
import ssl
import urllib.request

import httpx
import pytest
import websockets
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from framewright.capture import gate, setup, stills, web
from framewright.capture.steps import parse
from framewright.core.errors import UserError
from net_help import Datagrams, Site

# every way of asking in tests/pages/every.html that a server can notice
WAYS = {
    "DELETE /fetch", "POST /post", "POST /beacon", "GET /events", "SOCKET /socket", "GET /image", "GET /script", "GET /style", "GET /frame", "GET /prefetch", "GET /go-image", "GET /go-frame", "POST /go-fetch", "GET /go-get",
    "POST /form", "POST /worker-fetch", "SOCKET /worker-socket", "POST /shared-fetch", "SOCKET /shared-socket", "POST /ping", "GET /window", "POST /last-beacon", "POST /last-fetch",
}  # fmt: skip


@pytest.fixture
def servers():
    made = []

    def make(*a, **kw):
        made.append(Site(*a, **kw))
        return made[-1]

    yield make
    for s in made:
        s.close()


def visit(url, state, tmp_path, *more):
    """What the reply of a visit says; the page is left at the end, so its last words are sent too."""
    got = []
    steps = [{"do": "open", "url": url}, {"do": "wait", "for": "asked"}, *more, {"do": "open", "url": url.split("/", 3)[0] + "//" + url.split("/")[2] + "/app.html"}, {"do": "shot", "label": "x"}]
    stills.take([("", parse(steps), web.Look(size="402x874@1", calm=True, setup=setup.parse(state)))], tmp_path, lambda f, m: None, lambda: False, lambda i, f: got.append(f))
    assert got[0].failed is None and len(got[0].shots) == 1, got[0].failed
    return got[0].notes


@pytest.mark.parametrize("tls", [False, True])
def test_blocked_means_blocked_for_everything_a_page_can_ask(servers, tmp_path, tls):
    home, other, udp = servers(), servers(gate.key()[0] if tls else None), Datagrams()
    url = f"http://127.0.0.1:{home.port}/every.html?to=localhost:{other.port}&udp={udp.port}" + ("&s=s" if tls else "")
    notes = visit(url, {"block": "*"}, tmp_path)
    assert other.got == [] and other.touched == 0 and udp.n == 0
    assert "POST /go" in home.got  # its own server it may reach, and the redirect came from there
    said = next(n for n in notes if n.startswith("Blocked as asked, no real server"))
    assert "WebSocket ws" in said and "POST http" in said
    # the same page and the same gate, with nothing blocked for this address: all of it arrives, so the page does try
    notes = visit(url, {"block": "nobody.invalid"}, tmp_path)
    assert set(other.got) >= WAYS, WAYS - set(other.got)
    udp.close()


def test_a_service_worker_has_no_other_way_out(servers):
    """The recorder does not let one start. Should one start all the same, it stands before the same gate."""
    from playwright.async_api import async_playwright

    async def work(g, at):
        home, other = servers(), servers()
        async with async_playwright() as pw:
            br = await web.launch(pw, None, more=gate.flags())
            for block, want in (([], ["POST /service-fetch"]), (["*"], [])):
                g.rules.block, g.rules.home = block, f"http://127.0.0.1:{home.port}"
                other.got.clear()
                box = await br.new_context(proxy={"server": at, "bypass": "<-loopback>"})
                p = await box.new_page()
                await p.goto(f"http://127.0.0.1:{home.port}/app.html")
                await p.evaluate("to => navigator.serviceWorker.register('/service.js?to=' + encodeURIComponent(to)).then(() => new Promise(r => setTimeout(r, 1000)))", f"http://localhost:{other.port}")
                assert other.got == want and home.got.count("GET /service.js") > 0
                await box.close()
            await br.close()

    through(gate.Rules([], [], ""), work)


PAGE = """<!doctype html><meta charset=utf-8><p id=said></p><p id=done></p><script>
const to = 'http://localhost:PORT', said = []; const ask = (name, p, o) => fetch(to + p, o).then(r => r.text()).then(t => said.push(name + '=' + t), () => said.push(name + '=no'));
const post = b => ({method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify(b)});
(async () => {
  await ask('three', '/v1/plan', post({week: 3})); await ask('four', '/v1/plan', post({week: 4, delete: true})); await ask('delete', '/v1/plan', {method: 'DELETE'}); await ask('get', '/v1/plan?all=1');
  await ask('again', '/v1/plan', post({week: 3})); await ask('save', '/v1/save', post({name: 'Ana'})); await ask('list', '/v1/list');
  await fetch('/go?to=' + encodeURIComponent(to + '/v1/plan'), {method: 'POST', body: '{"week": 5}'}).catch(() => {});
  await new Promise(done => { const s = new WebSocket('ws://localhost:PORT/v1/plan'); s.onerror = s.onopen = done });
  await new Promise(done => { new SharedWorker(URL.createObjectURL(new Blob([`onconnect = e => fetch('${to}/v1/plan', {method: 'PUT', body: '{}'}).then(() => 1, () => 1).then(() => e.ports[0].postMessage(1))`]))).port.onmessage = done });
  document.getElementById('said').textContent = said.join(' '); document.getElementById('done').textContent = 'asked';
})();
</script>"""


def test_an_address_with_an_answer_never_reaches_the_real_server(servers, tmp_path):
    other = servers()
    home = servers(pages={"/plan.html": PAGE.replace("PORT", str(other.port))})
    at = f"http://localhost:{other.port}/v1/plan"
    plan = {"url": at, "method": "POST", "body": {"week": 3}, "json": {"plan": "water"}}
    url = f"http://127.0.0.1:{home.port}/plan.html"
    steps = [{"do": "wait", "for": 'three={"plan": "water"} four=no delete=no get=no again={"plan": "water"} save={} list={}'}]
    notes = visit(url, {"answers": [plan]}, tmp_path, *steps)
    assert set(other.got) == {"OPTIONS /v1/save", "POST /v1/save", "GET /v1/list"}
    said = next(n for n in notes if n.startswith("Refused"))
    for part in (f"POST {at} (other values in week)", f"DELETE {at} (only POST prepared)", f"GET {at} (only POST prepared)", f"PUT {at} (only POST prepared)", f"WebSocket ws{at[4:]} (only POST prepared)"):
        assert part in said, said
    assert any(n.startswith("Reached a real server") and f"POST http://localhost:{other.port}/v1/save" in n and "/v1/list" not in n for n in notes)
    # only what the caller names goes through
    other.got.clear()
    notes = visit(url, {"answers": [plan, {"url": at, "method": "DELETE", "real": True}]}, tmp_path)
    assert {q for q in other.got if q.endswith("/plan")} == {"OPTIONS /v1/plan", "DELETE /v1/plan"}
    assert "DELETE" not in next(n for n in notes if n.startswith("Refused"))


def test_a_recording_of_the_network_answers_and_refuses_the_same_way(servers, tmp_path):
    other = servers()
    to = f"http://localhost:{other.port}"
    entry = lambda method, url, text, sent=None, **c: {"request": {"method": method, "url": to + url, **({"postData": {"text": sent}} if sent else {})}, "response": {"status": 200, "headers": [{"name": "Content-Encoding", "value": "gzip"}, {"name": "X-Of", "value": "har"}], "content": {"mimeType": "application/json", "text": text, **c}}}
    (tmp_path / "n.har").write_text(json.dumps({"log": {"entries": [entry("GET", "/v1/items?page=1", "b25l", encoding="base64"), entry("POST", "/v1/plan", "two", '{"week":3}')]}}))
    page = """<!doctype html><p id=said></p><p id=done></p><script>const said = [], ask = (p, o) => fetch('TO' + p, o).then(r => r.text()).then(t => said.push(t), () => said.push('no'));
    (async () => { await ask('/v1/items?page=1'); await ask('/v1/items?page=2'); await ask('/v1/plan', {method: 'POST', body: '{"week": 3}'}); await ask('/v1/plan', {method: 'POST', body: '{"week": 9}'}); await ask('/v1/items?page=1', {method: 'POST', body: 'x'});
    document.getElementById('said').textContent = said.join(' '); document.getElementById('done').textContent = 'asked' })()</script>"""
    home = servers(pages={"/har.html": page.replace("TO", to)})
    notes = visit(f"http://127.0.0.1:{home.port}/har.html", {"answers": str(tmp_path / "n.har")}, tmp_path, {"do": "wait", "for": "one no two no no"})
    assert other.touched == 0
    said = next(n for n in notes if n.startswith("Refused"))
    assert f"GET {to}/v1/items (another query)" in said and "another content" in said


def test_a_blocked_page_is_not_filmed_as_an_empty_one(servers, tmp_path):
    other, home = servers(), servers()
    steps = parse([{"do": "open", "url": f"http://127.0.0.1:{home.port}/app.html"}, {"do": "open", "url": f"http://localhost:{other.port}/app.html"}, {"do": "shot"}])
    got = []
    stills.take([("", steps, web.Look(size="402x874@1", setup=setup.parse({"block": "*"})))], tmp_path, lambda f, m: None, lambda: False, lambda i, f: got.append(f))
    assert "setup.block refuses it" in got[0].failed and got[0].shots == [] and other.touched == 0


# ---------------------------------------------------------------- the gate itself, without a browser


def through(rules, work):
    async def go():
        g = gate.Gate(rules)
        at = await g.start()
        try:
            return await work(g, at)
        finally:
            await g.stop()

    return asyncio.run(go())


def test_what_is_let_through_arrives_unchanged(servers):
    """Chunks, long bodies, several cookies, empty answers, a connection used again and one the server has given up meanwhile."""

    async def work(g, at):
        n = [0]
        ends = [0]

        async def serve_one(r, w):
            n[0] += 1
            while True:
                try:
                    head = (await r.readuntil(b"\r\n\r\n")).decode()
                except asyncio.IncompleteReadError:
                    return
                path = head.split()[1]
                size = next((int(q.split(":")[1]) for q in head.split("\r\n") if q.lower().startswith("content-length")), 0)
                body = await r.readexactly(size)
                if path == "/chunks":
                    w.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nSet-Cookie: a=1\r\nSet-Cookie: b=2\r\n\r\n")
                    for part in (b"one ", b"two ", b"three"):
                        w.write(b"%x\r\n%s\r\n" % (len(part), part))
                        await w.drain()
                        await asyncio.sleep(0.01)
                    w.write(b"0\r\n\r\n")
                elif path == "/nothing":
                    w.write(b"HTTP/1.1 304 Not Modified\r\nETag: x\r\n\r\n")
                elif path == "/open":  # its end is the end of the connection
                    w.write(b"HTTP/1.1 200 OK\r\n\r\nuntil the end")
                    w.close()
                    return
                elif path == "/tired":
                    w.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                    await w.drain()
                    ends[0] += 1
                    w.close()
                    return
                else:
                    w.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % (0 if head.startswith("HEAD") else len(body) + len(path)) + (b"" if head.startswith("HEAD") else path.encode() + body))
                await w.drain()

        server = await asyncio.start_server(serve_one, "127.0.0.1", 0)
        to = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        async with httpx.AsyncClient(proxy=at) as c:
            r = await c.get(to + "/chunks")
            assert r.text == "one two three" and r.headers.get_list("set-cookie") == ["a=1", "b=2"]
            for _ in range(3):
                assert (await c.get(to + "/x?y=1")).text == "/x?y=1"
            assert n[0] == 1  # one connection for all of them
            assert (await c.get(to + "/nothing")).status_code == 304 and (await c.head(to + "/h")).status_code == 200
            big = bytes(range(256)) * 20000
            assert (await c.post(to + "/", content=big)).content == b"/" + big
            assert (await c.get(to + "/tired")).text == "ok" and (await asyncio.sleep(0.05)) is None and (await c.get(to + "/after")).text == "/after"
            assert (await c.get(to + "/open")).text == "until the end"
            server.close()
        async with httpx.AsyncClient(proxy=at) as c:
            with pytest.raises(httpx.HTTPError):
                await c.get("http://127.0.0.1:9/gone")
        assert "refused" in g.why("http://127.0.0.1:9/gone").lower() or "connect" in g.why("http://127.0.0.1:9/gone").lower()

    through(gate.Rules([], [], ""), work)


def test_sockets_talk_through_the_gate():
    async def work(g, at):
        async def echo(ws):
            async for m in ws:
                await ws.send(m[::-1])

        async with serve(echo, "127.0.0.1", 0) as s:
            port = s.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}/x", proxy=at) as ws:
                await ws.send("abc")
                assert await ws.recv() == "cba"
            g.rules.block.append("127.0.0.1")
            with pytest.raises((websockets.exceptions.WebSocketException, OSError, EOFError)):
                async with connect(f"ws://127.0.0.1:{port}/x", proxy=at):
                    pass

    through(gate.Rules([], [], ""), work)


def test_the_gate_is_no_server_for_others():
    """Another page in the person's own browser could send something to this port; only a browser that uses it as its way out is served."""

    async def work(g, at):
        with pytest.raises(OSError):
            await asyncio.to_thread(urllib.request.urlopen, at + "/anything", None, 5)

    through(gate.Rules([], [], ""), work)


def test_rules_decide_by_address_method_and_content():
    r = gate.Rules([gate.Rule("https://a.b/v1/*", "POST", {"x": 1}, listed="p"), gate.Rule("https://a.b/v1/open", None, real=True, listed="o"), gate.Rule("c.d", None, listed="c")], ["*"], "https://home.x")
    ask = lambda m, u, b=b"", **k: r.decide(gate.Asked(m, u, body=b, **k))
    assert isinstance(ask("POST", "https://a.b/v1/z", b'{"x": 1, "y": 2}'), gate.Rule) and ask("POST", "https://a.b/v1/z", b"no json") is False
    assert ask("DELETE", "https://a.b/v1/open") is True and ask("GET", "wss://a.b/v1/open", socket=True) is True and ask("GET", "wss://a.b/v1/z", socket=True) is False
    assert isinstance(ask("PUT", "http://c.d/any"), gate.Rule) and ask("GET", "https://e.f/") is False and ask("GET", "https://home.x/a") is True and ask("GET", "wss://home.x/a", socket=True) is True
    assert ask("GET", f"https://{gate.CHROME}/v1/pages/x") is False and gate.CHROME not in " ".join(r.notes())
    before = r.decide(gate.Asked("OPTIONS", "https://a.b/v1/z", [("Access-Control-Request-Method", "DELETE"), ("Origin", "https://home.x")]))
    assert isinstance(before, gate.Rule) and before.status == 204 and b"access-control-allow-origin: https://home.x" in gate._reply(before, gate.Asked("OPTIONS", "https://a.b/v1/z", [("Origin", "https://home.x")]))
    said = " ".join(r.notes())
    assert "WebSocket wss://home.x/a" in said and "token" not in (gate.Asked("GET", "https://a.b/x?token=1").name())


def test_other_spellings_of_an_address_are_the_same_address():
    r = gate.Rules([gate.Rule("http://localhost:3000/v1/plan", "POST", listed="p")], ["*.ads.com/*", "tracker.io"], "http://localhost:5173")
    for url in ("http://127.0.0.1:3000/v1/plan", "http://[::1]:3000/v1/plan", "http://LOCALHOST.:3000/v1/%70lan?x=1", "http://a@localhost:3000/v1/plan#x"):
        assert r.decide(gate.Asked("DELETE", url)) is False, url
    assert r.decide(gate.Asked("GET", "https://a.ads.com./x")) is False and r.decide(gate.Asked("GET", "wss://tracker.io./x", socket=True)) is False
    assert r.decide(gate.Asked("GET", "http://localhost:3001/v1/plan")) is True and gate.site("http://127.0.0.1:80/a") == gate.site("ws://localhost/b")


def test_values_are_put_where_the_page_looks_for_them():
    assert setup.origin("http://127.0.0.1:5173/a?b") == "http://127.0.0.1:5173" and setup.origin("file:///a/b.html") == "file:"


def test_prepared_and_real_at_once_is_refused_at_the_start():
    for bad in ({"url": "https://a.b/x", "real": True, "json": {}}, {"url": "file:///etc/hosts", "text": "x"}):
        with pytest.raises(UserError):
            setup.parse({"answers": [bad]})


def test_the_key_is_gone_from_the_disk_and_works_for_our_chrome_only(tmp_path, monkeypatch):
    monkeypatch.setattr(gate.tempfile, "tempdir", str(tmp_path))
    gate.key.cache_clear()
    try:
        ctx, mark = gate.key()
        assert not list(tmp_path.iterdir()) and len(mark) == 44 and any(mark in f for f in gate.flags())
    finally:
        gate.key.cache_clear()
    del ctx


def test_a_recording_cannot_hand_out_other_files(tmp_path):
    (tmp_path / "secret.txt").write_text("private")
    d = tmp_path / "har"
    d.mkdir()
    (d / "ok.txt").write_text("answer")
    (d / "link.txt").symlink_to(tmp_path / "secret.txt")
    har = lambda name: json.dumps({"log": {"entries": [{"request": {"method": "GET", "url": "https://a.b/x"}, "response": {"status": 200, "content": {"_file": name}}}]}})  # noqa: E731
    (d / "x.har").write_text(har("ok.txt"))
    assert gate.recorded(d / "x.har")[0].data == b"answer"
    for name in ("../secret.txt", str(tmp_path / "secret.txt"), "link.txt"):
        (d / "x.har").write_text(har(name))
        with pytest.raises(UserError, match="outside the folder"):
            gate.recorded(d / "x.har")


def test_only_this_mac_may_have_a_certificate_of_its_own(monkeypatch):
    """Names such as nas.local lead to other machines; without a check anybody in the same network could answer for them."""
    import socket

    names = {"app.test": ["127.0.0.1"], "localhost": ["::1", "127.0.0.1"], "nas.local": ["192.168.1.9"], "both.test": ["127.0.0.1", "10.0.0.2"], "shop.example": ["93.184.216.34"]}

    async def go(host):
        loop, seen = asyncio.get_running_loop(), []

        async def ask(h, port, **k):
            return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in names[h]]

        async def connect(where, port, ssl=None, server_hostname=None, **k):
            seen.append((where, ssl.verify_mode, ssl.check_hostname, server_hostname))
            raise OSError("far enough")

        monkeypatch.setattr(loop, "getaddrinfo", ask)
        monkeypatch.setattr(asyncio, "open_connection", connect)
        with pytest.raises(gate.Closed):
            await gate.Gate(gate.Rules([], [], "https://a.b"))._reach((host, 443, True))
        return seen[0]

    for host in ("app.test", "localhost"):
        assert asyncio.run(go(host)) == ("127.0.0.1", ssl.CERT_NONE, False, host)
    for host in ("nas.local", "both.test", "shop.example"):
        where, mode, checked, name = asyncio.run(go(host))
        assert (where, mode, checked, name) == (host, ssl.CERT_REQUIRED, True, host)
