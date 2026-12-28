"""The only way from a recorded page to the network, while answers are prepared or addresses are blocked.

It is a small proxy on this Mac, and the Chrome of the recording has no other connection. So it does not matter what asks: a script, a
frame, a worker of any kind, a redirect, a WebSocket, a beacon sent while the page closes. Encrypted addresses are opened here with a key
that is made for this process, never written down for longer than a moment and known to no other browser.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as dt
import functools
import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import socket
import ssl
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from ..core.errors import UserError

CHROME = "content-autofill.googleapis.com"  # asked by Chrome itself, not by the page
SAFE = ("GET", "HEAD", "OPTIONS")  # these change nothing
MOST = 64 << 20  # bytes of a request that are read to compare it
Head = list[tuple[str, str]]


@dataclass
class Rule:
    """One prepared answer, from setup.answers or from a recording of the network (.har)."""

    url: str
    method: str | None = None
    body: Any = None  # must be contained in the JSON of the request
    exact: bool = False  # from a recording: the query counts too
    text: str | None = None  # from a recording: what was sent
    status: int = 200
    head: dict[str, str] = field(default_factory=dict)
    data: bytes = b""
    kind: str = "text/plain; charset=utf-8"
    folder: Path | None = None
    real: bool = False  # goes to the real server, because the caller said so
    listed: str = ""  # its name in setup.answers


# ---------------------------------------------------------------- what may happen


def plain(url: str) -> str:
    """The address of a WebSocket as that of the server it belongs to."""
    return re.sub(r"^ws(s?):", r"http\1:", url)


def same(url: str) -> str:
    """One spelling for all that lead to the same place: this Mac has three names, a host may end in a dot, letters may be written as %70."""
    m = re.match(r"(?:(\w+)://)?(?:[^/?#@]*@)?(\[[^\]]*\]|[^/:?#]*)(.*)", plain(url), re.DOTALL)
    assert m
    host = m[2].lower().rstrip(".")
    return (f"{m[1].lower()}://" if m[1] else "") + ("localhost" if host in ("127.0.0.1", "[::1]") else host) + unquote(m[3])


def site(url: str) -> str:
    u = urlsplit(same(url))
    port = u.port if u.port not in (None, {"http": 80, "https": 443}.get(u.scheme)) else None
    return "file:" if u.scheme == "file" else f"{u.scheme}://{u.hostname}{f':{port}' if port else ''}"


def bare(url: str) -> str:
    return same(url).split("#")[0].split("?")[0]


def fits(pattern: str, url: str) -> bool:
    """* stands for anything; without one it is a host name, or an address without its query."""
    pattern, url = same(pattern), same(url)
    if "*" in pattern:
        return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), url, re.DOTALL) is not None
    u = urlsplit(url)
    return pattern in (u.hostname, u.netloc) or bare(url) == bare(pattern)


def _contains(got: Any, want: Any) -> bool:
    if isinstance(want, dict):
        return isinstance(got, dict) and all(k in got and _contains(got[k], v) for k, v in want.items())
    return bool(got == want)


def _json(body: bytes) -> Any:
    try:
        return json.loads(body or b"null")
    except ValueError:
        return None


@dataclass
class Asked:
    method: str
    url: str
    head: Head = field(default_factory=list)
    body: bytes = b""
    socket: bool = False  # a WebSocket is to be opened

    def of(self, name: str) -> str:
        return next((v for k, v in self.head if k.lower() == name), "")

    def name(self) -> str:
        """Without the query, which may hold a token."""
        return f"{'WebSocket' if self.socket else self.method} {self.url.split('#')[0].split('?')[0]}"[:160]


@dataclass
class Rules:
    """Decides about every request and remembers what the reply has to say."""

    rules: list[Rule]
    block: list[str]
    home: str
    used: set[int] = field(default_factory=set)
    blocked: dict[str, None] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)  # what: why
    passed: dict[str, None] = field(default_factory=dict)  # requests that may have changed something on a real server
    differs: dict[str, str] = field(default_factory=dict)

    def prepared(self, url: str) -> list[int]:
        """The answers for this address, whether they fit the request or not."""
        return [i for i, a in enumerate(self.rules) if (bare(a.url) == bare(url) if a.exact else fits(a.url, url))]

    def decide(self, q: Asked) -> Rule | None | bool:
        """An answer, True to let it through to the real server, or False to refuse it."""
        if urlsplit(same(q.url)).hostname == CHROME:
            return False
        here = self.prepared(q.url)
        if q.method == "OPTIONS" and (want := q.of("access-control-request-method")) and here:  # the browser asks whether it may ask
            if any(self.rules[i].real and self.rules[i].method in (None, want.upper()) for i in here):
                return True
            return Rule(q.url, status=204, head={"access-control-allow-methods": want, "access-control-allow-headers": q.of("access-control-request-headers") or "*", "access-control-allow-private-network": "true"})
        why = []
        for i in here:
            a = self.rules[i]
            if a.method and a.method != q.method and not (a.method == "GET" and q.method == "HEAD"):
                continue
            if no := self._differs(a, q):
                why.append(no)
                if a.listed:
                    self.differs[a.listed] = f"the page asked {q.name()} with {no}"
                continue
            self.used.add(i)
            return True if a.real else a
        if here:
            kinds = [sorted({a.method or "any" for i in here if (a := self.rules[i]).real is real}) for real in (False, True)]
            other = f"only {' and '.join(kinds[0])} prepared" if kinds[0] else f"only {' and '.join(kinds[1])} may pass"
            self.refused.setdefault(q.name(), " or ".join(dict.fromkeys(why)) or other)
            return False
        if any(fits(b, q.url) and not (b == "*" and site(q.url) == site(self.home)) for b in self.block):
            self.blocked[q.name()] = None
            return False
        if q.socket or q.method not in SAFE:
            self.passed[q.name()] = None
        return True

    def _differs(self, a: Rule, q: Asked) -> str:
        """Why an answer for this address and method is not one for this request; empty when it is."""
        if q.socket and not a.real:
            return "a WebSocket cannot be answered"
        if a.exact and same(q.url).split("#")[0] != same(a.url).split("#")[0]:
            return "another query"
        if a.text is not None and a.text.encode() != q.body and (not a.text or not q.body or _json(q.body) is None or _json(q.body) != _json(a.text.encode())):
            return "another content"
        if a.body is not None:
            got = _json(q.body)
            if not _contains(got, a.body):
                keys = [k for k, v in a.body.items() if not (isinstance(got, dict) and _contains(got.get(k), v))] if isinstance(a.body, dict) else []
                return f"other values in {', '.join(keys)}" if keys else "another content"
        return ""

    def notes(self) -> list[str]:
        some = lambda d: "; ".join(list(d)[:20]) + (f" and {len(d) - 20} more" if len(d) > 20 else "")
        out = []
        if self.refused:
            what = {f"{k} ({v})" for k, v in self.refused.items()}
            out.append(f"Refused, no real server got it, because the address has prepared answers and none fits: {some(sorted(what))}. Prepare one, or let it through with {{\"url\":\"...\",\"method\":\"...\",\"real\":true}}")
        if self.passed and (self.rules or "*" in self.block):
            out.append(f"Reached a real server and may have changed something there, since no answer is prepared for it and it is not blocked: {some(self.passed)}")
        if self.blocked:
            out.append(f"Blocked as asked, no real server got it: {some(self.blocked)}")
        for i, a in enumerate(self.rules):
            if a.listed and i not in self.used:
                out.append(f"The prepared answer for {a.listed} was never asked for" + (f": {self.differs[a.listed]}" if a.listed in self.differs else ""))
        return out


# ---------------------------------------------------------------- the key


@functools.cache
def key() -> tuple[ssl.SSLContext, str]:
    """What encrypted addresses are opened with, and the mark by which our Chrome, and only it, knows the key."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    k = ec.generate_private_key(ec.SECP256R1())
    who = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Framewright recording")])
    now = dt.datetime.now(dt.UTC)
    cert = x509.CertificateBuilder().subject_name(who).issuer_name(who).public_key(k.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=30)).sign(k, hashes.SHA256())
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.set_alpn_protocols(["http/1.1"])
    with tempfile.TemporaryDirectory(prefix="fw-gate-") as d:  # only this user can read it, and it is gone at once
        f = Path(d) / "key.pem"
        f.touch(0o600)
        f.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))
        ctx.load_cert_chain(f)
    spki = k.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return ctx, base64.b64encode(hashlib.sha256(spki).digest()).decode()


def flags() -> tuple[str, ...]:
    """How Chrome has to be started so that nothing gets past the gate: calls between browsers and names looked up directly would. The
    switch for calls has had two names."""
    return (f"--ignore-certificate-errors-spki-list={key()[1]}", "--webrtc-ip-handling-policy=disable_non_proxied_udp", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "--disable-quic")


@functools.cache
def _trust(local: bool) -> ssl.SSLContext:
    if local:
        c = ssl.create_default_context()
        c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
        return c
    import truststore  # the certificates macOS trusts, as Chrome itself does

    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


async def _on_this_mac(host: str, port: int) -> str | None:
    """The address to connect to when a name leads to this Mac and nowhere else. The name alone says nothing: x.local is another machine."""
    found = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM), 20)
    all_ = [str(q[4][0]) for q in found]
    return min(all_, key=lambda q: ":" in q) if all_ and all(ipaddress.ip_address(q.split("%")[0]).is_loopback for q in all_) else None


# ---------------------------------------------------------------- the gate


class Closed(Exception):
    """The connection ends without an answer, which a page sees as a network error."""


@dataclass
class Line:
    r: asyncio.StreamReader
    w: asyncio.StreamWriter
    to: tuple[str, int, bool] = ("", 0, False)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.w.close()


class Gate:
    def __init__(self, rules: Rules):
        self.rules = rules
        self.failed: dict[str, str] = {}  # sites that could not be reached, and why
        self._server: asyncio.Server | None = None
        self._open: set[asyncio.Task[None]] = set()

    async def start(self) -> str:
        """The address of the proxy."""
        self._server = await asyncio.start_server(self._client, "127.0.0.1", 0, limit=1 << 20)
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def stop(self) -> None:
        if self._server:
            self._server.close()
        for t in list(self._open):
            t.cancel()
        await asyncio.gather(*self._open, return_exceptions=True)

    def why(self, url: str) -> str:
        """Why the page at this address did not come, if it was for something here."""
        name = Asked("GET", url).name()
        if name in self.rules.blocked:
            return "setup.block refuses it"
        if name in self.rules.refused:
            return f"it has prepared answers, and none fits: {self.rules.refused[name]}"
        return self.failed.get(site(url), "")

    async def _client(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task
        self._open.add(task)
        me = Line(r, w)
        try:
            await self._talk(me)
        except (Closed, OSError, EOFError, ssl.SSLError, asyncio.LimitOverrunError, ValueError, asyncio.CancelledError):
            pass
        finally:
            me.close()
            self._open.discard(task)

    async def _talk(self, me: Line) -> None:
        """Requests of one connection. Behind CONNECT they are inside it, encrypted or not; without it they carry the whole address."""
        first = await _head(me.r)
        if first is None:
            return
        method, target, _ = first[0]
        if method != "CONNECT":
            await self._requests(me, None, first)
            return
        host, _, port = target.rpartition(":")
        host = host.strip("[]")
        me.w.transport.pause_reading()  # type: ignore[attr-defined]
        me.w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await me.w.drain()
        tls = await _next_byte(me.w) == b"\x16"
        if tls:
            await me.w.start_tls(key()[0])
        me.w.transport.resume_reading()  # type: ignore[attr-defined]
        name = f"[{host}]" if ":" in host else host
        await self._requests(me, f"http{'s' if tls else ''}://{name}" + ("" if int(port) == (443 if tls else 80) else f":{port}"), None)

    async def _requests(self, me: Line, base: str | None, first: Any) -> None:
        up: Line | None = None
        try:
            while True:
                got = first or await _head(me.r)
                first = None
                if got is None:
                    return
                (method, target, _), head = got
                if base is None and not target.startswith("http://"):  # somebody who talks to us as if we were a server
                    raise Closed
                q = Asked(method.upper(), target if base is None else base + target, head)
                q.socket = q.of("upgrade").lower() == "websocket"
                whole = bool(self.rules.prepared(q.url))
                if whole:
                    q.body = await _whole(me.r, head)
                if q.socket:
                    q.url = re.sub(r"^http", "ws", q.url)
                verdict = self.rules.decide(q)
                if verdict is False or verdict is None:
                    raise Closed
                if isinstance(verdict, Rule):
                    me.w.write(_reply(verdict, q))
                    await me.w.drain()
                    continue
                up = await self._forward(me, up, q, whole)
                if up is None:
                    return
        finally:
            if up:
                up.close()

    async def _reach(self, to: tuple[str, int, bool]) -> Line:
        host, port, tls = to
        try:
            here = await _on_this_mac(host, port) if tls else None  # a developer's own certificate counts only when nobody could stand in between
            ctx = _trust(here is not None) if tls else None
            r, w = await asyncio.wait_for(asyncio.open_connection(here or host, port, ssl=ctx, server_hostname=host if tls else None, limit=1 << 20), 20)
        except (OSError, TimeoutError, ssl.SSLError) as e:
            self.failed[site(f"http{'s' if tls else ''}://{host}:{port}")] = re.sub(r"^\('?|'?,?\)$", "", str(e)) or "no answer within 20 s"
            raise Closed from None
        return Line(r, w, to)

    async def _forward(self, me: Line, up: Line | None, q: Asked, whole: bool) -> Line | None:
        """Hand a request to the real server and its answer back, unchanged. Returns the connection if it can be used again."""
        u = urlsplit(plain(q.url))
        to = (u.hostname or "", u.port or (443 if u.scheme == "https" else 80), u.scheme == "https")
        empty = not (whole and q.body) and not _has_body(q.head)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        lines = [f"{q.method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in q.head if not k.lower().startswith("proxy-") and not (k.lower() == "upgrade" and not q.socket) and not (whole and k.lower() == "transfer-encoding"))]
        if whole and q.of("transfer-encoding"):
            lines.append(f"Content-Length: {len(q.body)}")
        reuse = up is not None and up.to == to and empty and not up.r.at_eof()
        if up and not reuse:
            up.close()
        while True:
            line = up if reuse and up else await self._reach(to)
            try:
                line.w.write("\r\n".join([*lines, "", ""]).encode("latin-1") + (q.body if whole else b""))
                if not whole:
                    await _body(me.r, line.w, q.head)
                await line.w.drain()
            except ConnectionError:  # it may have answered already
                pass
            try:
                got = await _head(line.r)
            except ConnectionError:
                got = None
            if got is None:
                line.close()
                if reuse:  # an old connection the server had just given up
                    reuse = False
                    continue
                raise Closed
            break
        while True:
            (version, status, _), head = got
            me.w.write(_raw(got))
            if status == "101":
                await _both(me, line)
                return None
            if status[0] != "1":
                break
            await me.w.drain()
            got = await _head(line.r)
            if got is None:
                raise Closed
        none = q.method == "HEAD" or status in ("204", "304")
        ends = none or await _body(line.r, me.w, head, until_close=True)
        await me.w.drain()
        stays = version == "HTTP/1.1" and next((v for k, v in head if k.lower() == "connection"), "").lower() != "close"
        if not ends or not stays:
            line.close()
            return None
        return line


# ---------------------------------------------------------------- HTTP


async def _head(r: asyncio.StreamReader) -> tuple[list[str], Head] | None:
    """The first line in its three parts, and the headers. None when the connection has ended."""
    try:
        raw = (await r.readuntil(b"\r\n\r\n")).decode("latin-1")
    except asyncio.IncompleteReadError:
        return None
    first, *rest = raw[:-4].lstrip("\r\n").split("\r\n")
    a = first.split(" ", 2)
    return [*a, ""][:3], [(k, v.strip()) for k, _, v in (q.partition(":") for q in rest)]


def _raw(got: tuple[list[str], Head]) -> bytes:
    return "\r\n".join([" ".join(got[0]), *(f"{k}: {v}" for k, v in got[1]), "", ""]).encode("latin-1")


def _has_body(head: Head) -> bool:
    return any(k.lower() == "transfer-encoding" or (k.lower() == "content-length" and v != "0") for k, v in head)


async def _pieces(r: asyncio.StreamReader, head: Head, until_close: bool = False) -> AsyncIterator[tuple[bytes | bool, bytes]]:
    """The body as it comes, with the marks between its parts; last a bool: whether the connection can go on."""
    if "chunked" in next((v for k, v in head if k.lower() == "transfer-encoding"), "").lower():
        while True:
            line = await r.readuntil(b"\r\n")
            yield line, b""
            n = int(line.split(b";")[0], 16)
            if n == 0:
                while (end := await r.readuntil(b"\r\n")) != b"\r\n":
                    yield end, b""
                yield end, b""
                break
            async for part in _count(r, n):
                yield part, part
            yield await r.readexactly(2), b""
        yield True, b""
    elif (n := next((v for k, v in head if k.lower() == "content-length"), None)) is not None:
        async for part in _count(r, int(n)):
            yield part, part
        yield True, b""
    else:
        while until_close and (part := await r.read(65536)):
            yield part, part
        yield not until_close, b""


async def _count(r: asyncio.StreamReader, n: int) -> AsyncIterator[bytes]:
    while n > 0:
        part = await r.read(min(n, 65536))
        if not part:
            raise EOFError
        n -= len(part)
        yield part


async def _body(r: asyncio.StreamReader, w: asyncio.StreamWriter, head: Head, until_close: bool = False) -> bool:
    on = True
    async for raw, _ in _pieces(r, head, until_close):
        if isinstance(raw, bool):
            on = raw
        else:
            w.write(raw)
            await w.drain()
    return on


async def _whole(r: asyncio.StreamReader, head: Head) -> bytes:
    out = bytearray()
    async for _, data in _pieces(r, head):
        out += data
        if len(out) > MOST:
            raise Closed
    return bytes(out)


async def _both(a: Line, b: Line) -> None:
    """Pass on everything in both directions until one side ends."""

    async def one(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()

    ways = [asyncio.ensure_future(one(a.r, b.w)), asyncio.ensure_future(one(b.r, a.w))]
    try:
        await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in ways:
            t.cancel()
        await asyncio.gather(*ways, return_exceptions=True)
        b.close()


async def _next_byte(w: asyncio.StreamWriter) -> bytes:
    """What comes next on a paused connection, without taking it: the start of an encrypted talk, or a plain one."""
    loop = asyncio.get_running_loop()
    s = socket.socket(fileno=os.dup(w.get_extra_info("socket").fileno()))
    s.setblocking(False)
    there = asyncio.Event()
    loop.add_reader(s, there.set)
    try:
        await asyncio.wait_for(there.wait(), 60)
        return s.recv(1, socket.MSG_PEEK)
    except TimeoutError:
        raise Closed from None
    finally:
        loop.remove_reader(s)
        s.close()


def _reply(a: Rule, q: Asked) -> bytes:
    data, kind = a.data, a.kind
    if a.folder:
        f = (a.folder / unquote(urlsplit(q.url).path).lstrip("/")).resolve()
        if not f.is_relative_to(a.folder) or not f.is_file():
            f = a.folder / "index.html"
        data, kind = f.read_bytes(), kind_of(f)
    origin = q.of("origin")
    head = {"content-type": kind, "access-control-allow-origin": origin or "*", **({"access-control-allow-credentials": "true"} if origin else {}), "cache-control": "no-store", **{k.lower(): v for k, v in a.head.items()}}
    head = {k: v for k, v in head.items() if k not in ("content-length", "transfer-encoding", "content-encoding", "connection")}
    lines = [f"HTTP/1.1 {a.status} Prepared", *(f"{k}: {v}" for k, v in head.items())]
    if a.status not in (204, 304):
        lines.append(f"content-length: {len(data)}")
    if any("\r" in q or "\n" in q for q in lines):
        raise ValueError("a header of a prepared answer has a line break")
    return "\r\n".join([*lines, "", ""]).encode("latin-1", "replace") + (b"" if q.method == "HEAD" or a.status in (204, 304) else data)


def kind_of(f: Path) -> str:
    kind = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".webp": "image/webp", ".json": "application/json"}.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    return f"{kind}; charset=utf-8" if kind.startswith("text/") or kind == "application/json" else kind


def _beside(har: Path, name: str) -> bytes:
    """A file that belongs to a recording. The recording may come from somebody else, and what it names is handed to the page."""
    root = har.parent.resolve()
    f = (root / name).resolve()
    if not f.is_relative_to(root):
        raise ValueError(f"{name} is outside the folder of the recording")
    return f.read_bytes()


def recorded(path: Path) -> list[Rule]:
    """The answers in a recording of the network (.har), in their order."""
    try:
        entries = json.loads(path.read_text())["log"]["entries"]
        out = []
        for e in entries:
            q, r = e["request"], e["response"]
            if int(r["status"]) < 100 or not q["url"].startswith("http"):  # broken off while recording
                continue
            c = r.get("content", {})
            data = _beside(path, c["_file"]) if c.get("_file") else base64.b64decode(c.get("text", "")) if c.get("encoding") == "base64" else c.get("text", "").encode()
            head = {h["name"]: h["value"] for h in r.get("headers", []) if not h["name"].startswith(":")}
            out.append(Rule(q["url"], q["method"].upper(), exact=True, text=q["postData"].get("text") if q.get("postData") else "", status=int(r["status"]), head=head, data=data, kind=c.get("mimeType") or "application/octet-stream"))
        return out
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise UserError(f"{path} is not a recording of the network: {type(e).__name__} {e}", "Save one in Chrome's developer tools: Network, Export HAR (with content)") from None
