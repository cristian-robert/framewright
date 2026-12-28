"""The pictures of a page: some 60 MB a second.

Camera fetches them on a connection of its own, through a port on this Mac. On the connection that also finds and taps things, every answer
waits behind them: up to two seconds each on a busy Mac. But through that port any program on this Mac could steer the browser, so a
recording that types a secret uses PrivateCamera, which stays on the one connection only we have.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import socket
import threading
from collections.abc import Callable
from typing import Any

from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

from ..core.errors import UserError

AHEAD = 240


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Camera:
    """Films one page from start() until stop(). add gets the moment and the JPEG of every picture."""

    def __init__(self, port: int, target: str, size: tuple[int, int], add: Callable[[float, bytes], None]):
        self.url, self.size, self.add = f"ws://127.0.0.1:{port}/devtools/page/{target}", size, add
        self.seen = threading.Event()  # the first picture is there
        self.live = True
        self._n = 0
        self._ws: ClientConnection | None = None
        self._error = ""

    async def start(self, wait: float) -> None:
        """Returns with the first picture."""
        threading.Thread(target=self._run, daemon=True).start()
        if not await asyncio.to_thread(self.seen.wait, wait) or self._error:
            raise _dark(self._error)

    def _send(self, method: str, **params: object) -> None:
        assert self._ws
        self._n += 1
        self._ws.send(json.dumps({"id": self._n, "method": method, "params": params}))

    def _run(self) -> None:
        try:
            with connect(self.url, compression=None, max_size=None, ping_interval=None, proxy=None, max_queue=4 * AHEAD) as ws:
                self._ws = ws
                self._send("Page.startScreencast", format="jpeg", quality=95, maxWidth=self.size[0], maxHeight=self.size[1])
                while True:
                    self._take(ws.recv(decode=False))
        except (OSError, WebSocketException) as e:  # at the end the page is gone, and its pictures with it
            self._error = str(e)
            self.seen.set()

    def _take(self, m: bytes) -> None:
        a = m.find(b'"data":"')
        if a < 0 or b'"Page.screencastFrame"' not in m[:200] + m[-400:]:
            return
        b = m.index(b'"', a + 8)  # only the small rest is read as JSON
        e = json.loads(m[: a + 8] + m[b:])["params"]
        # Chrome holds pictures back while two are unanswered. Answers given in advance keep it at full speed on a busy machine.
        for _ in range(1 if self.seen.is_set() else AHEAD):
            self._send("Page.screencastFrameAck", sessionId=e["sessionId"])
        if self.live:
            self.add(float(e["metadata"]["timestamp"]), base64.b64decode(m[a + 8 : b]))
        self.seen.set()

    async def stop(self) -> None:
        self.live = False
        if self._ws:
            with contextlib.suppress(WebSocketException, OSError):
                await asyncio.to_thread(self._ws.close)


class PrivateCamera:
    """The same over Playwright's connection, a pipe that no other program can open."""

    def __init__(self, cdp: Any, size: tuple[int, int], add: Callable[[float, bytes], None]):
        self.cdp, self.size, self.add = cdp, size, add
        self.live = True
        self._seen = asyncio.Event()
        self._answers: set[asyncio.Task[None]] = set()

    async def start(self, wait: float) -> None:
        self.cdp.on("Page.screencastFrame", self._take)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": self.size[0], "maxHeight": self.size[1]})
        try:
            await asyncio.wait_for(self._seen.wait(), wait)
        except TimeoutError:
            raise _dark("") from None

    def _take(self, e: dict[str, Any]) -> None:
        if self.live:
            self.add(float(e["metadata"]["timestamp"]), base64.b64decode(e["data"]))
        answer = asyncio.ensure_future(self._answer(e["sessionId"], 1 if self._seen.is_set() else AHEAD))
        self._answers.add(answer)
        answer.add_done_callback(self._answers.discard)
        self._seen.set()

    async def _answer(self, session: int, times: int) -> None:
        from playwright.async_api import Error

        with contextlib.suppress(Error):  # the page may be gone, and its pictures with it
            for _ in range(times):
                await self.cdp.send("Page.screencastFrameAck", {"sessionId": session})

    async def stop(self) -> None:
        from playwright.async_api import Error

        self.live = False
        with contextlib.suppress(Error):
            await self.cdp.send("Page.stopScreencast")


def _dark(why: str) -> UserError:
    return UserError(f"Chrome sent no picture of the page{f': {why}' if why else ''}", "Try again; if it stays like this, restart Chrome and record again")
