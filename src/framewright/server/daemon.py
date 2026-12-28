"""Local HTTP server: MCP at /mcp, REST at /api, the live viewer at /."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import signal
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import __version__
from ..capture import secrets
from ..core.errors import UserError
from ..core.paths import home
from ..media.shown import facts, shown
from . import pointing
from .engine import Engine, jpeg
from .stamp import code_stamp
from .tools import TOOLS, Out, call

HOST = "127.0.0.1"


def port() -> int:
    return int(os.environ.get("FRAMEWRIGHT_PORT", "4756"))


INSTRUCTIONS = """Framewright is a complete local video, audio and photo editor that you drive. Nothing leaves this Mac, except
the text of a voice-over (media_tool tts, dub), which ElevenLabs speaks with the key of the owner.
Loop: project_create -> media_import -> look and listen first (media_view, media_transcribe) -> edit (batches of ops, atomic, undoable) -> view / listen to judge the result -> check -> export.
Always look at frames after a visual change; use view(range=[a,b], count=12) to see motion and transitions, listen for sound.
Find looks, transitions, titles, sounds with catalog(kind, query, preview=true) and AI tools with catalog(kind="media_tools").
Asked to make or generate a video: help("make") says what is made here, in which looks (help("styles")), and what has to come from elsewhere.
Read help("start") once per session, then help("<the job>"), for example help("carousel"), and help("taste") before designing: it holds the craft rules."""


def make_mcp(eng: Engine) -> Any:
    import mcp.types as t
    from mcp.server import Server

    async def on_list(ctx: Any, params: Any) -> Any:
        return t.ListToolsResult(tools=[t.Tool(name=x.name, description=x.doc, input_schema=x.schema(), annotations=t.ToolAnnotations(read_only_hint=x.read_only, open_world_hint=x.name in ("media_tool", "dub"))) for x in TOOLS.values()])

    async def on_call(ctx: Any, params: Any) -> Any:
        ok, content = await asyncio.to_thread(invoke, eng, params.name, params.arguments or {})
        parts: list[Any] = [t.TextContent(text=c["text"]) if c["type"] == "text" else t.ImageContent(data=c["data"], mime_type=c["mimeType"]) for c in content]
        return t.CallToolResult(content=parts, is_error=not ok)

    return Server("framewright", version=__version__, instructions=INSTRUCTIONS, on_list_tools=on_list, on_call_tool=on_call)


def invoke(eng: Engine, name: str, args: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Run a tool and return MCP-style content blocks."""
    from ..render.gl import ShaderError

    try:
        r: Out = call(eng, name, args)
    except UserError as e:
        return False, [{"type": "text", "text": str(e)}]
    except ShaderError as e:
        return False, [{"type": "text", "text": f"Shader does not compile:\n{e}"}]
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        print(tb, flush=True)
        return False, [{"type": "text", "text": f"Internal error in {name}: {type(e).__name__}: {e}\n{tb[-900:]}"}]
    out: list[dict[str, Any]] = []
    if r.data is not None:
        out.append({"type": "text", "text": r.data if isinstance(r.data, str) else render(r.data)})
    out += [{"type": "image", "data": base64.b64encode(b).decode(), "mimeType": m} for b, m in r.images]
    return True, out or [{"type": "text", "text": "ok"}]


def render(d: Any) -> str:
    """JSON, except that long multi-line strings are shown as text."""
    if isinstance(d, dict) and any(isinstance(v, str) and "\n" in v for v in d.values()):
        rest = {k: v for k, v in d.items() if not (isinstance(v, str) and "\n" in v)}
        return json.dumps(rest, ensure_ascii=False, default=str) + "".join(f"\n\n{k}:\n{v}" for k, v in d.items() if isinstance(v, str) and "\n" in v)
    return json.dumps(d, ensure_ascii=False, default=str)


class LocalOnly:
    """Refuse anything that is not this machine talking to itself: other hosts, and web pages in the browser, those of other programs on
    this machine included. Programs send none of the headers a browser adds; the viewer's own page is the only one that is answered."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            h = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            host = h.get("host", "").rsplit(":", 1)[0]
            own = h.get("origin") in (None, f"http://{h.get('host', '')}")
            asked = h.get("sec-fetch-site") in (None, "same-origin", "none")  # an <img> or a form of another page sends no origin, but this
            opened = h.get("sec-fetch-mode") == "navigate" and h.get("sec-fetch-dest") == "document" and scope["method"] == "GET" and not scope["path"].startswith(("/api", "/mcp"))  # a link to the viewer
            if host not in ("127.0.0.1", "localhost", "[::1]") or not own or not (asked or opened):
                await Response("Framewright only answers this computer", 403)(scope, receive, send)
                return

            async def guarded(m: Any) -> None:
                if m["type"] == "http.response.start":
                    m = {**m, "headers": [*m.get("headers", []), (b"x-frame-options", b"DENY"), (b"content-security-policy", b"frame-ancestors 'none'"), (b"cross-origin-resource-policy", b"same-origin"), (b"x-content-type-options", b"nosniff")]}
                await send(m)

            await self.app(scope, receive, guarded)
            return
        await self.app(scope, receive, send)


def _is_json(req: Request) -> bool:
    """A browser asks first before another page may send this type; anything that merely contains the word it sends at once."""
    return req.headers.get("content-type", "").split(";")[0].strip().lower() == "application/json"


def create_app(eng: Engine) -> Any:
    stamp = code_stamp()
    started = time.time()
    server = make_mcp(eng)
    mcp_app = server.streamable_http_app(streamable_http_path="/")

    async def health(_: Request) -> Response:
        busy = sum(j.status in ("queued", "running") for j in eng.jobs.values())
        return JSONResponse({"app": "framewright", "version": __version__, "stamp": stamp, "pid": os.getpid(), "home": str(home()), "busy": busy, "uptime": round(time.time() - started)})

    async def tools(_: Request) -> Response:
        return JSONResponse({"instructions": INSTRUCTIONS, "tools": [{"name": x.name, "description": x.doc, "inputSchema": x.schema(), "readOnly": x.read_only} for x in TOOLS.values()]})

    async def do_call(req: Request) -> Response:
        if not _is_json(req):
            return JSONResponse({"ok": False, "content": [{"type": "text", "text": "Send application/json"}]}, 415)
        body = await req.json()

        asked: set[str] = set()

        def go() -> tuple[bool, list[dict[str, Any]]]:
            secrets.GIVEN.set(body.get("env") or {})  # for this call only; never kept or printed
            secrets.ASKED.set(asked)
            return invoke(eng, body.get("tool", ""), body.get("args") or {})

        ok, content = await asyncio.to_thread(go)
        return JSONResponse({"ok": ok, "content": content, **({"needs_env": sorted(asked)} if asked else {})})

    # ---- viewer data

    def guard(fn: Any) -> Any:
        async def inner(req: Request) -> Response:
            try:
                return await asyncio.to_thread(fn, req)
            except UserError as e:
                return JSONResponse({"error": str(e)}, 400)

        return inner

    def projects(_: Request) -> Response:
        return JSONResponse(eng.library.list())

    def project(req: Request) -> Response:
        st = eng.store(req.path_params["pid"])
        d = st.doc.model_dump(mode="json", exclude_none=True)
        d["rev"] = st.rev
        for a in d["assets"].values():  # the page shows no words that somebody wanted hidden
            a.pop("private", None)
        for s in d["sequences"].values():
            s["end"] = st.doc.sequences[s["id"]].end()
        d["history"] = st.history(30)
        d["remarks"] = pointing.load(st)["notes"]
        d["last"] = pointing.last_change(st)
        ex = st.folder / "exports"
        d["exports"] = [{"name": f.name, "size": f.stat().st_size, "at": f.stat().st_mtime} for f in sorted(ex.glob("*"), key=lambda f: -f.stat().st_mtime) if f.is_file()][:20] if ex.exists() else []
        d["jobs"] = [j.public() for j in eng.jobs.values() if j.project == st.doc.id][-10:]
        return JSONResponse(d)

    def frame(req: Request) -> Response:
        st = eng.store(req.path_params["pid"])
        t = float(req.query_params.get("t", 0))
        w = int(req.query_params.get("w", 960))
        sid = req.query_params.get("s") or None
        a = eng.frames(st.doc, sid, [t], w)[0]
        return Response(jpeg(a, 85), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def thumb(req: Request) -> Response:
        st = eng.store(req.path_params["pid"])
        a = st.doc.asset(req.path_params["aid"])
        tag = '"' + hashlib.sha1(json.dumps([facts(shown(st.doc, a)), req.query_params.get("t")]).encode()).hexdigest()[:16] + '"'
        if req.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers={"ETag": tag, "Cache-Control": "no-cache"})
        r = call(eng, "media_view", {"project": st.doc.id, "assets": [a.id], "times": [float(req.query_params.get("t", a.duration * 0.3))]} if a.kind in ("video", "matte") else {"project": st.doc.id, "assets": [a.id]})
        b, m = r.images[0]
        return Response(b, media_type=m, headers={"ETag": tag, "Cache-Control": "no-cache"})

    def preview(req: Request) -> Response:
        """A playable low-resolution file of the current timeline (chunks are cached, so this is quick after small edits)."""
        st = eng.store(req.path_params["pid"])
        sid = req.query_params.get("s") or None
        from ..render.export import export

        seq = st.doc.seq(sid)
        doc = st.doc.model_copy(deep=True)
        f = st.folder / "preview" / f"{seq.id}.mp4"
        f.parent.mkdir(exist_ok=True)
        j = eng.submit("preview", "preview", lambda q: export(doc, seq.id, str(f), "draft", {}, progress=lambda a, m: eng.update(q, a, m), cancelled=q.cancel.is_set), st.doc.id)
        return JSONResponse(j.public())

    def media(req: Request) -> Response:
        st = eng.store(req.path_params["pid"])
        rel = req.path_params["path"]
        f = (st.folder / rel).resolve()
        if not any(f.is_relative_to((st.folder / d).resolve()) for d in ("exports", "preview")) or not f.is_file():
            return JSONResponse({"error": "not found"}, 404)
        return FileResponse(f)

    def at(req: Request) -> Response:
        """Which clips lie at a point of the picture."""
        st = eng.store(req.path_params["pid"])
        q = req.query_params
        seq = st.doc.seq(q.get("s") or None)
        return JSONResponse({"clips": [c.id for c in pointing.under(eng, st.doc, seq, float(q.get("t", 0)), float(q.get("x", 0.5)), float(q.get("y", 0.5)))]})

    async def point(req: Request) -> Response:
        """The person selects something, leaves a note, or takes one back."""
        if not _is_json(req):
            return JSONResponse({"error": "Send application/json"}, 415)
        body = await req.json()

        def go() -> Any:
            st = eng.store(req.path_params["pid"])
            do = body.get("do", "look")
            if do == "look":
                return pointing.look(st, body)
            if do == "add":
                r: Any = pointing.add(st, body)
            elif do == "change":
                r = pointing.change(st, str(body.get("id")), body.get("state"), None, body.get("text"))
            elif do == "remove":
                pointing.remove(st, str(body.get("id")))
                r = {"removed": body.get("id")}
            else:
                raise UserError(f"Unknown action {do!r}")
            eng.emit(type="notes", project=st.doc.id)
            return r

        try:
            return JSONResponse(await asyncio.to_thread(go))
        except UserError as e:
            return JSONResponse({"error": str(e)}, 400)

    def notes(req: Request) -> Response:
        return JSONResponse(pointing.load(eng.store(req.path_params["pid"]))["notes"])

    async def events(req: Request) -> Response:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(500)
        loop = asyncio.get_running_loop()

        def push(ev: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(lambda: q.put_nowait(ev) if not q.full() else None)

        eng.listeners.append(push)

        async def gen() -> AsyncIterator[str]:
            try:
                yield 'data: {"type":"hello"}\n\n'
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                        yield f"data: {json.dumps(ev, default=str)}\n\n"
                    except TimeoutError:
                        yield ": keep\n\n"
            finally:
                with contextlib.suppress(ValueError):
                    eng.listeners.remove(push)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    async def shutdown(_: Request) -> Response:
        def end() -> None:
            eng.stop_jobs()
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Timer(0.3, end).start()
        return JSONResponse({"bye": True})

    static = Path(__file__).parent / "static"

    @contextlib.asynccontextmanager
    async def life(app: Starlette) -> AsyncIterator[None]:
        async with server.session_manager.run():
            try:
                yield
            finally:
                await asyncio.to_thread(eng.stop_jobs)

    app = Starlette(
        routes=[
            Route("/api/health", health), Route("/api/tools", tools), Route("/api/call", do_call, methods=["POST"]), Route("/api/events", events),
            Route("/api/shutdown", shutdown, methods=["POST"]), Route("/api/projects", guard(projects)), Route("/api/projects/{pid}", guard(project)),
            Route("/api/projects/{pid}/at", guard(at)), Route("/api/projects/{pid}/notes", guard(notes)), Route("/api/projects/{pid}/point", point, methods=["POST"]),
            Route("/api/projects/{pid}/frame", guard(frame)), Route("/api/projects/{pid}/thumb/{aid}", guard(thumb)),
            Route("/api/projects/{pid}/preview", guard(preview), methods=["POST"]), Route("/api/projects/{pid}/files/{path:path}", guard(media)),
            Mount("/mcp", app=mcp_app), Mount("/", app=StaticFiles(directory=static, html=True)),
        ],
        lifespan=life,
    )  # fmt: skip
    return LocalOnly(app)


def main() -> None:
    import uvicorn

    eng = Engine()
    (home() / "daemon.json").write_text(json.dumps({"pid": os.getpid(), "port": port()}))
    uvicorn.run(create_app(eng), host=HOST, port=port(), log_level="warning", access_log=False, timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
