"""MCP over stdio for Claude Code: a thin bridge to the shared daemon, so every session uses one warm engine."""

from __future__ import annotations

import asyncio
from typing import Any

from . import client


async def serve() -> None:
    import mcp.types as t
    from mcp.server import Server
    from mcp.server.stdio import stdio_server

    info: dict[str, Any] = {}

    async def load() -> dict[str, Any]:
        await asyncio.to_thread(client.ensure)
        return await asyncio.to_thread(client.request, "/api/tools")

    async def on_list(ctx: Any, params: Any) -> Any:
        info.update(await load())
        return t.ListToolsResult(tools=[t.Tool(name=x["name"], description=x["description"], input_schema=x["inputSchema"], annotations=t.ToolAnnotations(read_only_hint=x["readOnly"], open_world_hint=False)) for x in info["tools"]])

    async def on_call(ctx: Any, params: Any) -> Any:
        r: dict[str, Any] = {}
        for attempt in (0, 1):
            sent = False
            try:
                await asyncio.to_thread(client.ensure, attempt == 0)
                sent = True
                r = await asyncio.to_thread(client.call, params.name, params.arguments or {})
                break
            except Exception as e:
                sent = sent and not isinstance(getattr(e, "reason", e), ConnectionRefusedError)
                known = next((x for x in info.get("tools", []) if x["name"] == params.name), None)
                if sent and not attempt and not (known and known["readOnly"]):  # it may have been carried out: an edit twice, a recording twice, a voice paid twice
                    return t.CallToolResult(content=[t.TextContent(text=f"The Framewright engine stopped while it worked on this ({type(e).__name__}). Part of it may be done: look with project_get or jobs before calling again")], is_error=True)
                if attempt:
                    return t.CallToolResult(content=[t.TextContent(text=f"The Framewright daemon is not answering: {e}")], is_error=True)
        parts: list[Any] = [t.TextContent(text=c["text"]) if c["type"] == "text" else t.ImageContent(data=c["data"], mime_type=c["mimeType"]) for c in r["content"]]
        return t.CallToolResult(content=parts, is_error=not r["ok"])

    try:
        info.update(await load())
        text = info["instructions"]
    except Exception:
        text = "Framewright video editor. The local daemon could not start yet; call any tool to retry."
    server = Server("framewright", version="0.1.0", instructions=text, on_list_tools=on_list, on_call_tool=on_call)
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


def main() -> None:
    asyncio.run(serve())
