"""The stdio server, spoken to by a real MCP client, exactly as Claude Code does."""

import asyncio
import os
import socket
import sys

import pytest


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    e = {**os.environ, "FRAMEWRIGHT_PORT": str(free_port()), "FRAMEWRIGHT_HOME": str(tmp_path_factory.mktemp("mcp-home")), "FRAMEWRIGHT_PIN": "1"}
    yield e
    import subprocess

    subprocess.run([sys.executable, "-m", "framewright.cli", "stop"], env=e, capture_output=True)


def test_stdio_roundtrip(env, media):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "framewright.cli", "mcp"], env=env)) as (r, w), ClientSession(r, w) as s:
            info = await s.initialize()
            assert "Framewright" in (info.instructions or "")
            tools = {t.name: t for t in (await s.list_tools()).tools}
            assert {"edit", "view", "listen", "export", "catalog", "check"} <= set(tools)
            assert tools["view"].annotations.readOnlyHint if hasattr(tools["view"].annotations, "readOnlyHint") else True
            out = await s.call_tool("project_create", {"name": "mcp", "format": "320x180"})
            assert '"project": "mcp"' in out.content[0].text
            await s.call_tool("media_import", {"project": "mcp", "paths": [str(media["v30"])]})
            got = await s.call_tool("edit", {"project": "mcp", "ops": [{"op": "add", "asset": "v30.mov", "src_out": 2}], "show": [1]})
            assert [c.type for c in got.content] == ["text", "image"]
            bad = await s.call_tool("edit", {"project": "mcp", "ops": [{"op": "split", "at": 1, "clip": "zzz"}]})
            assert getattr(bad, "is_error", None) or getattr(bad, "isError", None)
            assert "zzz" in bad.content[0].text

    asyncio.run(go())


def test_daemon_refuses_strangers(env):
    import json
    import urllib.error
    import urllib.request

    base = f"http://127.0.0.1:{env['FRAMEWRIGHT_PORT']}"
    ok = json.loads(urllib.request.urlopen(base + "/api/health").read())
    assert ok["app"] == "framewright"
    for h in ({"Host": "evil.example"}, {"Origin": "https://evil.example"}):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/api/projects", headers=h))
        assert e.value.code == 403


def test_http_mcp(env):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def go():
        async with streamable_http_client(f"http://127.0.0.1:{env['FRAMEWRIGHT_PORT']}/mcp/") as streams, ClientSession(streams[0], streams[1]) as s:
            await s.initialize()
            assert len((await s.list_tools()).tools) >= 20
            r = await s.call_tool("project_list", {})
            assert "mcp" in r.content[0].text

    asyncio.run(go())


def test_command_line_without_mcp(env, media, tmp_path):
    """The on-demand route of the skill: every tool from the shell, long arguments on stdin, pictures as files."""
    import json
    import subprocess

    def fw(*args, stdin=None):
        return subprocess.run([sys.executable, "-m", "framewright.cli", *args], env=env, input=stdin, capture_output=True, text=True)

    assert "\nedit " in fw("tools").stdout
    text, schema = fw("tools", "view").stdout.split("\n\n")
    assert text and "project" in json.loads(schema)["properties"]
    unknown = fw("tools", "vieww")
    assert unknown.returncode == 1 and "view" in unknown.stderr
    assert fw("call", "project_create", '{"name": "shell", "format": "320x180"}').returncode == 0
    assert fw("call", "media_import", json.dumps({"project": "shell", "paths": [str(media["v30"])]})).returncode == 0
    ops = {"project": "shell", "ops": [{"op": "add", "asset": "v30.mov", "src_out": 2}], "show": [1]}
    r = fw("call", "edit", "--images", str(tmp_path / "frames"), "-", stdin=json.dumps(ops))
    assert r.returncode == 0, r.stdout + r.stderr
    picture = r.stdout.split("[picture] ")[1].splitlines()[0]
    assert (tmp_path / "frames").samefile(os.path.dirname(picture)) and os.path.getsize(picture) > 0
    assert fw("call", "edit", '{"project": "shell", "ops": [{"op": "split", "at": 1, "clip": "zzz"}]}').returncode == 1
