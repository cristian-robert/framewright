"""An engine that runs for days and serves several sessions: nothing gets stuck, goes on alone, happens twice or belongs to the wrong project."""

import asyncio
import threading
import time
import urllib.error

import pytest

from framewright.ai.registry import Cancelled


@pytest.fixture
def eng():
    from framewright.server.engine import Engine

    return Engine()


def test_a_cancelled_export_gives_its_place_back(eng):
    go = threading.Event()
    slots = 0
    while eng.heavy.acquire(blocking=False):
        slots += 1
    waiting = eng.submit("export", "waits", lambda j: "never", heavy=True)
    waiting.cancel.set()
    assert waiting.done.wait(5) and waiting.status == "cancelled"
    for _ in range(slots):
        eng.heavy.release()
    late = [eng.submit("export", f"busy {i}", lambda j: go.wait(5), heavy=False) for i in range(8)]  # every worker is taken
    queued = eng.submit("export", "cancelled before it starts", lambda j: "never", heavy=True)
    queued.cancel.set()
    go.set()
    assert queued.done.wait(5) and queued.status == "cancelled" and all(j.done.wait(5) for j in late)
    got = 0
    while eng.heavy.acquire(blocking=False):
        got += 1
    assert got == slots


def test_stopping_the_engine_ends_what_runs(eng):
    ended = threading.Event()

    def record(j):
        while not j.cancel.wait(0.02):
            pass
        ended.set()
        raise Cancelled

    j = eng.submit("record", "camera", record)
    time.sleep(0.05)
    t = time.time()
    eng.stop_jobs()
    assert ended.is_set() and j.status == "cancelled" and time.time() - t < 3


def test_a_cancelled_recording_does_not_finish_its_film(eng):
    from framewright.capture.run import _tell

    def film(j):
        j.cancel.set()  # the person changes their mind while the video is written
        _tell(eng, j)(0.9, "writing the video")
        return "kept"

    j = eng.submit("record", "web", film)
    assert j.done.wait(5) and j.status == "cancelled" and j.result is None


def test_models_are_let_go_when_nothing_runs(eng, monkeypatch):
    from framewright.ai import _speech_models as m
    from framewright.server import engine

    gone = []
    monkeypatch.setattr(m, "unload", lambda key=None: gone.append(key))
    monkeypatch.setattr(engine, "IDLE", 1.05)
    j = eng.submit("tool", "one", lambda j: 1)
    j.done.wait(5)
    hold = threading.Event()
    k = eng.submit("tool", "long", lambda j: hold.wait(5))
    time.sleep(1.4)
    assert not gone  # something still runs
    hold.set()
    k.done.wait(5)
    time.sleep(1.4)
    assert gone


@pytest.mark.parametrize(("tool", "error", "calls"), [("edit", ConnectionResetError(), 1), ("record", TimeoutError(), 1), ("view", ConnectionResetError(), 2), ("edit", urllib.error.URLError(ConnectionRefusedError()), 2)])
def test_a_call_that_may_have_been_carried_out_is_not_repeated(monkeypatch, tool, error, calls):
    from framewright.server import client, stdio

    made, server = [], {}
    listed = {"tools": [{"name": "edit", "description": "", "inputSchema": {"type": "object"}, "readOnly": False}, {"name": "view", "description": "", "inputSchema": {"type": "object"}, "readOnly": True}], "instructions": ""}

    def call(name, args):
        made.append(name)
        if len(made) == 1:
            raise error
        return {"ok": True, "content": [{"type": "text", "text": "done"}]}

    class Server:
        def __init__(self, *a, **k):
            server.update(k)

        async def run(self, *a):
            pass

        def create_initialization_options(self):
            return None

    monkeypatch.setattr(client, "ensure", lambda *a: None)
    monkeypatch.setattr(client, "request", lambda *a, **k: listed)
    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr("mcp.server.Server", Server)

    class Params:
        name, arguments = tool, {}

    async def go():
        await stdio.serve()
        return await server["on_call_tool"](None, Params())

    class Nothing:
        async def __aenter__(self):
            return None, None

        async def __aexit__(self, *a):
            return None

    monkeypatch.setattr("mcp.server.stdio.stdio_server", Nothing)
    r = asyncio.run(go())
    assert len(made) == calls and ("may be done" in r.content[0].text) == (calls == 1)


def test_a_copied_project_has_its_own_recordings(run, engine, project, media, tmp_path):
    import shutil

    p, _, _ = project
    st = engine.store(p)
    d = st.folder / "recordings" / "take-1"
    d.mkdir(parents=True)
    shutil.copy(media["v30"], d / "video.mov")
    a = run("media_import", project=p, paths=[str(d / "video.mov")]).data["assets"][0].split()[0]
    run("project_history", project=p, action="snapshot", name="before")
    n = engine.store(run("project_history", project=p, action="duplicate", name="own copy").data["project"])
    q = n.doc.assets[a].path
    assert str(n.folder.resolve()) in q and q != st.doc.assets[a].path
    run("project_history", project=p, action="delete")
    run("project_history", project=n.doc.id, action="restore", name="before")
    from pathlib import Path

    assert Path(n.doc.assets[a].path).exists() and str(n.folder.resolve()) in n.doc.assets[a].path
