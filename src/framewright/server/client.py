"""Talks to the daemon, starting it when needed. Kept import-light so MCP start-up is instant."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PORT = int(os.environ.get("FRAMEWRIGHT_PORT", "4756"))
BASE = f"http://127.0.0.1:{PORT}"


def request(path: str, body: Any = None, timeout: float = 30) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def health() -> dict[str, Any] | None:
    try:
        h = request("/api/health", timeout=4)
        return h if h.get("app") == "framewright" else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def log_file() -> Path:
    p = Path(os.environ.get("FRAMEWRIGHT_HOME", "~/Framewright")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p / "daemon.log"


def ensure(restart_if_stale: bool = True) -> dict[str, Any]:
    from .stamp import code_stamp

    h = health()
    if h and restart_if_stale and not os.environ.get("FRAMEWRIGHT_PIN") and h["stamp"] != code_stamp() and not h["busy"]:
        stop()
        h = None
    if h:
        return h
    lg = log_file()
    if lg.exists() and lg.stat().st_size > 5_000_000:
        lg.replace(lg.with_suffix(".old.log"))
    with lg.open("ab") as f:
        subprocess.Popen([sys.executable, "-m", "framewright.server.daemon"], stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
    for _ in range(600):
        time.sleep(0.2)
        h = health()
        if h:
            return h
    tail = lg.read_text(errors="replace")[-800:]
    raise RuntimeError(f"The Framewright daemon did not start on port {PORT}. Log ({lg}):\n{tail}")


def stop() -> bool:
    if not health():
        return False
    try:
        request("/api/shutdown", {}, 5)
    except (urllib.error.URLError, OSError):
        pass
    for _ in range(120):  # running recordings and encoders are ended first
        if not health():
            return True
        time.sleep(0.1)
    return False


def call(tool: str, args: dict[str, Any], timeout: float = 3600) -> dict[str, Any]:
    r = request("/api/call", {"tool": tool, "args": args}, timeout)
    if have := {n: os.environ[n] for n in r.get("needs_env") or [] if os.environ.get(n)}:  # private values travel only when a call asks for them
        r = request("/api/call", {"tool": tool, "args": args, "env": have}, timeout)
    return r
